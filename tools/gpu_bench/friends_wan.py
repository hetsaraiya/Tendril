"""Compare two b13733 RPC clients without moving or restarting the participants."""

import contextlib
import hashlib
import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import friends_run as run
import worker as w
from friends_run import require

LIBRARIES = ("libggml-rpc.so", "libllama.so.1")
ORDER = ("release", "wan", "wan", "release")
PROMPTS = (
    (0, "What is the capital of France?"),
    (1, "What is the capital city of Japan?"),
    (2, ("We are playing a trivia game on world geography. You will be asked one question about a country in Europe. "
        "What is the capital of Italy? Please give me just the name of the city.")),
    (0, "Please answer a geography question. What is the capital of France? Answer with just the city name."),
    (1, ("I am making a list of capitals for a school geography project. What is the capital of Japan? "
        "Answer with just the city name.")),
)
SAMPLES = (0, 1, 2, 3, 4, 0, 2)


def select_client(host, kind, libraries):
    """Redirect only the host's observed llama-server. Leave installed files and peers untouched."""
    require(kind in ORDER, "unknown RPC client")
    server = host.server.resolve()
    if kind == "wan":
        folder = host.root / "wan"
        if not folder.exists():
            folder.mkdir(mode=0o700)
            # Loading backends follows /proc/self/exe, so copy the executable.
            shutil.copy2(server, folder / server.name)
            for item in server.parent.iterdir():
                if item.name not in LIBRARIES and item.name != server.name and item.is_file():
                    (folder / item.name).symlink_to(item.resolve())
            for name in LIBRARIES:
                src = libraries / name
                require(src.is_file() and not src.is_symlink(), "missing WAN library")
                shutil.copyfile(src, folder / name)
        server = folder / server.name
    w.observe_engine(host.root, server, library_dir=server.parent)
    return server


def loaded_files(host, server):
    """Confirm the requested executable and libraries actually served this deployment."""
    logs = list(host.root.glob("engine-*.log"))
    require(len(logs) == 1, "expected one running llama-server")
    proc = Path("/proc") / str(int(logs[0].stem.split("-")[1]))
    require((proc / "exe").samefile(server) and (proc / "fd/1").samefile(logs[0]), "wrong serving process")
    mappings = {line.split(maxsplit=5)[-1] for line in (proc / "maps").read_text().splitlines()}
    files = {"llama-server": w.digest(server)}
    for name in LIBRARIES:
        path = (server.parent / name).resolve(strict=True)
        require(str(path) in mappings, "wrong active host library")
        files[name] = w.digest(path)
    if host.gpu:
        require(any(Path(path).name.startswith("libggml-cuda.so") for path in mappings), "missing CUDA backend")
    return files, proc


def release(host, proc):
    deployment = host.status()["deployments"][0]
    w.control(host.port, "models/unload", host.token, {"model": deployment["name"]})
    run.wait_until(lambda: not proc.exists() and not host.status()["deployments"], 20, "server did not unload")
    # Let each member receive the stop command and release its GPU allocations.
    time.sleep(2)


def compare(host, model, libraries, simultaneous, *, deadline, on_trial=None):
    """One session, four deployments. Use the same machines, prompts and build throughout."""
    case = host.case or ""
    require(case in ("", "bolt74_iq3"), "unknown comparison workload")
    if case:
        # w.weights verifies the full file when fetching it. A second 31 GB
        # read here would change the page cache before the first deployment.
        require(host.gpu and model.name in run.case_files(case, False), "unexpected capacity model")
    else:
        require(w.digest(model) == run.SLM["sha256"], "unexpected model file")
    trials = []
    for trial, kind in enumerate(ORDER):
        require(time.monotonic() < deadline, "insufficient time for another deployment")
        selected = select_client(host, kind, libraries)
        layout = host.load(model, min(620 if case else 180, deadline - time.monotonic()))
        files, proc = loaded_files(host, selected)
        ready_links = host.snapshot()["links"]
        deployment = host.status()["deployments"][0]["id"]
        print("Client loaded", trial, kind, layout["load_s"], flush=True)
        members = simultaneous(trial, deployment)
        record = {"layout": layout, "nodes": members, "ready_links": ready_links, "participants": 3,
                  "verified": True}
        if case:
            record.update(case=case, prefetch=True)
        if host.gpu:
            record["provisioners"] = ["Modal", "Lightning AI", "Modal"]
            run.validate(record)
        else:
            for i, m in enumerate(members):
                run.check_answer(m["answers"][0], i)
        # Vary the prompt length one request at a time so the batch the
        # engine receives is independent of network scheduling.
        samples = []
        for index in SAMPLES:
            require(time.monotonic() < deadline, "request deadline exceeded")
            question, prompt = PROMPTS[index]
            answer = host.ask(question, question=prompt)
            run.check_answer(answer, question)
            samples.append(answer)
            print("Client sample", trial, index, answer["first_s"], answer["wall_s"], flush=True)
        require(host.snapshot()["requests"] == 3 + len(samples), "unexpected extra traffic")
        trials.append({"client": kind, "files": files, "group": record, "samples": samples})
        if on_trial:
            on_trial(trial, trials[-1])
        release(host, proc)
    return {"trials": trials, "cpu_only": not host.gpu, "verified": True}


def summarize(data, *, rehearsal=False):
    require(data.get("verified") is True and data.get("cpu_only") is rehearsal, "wrong evidence type")
    trials = data["trials"]
    require(tuple(t["client"] for t in trials) == ORDER, "missing or reordered trials")
    case = trials[0]["group"].get("case", "")
    require(case == "" or (case == "bolt74_iq3" and not rehearsal), "unsupported comparison")
    context = run.CAPACITY[case]["ctx"] if case else 512
    model_hash = next(iter(run.case_files(case, False).values())) if case else run.SLM["sha256"]
    hashes = {}
    deployments = set()
    host_end = 0.0
    answers, prompts, assignments, devices = [], [], [], []
    for t in trials:
        record, files = t["group"], t["files"]
        if not rehearsal:
            run.validate(record)
            require(record["provisioners"] == ["Modal", "Lightning AI", "Modal"], "wrong services")
            east, west = record["nodes"][1:]
            deployment = east.get("deployment")
            require(isinstance(deployment, str) and deployment and deployment == west.get("deployment")
                    and deployment not in deployments, "stale or inconsistent deployment")
            deployments.add(deployment)
            devices.append([(m["identity"]["cloud"], m["identity"]["region"], m["identity"]["gpu"]["name"],
                             m["identity"]["binary"]) for m in record["nodes"]])
        require(set(files) == {"llama-server", *LIBRARIES} and
                all(re.fullmatch("[0-9a-f]{64}", digest) for digest in files.values()), "missing library identity")
        require(hashes.setdefault(t["client"], files) == files, "inconsistent client files")
        layout = record["layout"]
        require(record.get("case", "") == case and bool(record.get("prefetch")) == bool(case)
                and layout["context"] == context and layout["slots"] == 3 and
                layout["model_sha256"] == model_hash, "wrong workload")
        assignments.append([(s["machine"], s["layers"], s["weight_bytes"]) for s in layout["stages"]])
        replies = []
        for i, m in enumerate(record["nodes"]):
            require(len(m["answers"]) == 1, "expected one simultaneous round")
            run.check_answer(m["answers"][0], i)
            replies.append(m["answers"][0])
        # All serial measurements and the first request of each opening
        # round use one host clock. Allow for timestamps rounded to 0.1 ms.
        for sample in [replies[0], *t["samples"]]:
            require(sample["sent"] + 0.0002 >= host_end, "overlapping or replayed host request")
            host_end = sample["sent"] + sample["wall_s"]
        lengths = []
        for sample, index in zip(t["samples"], SAMPLES, strict=True):
            question, prompt = PROMPTS[index]
            run.check_answer(sample, question)
            require(sample["prompt_digest"] == hashlib.sha256(prompt.encode()).hexdigest() and
                    sample["prompt_tokens"] > 0 and sample["first_s"] > 0, "invalid sample")
            lengths.append(sample["prompt_tokens"])
            replies.append(sample)
        require(len(set(lengths[:len(PROMPTS)])) == len(PROMPTS)
                and all(lengths[i] == lengths[j] for i, j in enumerate(SAMPLES)), "wrong prompt lengths")
        answers.append([(a["digest"], a["tokens"]) for a in replies])
        prompts.append(lengths)
    require(hashes["release"]["llama-server"] == hashes["wan"]["llama-server"] and
            all(hashes["release"][n] != hashes["wan"][n] for n in LIBRARIES), "client change not isolated")
    require(all(d == devices[0] for d in devices), "different participants")
    require(all(p == prompts[0] for p in prompts), "different prompt sizes")
    require(all(a == answers[0] for a in answers), "outputs changed between trials")
    require(all(a == assignments[0] for a in assignments), "different layer assignments")
    metrics = {}
    for group, indices in (("new_lengths", range(len(PROMPTS))), ("repeats", range(len(PROMPTS), len(SAMPLES)))):
        for key in ("first_s", "wall_s"):
            pairs = [(trials[a]["samples"][i][key], trials[b]["samples"][i][key])
                     for a, b in ((0, 1), (3, 2)) for i in indices]
            saved = [100 * (1 - b / a) for a, b in pairs]
            metrics[group + "_" + key] = {
                "pairs": len(pairs),
                "release": round(median(a for a, _ in pairs), 4),
                "wan": round(median(b for _, b in pairs), 4),
                "median_saved_pct": round(median(saved), 1),
                "min_saved_pct": round(min(saved), 1),
                "passes_saved_pct": [round(median(batch), 1) for batch in
                                     (saved[:len(indices)], saved[len(indices):])],
            }
    return {"cpu_only": rehearsal, "matching_replies": len(trials) * len(answers[0]),
            "prompt_lengths": prompts[0], **metrics}


def rehearse(binary_dir, server, model, libraries):
    """Check the loader and the four deployments locally without cloud access."""
    from friends_guest import join_round

    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        root = Path(folder)
        port = w.free_port()
        url = f"http://127.0.0.1:{port}"
        auth = run.relay(stack, root, binary_dir / "tendril-relay", port)
        nodes = []
        invite = None
        for i in range(3):
            local = root / str(i)
            local.mkdir()
            node = run.Node(stack, local, i, binary_dir / "tendril", server, False)
            session = node.start(url, auth, invite)
            if not i:
                invite = session
            nodes.append(node)
        host = nodes[0]
        run.wait_until(lambda: host.connected(), 30, "incomplete group")

        previous = ""

        def simultaneous(trial, deployment):
            nonlocal previous
            with ThreadPoolExecutor(3) as pool:
                east = pool.submit(join_round, nodes[1], 30, other_than=previous)
                sync = time.time() + 0.5
                first = pool.submit(host.ask, 0, sync)
                last = pool.submit(nodes[2].ask, 2, sync)
                reply = east.result()
                require(reply["deployment"] == deployment, "stale reply")
                previous = deployment
                answers = [first.result(), reply["answers"][0], last.result()]
                return [{"index": n.index, "identity": n.snapshot(), "answers": [a]}
                        for n, a in zip(nodes, answers, strict=True)]

        return compare(host, model, libraries, simultaneous, deadline=time.monotonic() + 450)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--libraries", type=Path)
    args = parser.parse_args()
    if args.report:
        from friends_evidence import read_record
        study = read_record(args.report.read_text())
    else:
        if not (args.bin and args.model and args.libraries and shutil.which("llama-server")):
            parser.error("use --bin, --model, --libraries with b13733 on PATH, or --report")
        study = rehearse(args.bin.resolve(), Path(shutil.which("llama-server")).resolve(),
                         args.model.resolve(), args.libraries.resolve())
    print(json.dumps(summarize(study, rehearsal=not args.report), indent=2))

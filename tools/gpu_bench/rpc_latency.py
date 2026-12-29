"""Compare LFM3 boundaries or RPC modules using two local CPU agents and added delay."""

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from statistics import median

import worker

ENGINE = worker.MANIFEST["llama"]
ARCHIVE = ENGINE["files"][f"llama-{ENGINE['tag']}-bin-ubuntu-x64.tar.gz"]
MODEL = next(iter(worker.MANIFEST["models"]["liquid"]["files"].values()))
VISION_FILES = worker.MANIFEST["models"]["vision"]["files"]
VISION = next(v for k, v in VISION_FILES.items() if not k.startswith("mmproj"))
PROJECTOR = next(v for k, v in VISION_FILES.items() if k.startswith("mmproj"))
BLOCKS, CONTEXT, TOKENS = 24, 1024, 12
PLUGIN = "libggml-rpc.so"
PEER_HASH = "ac8ee6bbfccdbc3e19c7699d3ddc6e2536b87acd5a2a0a316b443e01850ba4ee"


def schedule(cuts):
    """Repeat in reverse deployment order. Balance delay order within each load."""
    for order in (cuts, cuts[::-1]):
        for cut in order:
            yield (
                cut,
                [
                    (i, ms)
                    for i in range(len(worker.PROMPTS))
                    for ms in ((0, 10) if (i + order.index(cut)) % 2 == 0 else (10, 0))
                ],
            )


def delay(root, ms):
    tmp = root / "next"
    tmp.write_text(str(ms))
    tmp.replace(root / "rtt")


def summarize_trace(raw, first):
    # These are contiguous runs of writes in one direction, not RPC message
    # counts. Several reads may correspond to the same logical transfer.
    rows = [line.split() for line in raw.splitlines()]
    if {r[0] for r in rows} != {"to", "from"}:
        raise ValueError("missing bidirectional RPC traffic")

    def phases(events):
        return sum(side == "to" for side, _ in itertools.groupby(r[0] for r in events))

    return {
        "sent": sum(int(n) for d, n, _, _ in rows if d == "to"),
        "received": sum(int(n) for d, n, _, _ in rows if d == "from"),
        "delay_us": round(median(int(us) for _, _, us, _ in rows)),
        "phases": phases(rows),
        "post_phases": phases(r for r in rows if float(r[3]) > first),
    }


def image_tasks():
    # Four different counts followed by two spatial questions about colors.
    counts = list(itertools.islice(worker.task_set(True), 24, 28))
    return counts + [next(worker.image_dialogue(i)) for i in (0, 3)]


def image_request(port, question):
    prompt, expected = question
    req = {
        "model": "test",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        **worker.chat_options(None, 48),
    }
    parts, first, finish, usage = [], None, None, {}
    start = time.perf_counter()
    with worker.post(port, "v1/chat/completions", req, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: ") or line.strip().endswith(b"[DONE]"):
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                content = choice.get("delta", {}).get("content")
                if content:
                    first = first or time.perf_counter()
                    parts.append(content)
    end = time.perf_counter()
    text = "".join(parts)
    if not first or not text.strip() or not usage:
        raise ValueError("missing streamed image answer or token counts")
    return {
        "tokens": usage["completion_tokens"],
        "prefill_n": usage["prompt_tokens"],
        "digest": hashlib.sha256(text.encode()).hexdigest(),
        "finish": finish,
        "ttft_ms": round((first - start) * 1000, 2),
        "elapsed_ms": round((end - start) * 1000, 2),
        "expected": expected,
        "correct": worker.matches(text, expected),
    }


@contextlib.contextmanager
def agents(root, binary, engine, peer_engine=None):
    token = secrets.token_hex(32)
    port, ctl = worker.free_port(), worker.free_port()
    while port == ctl:
        ctl = worker.free_port()
    delay(root, 0)
    wrapper = root / "relay"
    relay = Path(__file__).resolve().with_name("rpc_relay.py")
    wrapper.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, "-I", str(relay)]) + ' "$@"\n')
    wrapper.chmod(0o700)
    host = "127.0.0.1"
    env = {
        "HOME": str(root),
        "TENDRIL_TOKEN": token,
        "TRIAL": str(root),
        "PATH": os.defpath,
        "TENDRIL_LLAMA_SERVER": str(worker.observe_engine(root, engine / "llama-server")),
        "REAL_RPC": str((peer_engine or engine) / "ggml-rpc-server"),
        "TENDRIL_GGML_RPC_SERVER": str(wrapper),
        "TENDRIL_CACHE": str(root / "cache"),
        "LD_LIBRARY_PATH": str(engine),
        "CUDA_VISIBLE_DEVICES": "",
    }
    head = [
        binary,
        "serve",
        "--host",
        host,
        "--port",
        str(port),
        "--cluster-port",
        str(ctl),
        "--cluster-bind",
        host,
        "--name",
        "head",
    ]
    join = [binary, "join", f"{host}:{ctl}", "--cluster-bind", host, "--name", "peer"]
    with (
        worker.launched(head, f"http://{host}:{port}/health", root / "head.log", env=env, graceful=True),
        (root / "peer.log").open("wb") as log,
    ):
        peer = subprocess.Popen(join, env=env, stdout=log, stderr=log)
        try:
            for _ in range(300):
                if len(worker.control(port, "status", token)["machines"]) == 2:
                    break
                if peer.poll() is not None:
                    raise RuntimeError("peer exited")
                time.sleep(0.2)
            else:
                raise TimeoutError("peer connection")
            worker.FRONTENDS.add(port)
            yield port, token
            worker.control(port, "stop", token, {})
        finally:
            worker.FRONTENDS.discard(port)
            if peer.poll() is None:
                peer.send_signal(signal.SIGINT)
                try:
                    peer.wait(15)
                except subprocess.TimeoutExpired:
                    peer.kill()
                    peer.wait()


def load_split(port, token, root, model, cut):
    req = {"engine": "llama.cpp", "model": str(model), "context": CONTEXT, "concurrency": 1, "split_at": cut}
    plan = worker.control(port, "plan", token, req)
    if not plan["fits"]:
        raise RuntimeError(plan["reason"])

    def check(layout):
        if (
            [s["layers"] for s in layout["stages"]] != [[0, cut], [cut, BLOCKS]]
            or [s["serves_api"] for s in layout["stages"]] != [True, False]
            or layout["vision"] != model.is_dir()
            or not any("--rpc" in cmd for _, cmd in layout["commands"])
        ):
            raise RuntimeError("unexpected engine placement")

    check(plan)
    worker.control(port, "models", token, dict(req, expect_version=plan["pool_version"]))
    for _ in range(900):
        deployed = worker.control(port, "status", token)["deployments"]
        if deployed and deployed[0]["status"] == "ready":
            break
        if deployed and deployed[0]["status"] == "failed":
            raise RuntimeError("load failed")
        time.sleep(0.2)
    else:
        raise TimeoutError("RPC model load")
    check(deployed[0]["plan"])
    logs = "\n".join(worker.offload_logs(root))
    remote = max(
        (float(x) for x in re.findall(r"RPC0.*model buffer size\s*=\s*([0-9.]+) MiB", logs)), default=0
    )
    offload = f"{BLOCKS + 1 - cut}/{BLOCKS + 1}"
    if (
        sum(r["state"] == "ready" for r in deployed[0]["roles"]) != 2
        or not remote
        or f"offloaded {offload} layers" not in logs
    ):
        raise RuntimeError("missing remote layer evidence")
    return {"offload": offload, "remote_mib": remote}


def loaded_plugin(pid, expected):
    files = {
        s.split(None, 5)[-1]
        for s in Path(f"/proc/{pid}/maps").read_text().splitlines()
        if s.endswith("/" + PLUGIN)
    }
    if files != {str(expected.resolve())}:
        raise RuntimeError("unexpected RPC module loaded")
    return worker.digest(expected)


def run(root, binary, engine, model, cut, pairs, peer_engine=None):
    with agents(root, binary, engine, peer_engine) as (port, token):
        evidence = load_split(port, token, root, model, cut)
        if peer_engine:
            [log] = root.glob("engine-*.log")
            evidence["plugin"] = loaded_plugin(int(log.stem.split("-")[1]), engine / PLUGIN)
            evidence["peer"] = loaded_plugin(int((root / "peer-pid").read_text()), peer_engine / PLUGIN)
        worker.complete(port, "Hello, the capital of Finland is", TOKENS)
        images = image_tasks() if model.is_dir() else None

        def request(i):
            if images:
                return image_request(port, images[i])
            return worker.complete(port, worker.PROMPTS[i], TOKENS, timeout=240)

        samples = []
        with (root / "trace").open() as trace:
            for k, (index, ms) in enumerate(pairs):
                if k % 2 == 0:
                    delay(root, 0)
                    request(index)
                delay(root, ms)
                trace.read()
                marker = root / "recording"
                marker.touch()
                start = time.perf_counter()
                result = request(index)
                marker.unlink()
                traffic = summarize_trace(trace.read(), start + result["ttft_ms"] / 1000)
                samples.append(dict(index=index, rtt_ms=ms, **result, **traffic))
                print(cut, index, ms, result["elapsed_ms"], traffic["phases"], flush=True)
        delay(root, 0)
        quality = [worker.answer(port, q, None) for q in worker.QA]
        return dict(cut=cut, **evidence, samples=samples, quality=quality)


def experiment(args):
    vision = args.model.is_dir()
    if vision and {p.name for p in args.model.glob("*.gguf")} != set(VISION_FILES):
        raise ValueError("a directory must contain only the pinned LFM3-VL GGUF and F16 projector")
    files = [(args.model / k, v) for k, v in VISION_FILES.items()] if vision else [(args.model, MODEL)]
    for path, expected in [*files, (args.archive, ARCHIVE)]:
        if path.stat().st_size != expected["bytes"] or worker.digest(path) != expected["sha256"]:
            raise ValueError("expected the pinned CPU archive and LFM3 or LFM3-VL files")
    labels = args.cuts or [19, 20]
    if args.plugins:
        if not 0 < args.at < BLOCKS:
            raise ValueError("invalid fixed split")
        labels = ["stock", "batched"]
    elif len(set(labels)) != 2 or not all(0 < cut < BLOCKS for cut in labels):
        raise ValueError("supply two distinct block counts from 1 to 23")
    meta = {
        "binary": worker.digest(args.binary),
        "archive": ARCHIVE["sha256"],
        "model": (VISION if vision else MODEL)["sha256"],
        "context": CONTEXT,
    }
    if vision:
        meta["projector"] = PROJECTOR["sha256"]
    with tempfile.TemporaryDirectory() as tmp, args.out.open("x") as out:
        with tarfile.open(args.archive) as tf:
            tf.extractall(tmp, filter="data")
        engine = Path(tmp) / ("llama-" + ENGINE["tag"])
        if args.plugins and worker.digest(engine / PLUGIN) != PEER_HASH:
            raise ValueError("unexpected release plugin")
        for label, pairs in schedule(labels):
            with tempfile.TemporaryDirectory() as root:
                client = engine
                if args.plugins:
                    client = Path(root) / "client"
                    shutil.copytree(engine, client, symlinks=True)
                    shutil.copyfile(args.plugins / label / PLUGIN, client / PLUGIN)
                    print("plugin", label, flush=True)
                row = run(
                    Path(root),
                    args.binary.resolve(),
                    client,
                    args.model.resolve(),
                    args.at if args.plugins else label,
                    pairs,
                    engine if args.plugins else None,
                )
                if args.plugins:
                    row["variant"] = label
                print(json.dumps(dict(**meta, **row), separators=(",", ":")), file=out, flush=True)


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def check_answers(row, images=None):
    if len(row["quality"]) != len(worker.QA) or not all(
        type(score) is bool
        and valid_hash(digest)
        and finish in ("stop", "length")
        and type(nonempty) is bool
        and (not score or nonempty)
        for score, digest, finish, nonempty in row["quality"]
    ):
        raise ValueError("incomplete quality checks")
    for s in row["samples"]:
        if images:
            if (
                not 0 < s["tokens"] <= 48
                or s["finish"] not in ("stop", "length")
                or s["expected"] != images[s["index"]][1]
                or type(s["correct"]) is not bool
            ):
                raise ValueError("invalid image answer")
        elif s["tokens"] != TOKENS:
            raise ValueError("wrong completion length")
        if (
            not valid_hash(s["digest"])
            or s["prefill_n"] <= 0
            or not 0 < s["ttft_ms"] < s["elapsed_ms"] < math.inf
        ):
            raise ValueError("invalid sample")


def local_control(rows):
    """Validate partial offload separately from the full-GPU throughput trials."""
    if [r["kind"] for r in rows] != ["local_start"] + ["local_split"] * 8 + ["local_end"]:
        raise ValueError("incomplete local CPU/GPU control")
    meta, *runs, end = rows
    if (
        meta["gpu"]["name"].split()[-1] != "T4"
        or meta["tag"] != ENGINE["tag"]
        or any(meta[k] != v for k, v in worker.provenance(["liquid"], CONTEXT).items())
        or end["deployments"] != len(runs)
    ):
        raise ValueError("wrong control environment")
    cuts = [0, 18, 19, 20]
    for i, (row, cut) in enumerate(zip(runs, cuts + cuts[::-1], strict=True)):
        if (
            row["trial"] != i
            or row["cut"] != cut
            or row["offload"] != f"{25 - cut}/25"
            or not 0 < row["gpu_mib"] <= row["delta_mib"] <= meta["gpu"]["total"]
            or [s["index"] for s in row["samples"]] != list(range(len(worker.PROMPTS)))
        ):
            raise ValueError("missing local offload or prompt evidence")
        check_answers(row)
        if [s["prefill_n"] for s in row["samples"]] != [s["prefill_n"] for s in runs[0]["samples"]]:
            raise ValueError("different prompt lengths")
    out = []
    for order in (runs[:4], runs[4:]):
        group = {r["cut"]: r for r in order}
        a, b = (group[cut]["samples"] for cut in (19, 20))
        changes = [100 * (1 - y["elapsed_ms"] / x["elapsed_ms"]) for x, y in zip(a, b)]
        out.append(
            {
                "cuts": cuts,
                "first": order[0]["cut"],
                "elapsed_ms": [median(s["elapsed_ms"] for s in group[cut]["samples"]) for cut in cuts],
                "ttft_ms": [median(s["ttft_ms"] for s in group[cut]["samples"]) for cut in cuts],
                "correct": [sum(q[0] for q in group[cut]["quality"]) for cut in cuts],
                "quality_matched_19_20": group[19]["quality"] == group[20]["quality"],
                "identical_19_20": sum(x["digest"] == y["digest"] for x, y in zip(a, b)),
                "reduction_pct_19_20": round(median(changes), 2),
                "worst_pct_19_20": round(min(changes), 2),
            }
        )
    return out


def compare(rows):
    if len(rows) != 4:
        raise ValueError("need four deployments")
    plugins = any("variant" in r for r in rows)
    images = image_tasks() if any("projector" in r for r in rows) else None
    field = "variant" if plugins else "cut"
    labels = [r[field] for r in rows[:2]]
    if plugins:
        hashes = {r["variant"]: r["plugin"] for r in rows}
        if (
            labels != ["stock", "batched"]
            or len(set(hashes.values())) != 2
            or not all(valid_hash(h) for h in hashes.values())
            or any(r["peer"] != PEER_HASH or r["plugin"] != hashes[r["variant"]] for r in rows)
            or len({r["remote_mib"] for r in rows}) != 1
        ):
            raise ValueError("plugin comparison mixed builds, peers or model buffers")
    if len(set(labels)) != 2 or not all(0 < r["cut"] < BLOCKS for r in rows):
        raise ValueError("invalid split pair")
    for r, (label, pairs) in zip(rows, schedule(labels), strict=True):
        cut = rows[0]["cut"] if plugins else label
        if (
            not valid_hash(r["binary"])
            or r["binary"] != rows[0]["binary"]
            or r["archive"] != ARCHIVE["sha256"]
            or r["model"] != (VISION if images else MODEL)["sha256"]
            or r.get("projector") != (PROJECTOR["sha256"] if images else None)
            or r["context"] != CONTEXT
            or r[field] != label
            or r["cut"] != cut
            or r["offload"] != f"{BLOCKS + 1 - cut}/{BLOCKS + 1}"
            or not 0 < r["remote_mib"] < 2048
        ):
            raise ValueError("invalid deployment or remote layer evidence")
        if [(s["index"], s["rtt_ms"]) for s in r["samples"]] != pairs:
            raise ValueError("missing or misordered samples")
        check_answers(r, images)
        for s in r["samples"]:
            if (
                min(s["received"], s["sent"], s["phases"]) <= 0
                or not 0 <= s["post_phases"] <= s["phases"]
                or not s["rtt_ms"] * 500 <= s["delay_us"] < math.inf
            ):
                raise ValueError("invalid timing or relay trace")
    quality = all(r["quality"] == rows[0]["quality"] for r in rows)
    summaries = []
    for ms in (0, 10):
        for k in (0, 2):
            ordered = {r[field]: r for r in rows[k : k + 2]}
            a, b = [[s for s in ordered[label]["samples"] if s["rtt_ms"] == ms] for label in labels]
            if [s["prefill_n"] for s in a] != [s["prefill_n"] for s in b]:
                raise ValueError("different prompt lengths")
            changes = [100 * (1 - y["elapsed_ms"] / x["elapsed_ms"]) for x, y in zip(a, b)]
            same = sum(x["digest"] == y["digest"] for x, y in zip(a, b))
            results = {
                key: [median(s[key] for s in group) for group in (a, b)]
                for key in ("elapsed_ms", "ttft_ms", "sent", "received", "phases", "post_phases", "delay_us")
            }
            if images:
                results["images_correct"] = [sum(s["correct"] for s in group) for group in (a, b)]
            summaries.append(
                dict(
                    rtt_ms=ms,
                    first=rows[k][field],
                    cuts=[ordered[label]["cut"] for label in labels],
                    reduction_pct=round(median(changes), 2),
                    worst_pct=round(min(changes), 2),
                    identical=same,
                    quality_matched=quality,
                    correct=[sum(q[0] for q in ordered[label]["quality"]) for label in labels],
                    **results,
                )
            )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", type=Path, help="replay an existing JSONL offline")
    mode.add_argument("--local-report", type=Path, help="check a single-T4 control log or JSONL offline")
    parser.add_argument("--model", type=Path, help="LFM3 GGUF file or directory with LFM3-VL and projector")
    parser.add_argument("--archive", type=Path, help="pinned llama.cpp Ubuntu CPU tarball")
    parser.add_argument("--binary", type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--cuts", nargs=2, type=int, help="first-stage block counts (default 19 20)")
    layout.add_argument(
        "--plugins", type=Path, help="compare stock and batched client plugins at a fixed split"
    )
    parser.add_argument("--at", type=int, help="fixed CPU block count for --plugins (default 19)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.at is not None and not args.plugins:
        parser.error("--at requires --plugins")
    if args.at is None:
        args.at = 19
    if args.local_report:
        from analyze import records

        rows = [r for r in records(args.local_report) if r["kind"].startswith("local_")]
        for summary in local_control(rows):
            print(json.dumps(summary))
        if args.out:
            with args.out.open("x") as out:
                for row in rows:
                    print(json.dumps(row, separators=(",", ":")), file=out)
        return
    if args.report is None:
        if not all((args.model, args.archive, args.binary, args.out)):
            parser.error("provide --model, --archive, --binary and --out, or use --report")
        experiment(args)
    with (args.report or args.out).open() as source:
        for row in compare([json.loads(line) for line in source]):
            print(json.dumps(row))


if __name__ == "__main__":
    main()

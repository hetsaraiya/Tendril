"""Shared checks for the CLI friends workflow. Does not rent compute."""

import contextlib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import worker as w

SLM = {
    "repo": "bartowski/SmolLM2-135M-Instruct-GGUF",
    "revision": "09816acd5d99df7be770d85ea30822623dab342c",
    "file": "SmolLM2-135M-Instruct-Q4_K_M.gguf",
    "bytes": 105454432,
    "sha256": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
}
PROMPTS = [
    ("What is the capital of France? Answer with just the city name.", "paris"),
    ("What is the capital of Japan? Answer with just the city name.", "tokyo"),
    ("What is the capital of Italy? Answer with just the city name.", "rome"),
]
COLORS = ("red", "green", "blue")
VISION = w.MANIFEST["models"]["vision"]
VISION_PROMPT = "Which solid color fills this image? Reply with one word: red, green or blue."
VISION_CAPS = ("2150MiB", "1130MiB", "1130MiB")
# One nonempty remote block keeps the two-network smoke test small and
# makes its egress predictable. This is a connectivity and quality test.
PAIR_CAPS = ("4096MiB", "900MiB")
# The host models the usable share of a smaller unified-memory participant.
# The worker budgets for Bolt follow examples/friends.toml, irrespective of
# actual physical GPU capacity. In every case the file exceeds each budget.
CAPACITY = {
    "granite": {"caps": ("2GiB", "1675MiB", "1675MiB"), "ctx": 1024, "blocks": 40,
                "egress_mib": 1950, "remote_gb": 1.6},
    "bolt74_iq3": {"caps": ("8GiB", "14221MiB", "14221MiB"), "ctx": 2048, "blocks": 88,
                   "egress_mib": 3200, "remote_gb": 26},
    "qwen4": {"caps": ("8GiB", "10GiB", "10GiB"), "ctx": 2048, "blocks": 40,
              "egress_mib": 3600, "remote_gb": 18},
}

# Counts and payloads for the pinned text-only 41/36/11 partition.
# Read independently from the 763-entry GGUF directory at each threshold.
BOLT_WAN_CACHE = ((172, 12652068864), (157, 12670509056))


def case_files(case, vision):
    return {name: f["sha256"] for name, f in w.MANIFEST["models"][case]["files"].items()
            if vision or not name.startswith("mmproj")}


def pinned_source(spec):
    part = min(f for f in spec["files"] if not f.startswith("mmproj"))
    return f"{spec['repo']}/{part}@{spec['revision']}"


def require(ok, problem):
    if not ok:
        raise RuntimeError(problem)


def card_is(name, family):
    return bool(re.search(rf"\b{re.escape(family)}\b", name))


def correct(answer, index, vision):
    if vision:
        return re.findall(r"\b(?:red|green|blue)\b", answer.lower()) == [COLORS[index]]
    return PROMPTS[index][1] in answer.lower()


def check_answer(a, index, vision=False):
    require(a["question"] == index and a["correct"] and correct(a["answer"], index, vision), "incorrect answer")
    require(hashlib.sha256(a["answer"].encode()).hexdigest() == a["digest"], "invalid text digest")
    require(a["tokens"] > 0 and 0 <= a["first_s"] <= a["wall_s"], "incomplete chat")


def verify_buffers(layout, count, blocks):
    """Use the engine's physical allocations independently of the planned split."""
    devices = {}
    offloads = []
    for line in layout["buffers"]:
        fraction = re.search(r"offloaded (\d+)/(\d+) layers", line)
        if fraction:
            offloads.append(tuple(map(int, fraction.groups())))
        hit = re.search(r"(CUDA0|RPC\d+\[[^\]]+\]) model buffer size\s*=\s*([\d.]+) MiB", line)
        if hit and float(hit[2]) > 0:
            require(hit[1] not in devices, "duplicate device buffer")
            devices[hit[1]] = float(hit[2])
    # The output layer is also marked offloaded in b13733.
    require(offloads == [(blocks + 1, blocks + 1)], "incomplete layer offload")
    require(len(devices) == count and "CUDA0" in devices, "missing physical weight buffers")
    return sum(devices.values())


def matches_control(result):
    require(len(result["control"]) == len(PROMPTS), "missing control")
    vision = bool(result["layout"].get("vision"))
    for index, reference in enumerate(result["control"]):
        check_answer(reference, index, vision)
    return all(
        a["answer"] == result["control"][a["question"]]["answer"]
        for m in result["nodes"] for a in m["answers"]
    )


def validate(result, *, pair=False):
    """Audit a completed split offline without a Modal account or SDK."""
    require(result.get("verified") is not False and result.get("nodes") and result.get("layout"),
            "no complete inference evidence")
    nodes = result["nodes"]
    size = 2 if pair else 3
    require([m["index"] for m in nodes] == list(range(size)), "missing participant")
    info = [m["identity"] for m in nodes]
    require(len({m["cloud"] for m in info if m.get("cloud")}) == size, "need distinct cloud networks")
    require(len({m["gpu"]["name"] for m in info}) == size, "need distinct GPUs")
    placements = (("AWS", "T4"), ("GCP", "L4"), ("OCI", "A10"))
    for member, (cloud, gpu) in zip(info, placements[:size], strict=True):
        require(member["cloud"].removeprefix("CLOUD_PROVIDER_") == cloud and card_is(member["gpu"]["name"], gpu),
                "unexpected cloud or GPU")
    if "provisioners" in result or any(m.get("provisioner") not in (None, "Modal") for m in info):
        require(result.get("provisioners") == ["Modal", "Lightning AI", "Modal"]
                and [m.get("provisioner") for m in info] == result["provisioners"]
                and info[1].get("placement_source") in ("system vendor", "Lightning region", "Lightning cloud account"),
                "unconfirmed allocation service")
    require(len({m["binary"] for m in info}) == 1, "different builds")
    require(all(m["memory_used_mib"] > m["gpu"]["used"] for m in info), "no GPU memory increase")
    for m in info[1:]:
        require(any("CUDA0:" in line and m["gpu"]["name"] in line for line in m["rpc_device"]),
                "RPC accelerator missing")
        if result.get("prefetch"):
            require(m.get("direct_tensors", 0) > 0 and m.get("cached_bytes", 0) > 0, "no direct tensor download")
    names = {m["node"] for m in info}
    links = info[0]["links"]
    require(len(names) == size and len(links) == size - 1
            and {link["name"] for link in links} == names - {info[0]["node"]}, "missing link")
    require(all(link["connection"] == "relay" and link["sent_bytes"] > 0 and link["received_bytes"] > 0
                for link in links), "missing private relay traffic")
    layout = result["layout"]
    vision = bool(layout.get("vision"))
    scenario = result.get("case")
    if result.get("wan_prefetch") or any(m.get("wan_prefetch") for m in info):
        # Pinned 41/36/11 Bolt split. Verify actual counts and disk
        # payloads so an ignored command-line option cannot pass.
        require(scenario == "bolt74_iq3" and result.get("wan_files") and result.get("prefetch")
                and result.get("wan_prefetch") is True and not info[0].get("wan_prefetch")
                and all(m.get("wan_prefetch") is True for m in info[1:])
                and [s["machine"] for s in layout["stages"]] == [m["node"] for m in info[1:] + info[:1]]
                and [s["layers"] for s in layout["stages"]] == [[0, 41], [41, 77], [77, 88]]
                and tuple((m.get("direct_tensors"), m.get("cached_bytes")) for m in info[1:]) == BOLT_WAN_CACHE
                and info[1].get("prepared", {}).get("fetched_bytes") == BOLT_WAN_CACHE[0][1],
                "inconsistent WAN weight cache")
    elif (scenario == "bolt74_iq3" and result.get("prefetch")
          and [s["layers"] for s in layout["stages"]] == [[0, 41], [41, 77], [77, 88]]):
        require(sorted(m["direct_tensors"] for m in info[1:]) == [106, 118],
                "unexpected Bolt download receipts for the 10 MiB threshold")
    require(not pair or vision, "pair is an image test")
    if "wan_files" in result:
        files = result["wan_files"]
        require(scenario in ("qwen4", "bolt74_iq3") and "provisioners" in result
                and set(files) == {"llama-server", "libggml-rpc.so", "libllama.so.1"}
                and all(re.fullmatch("[0-9a-f]{64}", h) for h in files.values()),
                "unconfirmed WAN libraries")
    if scenario:
        require(scenario in CAPACITY and vision == (scenario == "qwen4"), "wrong capacity case")
        settings = CAPACITY[scenario]
        expected = case_files(scenario, vision)
        require(layout.get("files") == expected and layout["model_sha256"] == expected[min(expected)],
                "missing or incorrect files")
        require(layout["context"] == settings["ctx"], "wrong context")
        limits = {}
        for m, cap in zip(info, settings["caps"], strict=True):
            limits[m["node"]] = int(cap[:-3]) << (30 if cap.endswith("GiB") else 20)
        if "prepared" in info[1]:
            before = info[1]["prepared"]
            require(result.get("prefetch") and info[1].get("provisioner") == "Lightning AI" and
                    before["seconds"] > 0 and before["reused_bytes"] == 0 and
                    before["layers"] == layout["stages"][0]["layers"] and
                    info[1]["node"] == layout["stages"][0]["machine"] and
                    0 < before["tensor_bytes"] == before["fetched_bytes"] <= info[1]["cached_bytes"],
                    "incorrect pre-join cache")
        require(all(s["memory_free"] <= limits.get(s["machine"], 0) for s in layout["stages"]),
                "advertised capacity exceeds configured budget")
        require(all(layout["weights"] > s["memory_free"] for s in layout["stages"]),
                "one budget fits the entire model")
        if scenario == "bolt74_iq3":
            require(all(layout["weights"] > (m["gpu"]["total"] << 20) for m in info),
                    "one physical card fits the whole model")
    elif vision:
        require(layout["model_sha256"] == VISION["files"]["LFM3-VL-2B-Q4_K_M.gguf"]["sha256"],
                "incorrect vision model")
        require(layout["projector_sha256"] == VISION["files"]["mmproj-LFM3-VL-2B-F16.gguf"]["sha256"],
                "incorrect vision projector")
    else:
        require(layout["model_sha256"] == SLM["sha256"], "incorrect text model")
    require(layout["slots"] == size, "wrong slot count")
    require({s["machine"] for s in layout["stages"]} == names and len(layout["stages"]) == size,
            "missing weight holder")
    cursor = 0
    for s in layout["stages"]:
        a, b = s["layers"]
        require(a == cursor and a < b and s["backend"] == "CUDA", "invalid layer coverage")
        require(0 < s["weight_bytes"] <= s["memory_needed"] <= s["memory_free"], "over budget")
        cursor = b
    require(cursor == (CAPACITY[scenario]["blocks"] if scenario else (24 if vision else 30)), "incomplete model")
    buffer_mib = verify_buffers(layout, size, cursor)
    if scenario == "bolt74_iq3":
        require(buffer_mib > max(m["gpu"]["total"] for m in info),
                "measured GPU weight buffers fit one card")
    turns = len(nodes[0]["answers"])
    require(turns and all(len(m["answers"]) == turns for m in nodes), "incomplete chat round")
    if "text_probe" in result:
        require(scenario == "qwen4", "unexpected probe")
        check_answer(result["text_probe"], 0)
    require(info[0]["requests"] == size * turns + int("text_probe" in result), "inconsistent request counts")
    for round_index, turn in enumerate(zip(*(m["answers"] for m in nodes), strict=True)):
        for index, answer in enumerate(turn):
            case = (index + round_index) % 3 if vision or scenario else index
            check_answer(answer, case, vision)
        require(max(a["sent"] for a in turn) < min(a["sent"] + a["wall_s"] for a in turn),
                "chat requests did not overlap")


def wait_until(test, seconds, why):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = test()
        if result:
            return result
        time.sleep(0.15)
    raise TimeoutError(why)


def child(stack, argv, env, log):
    out = stack.enter_context(log.open("wb"))
    proc = stack.enter_context(
        subprocess.Popen(
            list(map(str, argv)), stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=env, start_new_session=True
        )
    )

    def close():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    stack.callback(close)
    return proc


def private_file(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(value)
    return path


def binary(root, source):
    copied = Path(shutil.copyfile(source, root / source.name))
    copied.chmod(0o700)
    return copied


def relay(stack, root, executable, port, *, ingress=False):
    auth = secrets.token_hex(32)
    file = private_file(root / "relay-token", auth)
    env = dict(os.environ, TENDRIL_RELAY_TOKEN_FILE=str(file))
    args = [executable, port] + (["--behind-ingress"] if ingress else [])
    proc = child(stack, args, env, root / "relay.log")

    def accepting():
        require(proc.poll() is None, "private relay exited")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            return False

    wait_until(accepting, 5, "private relay socket unavailable")
    return auth


class Node:
    def __init__(self, stack, root, index, executable, server, gpu):
        self.stack, self.index = stack, index
        self.root, self.gpu = root, gpu
        self.server = server
        self.name = ("host", "east", "west")[index]
        self.port = w.free_port()
        self.path = root / "group.invite"
        self.token = secrets.token_hex(32) if index == 0 else ""
        self.proc = None
        self.binary = executable
        self.log = root / "tendril.log"
        self.identity = {"node": self.name, "binary": w.digest(executable)}
        self.env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("MODAL_", "KAGGLE_", "COLAB_", "TENDRIL_", "HF_TOKEN"))
        }
        self.env.update(
            HOME=str(root),
            XDG_CONFIG_HOME=str(root / "config"),
            TENDRIL_CACHE=str(root / "cache"),
            TENDRIL_LLAMA_SERVER=str(w.observe_engine(root, server)),
            NO_COLOR="1",
        )
        rpc = server.with_name("ggml-rpc-server")
        require(rpc.is_file(), "missing RPC worker")
        wrapper = root / "rpc-diagnostics"
        wrapper.write_text(
            '#!/bin/sh\nif [ "$1" = "-H" ]; then\n'
            f'  exec {shlex.quote(str(rpc))} "$@" >{shlex.quote(str(root / "rpc.log"))} 2>&1\n'
            f'fi\nexec {shlex.quote(str(rpc))} "$@"\n'
        )
        wrapper.chmod(0o700)
        self.env.update(TENDRIL_GGML_RPC_SERVER=str(wrapper))
        if gpu:
            cards = w.gpus()
            require(len(cards) == 1, "expected one GPU per container")
            self.identity.update(
                gpu=cards[0],
                provisioner="Modal" if os.environ.get("MODAL_CLOUD_PROVIDER") else None,
                cloud=os.environ.get("MODAL_CLOUD_PROVIDER"),
                region=os.environ.get("MODAL_REGION"),
                region_id=os.environ.get("MODAL_REGION_ID"),
            )

    def start(self, url, auth, invite=None, slots=3, *, vision=False, prefetch=None, case=None, wan_prefetch=False):
        require(not wan_prefetch or self.index and prefetch, "WAN prefetch needs a pinned member source")
        self.pair = slots == 2
        self.case = case
        self.capacity = CAPACITY.get(case)
        if self.pair and not self.index:
            # Bound the smoke test. First chat includes cold kernel setup.
            self.env["TENDRIL_LLAMA_SERVER"] = str(w.observe_engine(self.root, self.server, ("--no-warmup",)))
        if self.index:
            private_file(self.path, invite)
            args = ["join"]
            if prefetch:
                args.extend(["--prefetch", prefetch])
                if wan_prefetch:
                    args.append("--wan")
                    self.identity["wan_prefetch"] = True
        else:
            self.env["TENDRIL_TOKEN"] = self.token
            context = self.capacity["ctx"] if self.capacity else 512
            args = ["serve", "--friends", str(slots), "--context", str(context)]
        self.env["TENDRIL_RELAY_TOKEN_FILE"] = str(private_file(self.root / "client-auth", auth))
        cap = ("16GiB" if self.index else "8GiB") if self.gpu else "2GiB"
        if vision and self.gpu:
            cap = (PAIR_CAPS if self.pair else VISION_CAPS)[self.index]
        if self.capacity:
            cap = self.capacity["caps"][self.index]
        self.proc = child(
            self.stack,
            [
                self.binary,
                *args,
                "--port",
                self.port,
                "--relay",
                url,
                "--name",
                self.name,
                "--invite-file",
                self.path,
                "--max-memory",
                cap,
            ],
            self.env,
            self.log,
        )
        if self.index == 0:
            wait_until(
                lambda: self.alive() and self.path.exists() and self.path.stat().st_size,
                34,
                "private relay handshake timeout",
            )
            return self.path.read_text().strip()
        return None

    def alive(self):
        require(self.proc.poll() is None, "Tendril stopped unexpectedly")
        return True

    def status(self):
        self.alive()
        return w.control(self.port, "status", self.token)

    def connected(self, slots=3):
        state = self.status()
        if len(state["machines"]) < slots:
            return False
        require(
            all(m["local"] or m.get("connection") == "relay" for m in state["machines"]),
            "a worker did not use the private relay",
        )
        if self.gpu:
            require(all(m["backend"] == "CUDA" for m in state["machines"]), "expected CUDA on every participant")
        return True

    def load(self, model, seconds, projector=None):
        start = time.monotonic()
        req = {"model": str(model), "engine": "llama.cpp"}
        if self.capacity:
            req["text_only"] = not projector
        plan = w.control(self.port, "plan", self.token, req)
        require(plan["fits"], "placement rejected: " + str(plan.get("reason")))
        stages = plan["stages"]
        require(
            len(stages) == plan["concurrency"] and len({s["key"] for s in stages}) == len(stages),
            "expected exactly one stage per machine and one slot per person",
        )
        previous = 0
        for stage in stages:
            a, b = stage["layers"]
            require(
                a == previous and a < b and stage["memory_needed"] <= stage["memory_free"],
                "invalid or over-budget partition",
            )
            previous = b
        require(previous == plan["layers"], "missing layers")
        require(plan["vision"] == bool(projector), "unexpected image configuration")
        if self.gpu:
            remote = sum(s["weight_bytes"] for s in stages if not s["serves_api"])
            limit = 55_000_000 if self.pair else (600_000_000 if projector else 110_000_000)
            if self.capacity:
                require(all(plan["weight_bytes"] > s["memory_free"] for s in stages), "model fits one budget")
                limit = self.capacity["remote_gb"] * 1e9
            require(remote <= limit, "large transfer refused")
            print("Planned blocks", [s["layers"] for s in stages], "assigned remote bytes", remote, flush=True)
        w.control(self.port, "models", self.token, dict(req, expect_version=plan["pool_version"]))

        next_report = start + 30

        def check():
            nonlocal next_report
            state = self.status()
            if self.gpu:
                limit = self.capacity["egress_mib"] if self.capacity else (120 if self.pair else 760)
                sent = sum(m["sent_bytes"] for m in state["machines"] if not m["local"])
                require(sent < limit << 20,
                        "network budget exhausted")
            d = state["deployments"][0]
            if self.gpu and time.monotonic() >= next_report:
                print("Loading", round(time.monotonic() - start), "seconds, sent", sent,
                      [(r["id"], r["state"], r["done"], r["total"]) for r in d["roles"]], flush=True)
                next_report = time.monotonic() + 30
            if d["status"] == "failed":
                require(len(state["machines"]) == len(stages), "participant disconnected during model load")
                raise RuntimeError("model load failed")
            if d["status"] == "ready":
                require(all(r["state"] == "ready" for r in d["roles"]), "a role failed")
                return True
            return False

        wait_until(check, seconds, "model readiness timeout")
        load_s = round(time.monotonic() - start, 3)
        # w.weights checks each pinned SHA-256 while fetching. Reuse those
        # digests without a second 33 GB read in the timed GPU allocation.
        files = case_files(self.case, bool(projector)) if self.capacity else {}
        return {
            "model": model.name,
            "files": files,
            "model_sha256": files[model.name] if files else w.digest(model),
            "vision": plan["vision"],
            "projector_sha256": (files[projector.name] if files else w.digest(projector)) if projector else None,
            "weights": plan["weight_bytes"],
            "slots": plan["concurrency"],
            "context": plan["context"],
            "load_s": load_s,
            "stages": [
                {k: s[k] for k in ("machine", "backend", "layers", "weight_bytes", "memory_needed", "memory_free")}
                for s in stages
            ],
            "buffers": w.offload_logs(self.root),
        }

    def ask(self, case, start_time=0, port=None, *, vision=False, question=None):
        prompt = question or PROMPTS[case][0]
        if vision:
            rgb = tuple(255 if i == case else 0 for i in range(3))
            prompt = [
                {"type": "image_url", "image_url": {"url": w.color_image(rgb)}},
                {"type": "text", "text": VISION_PROMPT},
            ]
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 17,
            "max_tokens": 10,
            "stream": True,
            "cache_prompt": False,
            "stream_options": {"include_usage": True},
        }
        if self.capacity:
            body.update(w.chat_options(None, 32))
        elif vision:
            body.update(w.chat_options(None, 16))
        time.sleep(max(0, start_time - time.time()))
        sent = time.time()
        first = None
        parts = []
        count = None
        input_count = None
        done = False
        stream_error = False
        reasoning = 0
        reason = None
        timeout = 350 if self.capacity else (200 if vision else 75)
        with w.post(port or self.port, "v1/chat/completions", body, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                stream_error |= "error" in chunk
                count = (chunk.get("usage") or {}).get("completion_tokens", count)
                input_count = (chunk.get("usage") or {}).get("prompt_tokens", input_count)
                for choice in chunk.get("choices", []):
                    reason = choice.get("finish_reason") or reason
                    fields = choice.get("delta") or {}
                    reasoning += len(fields.get("reasoning_content") or "")
                    delta = fields.get("content")
                    if delta:
                        first = first or time.time()
                        parts.append(delta)
        text = "".join(parts)
        if stream_error or not (done and text and first and isinstance(count, int) and count > 0):
            # Print only fixed labels and counters. Errors and reasoning can
            # contain private input and provider metadata.
            print("STREAM_STATS", json.dumps({
                "done": done, "error": stream_error, "content_chars": len(text), "reasoning_chars": reasoning,
                "finish": reason if reason in ("stop", "length", "error") else None,
                "count": count if isinstance(count, int) else None,
                "elapsed_s": round(time.time() - sent, 3),
            }), flush=True)
            raise RuntimeError("incomplete streamed chat")
        return {
            "question": case,
            "answer": text,
            "correct": correct(text, case, vision),
            "sent": round(sent, 4),
            "first_s": round(first - sent, 4),
            "wall_s": round(time.time() - sent, 4),
            "tokens": count,
            **({"prompt_tokens": input_count, "prompt_digest": hashlib.sha256(question.encode()).hexdigest()}
               if question else {}),
            "digest": hashlib.sha256(text.encode()).hexdigest(),
        }

    def snapshot(self):
        status = self.status()
        if self.index:
            require(status.get("member") and "commands" not in str(status), "privileged member view")
            try:
                w.control(self.port, "machines/detect", "test", {})
            except urllib.error.HTTPError as exc:
                require(exc.code == 404, "expected no control route")
            else:
                raise RuntimeError("guest can control the host")
        stats = dict(self.identity)
        if self.index:
            cache = self.root / "cache" / "engines"
            stats["cached_bytes"] = sum(f.stat().st_size for f in cache.glob("*/rpc/*") if f.is_file())
            stats["direct_tensors"] = len(list(cache.glob("*/prefetch/*")))
        if self.gpu:
            stats["memory_used_mib"] = w.gpus()[0]["used"]
            if self.index:
                lines = (self.root / "rpc.log").read_text(errors="replace").splitlines()
                stats["rpc_device"] = [s.strip() for s in lines if re.search(r"CUDA\d+:.*MiB free", s)][:1]
                require(stats["rpc_device"], "the RPC process did not confirm CUDA")
        if not self.index:
            stats["links"] = [
                {k: m[k] for k in ("name", "connection", "rtt_ms", "sent_bytes", "received_bytes")}
                for m in status["machines"]
                if not m["local"]
            ]
            require(
                all(m["sent_bytes"] and m["received_bytes"] for m in stats["links"]),
                "no exchange observed on a member link",
            )
            stats["requests"] = status["deployments"][0]["requests"]
        return stats

    def baseline(self, server, model, projector=None, *, timeout=47):
        port = w.free_port()
        cmd = [
            str(server),
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "999",
            "-c",
            str(3 * self.capacity["ctx"]) if self.capacity else "1536",
            "-np",
            "3",
            "--no-webui",
            "--jinja",
            "--ctx-checkpoints",
            "0",
            "--cache-ram",
            "0",
            "--fit",
            "off",
            "--ubatch-size",
            "128",
        ]
        if projector:
            cmd += ["--mmproj", str(projector), "--mmproj-device", "CUDA0"]
        with w.launched(
            cmd,
            f"http://127.0.0.1:{port}/health",
            self.root / "baseline.log",
            env=self.env,
            timeout=timeout,
            graceful=True,
        ):
            return [self.ask(i, port=port, vision=bool(projector)) for i in range(3)]


def loopback(binary_dir, model, server, projector=None, *, pair=False, prefetch=False, external=False,
             client=None, wan_prefetch=False):
    """Test the private-relay path locally, with no provider credentials or rental."""
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        require(not external or not (pair or projector or prefetch), "external rehearsal uses three text clients")
        require(not wan_prefetch or client and prefetch, "specify --client and --prefetch with --wan-prefetch")
        require(not client or not pair, "the two-member smoke test overrides the host client")
        source = None
        if prefetch:
            require(projector and w.digest(model) == VISION["files"]["LFM3-VL-2B-Q4_K_M.gguf"]["sha256"],
                    "use the pinned LFM3-VL files for --prefetch")
            source = pinned_source(VISION)
        directory = Path(folder)
        port = w.free_port()
        url = f"http://127.0.0.1:{port}"
        auth = relay(stack, directory, binary_dir / "tendril-relay", port)
        nodes = []
        try:
            size = 2 if pair else 3
            for i in range(size):
                root = directory / str(i)
                root.mkdir()
                nodes.append(Node(stack, root, i, binary_dir / "tendril", server, False))
            if client:
                from friends_wan import loaded_files, select_client
                selected = select_client(nodes[0], "wan", client)
            invite = nodes[0].start(url, auth, slots=size, vision=bool(projector))
            for node in nodes[1:]:
                node.start(url, auth, invite, slots=size, vision=bool(projector), prefetch=source,
                           wan_prefetch=wan_prefetch)
            wait_until(lambda: nodes[0].connected(size), 40, "group incomplete")
            layout = nodes[0].load(model, 420 if prefetch else 160, projector)
            sent = sum(m["sent_bytes"] for m in nodes[0].snapshot()["links"])
            if client:
                files, _ = loaded_files(nodes[0], selected)
            with ThreadPoolExecutor(size) as threads:
                if external:
                    from friends_guest import join_round
                    independent = threads.submit(join_round, nodes[1], 30)
                    sync = time.time() + 0.4
                    host = threads.submit(nodes[0].ask, 0, sync)
                    other = threads.submit(nodes[2].ask, 2, sync)
                    answers = [host.result(), independent.result()["answers"][0], other.result()]
                    require(max(a["sent"] for a in answers) < min(a["sent"] + a["wall_s"] for a in answers),
                            "the independent client did not overlap")
                else:
                    answers = list(threads.map(lambda n: n.ask(n.index, vision=bool(projector)), nodes))
            require(all(a["correct"] for a in answers), "quality check failed")
            evidence = [node.snapshot() for node in nodes]
            fetched = sum(m["direct_tensors"] for m in evidence[1:])
            require(not prefetch or fetched > 0, "no tensors fetched directly")
            return {
                **({"client_files": files, "wan_prefetch": wan_prefetch, "cpu_only": True,
                    "binary": nodes[0].identity["binary"], "projector_sha256": layout["projector_sha256"],
                    "context": layout["context"], "prefetch": prefetch} if client else {}),
                "roles": len(layout["stages"]),
                "buffers": len(layout["buffers"]),
                "paths": [m["connection"] for m in evidence[0]["links"]],
                "answers": [a["answer"] for a in answers],
                "model_sha256": layout["model_sha256"],
                "load_s": layout["load_s"],
                "stages": [m["layers"] for m in layout["stages"]],
                "host_sent_at_ready": sent,
                "direct_tensors": fetched,
                "rpc_cache_bytes": [m["cached_bytes"] for m in evidence[1:]],
            }
        except Exception:
            # Peer logs may contain invitation material or private addresses.
            # Do not forward them on a failed rehearsal.
            print("Local participants started", sum(node.proc is not None for node in nodes))
            raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("target/debug"))
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--prefetch", action="store_true", help="fetch member weights directly from public HF")
    parser.add_argument("--client", type=Path, help="select and verify a built host library pair on Linux")
    parser.add_argument("--wan-prefetch", action="store_true", help="join with the 1 MiB WAN prefetch policy")
    parser.add_argument("--external", action="store_true", help="one client participates using only member status")
    args = parser.parse_args()
    print(json.dumps(loopback(args.bin.resolve(), args.model.resolve(), Path(shutil.which("llama-server")),
                              args.projector, pair=args.pair, prefetch=args.prefetch, external=args.external,
                              client=args.client, wan_prefetch=args.wan_prefetch)))

"""Two private GPU containers. Only Tendril's encrypted sockets leave localhost."""
import contextlib
import io
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

app = modal.App("tendril-inference-bench")
image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
         .apt_install("ca-certificates", "libgomp1", "libcurl4t64"))
if modal.is_local():
    code = Path(__file__).resolve().parent
    for filename in ("worker.py", "models.json"):
        image = image.add_local_file(code / filename, "/opt/bench/" + filename)
    image = image.add_local_file(Path(os.environ["BENCH_BIN"]) / "candidate", "/opt/bench/candidate")
mode = os.environ.get("BENCH_NETWORK", "t4")
region, head_gpu, peer_gpu = {
    "t4": ("us-east", "T4", "T4"),
    "capacity": ("us-east", "T4", "T4"),
    "cache": ("us-east", "T4", "T4"),
    "cache-reverse": ("us-east", "T4", "T4"),
    "mixed": ("us-central", "L4", "T4"),
    "mixed-a100": ("us-central", "A100-40GB", "T4"),
    "mixed-east": ("us-east", "L40S", "T4"),
    "mixed-west": ("eu-west", "L4", "T4"),
}[mode]
settings = {"image": image, "i6pn": True, "region": region, "cpu": (2, 4),
            "memory": (16384, 32768) if mode == "capacity" else (8192, 16384),
            "max_containers": 1, "retries": 0, "scaledown_window": 2}
cache_test = mode in {"cache", "cache-reverse"}


def address():
    return socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)[0][4][0]


def prepare(root, token, key, *, is_peer=False):
    sys.path.insert(0, "/opt/bench")
    import worker as w

    with contextlib.redirect_stdout(io.StringIO()):
        server, count = w.install_engine(root)
        # For the capacity test only the head has the GGUF. A remote copy
        # could otherwise hide a broken transfer or use twice the disk.
        model = None
        if key != "qwen4" or not is_peer:
            model, _ = w.weights(root, key, key == "qwen4")
    if count != 1:
        raise RuntimeError("expected one CUDA device per machine")
    pinned = None
    if key != "qwen4":
        # Prepopulate both replica caches with the same verified file.
        m = w.MANIFEST["models"][key]
        repo, revision = m["repo"], m["revision"]
        pinned = f"{repo}@{revision}:Q4_K_M"
        dest = root / "cache" / "models" / repo.replace("/", "--") / revision / model.name
        dest.parent.mkdir(parents=True)
        dest.hardlink_to(model)
        Path(str(dest) + ".source").write_text(f"https://huggingface.co/{repo}/resolve/{revision}/{model.name}")
    server = w.observe_engine(root, server)
    binary = Path(shutil.copyfile("/opt/bench/candidate", root / "tendril"))
    binary.chmod(0o700)
    env = dict(os.environ, TENDRIL_TOKEN=token, TENDRIL_CACHE=str(root / "cache"), HOME=str(root),
               NO_COLOR="1", LLAMA_ARG_LOG_VERBOSITY="4", TENDRIL_LLAMA_SERVER=str(server))
    return w, binary, env, model, pinned


@app.function(gpu=peer_gpu, timeout=1020 if mode == "capacity" else 480 if cache_test else 720, **settings)
def peer(host, port, token, key):
    print("Peer starting", os.environ.get("MODAL_CLOUD_PROVIDER"), flush=True)
    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except OSError as exc:
        print("Private connection failed", type(exc).__name__, exc.errno, flush=True)
        return {"unreachable": True}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        w, binary, env, _, _ = prepare(root, token, key, is_peer=True)
        ip = address()
        if ip == host:
            raise RuntimeError("expected different network addresses")
        print("Peer ready to join", flush=True)
        cmd = [str(binary), "join", f"[{host}]:{port}", "--cluster-bind", "::", "--name", "peer"]
        before = w.gpus()[0]
        peak = before["used"]
        with (
            (root / "join.log").open("wb") as log,
            subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as p,
        ):
            until = time.monotonic() + {"qwen4": 960, "liquid": 630, "granite": 410}[key]
            try:
                while p.poll() is None and time.monotonic() < until:
                    peak = max(peak, w.gpus()[0]["used"])
                    time.sleep(2)
            finally:
                if p.poll() is None:
                    p.terminate()
                    p.wait(10)
        counts = re.findall(r"offloaded (\d+/\d+)", "\n".join(w.offload_logs(root)))
        return {"name": before["name"], "total": before["total"], "peak_mib": peak, "distinct": True,
                "offload": counts}


def compare(w, port, token, local, pinned, remote, cfg):
    def ctl(path, data=None):
        return w.control(port, path, token, data)

    last = None
    for i in range(1200):
        if i % 20 == 0:
            try:
                remote.get(timeout=0)
            except TimeoutError:
                pass
            else:
                raise RuntimeError("private peer exited before registration")
        state = ctl("status")
        names = sorted(m["name"] for m in state["machines"])
        if names != last:
            print("Registered", names, file=sys.stderr, flush=True)
            last = names
        if len(state["machines"]) == 2 and all(m["rtt_ms"] is not None for m in state["machines"]):
            break
        time.sleep(0.25)
    else:
        raise RuntimeError("private peer did not join and answer a ping")
    w.emit("network", agents=[{"name": m["name"], "chip": m["chip"], "rtt_ms": m["rtt_ms"]}
                              for m in state["machines"]])
    w.FRONTENDS.add(port)
    failures = 0
    key, slots = cfg["models"][0], max(cfg["widths"])
    for variant in cfg["variants"]:
        if variant in {"pooled", "affinity", "distributed"}:
            spec, extra = pinned, {"replicas": 2}
        elif variant == "sharded":
            spec, extra = str(local), {"min_machines": 2}
        elif variant == "peer":
            spec, extra = pinned, {"machines": ["peer"]}
        else:
            spec, extra = str(local), {"machines": ["head"]}
        for previous in local.parent.parent.glob("engine-*.log"):
            previous.unlink()
        print("Testing", variant, file=sys.stderr, flush=True)
        w.emit("launch", model=key, variant=variant, slots=slots)
        request = dict(engine="llama.cpp", model=spec, context=2048, concurrency=slots, **extra)
        name = None
        try:
            plan = ctl("plan", request)
            w.emit("plan", fits=plan["fits"], stages=[
                {k: s[k] for k in ("machine", "layers", "memory_needed", "weight_bytes")} for s in plan["stages"]])
            if variant == "oneplan":
                if plan["fits"]:
                    raise RuntimeError("model already fits on one GPU")
                continue
            if not plan["fits"] or plan["needs_trusted_network"]:
                raise RuntimeError("no valid encrypted placement")
            if ("replicas" in extra or variant == "sharded") and len({s["key"] for s in plan["stages"]}) != 2:
                raise RuntimeError("expected two machines")
            before = w.gpus()[0]["used"]
            t0 = time.monotonic()
            name = ctl("models", dict(request, expect_version=plan["pool_version"]))["loading"]
            for _ in range(1800 if key == "qwen4" else 560):
                dep = ctl("status")["deployments"][0]
                if dep["status"] == "ready":
                    break
                if dep["status"] == "failed":
                    w.emit("load_error", detail=(dep.get("reason") or "")[:220].replace(token, "[redacted]"))
                    raise RuntimeError("agent failed to load " + variant)
                time.sleep(0.25)
            else:
                raise RuntimeError("load timed out")
            status = ctl("status")
            usage = w.gpus()
            layers = w.offload_logs(local.parent.parent)
            w.emit("allocation", usage=usage, roles=[r["id"] for r in dep["roles"]], layers=layers,
                   load_ms=round(1000 * (time.monotonic() - t0)), delta_mib=[usage[0]["used"] - before],
                   peer_rtt_ms=next(m["rtt_ms"] for m in status["machines"] if m["name"] == "peer"))
            if variant == "sharded" and not any("RPC" in line and "model buffer size" in line for line in layers):
                raise RuntimeError("no remote model buffer")
            if variant != "peer":
                counts = re.findall(r"offloaded (\d+)/(\d+)", "\n".join(layers))
                if not counts or any(a != b for a, b in counts):
                    raise RuntimeError("incomplete layer offload")
            print("Serving", variant, file=sys.stderr, flush=True)
            w.workloads([port], cfg["samples"], cfg["tokens"], cfg["widths"], bool(cfg["vision"]),
                        extended=True, scored=cfg["scored"])
            if cfg["cache_pairs"]:
                w.cache_pairs(port, cfg["samples"], variant == "affinity")
            if cfg["check_failover"] and variant == cfg["variants"][-1]:
                # The second container only belongs to this private job.
                # Explicitly remove it after all network timings are complete.
                hosts = [m for m in status["machines"] if m["name"] == "peer" and not m["local"]]
                if len(hosts) != 1 or ctl("machines/remove", {"machine": hosts[0]["key"]})["removed"] != "peer":
                    raise RuntimeError("unexpected machine membership")
                w.check_survivor(port, token)
            w.emit("served", requests=ctl("status")["deployments"][0]["requests"])
        except (RuntimeError, OSError, ValueError) as exc:
            w.emit("error", model=key, variant=variant, code=getattr(exc, "code", type(exc).__name__),
                   detail=str(exc) if isinstance(exc, RuntimeError) else "")
            failures += 1
        finally:
            if name:
                ctl("models/unload", {"model": name})
                time.sleep(2)
    return failures


@app.function(gpu=head_gpu, timeout=1500 if mode == "capacity" else 600 if cache_test else 840, **settings)
def head(key, variants):
    token = secrets.token_hex(32)
    host, ctl = address(), 7420
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        w, binary, env, local, pinned = prepare(root, token, key)
        port = w.free_port()
        cmd = [str(binary), "serve", "--cluster-bind", "::", "--cluster-port", str(ctl),
               "--host", "127.0.0.1", "--port", str(port), "--name", "head"]
        out = io.StringIO()
        with w.launched(cmd, f"http://127.0.0.1:{port}/health", root / "head.log", env=env, graceful=True):
            print("Head ready", os.environ.get("MODAL_CLOUD_PROVIDER"), flush=True)
            remote = peer.spawn(host, ctl, token, key)
            # Cancellation can enter the cleanup block before compare returns.
            # Keep the original cancellation visible if the peer is still queued.
            failures = 0
            with contextlib.redirect_stdout(out):
                cache = key == "granite"
                cfg = {"models": [key], "variants": variants, "vision": [key] if key == "qwen4" else [],
                       "widths": [1, 2] if cache else [1, 4], "tokens": 64, "samples": 6, "extended": True,
                       "scored": not cache, "check_failover": key != "qwen4",
                       "cache_pairs": cache, "remote_replicas": cache}
                w.emit("start", tag=w.MANIFEST["llama"]["tag"], gpu=w.gpus(), binary=w.digest(binary),
                       **w.provenance([key]), config=cfg)
                try:
                    failures = compare(w, port, token, local, pinned, remote, cfg)
                except (RuntimeError, OSError, ValueError, modal.exception.Error) as exc:
                    w.emit("error", code=type(exc).__name__, detail=str(exc) if isinstance(exc, RuntimeError) else "")
                    failures = 1
                finally:
                    with contextlib.suppress(OSError):
                        w.control(port, "stop", token, {})
                    try:
                        info = remote.get(timeout=15)
                        w.emit("peer", **info)
                        expected = {"liquid": "25/25", "granite": "41/41"}.get(key)
                        if expected and info.get("offload") != [expected, expected]:
                            w.emit("error", code="RuntimeError", detail="missing peer offload evidence")
                            failures += 1
                        if info.get("peak_mib", 0) < 1024:
                            failures += 1
                    except (OSError, RuntimeError, ValueError, modal.exception.Error) as exc:
                        with contextlib.suppress(modal.exception.Error):
                            remote.cancel(terminate_containers=True)
                        w.emit("error", code=type(exc).__name__, detail="peer cleanup")
                        failures += 1
                w.emit("end", failures=failures)
        return out.getvalue()


@app.local_entrypoint()
def main():
    if cache_test:
        variants = ["pooled", "affinity"] if mode == "cache" else ["affinity", "pooled"]
        result = head.remote("granite", variants)
    elif mode == "capacity":
        result = head.remote("qwen4", ["oneplan", "sharded"])
    else:
        result = head.remote("liquid", ["head", "peer", "sharded", "distributed"])
    print(result)
    if '"kind":"end","failures":0' not in result:
        raise RuntimeError("incomplete distributed benchmark")

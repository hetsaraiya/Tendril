"""Replay a recorded CUDA budget over several context sizes. Planning only."""
import argparse
import contextlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import analyze
from worker import MANIFEST, control, digest, free_port, launched

MIB = 1 << 20
RUNS = ("m4", "m12", "m16", "m37", "m17")


def inventory(case):
    # Reconstruct the usable budget recorded after the 600 MiB CUDA reserve.
    lines = ["Available devices:"]
    stages = {s["machine"]: s for s in case["stages"]}
    for i, (gpu, total) in enumerate(zip(case["gpu"], case["total_mib"], strict=True)):
        mem = stages[f"head / CUDA{i}"]["memory_free"]
        free = mem // MIB + 600
        if mem % MIB or free > total:
            raise ValueError("invalid archived budget")
        lines.append(f"  CUDA{i}: {gpu} ({total} MiB, {free} MiB free)")
    return "\n".join(lines)


@contextlib.contextmanager
def headers(spec):
    # Limit selection to the measured files (including the exact projector).
    # The fixture serves only model headers from that pinned public revision.
    repo, rev = spec["repo"], spec["revision"]
    tree = json.dumps([{"type": "file", "path": name, "size": meta["bytes"]}
                       for name, meta in spec["files"].items()]).encode()
    files = {f"/{repo}/resolve/{rev}/{name}": info for name, info in spec["files"].items()
             if not name.startswith("mmproj")}
    cache = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.partition("?")[0] == f"/api/models/{repo}/tree/{rev}":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                data = tree
            elif self.path in files:
                match = re.fullmatch(r"bytes=0-(\d{1,9})", self.headers.get("Range", ""))
                if not match or int(match[1]) >= 64*MIB:
                    return self.send_error(416)
                total = files[self.path]["bytes"]
                n = min(total, int(match[1]) + 1)
                if len(cache.get(self.path, b"")) < n:
                    end = n - 1
                    req = urllib.request.Request("https://huggingface.co" + self.path,
                                                 headers={"Range": f"bytes=0-{end}"})
                    try:
                        with urllib.request.urlopen(req, timeout=45) as res:
                            if res.status != 206 or res.headers["Content-Range"] != f"bytes 0-{end}/{total}":
                                return self.send_error(502)
                            data = res.read(n)
                    except OSError:
                        return self.send_error(502)
                    if len(data) != n:
                        return self.send_error(502)
                    cache[self.path] = data
                data = cache[self.path][:n]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-{n-1}/{total}")
            else:
                return self.send_error(404)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def sweep(case, binary):
    analyze.validate(case)
    spec = MANIFEST["models"][case["model"]]
    name = next(f for f in spec["files"] if not f.startswith("mmproj"))
    model = f"{spec['repo']}/{name}@{spec['revision']}"
    token = secrets.token_hex(32)
    port = free_port()
    with tempfile.TemporaryDirectory() as home, headers(spec) as endpoint:
        probe = Path(home) / "inventory-only"
        probe.write_text("""#!/bin/sh
case "$1" in
  --version) echo 'version: planning only' ;;
  --list-devices) printf '%s\\n' "$RECORDED_INVENTORY" ;;
  *) exit 42 ;;
esac
""")
        probe.chmod(0o700)
        env = {"HOME": home, "PATH": os.defpath, "TENDRIL_LLAMA_SERVER": str(probe), "TENDRIL_TOKEN": token,
               "TENDRIL_HF_ENDPOINT": endpoint, "RECORDED_INVENTORY": inventory(case)}
        cmd = [str(binary.resolve()), "serve", "--host", "127.0.0.1", "--cluster-bind", "127.0.0.1",
               "--port", str(port), "--cluster-port", "0", "--name", "head"]
        with launched(cmd, f"http://127.0.0.1:{port}/health", Path(home)/"log", env=env, graceful=True):
            for _ in range(150):
                if control(port, "status", token)["machines"]:
                    break
                time.sleep(.2)
            else:
                raise TimeoutError("no local planner")
            rows = []
            for slots in [4, 1]:
                for context in [2048, 4096, 8192, 16384, 32768, 65536]:
                    p = control(port, "plan", token, {"engine": "llama.cpp", "model": model,
                                                      "context": context, "concurrency": slots})
                    if not p["vision"] or p["concurrency"] != slots or p["context"] != context:
                        raise ValueError("wrong workload")
                    keep = ("machine", "layers", "memory_needed", "memory_free", "weight_bytes")
                    stages = [{k: s[k] for k in keep} for s in p["stages"]]
                    if slots == 4 and context == 2048 and stages != case["stages"]:
                        raise ValueError(f"recorded placement could not be reproduced for {case['run']}")
                    rows.append({"context": context, "slots": slots, "fits": p["fits"], "stages": stages})
            return {"run": case["run"], "model": case["model"], "revision": case["revision"], "planning_only": True,
                    "binary": digest(binary), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runs", choices=RUNS, nargs="+", default=RUNS)
    args = parser.parse_args()
    cases = {c["run"]: c for c in map(json.loads, args.archive.read_text().splitlines())
             if c["provider"] == "modal" and c["variant"] == "placed"}
    for run in args.runs:
        print(json.dumps(sweep(cases[run], args.binary), separators=(",", ":")), flush=True)

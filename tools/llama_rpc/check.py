"""Test both client plugins with an unmodified b13733 loopback CPU server."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = json.loads((HERE.parent / "gpu_bench/models.json").read_text())["llama"]


def check(archive, build, prepare=None):
    meta = RELEASE["files"]["llama-b13733-bin-ubuntu-x64.tar.gz"]
    if (
        archive.stat().st_size != meta["bytes"]
        or hashlib.sha256(archive.read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("expected the pinned CPU release archive")
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(archive) as tf:
            tf.extractall(folder, filter="data")
        engine = Path(folder) / "llama-b13733"
        env = {"HOME": folder, "PATH": os.defpath, "LD_LIBRARY_PATH": str(engine)}
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [engine / "ggml-rpc-server", "-H", "127.0.0.1", "-p", str(port)]
        server = subprocess.Popen(command, env=env, cwd=folder, stdout=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("RPC process exited early")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise TimeoutError("RPC server startup")
            for variant in ("stock", "batched"):
                exe = Path(folder) / variant
                plugin = build.resolve() / variant / "libggml-rpc.so"
                subprocess.run(
                    [
                        "c++",
                        "-std=c++17",
                        "-O2",
                        "-I",
                        build / "src/ggml/include",
                        HERE / "check_reads.cpp",
                        plugin,
                        "-L",
                        engine,
                        "-lggml",
                        "-lggml-base",
                        "-o",
                        exe,
                    ],
                    check=True,
                )
                print(variant, flush=True)
                subprocess.run([exe, f"127.0.0.1:{port}"], cwd=folder, env=env, check=True, timeout=45)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        if prepare:
            # copytree refuses an existing destination, including an installed
            # engine. The plugin and bundled base library must stay together.
            shutil.copytree(engine, prepare, symlinks=True)
            shutil.copyfile(build / "batched/libggml-rpc.so", prepare / "libggml-rpc.so")
            print("Prepared an isolated llama-server in", prepare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--prepare", type=Path, help="put a tested client in a new directory")
    args = parser.parse_args()
    check(args.archive, args.build, args.prepare)

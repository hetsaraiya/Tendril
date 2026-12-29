"""Bounded, ephemeral GPU jobs. No public endpoints or provider credentials in the worker."""
import os
from pathlib import Path

import modal

app = modal.App("tendril-inference-bench")
image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
         .apt_install("ca-certificates", "libgomp1", "libcurl4t64"))

# Only these executables are needed for a paired end-to-end test. Use an
# explicit directory so the rest of the user's working tree stays local.
if os.environ.get("BENCH_BIN"):
    for name in ("base", "candidate"):
        image = image.add_local_file(Path(os.environ["BENCH_BIN"]) / name, "/opt/bench/" + name)


PROFILES = {
    "t4-solo": ("T4", 720, (12288, 24576)),
    "t4": ("T4:2", 900, (12288, 24576)),
    "t4-short": ("T4:2", 540, (12288, 24576)),
    "capacity": ("T4:2", 1800, (24576, 49152)),
    "capacity-short": ("T4:2", 960, (24576, 49152)),
    "t4x3": ("T4:3", 1800, (24576, 49152)),
    "l4": ("L4:2", 900, (12288, 24576)),
    "l4x3": ("L4:3", 1800, (32768, 65536)),
    "a100": ("A100-40GB:2", 1050, (24576, 49152)),
    "a100-short": ("A100-40GB:2", 720, (24576, 49152)),
}
gpu, seconds, memory = PROFILES[os.environ.get("BENCH_PROFILE", "t4")]


@app.function(image=image, gpu=gpu, cpu=(2, 4), memory=memory, timeout=seconds,
              max_containers=1, scaledown_window=2, retries=0)
def bench(source: str) -> str:
    import subprocess
    import sys
    import tempfile
    import time

    start = time.monotonic()
    # Keep generated CUDA kernels across successive model loads in this
    # temporary container. No state is carried into a different run.
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(2 << 30))
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "bench.py"
        src.write_text(source)
        lines = []
        with subprocess.Popen([sys.executable, "-I", str(src)], stdout=subprocess.PIPE, text=True,
                              cwd=folder) as p:
            for line in p.stdout:
                if line.startswith("TENDRIL "):
                    lines.append(line.rstrip())
                    # Preserve individual records in the private job log if
                    # the local client disconnects before the result returns.
                    print("Checkpoint", line[8:].rstrip(), flush=True)
        if p.returncode:
            print("Worker exit", p.returncode)
        print("Worker time (s)", round(time.monotonic() - start, 2))
        return "\n".join(lines)


@app.local_entrypoint()
def main(script: str):
    result = bench.remote(Path(script).read_text())
    print(result)
    if '"kind":"end","failures":0' not in result:
        raise RuntimeError("Incomplete benchmark, check the worker report")

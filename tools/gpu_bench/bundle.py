"""Package only the public benchmark and manifest for a single-file notebook runner."""
import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bundle(args, save_output=False, bin_dir=None):
    script = (HERE / "worker.py").read_text()
    manifest = json.loads((HERE / "models.json").read_text())
    script = script.replace("EMBEDDED = None", "EMBEDDED = " + repr(manifest), 1)
    boot = "import sys\nsys.argv = ['worker.py'] + " + repr(args) + "\n"
    if save_output:
        script = script.replace("SAVE_OUTPUT = False", "SAVE_OUTPUT = True", 1)
    if bin_dir:
        # For private, single-file notebook jobs. Do not include a repository,
        # home directory, credential file or unrelated executable.
        bins = {}
        for name in ("base", "candidate"):
            path = bin_dir / name
            if path.is_file():
                data = path.read_bytes()
                bins[name] = (hashlib.sha256(data).hexdigest(), base64.b64encode(lzma.compress(data)).decode())
        if not bins:
            raise ValueError("the binary directory must contain base or candidate")
        script = script.replace("BINARIES = {}", "BINARIES = " + repr(bins), 1)
    return boot + script


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-output", action="store_true")
    parser.add_argument("--bin-dir", type=Path, help="embed Tendril executables for a private notebook")
    parser.add_argument("path", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    ns.path.write_text(bundle(ns.args, ns.save_output, ns.bin_dir))

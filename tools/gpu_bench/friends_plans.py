"""Print planner estimates from pinned public GGUF headers. No GPUs or inference."""

import argparse
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = json.loads((HERE / "models.json").read_text())["models"]


def cases():
    for name in MODELS:
        yield name, "friends", False
    yield "bolt74_iq3", "friends", True
    yield "bolt74_iq3", "friends-spark", False
    yield "nemochonk", "friends-spark", False


def preview(binary, name, cluster, text_only, *, wan=False):
    spec = MODELS[name]
    part = min(f for f in spec["files"] if not f.startswith("mmproj"))
    source = f"{spec['repo']}/{part}@{spec['revision']}"
    config = f"examples/{cluster}.toml"
    cmd = [binary, "plan", "--friends", "--cluster", config, source, "--json"]
    if text_only:
        cmd.append("--text-only")
    if wan:
        cmd.append("--wan")
    env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}
    data = subprocess.check_output(cmd, env=env, cwd=REPO, text=True, timeout=180)
    return {"estimate": True, "case": name, "cluster": config, "text_only": text_only,
            "source": source, "plan": json.loads(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=REPO / "target/release/tendril")
    parser.add_argument("--wan", action="store_true", help="estimate direct downloads for the WAN client")
    args = parser.parse_args()
    for case in cases():
        data = preview(args.bin.resolve(strict=True), *case, wan=args.wan)
        print(json.dumps(data, separators=(",", ":")), flush=True)

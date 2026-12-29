"""Print planner estimates from pinned public GGUF headers. No GPUs or inference."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = json.loads((HERE / "models.json").read_text())["models"]
SUPER_VL = "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B"
SUPER_REVISION = "75a5829055f69a0359085ae6bbd0a81b60bc05c6"


def cases():
    for name in MODELS:
        yield name, "friends", False
    yield "bolt74_iq3", "friends", True
    yield "bolt74_iq3", "friends-spark", False
    yield "nemochonk", "friends-spark", False


def cli(binary, *args, cache=None):
    env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}
    if cache:
        env["TENDRIL_CACHE"] = cache
    data = subprocess.check_output([binary, *args, "--json"], env=env, cwd=REPO, text=True, timeout=180)
    return json.loads(data)


def preview(binary, name, cluster, text_only, *, wan=False):
    spec = MODELS[name]
    part = min(f for f in spec["files"] if not f.startswith("mmproj"))
    source = f"{spec['repo']}/{part}@{spec['revision']}"
    config = f"examples/{cluster}.toml"
    cmd = ["plan", "--friends", "--cluster", config, source]
    if text_only:
        cmd.append("--text-only")
    if wan:
        cmd.append("--wan")
    return {"estimate": True, "case": name, "cluster": config, "text_only": text_only,
            "source": source, "plan": cli(binary, *cmd)}


def spark_members(binary, *, wan):
    """Reconcile each worker's own estimate against a mixed Metal/CUDA plan."""
    config = "examples/friends-spark.toml"
    flags = ["--wan"] if wan else []
    for bits, shards in ((4, 3), (5, 4), (6, 4)):
        tag = f"UD-Q{bits}_K_XL"
        source = (f"unsloth/{SUPER_VL}-GGUF/{tag}/{SUPER_VL}-{tag}-00001-of-{shards:05}.gguf"
                  f"@{SUPER_REVISION}")
        plan = cli(binary, "plan", "--friends", "--cluster", config, source, "--context", "2048",
                   "--concurrency", "3", "--upload-mbps", "40", *flags)
        members = {}
        if plan["fits"]:
            for stage in plan["stages"]:
                if stage["serves_api"]:
                    continue
                first, end = stage["layers"]
                with tempfile.TemporaryDirectory() as cache:
                    estimate = cli(binary, "prefetch", source, "--estimate", "--layers", f"{first}-{end - 1}",
                                   *flags, cache=cache)
                    expected = stage["prefetch_eligible_bytes"]
                    if estimate != {"tensor_bytes": expected, "reused_bytes": 0, "missing_bytes": expected}:
                        raise RuntimeError("member estimate differs from assignment")
                    if any(p.name in {"rpc", "prefetch"} for p in Path(cache).rglob("*")):
                        raise RuntimeError("unexpected weight cache during estimate")
                    members[stage["machine"]] = estimate
        yield {"estimate": True, "case": tag, "cluster": config, "text_only": False,
               "source": source, "plan": plan, "members": members}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=REPO / "target/release/tendril")
    parser.add_argument("--wan", action="store_true", help="estimate direct downloads for the WAN client")
    parser.add_argument("--spark-members", action="store_true", help="check member estimates for the Air, T4 and Spark")
    args = parser.parse_args()
    binary = args.bin.resolve(strict=True)
    rows = (spark_members(binary, wan=args.wan) if args.spark_members else
            (preview(binary, *case, wan=args.wan) for case in cases()))
    for data in rows:
        print(json.dumps(data, separators=(",", ":")), flush=True)

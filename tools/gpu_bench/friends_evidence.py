"""Verify a friends benchmark record or recover it from a private job log."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from friends_run import matches_control, require, validate, verify_buffers


def read_record(raw):
    """Ignore unrelated log output and fail closed on mixed or incomplete runs."""
    if raw.lstrip().startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass  # Provider logs may start with a different JSON message.
    full = []
    pieces = {}
    for line in raw.splitlines():
        if line.startswith("FRIENDS_RESULT "):
            full.append(json.loads(line.split(" ", 1)[1]))
        elif match := re.search(r'\bFRIENDS_EVIDENCE (\d+) (".*")\s*$', line):
            offset, chunk = int(match[1]), json.loads(match[2])
            require(pieces.setdefault(offset, chunk) == chunk, "conflicting results")
    require(len(full) <= 1, "ambiguous job log")
    if pieces:
        body = ""
        for offset, chunk in sorted(pieces.items()):
            require(offset == len(body), "missing log fragment")
            body += chunk
        recovered = json.loads(body)
        require(not full or full[0] == recovered, "server and client results differ")
        return recovered
    require(full, "no result in job log")
    return full[0]


def _compare_upload(before, after, current):
    """Compare traffic at readiness only, even if the runs have different lengths."""
    baseline = summarize(before)
    require("host_bytes_until_ready" in baseline and "host_bytes_until_ready" in current,
            "both runs need traffic at readiness")
    fields = ("model_sha256", "projector_sha256", "files", "context", "slots", "weights", "stages")
    require(all(before["layout"].get(k) == after["layout"].get(k) for k in fields)
            and before.get("provisioners") == after.get("provisioners"),
            "incompatible models, deployment or split")
    rounds = min(baseline["overlapping_rounds"], current["overlapping_rounds"])
    for a, b in zip(before["nodes"], after["nodes"], strict=True):
        left, right = a["identity"], b["identity"]
        require(left["node"] == right["node"] and left["gpu"]["name"] == right["gpu"]["name"],
                "different GPU assignments")
        for x, y in zip(a["answers"][:rounds], b["answers"][:rounds], strict=True):
            require(all(x[k] == y[k] for k in ("question", "digest", "tokens")), "different replies")
    original = baseline["host_bytes_until_ready"]
    saved = original - current["host_bytes_until_ready"]
    change = {
        "baseline_bytes": original,
        "saved_bytes": saved,
        "saved_pct": round(100 * saved / original, 2),
        "matched_answers": rounds * len(after["nodes"]),
        "same_tendril_build": before["nodes"][0]["identity"]["binary"] == after["nodes"][0]["identity"]["binary"],
    }
    if "wan_files" in before or "wan_files" in after:
        change["same_wan_files"] = before.get("wan_files") == after.get("wan_files")
    return change


def summarize(record, *, upload_baseline=None):
    require(record.get("verified") is True, "incomplete run")
    validate(record, pair=record.get("participants") == 2)
    layout = record["layout"]
    nodes = record["nodes"]
    turns = list(zip(*(n["answers"] for n in nodes), strict=True))
    slowest = [max(r["wall_s"] for r in turn) for turn in turns]
    buffer_mib = verify_buffers(layout, len(nodes), layout["stages"][-1]["layers"][1])
    largest_mib = max(n["identity"]["gpu"]["total"] for n in nodes)
    result = {
        "model": layout["model"],
        "blocks_per_stage": [s["layers"][1] - s["layers"][0] for s in layout["stages"]],
        "gpu_weight_buffers_mib": round(buffer_mib, 2),
        "largest_gpu_mib": largest_mib,
        "buffers_exceed_every_card": buffer_mib > largest_mib,
        "load_s": layout["load_s"],
        "overlapping_rounds": len(turns),
        "answers": len(nodes) * len(turns),
        "slowest_cold_request_s": slowest[0],
        "median_slowest_warm_request_s": round(statistics.median(slowest[1:]), 4) if len(slowest) > 1 else None,
    }
    if "provisioners" in record:
        result["provisioners"] = record["provisioners"]
        result["clouds"] = [m["identity"]["cloud"].removeprefix("CLOUD_PROVIDER_") for m in nodes]
    if "prepared" in nodes[1]["identity"]:
        result["prepared_before_join"] = nodes[1]["identity"]["prepared"]
    if record.get("prefetch"):
        peers = [m["identity"] for m in nodes[1:]]
        # The disk cache can also contain tensors supplied by the host.
        # Count direct downloads from their separate prefetch receipts.
        result["wan_prefetch"] = record.get("wan_prefetch", False)
        result["direct_tensors_per_member"] = [m["direct_tensors"] for m in peers]
        result["member_cache_bytes"] = [m["cached_bytes"] for m in peers]
    if "wan_files" in record:
        result["wan_files"] = record["wan_files"]
    if "text_probe" in record:
        result["initial_text_s"] = record["text_probe"]["wall_s"]
    if "control" in record:
        result["matches_control"] = matches_control(record)
        require(result["matches_control"] == record["matches_control"], "inconsistent control result")
    if "ready_links" in record:
        links = record["ready_links"]
        final = {m["name"]: m["sent_bytes"] for m in nodes[0]["identity"]["links"]}
        require(len(links) == len(final) and {m["name"] for m in links} == set(final)
                and all(m["connection"] == "relay" and type(m["sent_bytes"]) is int
                        and 0 < m["sent_bytes"] <= final[m["name"]] for m in links),
                "invalid traffic at readiness")
        result["host_bytes_until_ready"] = sum(m["sent_bytes"] for m in links)
    if upload_baseline is not None:
        result["upload_comparison"] = _compare_upload(upload_baseline, record, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="JSON result or private log (default stdin)")
    parser.add_argument("--upload-baseline", type=Path, help="compare host bytes against a verified run of the same split")
    args = parser.parse_args()
    try:
        raw = args.path.read_text() if args.path else sys.stdin.read()
        baseline = read_record(args.upload_baseline.read_text()) if args.upload_baseline else None
        print(json.dumps(summarize(read_record(raw), upload_baseline=baseline), indent=2))
    except (KeyError, ValueError, RuntimeError, TypeError, IndexError, OSError) as exc:
        # Never echo an untrusted log, including de-serialization errors.
        parser.exit(1, f"Incomplete or inconsistent benchmark evidence ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()

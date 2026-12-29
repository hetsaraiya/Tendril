"""Validate finished runs, strip provider logs, and compare matched trials.

Without --save the inputs are previously exported JSONL files. With --save,
pass PROVIDER/ID=path entries for raw worker logs or notebook results.jsonl.
"""
import argparse
import ast
import hashlib
import json
import math
import re
from itertools import pairwise
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "models.json").read_text())
DRAFTS = {v: (d, n) for d in MANIFEST["drafts"].values() for v, n in d["variants"].items()}
POOLED = {"pooled", "affinity"}
LOCAL_LAYOUTS = {"placed", "pinned", *POOLED, *DRAFTS}
CONVERSATIONS = ("dialogue", "image_dialogue")
FRONTENDS = {"base", "replay", "placed", "pinned", "rpc", "head", "peer", "distributed", "sharded", *POOLED, *DRAFTS}
PLANS = {"oldplan", "oneplan", "twoplan"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value),
            "bad output or executable fingerprint")
    return value


def valid_scores(values, count):
    return len(values) == count and all(isinstance(v, bool) for v in values)


def timings(values, count):
    return len(values) == count and all(math.isfinite(ms) and ms > 0 for ms in values)


def answers(wave, width=4):
    """Verify one task batch before comparing two layouts."""
    require(valid_scores(wave["scores"], width) and len(wave["digests"]) == width, "partial task batch")
    require(sum(wave["scores"]) <= wave["nonempty"] <= width, "invalid nonempty count")
    for h in wave["digests"]:
        fingerprint(h)
    if "finish" in wave:
        require(len(wave["finish"]) == width, "missing termination reasons")


def selected_manifest(keys):
    selected = {"llama": MANIFEST["llama"], "models": {k: MANIFEST["models"][k] for k in keys}}
    raw = json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
    return selected, hashlib.sha256(raw).hexdigest()


def checked_manifest(start, path):
    """Older runs predate the manifest hash. Verify their original input bundles."""
    keys = start["config"]["models"]
    selected, checksum = selected_manifest(keys)
    require(start["tag"] == selected["llama"]["tag"], "different llama.cpp version")
    if "manifest_sha256" in start:
        require(fingerprint(start["manifest_sha256"]) == checksum, "manifest has changed")
        require(start["revisions"] == {k: v["revision"] for k, v in selected["models"].items()},
                "model revisions have changed")
    else:
        # Read literal data only. Never execute the archived notebook.
        bundle = path.with_suffix(".py")
        if bundle.is_file():
            line = next((s for s in bundle.read_text().splitlines() if s.startswith("EMBEDDED = ")), None)
            require(line, "original notebook has no pinned manifest")
            original = ast.literal_eval(line.split("=", 1)[1].strip())
        else:
            original = json.loads((path.parent / ("job_" + path.stem) / "models.json").read_text())
        require(original["llama"] == selected["llama"] and
                all(original["models"][k] == selected["models"][k] for k in keys),
                "original bundle used different files")
    return checksum


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("TENDRIL "):
                yield json.loads(line[8:])
            elif path.suffix == ".jsonl" and line.strip():
                yield json.loads(line)


def validate(case):
    require(case["engine"] == MANIFEST["llama"]["tag"] and
            case["revision"] == MANIFEST["models"][case["model"]]["revision"], "unexpected version")
    fingerprint(case["manifest_sha256"])
    require(case["samples"] >= 1 and case["tokens"] >= 1 and case["context"] > 0, "invalid workload")
    widths = case["widths"]
    require(widths and len(widths) == len(set(widths)) and min(widths) >= 1 and
            max(widths) == case["slots"], "invalid concurrency")
    if case.get("error"):
        return
    if case["variant"] in PLANS:
        require("fits" in case and not case["trials"], "missing plan control")
        return
    if case["variant"] in DRAFTS:
        draft, limit = DRAFTS[case["variant"]]
        require(draft["model"] == case["model"] and case.get("draft_sha256") == draft["sha256"],
                "missing or different draft weights")
        if draft["type"] != "mtp":
            require(case["widths"] == [1] and case.get("draft_limit") == limit, "wrong draft setting")
    copies = 2 if case["variant"] == "replicas" else 1
    require(len(case.get("allocation", [])) == copies, "missing allocation or unexpected extra server")
    remote = case.get("remote_replicas", False)
    if remote:
        require(case["variant"] in POOLED and len(case["gpu"]) == 1 and "dialogue" in case
                and case.get("peer_rtt_ms", 0) > 0
                and {s["machine"] for s in case.get("stages", [])} == {"head / CUDA0", "peer / CUDA0"},
                "expected separate machines for remote replicas")
        require(verified_offload(case), "missing remote replica offload")
    if "fits" in case:
        require(case["fits"] and case.get("stages"), "empty or rejected placement")
        slices = [stage["layers"] for stage in case["stages"]]
        if case["variant"] in POOLED or case["variant"] == "distributed":
            require(len(slices) == 2 and slices[0] == slices[1], "partial replica")
        else:
            require(all(left[1] == right[0] for left, right in pairwise(slices)),
                    "noncontiguous layer split")
        require(slices[0][0] == 0 and all(0 <= a < b for a, b in slices), "invalid layer range")
    for alloc in case["allocation"]:
        require(len(alloc["used_mib"]) == len(case["gpu"]), "wrong number of GPU measurements")
        delta = alloc["delta_mib"]
        if delta is not None:
            require(len(delta) == len(case["gpu"]), "missing memory deltas")
        if case["variant"] in {"tensor", "split"}:
            require(delta and len(delta) >= 2 and min(delta[:2]) >= 512, "two active GPUs required")
        if alloc["offload"] and "stages" in case:
            positions = case["stages"][-1]["layers"][1] + 1
            servers = 2 if case["variant"] in POOLED and not remote else 1
            require(alloc["offload"].count(f"{positions}/{positions}") == servers,
                    "offload count disagrees with planned layers or replicas")
            if case["variant"] in LOCAL_LAYOUTS:
                for stage in case["stages"]:
                    device = re.search(r"/ (CUDA\d+)$", stage.get("machine", ""))
                    if device:
                        require(alloc.get("model_mib", {}).get(device[1], 0) > 0,
                                "missing model buffer on selected GPU")
        for layers in alloc["offload"]:
            a, b = map(int, layers.split("/"))
            require(a == b and a > 0, "partial offload")
    if case.get("check_failover") or "failover" in case:
        require(case.get("failover") == {"survivors": 1, "completions": 3, "tokens": 48}, "incomplete recovery")
    if "long_context" in case:
        long = case["long_context"]
        require(case["model"] == "qwen4" and case["vision"] and case["variant"] == "placed"
                and case["context"] == 16384 and case["slots"] == 4 and long and len(long["requests"]) == 4,
                "incomplete long-context test")
        require(len(long["peak_used_mib"]) == len(case["gpu"]) and long["polls"] > 0
                and all(0 < used <= total for used, total in zip(long["peak_used_mib"], case["total_mib"], strict=True)),
                "invalid long-context memory sample")
        require(len({r["input_sha256"] for r in long["requests"]}) == 4, "duplicate long prompt")
        for i, item in enumerate(long["requests"]):
            require(item["index"] == i and 0 <= item["cached"] and 12288 <= item["processed"]
                    and item["prompt_tokens"] == item["processed"] + item["cached"]
                    and 0 < item["generated"] <= 48 and item["prompt_tokens"] + item["generated"] <= case["context"]
                    and 0 < item["ms"] <= long["wall_ms"] and math.isfinite(long["wall_ms"]),
                    "invalid long-context usage")
            require(isinstance(item["correct"], bool) and isinstance(item["nonempty"], bool)
                    and (not item["correct"] or item["nonempty"]), "invalid long-context score")
            fingerprint(item["digest"])
            fingerprint(item["input_sha256"])
    if "cli_turns" in case:
        require("dialogue" in case and case["variant"] in POOLED and len(case["cli_turns"]) == 2,
                "incomplete CLI test")
        expected = "keyed" if case["variant"] == "affinity" else "rotating"
        for i, turn in enumerate(case["cli_turns"], 1):
            require(turn["turn"] == i and turn["routing"] == expected and turn["completion_tokens"] == 16
                    and 0 <= turn["cached_tokens"] <= turn["prompt_tokens"] and turn["prompt_tokens"] > 0
                    and 0 < turn["ttft_ms"] <= turn["total_ms"] and math.isfinite(turn["total_ms"]),
                    "invalid CLI turn")
    if case["variant"] in FRONTENDS:
        minimum = case["samples"] * sum(case["widths"]) + sum(len(case.get(k, [])) for k in CONVERSATIONS)
        if "cli_turns" in case:
            minimum += 4  # warm-up, independent request and two turns
        if "long_context" in case:
            minimum += 4
        require(case.get("served", 0) >= minimum, "incomplete API workload")
    require(len(case["quality"]) == copies and all(valid_scores(q, 6) for q in case["quality"]), "missing QA")
    require(valid_scores(case["images"], 3 if case["vision"] else 0), "missing image probes")
    require(valid_scores(case["spatial"], 6 if case["extended"] and case["vision"] else 0), "missing spatial probes")
    for field, count in [("image_ms", len(case["images"]) + len(case["spatial"])),
                         ("warmup_ms", copies), ("chat_ms", 6 * copies)]:
        if field in case:
            require(timings(case[field], count), f"incomplete or invalid {field}")
    if case["extended"]:
        require(valid_scores(case.get("batch_quality", []), 12), "missing batch QA")
        require(len(case["batch_sha256"]) == 12, "missing batch response digests")
        for h in case["batch_sha256"]:
            fingerprint(h)
    if case.get("scored"):
        waves = case.get("waves", [])
        require(len(waves) == (9 if case["vision"] else 6), "missing answer batches")
        for i, w in enumerate(waves):
            require(i == w["wave"] and w["group"] == ("text" if i < 6 else "count"), "out-of-order tasks")
            require(math.isfinite(w["ms"]) and w["ms"] > 0, "invalid task latency")
            answers(w)
    if case.get("answer_audit"):
        require(len(case.get("long_answers", [])) == 6, "missing long answers")
        for i, item in enumerate(case["long_answers"]):
            require(i == item["wave"] and "finish" in item, "incomplete answer comparison")
            answers(item)
            require(len(case["waves"][i]["finish"]) == 4, "missing termination reasons")
    if "holdout" in case:
        groups = ["math", "code", "copy", "lookup"] * 8 + (["quadrant"] * 8 if case["vision"] else [])
        require([item["group"] for item in case["holdout"]] == groups, "missing holdout task")
        for i, item in enumerate(case["holdout"]):
            require(item["index"] == i and math.isfinite(item["ms"]) and item["ms"] > 0, "invalid holdout task")
            require(isinstance(item["correct"], bool) and (not item["correct"] or item["nonempty"]),
                    "invalid holdout score")
            fingerprint(item["digest"])
    if "paired" in case:
        require(widths == [1, 2] and case.get("holdout") and len(case["paired"])*2 == len(case["holdout"]),
                "missing paired task")
        for i, wave in enumerate(case["paired"]):
            require(wave["index"] == i*2 and math.isfinite(wave["ms"]) and wave["ms"] > 0, "invalid paired task")
            answers(wave, width=2)
    for kind in CONVERSATIONS:
        if kind not in case and not (kind == "dialogue" and case["variant"] == "affinity"):
            continue
        require(case["variant"] in POOLED and widths == [1, 2]
                and len(case.get(kind, [])) == 2 * case["samples"], "incomplete conversations")
        require(kind == "dialogue" or case["vision"], "image conversation needs projector")
        for i, turn in enumerate(case[kind]):
            require((turn["index"], turn["turn"]) == divmod(i, 2)
                    and turn["keyed"] is (case["variant"] == "affinity"), "wrong routing or turn order")
            require(timings([turn["ms"]], 1) and turn["processed"] > 0 and turn["cached"] >= 0
                    and turn["processed"] + turn["cached"] == turn["prompt_tokens"]
                    and 0 < turn["generated"] <= 48, "invalid cached prompt metrics")
            require(isinstance(turn["correct"], bool) and (not turn["correct"] or turn["nonempty"]),
                    "invalid dialogue score")
            fingerprint(turn["input_sha256"])
            fingerprint(turn["digest"])
    expected = {(w, i) for w in case["widths"] for i in range(case["samples"])}
    for t in case["trials"]:
        key = (t["width"], t["trial"])
        require(key in expected, "duplicate or unexpected trial")
        expected.remove(key)
        require(math.isfinite(t["tps"]) and t["tps"] > 0, "invalid throughput")
        if case["variant"] in DRAFTS:
            require(0 <= t["accepted"] <= t["drafted"] and t["accepted"] <= t["width"] * case["tokens"],
                    "invalid speculative token counts")
        for field in ("text_sha256", "ttft_ms", "elapsed_ms"):
            require(len(t[field]) == t["width"], "wrong stream count")
        for h in t["text_sha256"]:
            fingerprint(h)
        for first, elapsed in zip(t["ttft_ms"], t["elapsed_ms"]):
            require(0 <= first <= elapsed and math.isfinite(elapsed), "invalid latency")
    require(not expected, f"missing trials {expected}")


def convert(label, path):
    provider, run_id = label.split("/")
    require(provider in {"colab", "modal", "kaggle", "local"} and re.fullmatch("[a-z0-9-]+", run_id),
            "use a non-identifying run label")
    rows = list(records(path))
    require(rows and rows[0]["kind"] == "start" and rows[-1]["kind"] == "end", "incomplete worker log")
    start = rows[0]
    manifest_hash = checked_manifest(start, path)
    cfg = start["config"]
    cases = {}
    case = None
    for row in rows[1:-1]:
        kind = row["kind"]
        if kind == "launch":
            key = (row["model"], row["variant"])
            if row.get("index", 0):
                require(case is cases.get(key) and row["variant"] == "replicas", "unmatched second copy")
                continue
            require(key not in cases, "duplicate launch")
            model, variant = key
            require(model in cfg["models"] and variant in cfg["variants"], "unexpected launch")
            case = {"provider": provider, "run": run_id, "engine": start["tag"], "model": model,
                    "revision": MANIFEST["models"][model]["revision"], "variant": variant,
                    "manifest_sha256": manifest_hash, "context": start.get("context", 2048),
                    "slots": row["slots"] * (2 if variant == "replicas" else 1),
                    "reasoning_effort": cfg.get("reasoning_effort"),
                    "scored": cfg.get("scored", False),
                    "gpu": [g["name"] for g in start["gpu"]], "driver": start["gpu"][0]["driver"],
                    "total_mib": [g["total"] for g in start["gpu"]],
                    "samples": cfg["samples"], "tokens": cfg["tokens"], "widths": cfg["widths"],
                    "vision": model in cfg.get("vision", []), "extended": cfg.get("extended", False),
                    "quality": [], "images": [], "spatial": [], "allocation": [], "trials": []}
            if "binary" in row or "binary" in start:
                case["binary"] = fingerprint(row.get("binary") or start["binary"])
            if cfg.get("holdout"):
                case["holdout"] = []
            if cfg.get("paired_holdout"):
                case["paired"] = []
            if cfg.get("cache_pairs"):
                case["dialogue"] = []
            if cfg.get("image_dialogues"):
                case["image_dialogue"] = []
            if cfg.get("cli_turns"):
                case["cli_turns"] = []
            if cfg.get("long_context") and variant == "placed":
                case["long_context"] = None
            if cfg.get("remote_replicas"):
                case["remote_replicas"] = True
            if (cfg.get("check_failover") and (variant in POOLED or variant == "distributed")
                    and (not cfg.get("remote_replicas") or variant == cfg["variants"][-1])):
                case["check_failover"] = True
            cases[key] = case
        elif kind == "plan":
            case["fits"] = row["fits"]
            case["stages"] = [{k: stage[k] for k in ("machine", "layers", "memory_needed", "weight_bytes",
                                                      "memory_free") if k in stage}
                              for stage in row["stages"]]
        elif kind == "draft":
            require(case["variant"] in DRAFTS and row["max_tokens"] == DRAFTS[case["variant"]][1],
                    "wrong draft setting")
            case["draft_sha256"] = fingerprint(row["sha256"])
            if DRAFTS[case["variant"]][0]["type"] != "mtp":
                case["draft_limit"] = row["max_tokens"]
        elif kind == "allocation":
            layers = [m[1] for line in row.get("layers", [])
                      if (m := re.search(r"offloaded (\d+/\d+) layers", line))]
            require(all(a == b for a, b in (l.split("/") for l in layers)), "partial offload")
            # CUDA initialization alone can consume several hundred MiB.
            # Preserve explicit device buffers separately from nvidia-smi.
            model_mib = {}
            for line in row.get("layers", []):
                m = re.search(r"(CUDA\d+)\s+model buffer size\s*=\s*([\d.]+) MiB", line)
                if m:
                    model_mib[m[1]] = round(model_mib.get(m[1], 0) + float(m[2]), 2)
            case["allocation"].append({"used_mib": [g["used"] for g in row["usage"]], "offload": layers,
                                       "model_mib": model_mib, "delta_mib": row.get("delta_mib")})
            if "peer_rtt_ms" in row:
                case["peer_rtt_ms"] = row["peer_rtt_ms"]
                case["remote_buffer"] = any("RPC" in line and "model buffer size" in line
                                            for line in row.get("layers", []))
            if "load_ms" in row:
                case["load_ms"] = row["load_ms"]
        elif kind == "quality":
            case["quality"].append(row["scores"])
            if "nonempty" in row:
                case.setdefault("qa_nonempty", []).append(row["nonempty"])
        elif kind == "warmed":
            case.setdefault("warmup_ms", []).append(row["elapsed_ms"])
        elif kind == "chat_ready":
            times = case.setdefault("chat_ms", [])
            require(row["index"] == len(times) % 6, "out-of-order chat warmup")
            times.append(row["elapsed_ms"])
        elif kind == "holdout":
            case["holdout"].append({k: row[k] for k in ("index", "group", "correct", "digest", "finish",
                                                       "nonempty", "ms")})
        elif kind == "paired":
            case["paired"].append({k: row[k] for k in ("index", "scores", "digests", "finish", "nonempty", "ms")})
        elif kind in CONVERSATIONS:
            case[kind].append({k: row[k] for k in (
                "index", "turn", "keyed", "input_sha256", "digest", "finish", "correct", "nonempty",
                "cached", "processed", "generated", "prompt_tokens", "ms")})
        elif kind == "cli_turn":
            case["cli_turns"].append({k: row[k] for k in (
                "turn", "routing", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_ms", "total_ms")})
        elif kind == "long_context":
            require("long_context" in case and case["long_context"] is None, "unexpected long-context record")
            batch = {k: row[k] for k in ("polls", "peak_used_mib", "wall_ms")}
            batch["requests"] = [{k: r[k] for k in ("index", "input_sha256", "digest", "finish", "correct",
                                                    "nonempty", "cached", "processed", "generated", "prompt_tokens",
                                                    "ms")} for r in row["requests"]]
            case["long_context"] = batch
        elif kind == "batch_quality":
            case["batch_quality"] = row["scores"]
            case["batch_sha256"] = [fingerprint(s) for s in row["digests"]]
            if "nonempty" in row:
                case["batch_nonempty"] = row["nonempty"]
        elif kind in ("image", "spatial"):
            case["images" if kind == "image" else kind].append(row["correct"])
            case.setdefault("image_ms", []).append(row["elapsed_ms"])
            if "nonempty" in row:
                case.setdefault("image_nonempty", []).append(row["nonempty"])
        elif kind == "failover":
            case["failover"] = {k: row[k] for k in ("survivors", "completions", "tokens")}
        elif kind == "served":
            case["served"] = row["requests"]
        elif kind == "scored":
            wave = {k: row[k] for k in ("group", "wave", "scores", "digests", "ms", "nonempty")}
            if "finish" in row:
                wave["finish"] = row["finish"]
            case.setdefault("waves", []).append(wave)
            if cfg.get("answer_audit"):
                case["answer_audit"] = True
        elif kind == "long_answers":
            case.setdefault("long_answers", []).append(
                {k: row[k] for k in ("wave", "scores", "nonempty", "finish", "digests")})
        elif kind == "peer":
            offloads = row.get("offload", [])
            if offloads:
                require(all(re.fullmatch(r"(\d+)/\1", count) for count in offloads), "partial peer offload")
            for item in cases.values():
                item["peer"] = {k: row[k] for k in ("name", "peak_mib", "distinct", "offload") if k in row}
                if item["variant"] == "peer" and offloads:
                    item["allocation"][0]["offload"] = offloads[:1]
        elif kind == "sample":
            outputs = row["outputs"]
            require(all(o["tokens"] == cfg["tokens"] for o in outputs), "incomplete generation")
            case["trials"].append({"width": row["width"], "trial": row["trial"], "tps": row["tps"],
                                   "ttft_ms": [o["ttft_ms"] for o in outputs],
                                   "elapsed_ms": [o["elapsed_ms"] for o in outputs],
                                   "text_sha256": [o["digest"] for o in outputs]})
            if case["variant"] in DRAFTS:
                case["trials"][-1].update(drafted=sum(o["drafted"] for o in outputs),
                                          accepted=sum(o["accepted"] for o in outputs))
        elif kind == "error":
            require(case and row.get("variant") == case["variant"], "worker-level error")
            case["error"] = row["code"]
    require(sum("error" in c for c in cases.values()) == rows[-1]["failures"], "unaccounted failure")
    expected = {(m, v) for m in cfg["models"] for v in cfg["variants"]
                if not (len(start["gpu"]) == 1 and v in ("replicas", "split", "tensor"))}
    require(expected == cases.keys(), "missing or unrequested variants")
    for case in cases.values():
        validate(case)
    return list(cases.values())


def trials(case, width):
    return sorted((t for t in case["trials"] if t["width"] == width), key=lambda t: t["trial"])


def verified_offload(case):
    if not case["allocation"] or not all(a["offload"] for a in case["allocation"]):
        return False
    if case["variant"] in {"distributed", "sharded", "peer"} or case.get("remote_replicas"):
        peer = case.get("peer", {})
        if not peer.get("distinct") or peer.get("peak_mib", 0) < 256:
            return False
        if case["variant"] == "sharded":
            return bool(case.get("remote_buffer"))
        if case.get("remote_replicas"):
            # Two fresh loads of both machines in one job, one per route.
            target = case["allocation"][0]["offload"]
            return len(target) == 1 and peer.get("offload") == target * 2
        # The network harness runs the standalone peer, then the remote
        # replica. A single log entry cannot establish both offloads.
        target = case["allocation"][0]["offload"][0]
        return peer.get("offload", []).count(target) >= (2 if case["variant"] == "distributed" else 1)
    return True


def image_checks(case, width):
    if not all(case["images"] + case["spatial"]):
        return False
    if width == 1:
        return all(item["correct"] for item in case.get("holdout", []) if item["group"] == "quadrant")
    if width == 2 and case.get("paired"):
        return all(score for wave in case["paired"] for j, score in enumerate(wave["scores"])
                   if case["holdout"][wave["index"] + j]["group"] == "quadrant")
    return all(all(w["scores"]) for w in case.get("waves", []) if w["group"] == "count")


def compare(baseline, candidate, width):
    for field in ("provider", "run", "model", "engine", "revision", "widths", "tokens", "samples",
                  "vision", "gpu", "driver", "context", "slots", "extended", "reasoning_effort", "manifest_sha256",
                  "scored"):
        require(baseline[field] == candidate[field], f"mismatched {field}")
    require(bool(baseline.get("answer_audit")) == bool(candidate.get("answer_audit")), "different answer limits")
    require(baseline.get("remote_replicas") == candidate.get("remote_replicas"), "different replica topology")
    require(("holdout" in baseline) == ("holdout" in candidate), "different holdout tests")
    require(("paired" in baseline) == ("paired" in candidate), "different paired tests")
    require(("cli_turns" in baseline) == ("cli_turns" in candidate), "different CLI tests")
    if candidate["variant"] == "replay":
        require(baseline.get("binary") and baseline["binary"] == candidate.get("binary"), "different replay binary")
    if candidate["variant"] in DRAFTS:
        def layout(c):
            return [(s.get("machine"), s["layers"]) for s in c.get("stages", [])]
        require(baseline["variant"] == "placed" and baseline.get("binary")
                and baseline["binary"] == candidate.get("binary") and layout(baseline) == layout(candidate),
                "draft needs the same executable and target placement")
    if baseline["variant"] == "base" and candidate["variant"] not in {"replay", "base"}:
        require(baseline["binary"] != candidate["binary"], "same binary for original and candidate")
    a, b = trials(baseline, width), trials(candidate, width)
    require(a and len(a) == len(b), "unmatched trial count")
    gains = [100 * (y["tps"] / x["tps"] - 1) for x, y in zip(a, b)]
    same = [h == k for x, y in zip(a, b) for h, k in zip(x["text_sha256"], y["text_sha256"])]
    scores = all(s == baseline["quality"][0] for c in (candidate, baseline) for s in c["quality"])
    if width == 1:
        scores &= [x["correct"] for x in candidate.get("holdout", [])] == [
            x["correct"] for x in baseline.get("holdout", [])]
    if width > 1 or baseline["slots"] == 1:
        scores &= candidate.get("batch_quality") == baseline.get("batch_quality")
        scores &= [w["scores"] for w in candidate.get("waves", [])] == [
            w["scores"] for w in baseline.get("waves", [])]
        scores &= [w["scores"] for w in candidate.get("long_answers", [])] == [
            w["scores"] for w in baseline.get("long_answers", [])]
        scores &= [w["scores"] for w in candidate.get("paired", [])] == [
            w["scores"] for w in baseline.get("paired", [])]
    images = all(image_checks(c, width) for c in (baseline, candidate))
    verified = all(verified_offload(c) for c in (baseline, candidate))
    if candidate["variant"] in DRAFTS:
        verified &= all(t["drafted"] > 0 for t in b)
    passed = len(gains) >= 5 and min(gains) >= 15 and all(same) and scores and images and verified
    return {"gain_pct": round(median(gains), 1), "min_pct": round(min(gains), 1),
            "wins": sum(x >= 15 for x in gains), "equal": sum(same), "total": len(same),
            "same_scores": scores, "images_pass": images, "verified": verified, "gate": passed}


def task_scores(case, group):
    waves = [w for w in case["waves"] if w["group"] == group]
    scores = [s for w in waves for s in w["scores"]]
    return {"correct": sum(scores), "total": len(scores),
            "correct_per_s": round(1000 * sum(scores) / sum(w["ms"] for w in waves), 3)}


def isolation(reference, case):
    """Compare pairs against isolated prompts as a separate diagnostic.

    This never changes the normal same-width speed/quality test. The fixed
    workload rotates exactly six prompts, one prompt per isolated trial.
    """
    require(reference["samples"] == case["samples"] == 6 and reference["widths"] == case["widths"] == [1, 2],
            "isolation requires six prompts and widths 1 2")
    single = [trial["text_sha256"][0] for trial in trials(reference, 1)]
    fixed = [h == single[(trial["trial"] + j) % 6] for trial in trials(case, 2)
             for j, h in enumerate(trial["text_sha256"])]
    digests = [h for wave in case["paired"] for h in wave["digests"]]
    correct = [s for wave in case["paired"] for s in wave["scores"]]
    targets = reference["holdout"]
    require(len(targets) == len(digests) == len(correct), "unmatched holdout count")
    return {"stream_matches": sum(fixed), "streams": len(fixed), "answer_matches": sum(
                h == task["digest"] for h, task in zip(digests, targets)),
            "answers": len(digests), "correct": sum(correct),
            "same_scores": correct == [t["correct"] for t in targets],
            "seconds": round(sum(w["ms"] for w in case["paired"]) / 1000, 3)}


def compare_dialogues(reference, keyed, kind="dialogue"):
    """Measure two-turn latency separately from fixed-length generation."""
    require(reference["variant"] == "pooled" and keyed["variant"] == "affinity"
            and reference["binary"] == keyed["binary"], "expected same-build replica controls")
    # Reuse the workload and hardware checks before pairing any samples.
    control = compare(reference, keyed, 1)
    require(kind in reference and kind in keyed, "missing conversation control")
    a, b = reference[kind], keyed[kind]
    require(len(a) == len(b) == 2 * reference["samples"], "unmatched dialogue length")
    follow = [100 * (1 - y["ms"]/x["ms"]) for x, y in zip(a[1::2], b[1::2])]
    elapsed = [[first["ms"] + second["ms"] for first, second in zip(turns[::2], turns[1::2])]
               for turns in (a, b)]
    gains = [100 * (1 - y/x) for x, y in zip(*elapsed)]
    inputs = sum(x["input_sha256"] == y["input_sha256"] for x, y in zip(a, b))
    equal = sum(x["digest"] == y["digest"] for x, y in zip(a, b))
    matched = all(x["correct"] == y["correct"] and x["nonempty"] and y["nonempty"]
                  and x["finish"] == y["finish"] == "stop" for x, y in zip(a, b))
    reuse = all(y["cached"] > x["cached"] for x, y in zip(a[1::2], b[1::2]))
    verified = (control["verified"] and control["images_pass"] and control["same_scores"]
                and reference.get("batch_quality") == keyed.get("batch_quality"))
    if kind == "image_dialogue":
        verified &= all(turn["correct"] for turn in a + b)
    return {"cached_per_followup": [median(x["cached"] for x in t[1::2]) for t in (a, b)],
            "followup_ms": [round(median(x["ms"] for x in t[1::2]), 1) for t in (a, b)],
            "followup_reduction_pct": round(median(follow), 1),
            "exchange_ms": [round(median(t), 1) for t in elapsed],
            "reduction_pct": round(median(gains), 1), "min_pct": round(min(gains), 1),
            "inputs": inputs, "equal": equal, "total": len(a),
            "correct": [sum(x["correct"] for x in t) for t in (a, b)],
            "gate": len(gains) >= 5 and min(gains) >= 15 and inputs == equal == len(a)
            and matched and reuse and verified}


def capacity(case, controls):
    """Report hardware evidence and smoke accuracy separately from speed."""
    stages = case["stages"]
    positions = stages[-1]["layers"][1] + 1
    last = case["allocation"][-1]
    devices = len(last.get("model_mib", {})) or (
        sum(d >= 512 for d in last["delta_mib"]) if last["delta_mib"] else None)
    if case["variant"] == "sharded":
        peer = case.get("peer", {})
        devices = (devices + 1 if devices and peer.get("distinct") and case.get("remote_buffer")
                   and peer.get("peak_mib", 0) > 0 else None)
    offloaded = f"{positions}/{positions}" in last["offload"]
    return {"active_gpus": devices, "full_offload": offloaded,
            "one_gpu_fits": controls.get("oneplan", {}).get("fits"),
            "two_gpus_fit": controls.get("twoplan", {}).get("fits"),
            "qa": sum(case["quality"][0]), "images": sum(case["images"] + case["spatial"])}


def summarize(cases):
    lookup = {}
    models = {}
    for c in cases:
        validate(c)
        key = (c["provider"], c["run"], c["model"], c["variant"])
        require(key not in lookup, "duplicate case")
        lookup[key] = c
        models.setdefault(key[:2], set()).add(c["model"])
    # Rebuild the original selection even when the raw worker is unavailable.
    # A changed projector, engine archive or missing model invalidates the job.
    checksums = {job: selected_manifest(keys)[1] for job, keys in models.items()}
    for key, case in lookup.items():
        require(case["manifest_sha256"] == checksums[key[:2]],
                f"manifest mismatch or incomplete model set for {key[0]}/{key[1]}")
    for key, case in lookup.items():
        name = " ".join(key)
        if "error" in case or case["variant"] in PLANS:
            print(name, "excluded" if case.get("error") else "fits=" + str(case["fits"]))
            continue
        controls = ("placed",) if case["variant"] in DRAFTS else ("base", "auto", "head", "placed", "pooled")
        base = next((lookup[(*key[:3], b)] for b in controls
                     if (*key[:3], b) in lookup and "error" not in lookup[(*key[:3], b)]), None)
        if case["variant"] in DRAFTS:
            require(base is not None, "missing draft control")
        if case["variant"] in {"placed", "sharded"} and len(case.get("stages", [])) > 1:
            controls = {v: lookup.get((*key[:3], v), {}) for v in PLANS}
            print(name, "capacity", capacity(case, controls))
        for width in case["widths"]:
            lines = trials(case, width)
            result = compare(base, case, width) if base and base is not case else {}
            speed = median(t["tps"] for t in lines)
            ttft = median(value for t in lines for value in t["ttft_ms"])
            if case["variant"] in DRAFTS:
                print(name, width, sum(t["accepted"] for t in lines), "of", sum(t["drafted"] for t in lines),
                      "draft tokens accepted")
            print(name, width, f"{speed:.1f} tok/s", f"TTFT {ttft:.1f} ms", result)
        if case.get("scored"):
            for group in sorted({w["group"] for w in case["waves"]}):
                print(name, group, task_scores(case, group))
        if case.get("answer_audit"):
            for cap, items in [(48, case["waves"][:6]), (256, case["long_answers"])]:
                print(name, cap, "token cap", sum(sum(w["scores"]) for w in items), "/24 correct,",
                      sum(w["finish"].count("length") for w in items), "truncated")
        if case.get("holdout"):
            items = case["holdout"]
            print(name, "single-request holdout", sum(x["correct"] for x in items), "/", len(items),
                  "correct in", round(sum(x["ms"] for x in items) / 1000, 2), "s")
        if case.get("paired"):
            print(name, "two requests vs isolated reference", isolation(base or case, case))
        if case.get("cli_turns"):
            follow = case["cli_turns"][1]
            print(name, "CLI follow-up", follow["routing"], follow["cached_tokens"], "/", follow["prompt_tokens"],
                  "cached, TTFT", round(follow["ttft_ms"], 1), "ms, total", round(follow["total_ms"], 1), "ms")
        if case.get("long_context"):
            batch = case["long_context"]
            queries = batch["requests"]
            print(name, "long prompts", [r["prompt_tokens"] for r in queries], "tokens,",
                  sum(r["correct"] for r in queries), "/ 4 correct,", batch["wall_ms"], "ms,",
                  batch["peak_used_mib"], "MiB high water across", batch["polls"], "samples")
        if case["variant"] == "affinity":
            require(base is not None and base.get("dialogue"), "missing unkeyed control")
            for kind in CONVERSATIONS:
                if kind in case or kind in base:
                    print(name, "two-turn conversations", kind, compare_dialogues(base, case, kind))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cases = []
    for source in args.inputs:
        if args.save:
            label, path = source.split("=", 1)
            cases.extend(convert(label, Path(path)))
        else:
            cases.extend(json.loads(line) for line in Path(source).read_text().splitlines())
    summarize(cases)
    if args.save:
        args.save.write_text("".join(json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in cases))


if __name__ == "__main__":
    main()

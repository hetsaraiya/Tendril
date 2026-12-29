"""Audit the real three-cloud run offline, including its failure conditions."""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

import friends_run as friends
from friends_evidence import read_record, summarize
from friends_plans import SUPER_REVISION, cases

RESULTS = Path(__file__).parent / "results"


class FriendsEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((RESULTS / "friends-2026-12-29.json").read_text())

    def test_control_and_split(self):
        friends.validate(self.record)
        self.assertTrue(friends.matches_control(self.record))
        self.assertEqual(
            [n["identity"]["cloud"] for n in self.record["nodes"]],
            ["CLOUD_PROVIDER_AWS", "CLOUD_PROVIDER_GCP", "CLOUD_PROVIDER_OCI"],
        )

    def test_granite_needs_the_group_under_configured_limits(self):
        base = json.loads((RESULTS / "friends-granite-2026-12-29.json").read_text())
        friends.validate(base)
        self.assertTrue(friends.matches_control(base))
        self.assertEqual(base["case"], "granite")
        self.assertEqual(base["nodes"][0]["identity"]["requests"], 21)
        self.assertFalse(base["prefetch"])
        self.assertTrue(all(s["memory_free"] < base["layout"]["weights"] for s in base["layout"]["stages"]))
        # The physical cards can fit this file. This is only a capped test.
        self.assertTrue(all(n["identity"]["gpu"]["total"] << 20 > base["layout"]["weights"]
                            for n in base["nodes"]))
        for field, value in (("files", {}), ("context", 4096), ("weights", 1)):
            invalid = copy.deepcopy(base)
            invalid["layout"][field] = value
            with self.subTest(field), self.assertRaises(RuntimeError):
                friends.validate(invalid)
        invalid = copy.deepcopy(base)
        invalid["layout"]["stages"][0]["memory_free"] += 1
        with self.assertRaisesRegex(RuntimeError, "configured budget"):
            friends.validate(invalid)

    def test_granite_direct_downloads_keep_all_21_accepted_answers(self):
        before, after = (json.loads((RESULTS / f"friends-granite{suffix}-2026-12-29.json").read_text())
                         for suffix in ("", "-prefetch"))
        for result in (before, after):
            friends.validate(result)
            self.assertTrue(friends.matches_control(result))
            self.assertEqual(result["nodes"][0]["identity"]["requests"], 21)
        self.assertTrue(after["prefetch"])
        for key in ("slots", "context", "files", "weights", "stages"):
            self.assertEqual(before["layout"][key], after["layout"][key])
        for a, b in zip(before["nodes"], after["nodes"], strict=True):
            for key in ("node", "binary", "cloud"):
                self.assertEqual(a["identity"][key], b["identity"][key])
            self.assertEqual(a["identity"]["gpu"]["name"], b["identity"]["gpu"]["name"])
            self.assertEqual([r["digest"] for r in a["answers"]], [r["digest"] for r in b["answers"]])
        self.assertEqual(sum(n["identity"]["direct_tensors"] for n in after["nodes"][1:]), 84)
        sent = [sum(link["sent_bytes"] for link in r["ready_links"]) for r in (before, after)]
        self.assertLess(sent[1], sent[0] * 0.20)
        delta = summarize(after, upload_baseline=before)["upload_comparison"]
        self.assertEqual(delta["matched_answers"], 21)
        self.assertEqual(delta["saved_bytes"], 1081677785)
        self.assertEqual(delta["saved_pct"], 80.51)
        self.assertTrue(delta["same_tendril_build"])
        self.assertNotIn("same_wan_files", delta)
        reverse = summarize(before, upload_baseline=after)["upload_comparison"]
        self.assertEqual(reverse["saved_bytes"], -delta["saved_bytes"])
        self.assertLess(reverse["saved_pct"], 0)

    def test_upload_comparison_rejects_unmatched_evidence(self):
        record = read_record((RESULTS / "friends-granite-prefetch-2026-12-29.json").read_text())
        for fault, message in (("split", "incompatible"), ("traffic", "both runs"),
                               ("answer", "different replies"), ("fraction", "invalid traffic")):
            baseline = copy.deepcopy(record)
            if fault == "split":
                baseline["layout"]["stages"][0]["layers"][1] += 1
                baseline["layout"]["stages"][1]["layers"][0] += 1
            elif fault == "traffic":
                del baseline["ready_links"]
            elif fault == "fraction":
                baseline["ready_links"][0]["sent_bytes"] = 0.5
            else:
                baseline["nodes"][2]["answers"][-1]["tokens"] += 1
            with self.subTest(fault), self.assertRaisesRegex(RuntimeError, message):
                summarize(record, upload_baseline=baseline)

    def test_upload_cli_reports_only_verified_comparisons(self):
        script = Path(__file__).with_name("friends_evidence.py")
        candidate = RESULTS / "friends-granite-prefetch-2026-12-29.json"
        command = [sys.executable, str(script), str(candidate), "--upload-baseline"]
        valid = subprocess.run([*command, RESULTS / "friends-granite-2026-12-29.json"],
                               capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(valid.stdout)["upload_comparison"]["saved_pct"], 80.51)
        invalid = subprocess.run([*command, RESULTS / "friends-bolt74-2026-12-29.json"],
                                 capture_output=True, text=True, check=False)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertEqual(invalid.stdout, "")
        self.assertNotIn("bolt74", invalid.stderr)

    def test_detached_evidence_must_be_complete_and_consistent(self):
        body = json.dumps(self.record, sort_keys=True)
        fragments = [f"timestamp FRIENDS_EVIDENCE {i} {json.dumps(body[i:i + 1200])}"
                     for i in range(0, len(body), 1200)]
        full = "FRIENDS_RESULT " + body
        self.assertEqual(read_record(full), self.record)
        self.assertEqual(read_record("\n".join(reversed(fragments))), self.record)
        self.assertEqual(read_record("\n".join([*fragments, full])), self.record)
        for bad in (fragments[1:], [*fragments, 'FRIENDS_EVIDENCE 0 "conflict"'],
                    [*fragments, 'FRIENDS_RESULT {}'], [full, full], ["no results"]):
            with self.assertRaises(RuntimeError):
                read_record("\n".join(bad))

    def test_summary_distinguishes_capped_memory_from_physical_capacity(self):
        record = json.loads((RESULTS / "friends-granite-prefetch-2026-12-29.json").read_text())
        result = summarize(record)
        self.assertEqual(result["answers"], 21)
        self.assertFalse(result["buffers_exceed_every_card"])
        self.assertEqual(result["host_bytes_until_ready"], 261844209)
        self.assertEqual(result["gpu_weight_buffers_mib"], 1998.84)
        self.assertEqual(result["median_slowest_warm_request_s"], 1.303)
        for invalid in (0, 100_000_000_000):
            record["ready_links"][0]["sent_bytes"] = invalid
            with self.assertRaisesRegex(RuntimeError, "traffic"):
                summarize(record)

    def test_bolt_requires_more_physical_gpu_memory_than_any_participant_has(self):
        record = json.loads((RESULTS / "friends-bolt74-2026-12-29.json").read_text())
        result = summarize(record)
        self.assertTrue(result["buffers_exceed_every_card"])
        self.assertEqual(result["blocks_per_stage"], [41, 36, 11])
        self.assertEqual(result["largest_gpu_mib"], 23034)
        self.assertEqual(result["gpu_weight_buffers_mib"], 29671.49)
        self.assertEqual(result["answers"], 21)
        self.assertNotIn("matches_control", result)
        self.assertEqual(result["host_bytes_until_ready"], 550667559)
        self.assertFalse(result["wan_prefetch"])
        self.assertEqual(result["direct_tensors_per_member"], [118, 106])
        larger = copy.deepcopy(record)
        larger["nodes"][1]["identity"]["gpu"]["total"] = 64 * 1024
        with self.assertRaisesRegex(RuntimeError, "physical card"):
            friends.validate(larger)
        # Simulate CPU spill even though the planner still requests all layers.
        smaller = copy.deepcopy(record)
        buffers = smaller["layout"]["buffers"]
        for i, line in enumerate(buffers):
            if "model buffer size" in line:
                buffers[i] = line.split("=")[0] + "= 1000.00 MiB"
        with self.assertRaisesRegex(RuntimeError, "measured GPU weight buffers"):
            friends.validate(smaller)

    def test_large_split_across_two_services_and_three_clouds(self):
        record = read_record((RESULTS / "friends-bolt74-lightning-2026-12-29.json").read_text())
        reference = read_record((RESULTS / "friends-bolt74-2026-12-29.json").read_text())
        study = read_record((RESULTS / "friends-wan-2026-12-29.json").read_text())
        report = summarize(record)
        self.assertEqual(report["clouds"], ["AWS", "GCP", "OCI"])
        self.assertEqual(report["provisioners"], ["Modal", "Lightning AI", "Modal"])
        self.assertEqual(report["wan_files"], study["trials"][1]["files"])
        self.assertEqual(report["blocks_per_stage"], [41, 36, 11])
        self.assertEqual(report["gpu_weight_buffers_mib"], 29671.49)
        self.assertTrue(report["buffers_exceed_every_card"])
        self.assertEqual(report["host_bytes_until_ready"], 555878931)
        self.assertEqual(report["prepared_before_join"]["tensor_bytes"], 12398837760)
        self.assertFalse(report["wan_prefetch"])
        self.assertEqual(report["member_cache_bytes"], [12398837760, 12421734400])
        self.assertEqual(report["direct_tensors_per_member"], [118, 106])
        for item in (record, record["nodes"][1]["identity"]):
            item["wan_prefetch"] = True
            with self.assertRaisesRegex(RuntimeError, "WAN weight cache"):
                summarize(record)
            del item["wan_prefetch"]
        # A run may stop after the first round. Do not count the six missing
        # rounds or include the initial GPU work in warm measurements.
        self.assertEqual((report["overlapping_rounds"], report["answers"]), (1, 3))
        self.assertIsNone(report["median_slowest_warm_request_s"])
        for member, control in zip(record["nodes"], reference["nodes"], strict=True):
            for key in ("digest", "tokens"):
                self.assertEqual(member["answers"][0][key], control["answers"][0][key])
        for field, value in (("layers", [0, 42]), ("fetched_bytes", 0), ("seconds", 0), ("reused_bytes", 1)):
            bad = copy.deepcopy(record)
            bad["nodes"][1]["identity"]["prepared"][field] = value
            with self.subTest(field), self.assertRaisesRegex(RuntimeError, "pre-join"):
                summarize(bad)
        del record["wan_files"]["libllama.so.1"]
        with self.assertRaisesRegex(RuntimeError, "WAN libraries"):
            summarize(record)

    def test_wan_cache_receipts_must_agree_with_the_plan_and_activation_flags(self):
        # In-memory fixture only. No WAN cache timing or traffic is inferred.
        record = read_record((RESULTS / "friends-bolt74-lightning-2026-12-29.json").read_text())
        rows = (RESULTS / "friends-plans-wan.jsonl").read_text().splitlines()
        plan = next(r["plan"] for r in map(json.loads, rows) if r["case"] == "bolt74_iq3" and r["text_only"])
        expected = [s["prefetch_eligible_bytes"] for s in plan["stages"][:2]]
        record["wan_prefetch"] = True
        for m, count, size in zip(record["nodes"][1:], (172, 157), expected, strict=True):
            m["identity"].update(wan_prefetch=True, direct_tensors=count, cached_bytes=size)
        record["nodes"][1]["identity"]["prepared"].update(tensor_bytes=expected[0], fetched_bytes=expected[0])
        report = summarize(record)
        self.assertTrue(report["wan_prefetch"])
        self.assertEqual(report["direct_tensors_per_member"], [172, 157])
        self.assertEqual(report["member_cache_bytes"], expected)
        for key, value in (("wan_prefetch", False), ("direct_tensors", 106), ("cached_bytes", 12421734400)):
            changed = copy.deepcopy(record)
            changed["nodes"][2]["identity"][key] = value
            with self.subTest(key), self.assertRaisesRegex(RuntimeError, "WAN weight cache"):
                summarize(changed)
        swapped = copy.deepcopy(record)
        left, right, _ = swapped["layout"]["stages"]
        left["machine"], right["machine"] = right["machine"], left["machine"]
        with self.assertRaisesRegex(RuntimeError, "WAN weight cache"):
            summarize(swapped)
        del record["wan_prefetch"]
        for m in record["nodes"][1:]:
            del m["identity"]["wan_prefetch"]
        with self.assertRaisesRegex(RuntimeError, "download receipts"):
            summarize(record)

    def test_seven_overlapping_image_rounds_match_the_reference(self):
        record = json.loads((RESULTS / "friends-series-2026-12-29.json").read_text())
        friends.validate(record)
        self.assertTrue(record["layout"]["vision"])
        self.assertEqual([s["layers"] for s in record["layout"]["stages"]], [[0, 8], [8, 16], [16, 24]])
        self.assertTrue(friends.matches_control(record))
        self.assertEqual(record["nodes"][0]["identity"]["requests"], 21)
        for member in record["nodes"]:
            self.assertEqual({a["question"] for a in member["answers"]}, {0, 1, 2})

    def test_direct_downloads_preserve_block_ranges_and_all_answers(self):
        a, b = [json.loads((RESULTS / f"friends-{mode}-2026-12-29.json").read_text())
                for mode in ("series", "prefetch")]
        friends.validate(b)
        self.assertTrue(b["prefetch"])
        self.assertTrue(friends.matches_control(b))
        for key in ("slots", "context", "model_sha256", "projector_sha256"):
            self.assertEqual(a["layout"][key], b["layout"][key])
        # The two equal-budget workers swapped ranges between these runs.
        # Keep that placement difference explicit in the archived evidence.
        for before, after in zip(a["layout"]["stages"], b["layout"]["stages"], strict=True):
            for key in ("layers", "weight_bytes", "memory_free", "memory_needed", "backend"):
                self.assertEqual(before[key], after[key])
        self.assertEqual([s["machine"] for s in a["layout"]["stages"]], ["west", "east", "host"])
        self.assertEqual([s["machine"] for s in b["layout"]["stages"]], ["east", "west", "host"])
        for first, second in zip(a["nodes"], b["nodes"], strict=True):
            self.assertEqual([r["answer"] for r in first["answers"]], [r["answer"] for r in second["answers"]])
        sent = [sum(m["sent_bytes"] for m in r["ready_links"]) for r in (a, b)]
        self.assertLess(sent[1], sent[0] * 0.85)
        for member in b["nodes"][1:]:
            self.assertGreater(member["identity"]["direct_tensors"], 0)

    def test_reject_missing_physical_evidence(self):
        edits = {
            "same cloud": lambda d: d["nodes"][1]["identity"].update(cloud=d["nodes"][0]["identity"]["cloud"]),
            "same GPU": lambda d: d["nodes"][1]["identity"].update(gpu=d["nodes"][0]["identity"]["gpu"]),
            "wrong placement": lambda d: d["nodes"][1]["identity"].update(cloud="CLOUD_PROVIDER_OTHER"),
            "unexpected accelerator": lambda d: d["nodes"][0]["identity"]["gpu"].update(name="A100"),
            "CPU fallback": lambda d: d["nodes"][1]["identity"].update(rpc_device=[]),
            "no VRAM": lambda d: d["nodes"][2]["identity"].update(memory_used_mib=0),
            "idle connection": lambda d: d["nodes"][0]["identity"]["links"][0].update(received_bytes=0),
            "no shared buffers": lambda d: d["layout"].update(buffers=[]),
            "partial GPU load": lambda d: d["layout"]["buffers"].__setitem__(0, "offloaded 29/31 layers"),
            "wrong layer count": lambda d: d["layout"]["buffers"].__setitem__(0, "offloaded 30/30 layers"),
            "repeated buffer": lambda d: d["layout"]["buffers"].extend(d["layout"]["buffers"][1:4]),
            "duplicate layer": lambda d: d["layout"]["stages"][1]["layers"].__setitem__(0, 0),
            "excessive reservation": lambda d: d["layout"]["stages"][1].update(memory_free=1),
            "no answer": lambda d: d["nodes"][2].update(answers=[]),
            "incorrect": lambda d: d["nodes"][1]["answers"][0].update(answer="London"),
            "sequential": lambda d: d["nodes"][1]["answers"][0].update(sent=0),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                invalid = copy.deepcopy(self.record)
                edit(invalid)
                with self.assertRaises(RuntimeError):
                    friends.validate(invalid)

    def test_different_control(self):
        invalid = copy.deepcopy(self.record)
        invalid["control"][1]["answer"] = "Tokyo"
        with self.assertRaises(RuntimeError):
            friends.matches_control(invalid)

    def test_partial_weight_allocation_is_not_inference(self):
        for profile in ("pair", "vision"):
            record = json.loads((RESULTS / f"friends-{profile}-2026-12-29.json").read_text())
            with self.assertRaises(RuntimeError):
                friends.validate(record, pair=profile == "pair")

    def test_cpu_qualification(self):
        rows = [json.loads(s) for s in (RESULTS / "friends-warmup-cpu.jsonl").read_text().splitlines()]
        self.assertEqual([r["warmup"] for r in rows], [True, False, False, True] * 2)
        for row in rows:
            self.assertTrue(row["cpu_only"])
            self.assertEqual(row["answers"], rows[0]["answers"])
            self.assertEqual(row["model_sha256"], friends.SLM["sha256"])
            self.assertEqual(row["lost_member_http"], 503)
            self.assertTrue(0 < row["load_s"] < row["cold_s"])

    def test_pinned_header_plans(self):
        lines = (RESULTS / "friends-plans.jsonl").read_text().splitlines()
        for raw, (case, cluster, text) in zip(lines, cases(), strict=True):
            d = json.loads(raw)
            self.assertTrue(d["estimate"])
            self.assertEqual((d["case"], d["cluster"], d["text_only"]), (case, f"examples/{cluster}.toml", text))
            self.assertRegex(d["source"], r"\.gguf@[0-9a-f]{40}$")
            p = d["plan"]
            self.assertEqual((p["concurrency"], p["context"]), (3, 2048))
            self.assertEqual(p["fits"], all(s["memory_needed"] <= s["memory_free"] for s in p["stages"]))
            self.assertEqual(len(p["stages"]), 3)
            self.assertEqual(p["stages"][-1]["machine"], "air")
            self.assertEqual(p["stages"][-1]["memory_free"], 8 << 30)
            self.assertEqual(p["remote_weight_bytes"], sum(s["weight_bytes"] for s in p["stages"][:-1]))
            self.assertLessEqual(p["prefetch_eligible_bytes"], p["remote_weight_bytes"])
            cursor = 0
            for stage in p["stages"]:
                a, b = stage["layers"]
                self.assertTrue(a == cursor and a < b)
                cursor = b
            self.assertEqual(cursor, p["layers"])
            if case == "bolt74_iq3" and cluster == "friends":
                self.assertEqual(p["fits"], text)
                self.assertTrue(all(s["memory_free"] < p["weight_bytes"] for s in p["stages"]))
                if not text:
                    self.assertIn("--text-only", p["hint"])

    def test_spark_member_estimates_match_each_assigned_range(self):
        path = RESULTS / "friends-spark-members.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["case"] for r in rows], ["UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL"])
        self.assertEqual([r["plan"]["fits"] for r in rows], [True, True, False])
        self.assertEqual([r["plan"]["weight_bytes"] for r in rows], [88633016672, 112428241248, 122711626080])
        budgets = {"air": 8 << 30, "east": 14221 << 20, "spark": 100 << 30}
        for row in rows:
            p, members = row["plan"], row["members"]
            self.assertTrue(row["estimate"] and p["wan"] and not row["text_only"])
            self.assertEqual(row["cluster"], "examples/friends-spark.toml")
            self.assertTrue(row["source"].endswith(".gguf@" + SUPER_REVISION))
            self.assertEqual((p["layers"], p["context"], p["concurrency"]), (89, 2048, 3))
            self.assertEqual(p["projector_bytes"], 1733695840)
            stages = p["stages"]
            self.assertEqual({s["machine"]: s["memory_free"] for s in stages}, budgets)
            self.assertEqual([s["backend"] for s in stages], ["CUDA", "CUDA", "Metal"])
            self.assertEqual(p["fits"], all(s["memory_needed"] <= s["memory_free"] for s in stages))
            if not p["fits"]:
                self.assertEqual(members, {})
                self.assertNotIn("host_upload", p)
                continue
            self.assertEqual(set(members), {"east", "spark"})
            self.assertEqual(stages[2]["layers"], [88, 89])
            self.assertEqual(p["host_upload"]["mbps"], 40)
            for stage in stages[:2]:
                size = stage["prefetch_eligible_bytes"]
                self.assertGreater(size, 0)
                self.assertEqual(members[stage["machine"]],
                                 {"tensor_bytes": size, "reused_bytes": 0, "missing_bytes": size})
            prepared = sum(m["missing_bytes"] for m in members.values())
            self.assertEqual(prepared, p["prefetch_eligible_bytes"])
            self.assertAlmostEqual(p["host_upload"]["prepared_weight_s"],
                                   (p["remote_weight_bytes"] - prepared) / 5_000_000)
        self.assertGreater(rows[1]["plan"]["weight_bytes"], budgets["spark"])

    def test_wan_prefetch_changes_only_download_estimates(self):
        def plans(name):
            return [json.loads(s) for s in (RESULTS / name).read_text().splitlines()]

        baseline = plans("friends-plans.jsonl")
        wan = plans("friends-plans-wan.jsonl")
        for before, after in zip(baseline, wan, strict=True):
            with self.subTest(case=after["case"], cluster=after["cluster"], text_only=after["text_only"]):
                p, q = before["plan"], after["plan"]
                self.assertTrue(q.pop("wan"))
                old = p.pop("prefetch_eligible_bytes")
                new = q.pop("prefetch_eligible_bytes")
                self.assertLess(old, new)
                self.assertLessEqual(new, p["remote_weight_bytes"])
                total = 0
                for stage in q["stages"]:
                    eligible = stage.pop("prefetch_eligible_bytes")
                    self.assertTrue(0 <= eligible <= stage["weight_bytes"])
                    if stage["serves_api"]:
                        self.assertEqual(eligible, 0)
                    total += eligible
                self.assertEqual(total, new)
                self.assertEqual(before, after)

    def test_wan_cache_upload_trials_use_the_same_client_and_vision_model(self):
        rows = [json.loads(line) for line in (RESULTS / "friends-cache-wan-cpu.jsonl").read_text().splitlines()]
        self.assertEqual([r["wan_prefetch"] for r in rows], [True, False, False, True])
        reference = rows[0]
        for row in rows:
            self.assertTrue(row["cpu_only"] and row["prefetch"])
            self.assertEqual(row["binary"], reference["binary"])
            self.assertEqual(row["client_files"], reference["client_files"])
            self.assertEqual(row["stages"], [[0, 1], [1, 13], [13, 24]])
            self.assertEqual(row["paths"], ["relay", "relay"])
            self.assertEqual(row["context"], 512)
            self.assertEqual(row["roles"], 3)
            self.assertEqual(row["answers"], ["Red", "Green", "Blue"])
            self.assertEqual(row["model_sha256"], friends.VISION["files"]["LFM3-VL-2B-Q4_K_M.gguf"]["sha256"])
            self.assertEqual(row["projector_sha256"], friends.VISION["files"]["mmproj-LFM3-VL-2B-F16.gguf"]["sha256"])
            self.assertEqual(row["direct_tensors"], 115 if row["wan_prefetch"] else 11)
            self.assertGreater(row["host_sent_at_ready"], 0)
        for baseline, wan in ((rows[1], rows[0]), (rows[2], rows[3])):
            self.assertLess(wan["host_sent_at_ready"], 0.27 * baseline["host_sent_at_ready"])

    def test_startup_interruptions_require_a_recovery_mode_and_a_measured_model(self):
        script = Path(__file__).with_name("friends_netns.py")
        for options in ([], ["--installed-wan"], ["--recover"], ["--auto-recover"]):
            with self.subTest(options):
                result = subprocess.run([sys.executable, script, "unused", "--drop-during-load", "network", *options],
                                        check=False, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--drop-during-load needs a measured SmolLM2 run", result.stderr)

    def test_interrupted_first_load_and_subsequent_restart(self):
        path = RESULTS / "friends-startup-recovery-cpu.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        controls = [(how, mode, False) for how in ("join", "network") for mode in ("manual", "auto")]
        self.assertCountEqual([(r["interruption"], r["recovery"], "wan_files" in r) for r in rows],
                              controls + [("network", "auto", True)])
        reference = json.loads((RESULTS / "friends-uplink-40mbit-cpu.jsonl").read_text().splitlines()[0])
        for r in rows:
            with self.subTest(outage=r["interruption"], mode=r["recovery"], wan="wan_files" in r):
                if "wan_files" in r:
                    self.assertEqual(r["wan_files"], reference["wan_files"])
                self.assertEqual(r["networks"], 3)
                self.assertTrue(r["cpu_only"] and r["loopback_only"] and r["udp_only"] and r["warmup"])
                self.assertEqual(r["binary_sha256"], rows[0]["binary_sha256"])
                self.assertEqual(r["model_sha256"], friends.SLM["sha256"])
                self.assertEqual(r["delay_ms"], [8, 16])
                self.assertEqual(r["budget_bytes"], [2 << 30] * 3)
                self.assertEqual(r["layers"], [[0, 8], [8, 22], [22, 30]])
                self.assertGreaterEqual(r["startup_drop_bytes"], 1 << 20)
                self.assertEqual((r["startup_outage_http"], r["lost_member_http"]), (503, 503))
                commands = 0 if r["recovery"] == "auto" else 2
                self.assertEqual((r["startup_host_commands"], r["host_commands"]), (commands, commands))
                for key in ("startup_drop_to_503_s", "startup_restart_to_ready_s", "stop_to_503_s", "restart_to_ready_s"):
                    self.assertGreater(r[key], 0)
                self.assertEqual(r["chats"], [8, 8, 8])
                self.assertEqual(r["recovered_chats"], r["chats"])
                self.assertEqual(r["answers"], rows[0]["answers"])
                self.assertEqual(len(r["answers"]), 3)
                self.assertTrue(all(friends.correct(answer, i, False) for i, answer in enumerate(r["answers"])))

    def test_shared_uplink_requires_the_controlled_vision_workload(self):
        script = Path(__file__).with_name("friends_netns.py")
        flags = ["--installed-wan", "--vision", "--prepared", "wan", "--upload-mbps"]
        for options in (["--verify-prepared"], ["--upload-mbps", "40"], flags[:-1], [*flags, "0"], [*flags, "201"],
                        [*flags, "40", "--require-pooled"], [*flags, "40", "--recover"]):
            with self.subTest(options):
                result = subprocess.run([sys.executable, script, "unused", *options],
                                        check=False, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--upload-mbps 20..200", result.stderr)

    def test_prepared_members_share_one_limited_uplink(self):
        path = RESULTS / "friends-uplink-40mbit-cpu.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["prepared"] for r in rows], ["wan", "stock", "stock", "wan"])
        for r in rows:
            self.assertEqual(r["networks"], 3)
            self.assertTrue(r["cpu_only"] and r["loopback_only"] and r["udp_only"] and r["warmup"])
            self.assertEqual(r["budget_bytes"], [2 << 30] * 3)
            self.assertEqual(r["layers"], [[0, 1], [1, 13], [13, 24]])
            self.assertEqual((r["upload_mbps"], r["delay_ms"]), (40, [25, 50]))
            self.assertEqual(r["binary_sha256"], rows[0]["binary_sha256"])
            self.assertEqual(r["wan_files"], rows[0]["wan_files"])
            self.assertEqual(r["model_sha256"], friends.VISION["files"]["LFM3-VL-2B-Q4_K_M.gguf"]["sha256"])
            self.assertEqual(r["projector_sha256"], friends.VISION["files"]["mmproj-LFM3-VL-2B-F16.gguf"]["sha256"])
            expected = [423714816, 396509184] if r["prepared"] == "wan" else [64512000, 77414400]
            self.assertEqual(r["prepared_bytes"], expected)
            self.assertEqual((r["answers"], r["chats"]), (["Red", "Green", "Blue"], [2, 2, 2]))
            self.assertEqual(r["lost_member_http"], 503)
            self.assertTrue(0 < r["load_s"] < r["cold_s"] and r["warm_s"] > 0 and r["prepare_s"] > 0)
            self.assertGreater(r["uplink_bytes"], sum(r["first_load_bytes_sent"]))
            # The bucket can send at most 5 MB each second plus its initial burst.
            self.assertLessEqual(r["uplink_bytes"], r["load_s"] * 5_000_000 + 65536)
        for stock, wan in ((rows[1], rows[0]), (rows[2], rows[3])):
            self.assertLess(wan["uplink_bytes"], 0.27 * stock["uplink_bytes"])
            self.assertLess(wan["load_s"], stock["load_s"])

    def test_both_members_verified_their_cache_after_network_isolation(self):
        offline = json.loads((RESULTS / "friends-prefetch-offline-cpu.json").read_text())
        reference = json.loads((RESULTS / "friends-uplink-40mbit-cpu.jsonl").read_text().splitlines()[0])
        self.assertIs(offline["verified_without_origin"], True)
        self.assertNotIn("verified_without_origin", reference)
        for key in ("cpu_only", "networks", "udp_only", "loopback_only", "delay_ms", "upload_mbps", "wan_files",
                    "model_sha256", "projector_sha256", "prepared", "prepared_bytes", "layers", "budget_bytes",
                    "answers", "chats", "lost_member_http"):
            self.assertEqual(offline[key], reference[key], key)

"""The WAN comparison must reject mismatched deployments and quality regressions."""

import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import friends_evidence
import friends_guest
import friends_lightning
import friends_wan as wan


class WanStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent / "results"
        cls.group = json.loads((root / "friends-lightning-2026-12-29.json").read_text())

    def test_individual_trial_fragments_never_approve_a_study(self):
        part = 'FRIENDS_TRIAL 0 0 ' + json.dumps(json.dumps(self.group))
        with self.assertRaisesRegex(RuntimeError, "no result"):
            friends_evidence.read_record(part)
        result = {"verified": False}
        full = 'FRIENDS_RESULT ' + json.dumps(result)
        self.assertEqual(friends_evidence.read_record(part + "\n" + full), result)

    @patch("friends_guest.time.sleep")
    def test_one_guest_response_per_deployment(self, _):
        node = Mock()
        node.status.side_effect = [
            {"member": True, "deployments": [{"id": name, "status": "ready", "requests": count}]}
            for name, count in (("d1", 8), ("d1", 10), ("d2", 0), ("d2", 2))
        ]
        node.ask.return_value = self.group["nodes"][1]["answers"][0]
        member = friends_guest.join_round(node, 20, other_than="d1")
        self.assertEqual(member["deployment"], "d2")
        node.ask.assert_called_once_with(1)

    @patch("friends_lightning.time.sleep")
    def test_job_tail_replays_do_not_merge_deployments(self, _):
        node = self.group["nodes"][1]
        lines = ["FRIENDS_GUEST " + json.dumps({**node, "turn": i, "deployment": f"d{i}"})
                 for i in range(4)]
        mailbox = Mock()
        mailbox.get.return_value = None
        job = Mock(state="running", cloud_account=None)
        job.logs.side_effect = [lines[0], lines[0], "\n".join(lines)]
        friends_lightning.read_reply(job, "gcp", mailbox, compare=True)
        replies = [call.args[0] for call in mailbox.put.call_args_list]
        self.assertEqual([r["deployment"] for r in replies], ["d0", "d1", "d2", "d3"])
        self.assertEqual([len(r["answers"]) for r in replies], [1] * 4)

    def mock_study(self):
        trials = []
        for trial, kind in enumerate(wan.ORDER):
            group = copy.deepcopy(self.group)
            for node in group["nodes"]:
                node["answers"][0]["sent"] = 1000 * trial
                if node["index"]:
                    node["deployment"] = f"model-{trial}"
            files = {name: ("b" if kind == "release" else "c") * 64 for name in wan.LIBRARIES}
            files["llama-server"] = "a" * 64
            samples = []
            for i in wan.SAMPLES:
                q, prompt = wan.PROMPTS[i]
                answer = self.group["nodes"][q]["answers"][0]
                samples.append(dict(answer, sent=1000 * trial + 200 + 5 * len(samples),
                                    prompt_tokens=20 + i, prompt_digest=hashlib.sha256(prompt.encode()).hexdigest(),
                                    first_s=2 if kind == "release" else 1, wall_s=3))
            trials.append({"client": kind, "files": files, "group": group, "samples": samples})
        return {"trials": trials, "verified": True, "cpu_only": False}

    def test_paired_savings_do_not_imply_decode_speed(self):
        stats = wan.summarize(self.mock_study())
        self.assertEqual(stats["matching_replies"], 40)
        self.assertEqual(stats["new_lengths_first_s"]["pairs"], 10)
        self.assertEqual(stats["repeats_first_s"]["pairs"], 4)
        self.assertEqual(stats["new_lengths_first_s"]["passes_saved_pct"], [50, 50])
        self.assertEqual(stats["new_lengths_wall_s"]["median_saved_pct"], 0)

    def test_same_three_gpu_session_above_threshold_in_both_orders(self):
        path = Path(__file__).parent / "results/friends-wan-2026-12-29.json"
        study = json.loads(path.read_text())
        stats = wan.summarize(study)
        self.assertEqual(stats["matching_replies"], 40)
        self.assertEqual(stats["prompt_lengths"], [37, 38, 69, 50, 57, 37, 69])
        for name in ("new_lengths_first_s", "new_lengths_wall_s"):
            self.assertGreaterEqual(min(stats[name]["passes_saved_pct"]), 15)
        self.assertLess(stats["repeats_wall_s"]["min_saved_pct"], 0)

    def test_two_provider_bolt_comparison_kept_the_same_clients_and_outputs(self):
        root = Path(__file__).parent / "results"
        small = json.loads((root / "friends-wan-2026-12-29.json").read_text())
        study = json.loads((root / "friends-bolt74-wan-2026-12-29.json").read_text())
        control = json.loads((root / "friends-bolt74-lightning-2026-12-29.json").read_text())
        stats = wan.summarize(study)
        self.assertEqual(stats["matching_replies"], 40)
        self.assertEqual(stats["prompt_lengths"], [23, 24, 56, 36, 44, 23, 56])
        for a, b in zip(study["trials"], small["trials"], strict=True):
            self.assertEqual(a["files"], b["files"])
            group = a["group"]
            self.assertEqual(group["case"], "bolt74_iq3")
            self.assertEqual([s["layers"] for s in group["layout"]["stages"]], [[0, 41], [41, 77], [77, 88]])
            for node, prior in zip(group["nodes"], control["nodes"], strict=True):
                self.assertEqual(node["identity"]["binary"], prior["identity"]["binary"])
                for key in ("digest", "tokens"):
                    self.assertEqual(node["answers"][0][key], prior["answers"][0][key])
        for key in ("new_lengths_first_s", "new_lengths_wall_s"):
            self.assertGreaterEqual(min(stats[key]["passes_saved_pct"]), 15)
            self.assertEqual(stats[key]["pairs"], 10)
        self.assertEqual(stats["repeats_wall_s"]["pairs"], 4)

    def test_bolt_comparison_requires_the_full_model_in_every_deployment(self):
        # Use the three-cloud capacity record only as a source of test
        # fixtures. Each simulated deployment supplies just one chat round.
        data = self.mock_study()
        path = Path(__file__).parent / "results/friends-bolt74-2026-12-29.json"
        template = json.loads(path.read_text())
        for t in data["trials"]:
            group = t["group"]
            group.update(case=template["case"], prefetch=True, layout=copy.deepcopy(template["layout"]))
            for node, large in zip(group["nodes"], template["nodes"], strict=True):
                identity = node["identity"]
                identity.update(large["identity"])
                node["answers"] = [dict(large["answers"][0], sent=node["answers"][0]["sent"])]
            group["nodes"][0]["identity"]["requests"] = 3
        self.assertEqual(wan.summarize(data)["matching_replies"], 40)
        for key, value in (("context", 512), ("slots", 2), ("buffers", [])):
            altered = copy.deepcopy(data)
            altered["trials"][2]["group"]["layout"][key] = value
            with self.subTest(key), self.assertRaises(RuntimeError):
                wan.summarize(altered)
        data["trials"][3]["group"]["prefetch"] = False
        with self.assertRaisesRegex(RuntimeError, "wrong workload"):
            wan.summarize(data)

    @patch("friends_lightning.package", return_value="a" * 64)
    @patch("friends_lightning.read_reply")
    @patch("builtins.print")
    def test_independent_member_gets_both_model_and_study_mode(self, _, read, package):
        api, queue, space, jobs = Mock(), Mock(), Mock(), Mock()
        queue.get.return_value = {"relay": "https://example.invalid", "auth": "x", "invite": "y"}
        job = jobs.run.return_value
        job.state, job.started_at = "completed", None
        args = (api, queue, Path(), space, jobs, "gcp")
        for case, flags in (("qwen4", {"compare": True}), ("bolt74_iq3", {"compare": True, "wan": True})):
            with self.assertRaises(RuntimeError):
                friends_lightning.trial(*args, case, **flags)
        package.assert_not_called()
        friends_lightning.trial(*args, "bolt74_iq3", compare=True)
        queue.put.assert_called_once_with(True, partition="start")
        api.spawn.assert_called_once_with(False, False, True, True, "bolt74_iq3", queue,
                                          compare=True, wan=False, wan_prefetch=False)
        config = json.loads(jobs.run.call_args.kwargs["secrets"]["TENDRIL_ROUND"])
        self.assertIn("timeout -k 5s 2700s", jobs.run.call_args.kwargs["command"])
        self.assertEqual(friends_lightning.job_seconds(False, True), 1920)
        self.assertEqual(friends_lightning.job_seconds(True, False), 1920)
        self.assertEqual(config, {**queue.get.return_value, "case": "bolt74_iq3", "compare": True})
        read.assert_called_once_with(job, "gcp", queue, capacity=True, compare=True, vision=False)

    def test_incomparable_work_is_rejected(self):
        for failure in ("cpu", "variant", "library", "order", "region", "weights", "length", "digest", "output",
                        "stale", "overlap", "replay"):
            data = self.mock_study()
            item = data["trials"][1]
            if failure == "cpu":
                data["cpu_only"] = True
            elif failure == "variant":
                item["client"] = "release"
            elif failure == "library":
                item["files"]["libllama.so.1"] = "b" * 64
            elif failure == "order":
                del data["trials"][-1]
            elif failure == "region":
                item["group"]["nodes"][0]["identity"]["region"] = "other"
            elif failure == "weights":
                item["group"]["layout"]["stages"][0]["weight_bytes"] -= 1
            elif failure == "length":
                item["samples"][0]["prompt_tokens"] += 1
            elif failure == "digest":
                item["samples"][1]["prompt_digest"] = ""
            elif failure == "output":
                item["samples"][0]["tokens"] += 1
            elif failure == "stale":
                item["group"]["nodes"][2]["deployment"] = "other"
            elif failure == "overlap":
                item["samples"][1]["sent"] = item["samples"][0]["sent"] + 1
            elif failure == "replay":
                data["trials"][2] = copy.deepcopy(item)
            with self.subTest(failure), self.assertRaises(RuntimeError):
                wan.summarize(data)

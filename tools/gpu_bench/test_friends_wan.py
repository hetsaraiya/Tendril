"""The WAN comparison must reject mismatched deployments and quality regressions."""

import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import friends_guest
import friends_lightning
import friends_wan as wan


class WanStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent / "results"
        cls.group = json.loads((root / "friends-lightning-2026-12-29.json").read_text())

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
        for kind in wan.ORDER:
            files = {name: ("b" if kind == "release" else "c") * 64 for name in wan.LIBRARIES}
            files["llama-server"] = "a" * 64
            samples = []
            for i in wan.SAMPLES:
                q, prompt = wan.PROMPTS[i]
                answer = self.group["nodes"][q]["answers"][0]
                samples.append(dict(answer, prompt_tokens=20 + i, prompt_digest=hashlib.sha256(prompt.encode()).hexdigest(),
                                    first_s=2 if kind == "release" else 1, wall_s=3))
            trials.append({"client": kind, "files": files, "group": copy.deepcopy(self.group), "samples": samples})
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

    def test_incomparable_work_is_rejected(self):
        for failure in ("cpu", "variant", "library", "order", "region", "weights", "length", "digest", "output"):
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
            with self.subTest(failure), self.assertRaises(RuntimeError):
                wan.summarize(data)

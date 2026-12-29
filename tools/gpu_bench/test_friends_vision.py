"""Guard image and text trials on a member provisioned independently."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import friends_evidence as evidence
import friends_guest as guest
import friends_lightning as lightning
import friends_run as friends

RESULTS = Path(__file__).parent / "results"


class ImageMember(unittest.TestCase):
    def test_two_provider_qwen4_uses_all_endpoints_for_every_color(self):
        record = evidence.read_record((RESULTS / "friends-qwen4-lightning-2026-12-29.json").read_text())
        result = evidence.summarize(record)
        self.assertEqual(result["clouds"], ["AWS", "GCP", "OCI"])
        self.assertEqual(result["provisioners"], ["Modal", "Lightning AI", "Modal"])
        self.assertEqual(result["blocks_per_stage"], [16, 16, 8])
        self.assertFalse(result["buffers_exceed_every_card"])
        self.assertEqual(result["overlapping_rounds"], 7)
        self.assertEqual(result["answers"], 21)
        self.assertGreater(result["initial_text_s"], 0)
        self.assertEqual(record["nodes"][0]["identity"]["requests"], 22)
        self.assertEqual(result["host_bytes_until_ready"], 967526623)
        self.assertEqual(sum(m["identity"]["direct_tensors"] for m in record["nodes"][1:]), 129)
        for node in record["nodes"]:
            self.assertEqual({a["answer"].lower() for a in node["answers"]}, set(friends.COLORS))
        bolt = evidence.read_record((RESULTS / "friends-bolt74-lightning-2026-12-29.json").read_text())
        self.assertEqual(record["wan_files"], bolt["wan_files"])
        del record["text_probe"]
        with self.assertRaisesRegex(RuntimeError, "request counts"):
            evidence.summarize(record)

    def test_failed_cold_image_cannot_count_as_accepted(self):
        record = json.loads((RESULTS / "friends-qwen4-cold-2026-12-29.json").read_text())
        self.assertFalse(record["verified"])
        self.assertNotIn("logs", record)
        self.assertEqual(record["detail"], "incomplete streamed chat")
        self.assertGreater(friends.verify_buffers(record["layout"], 3, 40), 0)
        with self.assertRaises(RuntimeError):
            evidence.summarize(record)

    @patch("friends_guest.time.sleep")
    def test_text_probe_does_not_trigger_member_image(self, _):
        node = Mock()
        node.status.side_effect = [
            {"member": True, "deployments": [{"status": "ready", "requests": count}]} for count in (0, 1, 3)
        ]
        prior = json.loads((RESULTS / "friends-series-2026-12-29.json").read_text())
        node.ask.return_value = prior["nodes"][1]["answers"][0]
        node.snapshot.return_value = {"cloud": "GCP", "gpu": {"name": "L4"}, "provisioner": "Lightning AI"}
        result = guest.join_round(node, 30, vision=True)
        node.ask.assert_called_once_with(1, vision=True)
        self.assertEqual(node.status.call_count, 3)
        lightning.check_cloud(result, "", vision=True)
        with self.assertRaisesRegex(RuntimeError, "incorrect answer"):
            lightning.check_cloud(result, "", turn=1, vision=True)

    def test_error_responses_report_only_counts(self):
        node = object.__new__(friends.Node)
        node.capacity, node.port = True, 8080
        for event in ({"error": {"message": "private"}},
                      {"choices": [{"delta": {"reasoning_content": "private"}, "finish_reason": "length"}]},
                      {"choices": [{"delta": {"content": "private"}}]}):
            with self.subTest(event):
                raw = "data: " + json.dumps(event) + "\n\ndata: [DONE]\n"
                log = io.StringIO()
                with patch.object(friends.w, "post", return_value=io.BytesIO(raw.encode())), \
                        contextlib.redirect_stdout(log), self.assertRaisesRegex(RuntimeError, "incomplete"):
                    node.ask(0)
                self.assertIn("STREAM_STATS", log.getvalue())
                self.assertNotIn("private", log.getvalue())

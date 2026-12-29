"""No cloud SDK, account, GPU, network access or billing required."""

import copy
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import friends_evidence
import friends_guest as guest
import friends_lightning as lightning
import friends_run as friends


class IndependentWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the existing *Modal* text result solely as a mock response.
        path = Path(__file__).parent / "results" / "friends-2026-12-29.json"
        cls.record = json.loads(path.read_text())

    @patch.dict(os.environ, {}, clear=True)
    def test_require_exactly_one_authorized_teamspace(self):
        one, two = SimpleNamespace(id="first"), SimpleNamespace(id="second")
        for options in ([], [one, two]):
            with self.assertRaises(RuntimeError):
                lightning.select_space(options)
        self.assertIs(lightning.select_space([one]), one)
        os.environ["BENCH_TEAMSPACE"] = two.id
        self.assertIs(lightning.select_space([one, two]), two)
        with self.assertRaises(RuntimeError):
            lightning.select_space([one])

    def test_only_send_the_expected_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "tendril").write_bytes(b"binary")
            (root / "private.log").write_text("sensitive")
            archive = root / "test.tar.gz"
            digest = lightning.package(root, archive)
            with tarfile.open(archive) as contents:
                self.assertEqual(contents.getnames(), [*lightning.FILES, "tendril"])
            self.assertEqual(digest, friends.w.digest(archive))
            self.assertRaises(RuntimeError, lightning.command, "../test.tar.gz", digest)
            self.assertRaises(RuntimeError, lightning.command, "uploads/tendril-" + "a" * 24 + ".tar.gz", "bad")

    def test_no_substitution_of_a_different_or_private_cloud(self):
        private = SimpleNamespace(name="GCP custom", id="private")
        other = SimpleNamespace(name="Lightning public", id="other")
        google = SimpleNamespace(name="GCP Lightning public", id="gcp")
        self.assertRaises(RuntimeError, lightning.gcp_account, [private, other])
        self.assertEqual(lightning.gcp_account([private, other, google]), "gcp")

    def test_external_member_joins_only_an_active_round(self):
        node = Mock()
        node.status.side_effect = [
            OSError("starting"),
            {"member": True, "deployments": []},
            {"member": True, "deployments": [{"status": "ready", "requests": 0}]},
            {"member": True, "deployments": [{"status": "ready", "requests": 2}]},
        ]
        node.ask.return_value = self.record["nodes"][1]["answers"][0]
        with patch("friends_guest.time.sleep"):
            self.assertEqual(guest.join_round(node, 30)["answers"][0], node.ask.return_value)
        node.ask.assert_called_once_with(1)
        node.status.side_effect = [{"member": False}]
        self.assertRaises(RuntimeError, guest.join_round, node, 30)

    def test_no_double_reply_when_the_host_advances_to_the_next_round(self):
        node = Mock()
        node.status.side_effect = [
            {"member": True, "deployments": [{"status": "ready", "requests": n}]} for n in (2, 3, 4)
        ]
        node.ask.return_value = self.record["nodes"][2]["answers"][0]
        with patch("friends_guest.time.sleep"):
            result = guest.join_round(node, 30, turn=1)
        self.assertEqual(result["turn"], 1)
        node.ask.assert_called_once_with(2)

    @patch("friends_lightning.time.sleep")
    def test_multiple_independent_rounds(self, _):
        path = Path(__file__).parent / "results" / "friends-bolt74-2026-12-29.json"
        member = json.loads(path.read_text())["nodes"][1]
        self.assertTrue(friends.card_is(member["identity"]["gpu"]["name"], "L4"))
        member["identity"].update(cloud="GCP", provisioner="Lightning AI")
        lines = ["FRIENDS_GUEST " + json.dumps({**member, "answers": [a], "turn": i})
                 for i, a in enumerate(member["answers"])]
        mailbox = Mock()
        mailbox.get.return_value = None
        job = Mock(state="running", cloud_account=None)
        job.logs.side_effect = [OSError("starting"), lines[0], lines[0], *["\n".join(lines[:n]) for n in range(2, 8)]]
        lightning.read_reply(job, "gcp", mailbox, capacity=True)
        snapshots = [c.args[0] for c in mailbox.put.call_args_list]
        self.assertEqual([len(m["answers"]) for m in snapshots], list(range(1, 8)))
        self.assertEqual(snapshots[-1]["answers"], member["answers"])
        job.logs.side_effect = [lines[2]]
        with self.assertRaisesRegex(RuntimeError, "missing independent round"):
            lightning.read_reply(job, "gcp", mailbox, capacity=True)
        job.logs.side_effect = [lines[0], lines[0].replace('"wall_s":', '"extra":1, "wall_s":')]
        with self.assertRaisesRegex(RuntimeError, "conflicting independent reply"):
            lightning.read_reply(job, "gcp", mailbox, capacity=True)

    def test_coordinator_abort_stops_polling(self):
        mailbox, job = Mock(), Mock()
        mailbox.get.return_value = True
        lightning.read_reply(job, "gcp", mailbox)
        job.refresh.assert_not_called()
        mailbox.put.assert_not_called()

    def test_provisioning_requires_distinct_evidence(self):
        record = copy.deepcopy(self.record)
        record["provisioners"] = ["Modal", "Lightning AI", "Modal"]
        with self.assertRaisesRegex(RuntimeError, "allocation service"):
            friends.validate(record)
        for node, provider in zip(record["nodes"], record["provisioners"], strict=True):
            node["identity"]["provisioner"] = provider
        member = record["nodes"][1]
        member["identity"]["cloud"] = None
        self.assertRaises(RuntimeError, lightning.check_cloud, member, "")
        lightning.check_cloud(member, "us-east4")
        friends.validate(record)
        member["identity"]["cloud"] = "AWS"
        self.assertRaises(RuntimeError, lightning.check_cloud, member, "us-east4")
        self.assertFalse(friends.card_is("NVIDIA L40S", "L4"))

    def test_actual_cross_service_result(self):
        path = Path(__file__).parent / "results" / "friends-lightning-2026-12-29.json"
        record = friends_evidence.read_record(path.read_text())
        summary = friends_evidence.summarize(record)
        self.assertEqual(summary["answers"], 3)
        self.assertEqual(summary["provisioners"], ["Modal", "Lightning AI", "Modal"])
        self.assertEqual(summary["clouds"], ["AWS", "GCP", "OCI"])
        self.assertEqual(summary["host_bytes_until_ready"], 77_263_918)
        del record["nodes"][1]["identity"]["placement_source"]
        with self.assertRaisesRegex(RuntimeError, "allocation service"):
            friends_evidence.summarize(record)

    def test_abort_on_wrong_host_before_requesting_l4(self):
        api, mailbox, space, jobs = Mock(), Mock(), Mock(), Mock()
        mailbox.get.return_value = None
        api.spawn.return_value.get.return_value = {"verified": False}
        with patch("friends_lightning.package", return_value="a" * 64):
            outcome = lightning.trial(api, mailbox, Path(), space, jobs, "gcp")
        jobs.run.assert_not_called()
        self.assertFalse(outcome["verified"])
        space.delete_file.assert_called_once()

    def test_retry_and_cleanup_limits_even_when_the_worker_fails(self):
        api, mailbox, space, jobs = Mock(), Mock(), Mock(), Mock()
        mailbox.get.return_value = {"relay": "https://example.invalid", "auth": "dummy", "invite": "private"}
        job = jobs.run.return_value
        job.state = "running"
        job.started_at = None
        job.wait.side_effect = lambda **kwargs: setattr(job, "state", "stopped")
        with patch("friends_lightning.package", return_value="a" * 64), patch("builtins.print"), \
                patch("friends_lightning.read_reply", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            lightning.trial(api, mailbox, Path(), space, jobs, "gcp")
        args = jobs.run.call_args.kwargs
        self.assertEqual(args["num_machines"], 1)
        self.assertEqual(args["max_run_attempts"], 1)
        self.assertEqual(args["keep_minutes"], 0)
        self.assertNotIn("private", args["command"])
        self.assertIn("timeout -k 5s 480s", args["command"])
        self.assertEqual(json.loads(args["secrets"]["TENDRIL_ROUND"]), mailbox.get.return_value)
        job.stop.assert_called_once()
        job.wait.assert_called_once()
        api.spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)
        self.assertEqual(args["cloud_account"], "gcp")
        space.delete_file.assert_called_once_with(space.upload_file.call_args.kwargs["remote_path"],
                                                 cloud_account="gcp")

    def test_bolt_is_explicit_bounded_and_uses_one_l4(self):
        api, mailbox, space, jobs = Mock(), Mock(), Mock(), Mock()
        mailbox.get.return_value = {"relay": "https://example.invalid", "auth": "dummy", "invite": "private"}
        job = jobs.run.return_value
        job.state = "completed"
        job.started_at = None
        with patch("friends_lightning.package", return_value="b" * 64), patch("builtins.print"), \
                patch("friends_lightning.read_reply"):
            lightning.trial(api, mailbox, Path(), space, jobs, "gcp", "bolt74_iq3")
        api.spawn.assert_called_once_with(False, False, True, True, "bolt74_iq3", mailbox, compare=False)
        args = jobs.run.call_args.kwargs
        self.assertIn("timeout -k 5s 1920s", args["command"])
        self.assertEqual((args["num_machines"], args["max_run_attempts"]), (1, 1))
        self.assertEqual(json.loads(args["secrets"]["TENDRIL_ROUND"])["case"], "bolt74_iq3")
        job.stop.assert_not_called()
        self.assertRaises(RuntimeError, lightning.trial, api, mailbox, Path(), space, jobs, "gcp", "unknown")

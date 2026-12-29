"""No cloud SDK, account, GPU, network access or billing required."""

import copy
import json
import os
import runpy
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import friends_evidence
import friends_guest as guest
import friends_lightning as lightning
import friends_run as friends


class PlacementProfiles(unittest.TestCase):
    def load(self, profile, **extra):
        # Intercept every SDK call, including image construction. No provider
        # package, credentials, network or hardware is required by this test.
        modal = MagicMock()
        modal.is_local.return_value = False
        app = modal.App.return_value
        app.function.return_value = app.local_entrypoint.return_value = lambda fn: fn
        env = dict(BENCH_FRIENDS=profile, BENCH_BIN="build", **extra)
        with patch.dict(sys.modules, modal=modal), patch.dict(os.environ, env, clear=True):
            script = runpy.run_path(str(Path(__file__).with_name("friends_app.py")))
        limits = {call.kwargs["gpu"]: call.kwargs for call in app.function.call_args_list}
        return script, limits

    def test_narrow_region_only_on_requested_member(self):
        for profile in ("lightning-bolt", "lightning-qwen4"):
            _, broad = self.load(profile)
            self.assertEqual({v["region"] for v in broad.values()}, {"us"})
            script, narrow = self.load(profile, BENCH_A10_REGION="us-west")
            self.assertEqual(narrow["A10"]["region"], "us-west")
            self.assertEqual(narrow["T4"]["region"], "us")
            self.assertTrue(all(v["max_containers"] == 1 and v["retries"] == 0 for v in narrow.values()))
            self.assertEqual((narrow["A10"]["timeout"], narrow["T4"]["timeout"]), (1920, 3390))
            self.assertEqual(narrow["T4"]["memory"][1], 24576 if profile == "lightning-qwen4" else 12288)
            self.assertEqual(script["capacity_limits"]("bolt74_iq3", True), (1920, 3390))
        with self.assertRaises(ValueError):
            self.load("text", BENCH_A10_REGION="us-west")
        with self.assertRaises(ValueError):
            self.load("lightning-bolt", BENCH_A10_REGION="other")

    def test_reimport_without_operator_environment_keeps_the_capacity_limit(self):
        script, _ = self.load("text")
        self.assertEqual(script["capacity_limits"]("qwen4", True), (1920, 3390))
        self.assertEqual(script["capacity_limits"]("bolt74_iq3", False), (1920, 2340))
        self.assertEqual(script["capacity_limits"]("granite", False), (660, 840))

    def test_preempted_roles_fail_before_downloading_or_consuming_chat_messages(self):
        script, _ = self.load("lightning-bolt-study")
        queue = Mock()
        queue.get.return_value = None
        with patch.dict(script["coordinator"].__globals__, prepare=Mock()) as namespace, patch("builtins.print"):
            result = script["coordinator"](False, False, True, True, "bolt74_iq3", queue, compare=True)
            self.assertFalse(result["verified"])
            self.assertEqual(result["detail"], "host allocation already consumed")
            queue.get.assert_called_once_with(block=False, partition="start")
            queue.put.assert_any_call(True, partition="closed")
            queue.reset_mock()
            self.assertFalse(script["guest"](queue, 2))
            queue.get.assert_called_once_with(block=False, partition="start-2")
            namespace["prepare"].assert_not_called()

    def test_four_large_deployments_have_a_distinct_bounded_profile(self):
        script, limits = self.load("lightning-bolt-study", BENCH_A10_REGION="us-west")
        self.assertEqual((limits["T4"]["timeout"], limits["A10"]["timeout"]), (3540, 2520))
        self.assertEqual(limits["A10"]["region"], "us-west")
        self.assertTrue(all(v["max_containers"] == 1 and v["retries"] == 0 for v in limits.values()))
        options = {"lightning": True, "case": "bolt74_iq3", "series": True, "prefetch": True, "compare": True}
        with patch.dict(os.environ, {"BENCH_BIN": "bin", "BENCH_WAN": "libs"}, clear=True), \
                patch.object(lightning, "run_once", return_value={"verified": True}) as start, \
                patch.object(sys, "path", sys.path.copy()), patch("builtins.print"):
            for changes in ({"compare": False}, {"wan": True}, {"series": False}, {"prefetch": False},
                            {"case": "qwen4", "vision": True}, {"pair": True}):
                with self.subTest(changes), self.assertRaises(ValueError):
                    script["main"](**{**options, **changes})
            start.assert_not_called()
            script["main"](**options)
            self.assertEqual(start.call_count, 1)
            self.assertEqual(start.call_args.kwargs, {"compare": True, "wan": False, "wan_prefetch": False})

    def test_bolt_cache_profile_cannot_accidentally_start_other_workloads(self):
        script, limits = self.load("lightning-bolt-cache", BENCH_A10_REGION="us-west")
        self.assertEqual((limits["T4"]["timeout"], limits["A10"]["timeout"]), (1800, 900))
        self.assertEqual(script["capacity_limits"]("bolt74_iq3", True, wan_prefetch=True), (900, 1800))
        self.assertTrue(all(v["max_containers"] == 1 and v["retries"] == 0 for v in limits.values()))
        options = {"lightning": True, "case": "bolt74_iq3", "series": True, "prefetch": True,
                   "wan": True, "wan_prefetch": True}
        with patch.dict(os.environ, {"BENCH_BIN": "bin", "BENCH_WAN": "libs"}, clear=True), \
                patch("friends_lightning.run_once", return_value={"verified": True}) as start, \
                patch.object(sys, "path", sys.path.copy()), patch("builtins.print"):
            for changes in ({"compare": True}, {"wan": False}, {"wan_prefetch": False}, {"prefetch": False},
                            {"case": "qwen4", "vision": True}, {"series": False}, {"lightning": False}):
                with self.subTest(changes), self.assertRaises(ValueError):
                    script["main"](**{**options, **changes})
            self.assertRaises(ValueError, self.load("lightning-bolt")[0]["main"], **options)
            start.assert_not_called()
            script["main"](**options)
            self.assertEqual(start.call_count, 1)
            self.assertEqual(start.call_args.kwargs, {"compare": False, "wan": True, "wan_prefetch": True})

    def test_bolt_cache_reserves_time_for_chat_and_clean_shutdown_on_both_gpus(self):
        script, _ = self.load("lightning-bolt-cache")
        remaining = script["capacity_window"]
        # The A10 starts only after the independent member joins.
        self.assertEqual(remaining("bolt74_iq3", True, 701, 0, wan_prefetch=True), 740)
        self.assertEqual(remaining("bolt74_iq3", True, 1460, 45, wan_prefetch=True), 130)
        self.assertEqual(remaining("bolt74_iq3", True, 1590, 0, wan_prefetch=True), 0)
        self.assertEqual(remaining("bolt74_iq3", True, 1200, 740, wan_prefetch=True), 0)
        self.assertEqual(remaining("bolt74_iq3", True, 701, 0), 1760)
        self.assertEqual(remaining("granite", False, 100, 0), 535)
        with self.assertRaises(ValueError):
            remaining("bolt74_iq3", False, 0, 0, wan_prefetch=True)

    def test_lost_member_is_distinct_from_an_engine_failure(self):
        stages = [{"key": i, "layers": [i, i + 1], "memory_needed": 2, "memory_free": 5} for i in range(3)]
        plan = {"fits": True, "concurrency": 3, "layers": 3, "vision": False, "stages": stages, "pool_version": 9}
        node = SimpleNamespace(capacity=None, gpu=False, port=1, token="", status=Mock())
        for count, error in ((2, "participant disconnected"), (3, "model load failed")):
            node.status.return_value = {"machines": [{}] * count, "deployments": [{"status": "failed"}]}
            with self.subTest(count), patch.object(friends.w, "control", return_value=plan), \
                    self.assertRaisesRegex(RuntimeError, error):
                friends.Node.load(node, Path("absent.gguf"), 10)

    def test_reject_mismatched_paid_job_flags_before_requesting_a_worker(self):
        script, _ = self.load("lightning-qwen4")
        with patch.dict(os.environ, {}, clear=True), patch.object(lightning, "run_once") as start:
            options = {"lightning": True, "case": "qwen4", "vision": True, "series": True, "prefetch": True}
            for changes in ({"wan": True}, {"compare": True}, {"vision": False}, {"case": "bolt74_iq3"},
                            {"prefetch": False}, {"series": False}, {"pair": True}, {"lightning": False}):
                with self.subTest(changes), self.assertRaises(ValueError):
                    script["main"](**{**options, **changes})
            start.assert_not_called()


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
            lightning.trial(api, mailbox, Path(), space, jobs, "gcp", "bolt74_iq3", wan=True)
        api.spawn.assert_called_once_with(False, False, True, True, "bolt74_iq3", mailbox,
                                          compare=False, wan=True, wan_prefetch=False)
        args = jobs.run.call_args.kwargs
        self.assertIn("timeout -k 5s 1920s", args["command"])
        self.assertEqual((args["num_machines"], args["max_run_attempts"]), (1, 1))
        self.assertEqual(json.loads(args["secrets"]["TENDRIL_ROUND"])["case"], "bolt74_iq3")
        job.stop.assert_not_called()
        self.assertRaises(RuntimeError, lightning.trial, api, mailbox, Path(), space, jobs, "gcp", "unknown")
        self.assertRaises(RuntimeError, lightning.trial, api, mailbox, Path(), space, jobs, "gcp", wan=True)

    @patch("friends_lightning.package", return_value="a" * 64)
    @patch("friends_lightning.read_reply")
    @patch("builtins.print")
    def test_smaller_weight_cache_requires_a_matching_host_and_early_download(self, _, read, package):
        api, mailbox, space, jobs = Mock(), Mock(), Mock(), Mock()
        mailbox.get.return_value = {"relay": "https://example.invalid", "auth": "x", "invite": "y"}
        job = jobs.run.return_value
        job.state, job.started_at = "completed", None
        args = (api, mailbox, Path(), space, jobs, "gcp")
        for case, flags in [("bolt74_iq3", {}), ("qwen4", {"wan": True}), ("", {})]:
            with self.assertRaises(RuntimeError):
                lightning.trial(*args, case, wan_prefetch=True, **flags)
        package.assert_not_called()
        lightning.trial(*args, "bolt74_iq3", wan=True, wan_prefetch=True)
        api.spawn.assert_called_once_with(False, False, True, True, "bolt74_iq3", mailbox,
                                          compare=False, wan=True, wan_prefetch=True)
        opts = jobs.run.call_args.kwargs
        self.assertEqual(json.loads(opts["secrets"]["TENDRIL_ROUND"]),
                         {**mailbox.get.return_value, "case": "bolt74_iq3", "wan_prefetch": True})
        read.assert_called_once_with(job, "gcp", mailbox, capacity=True, compare=False, vision=False)

    @patch("friends_guest.subprocess.run")
    def test_early_cache_policy_matches_the_final_join(self, command):
        node = SimpleNamespace(binary=Path("/bin/tendril"), index=1, env={}, identity={})
        stats = {"tensor_bytes": 12652068864, "fetched_bytes": 12652068864, "reused_bytes": 0}
        command.return_value.stdout = json.dumps(stats)
        with patch("builtins.print"):
            source = guest.prepare_member(node, "bolt74_iq3", wan_prefetch=True)
        self.assertEqual(command.call_args.args[0],
                         [node.binary, "prefetch", source, "--layers", "0-40",
                          "--max-cache", "14221MiB", "--json", "--wan"])
        command.return_value.stdout = json.dumps(dict(stats, tensor_bytes=12398837760, fetched_bytes=12398837760))
        with self.assertRaisesRegex(RuntimeError, "pre-join WAN"):
            guest.prepare_member(node, "bolt74_iq3", wan_prefetch=True)

    @patch("friends_guest.subprocess.run")
    def test_prepare_only_the_planned_blocks_before_join(self, command):
        node = SimpleNamespace(binary=Path("/bin/tendril"), index=1, env={}, identity={})
        stats = {"tensor_bytes": 98765, "fetched_bytes": 98765, "reused_bytes": 0}
        command.return_value.stdout = json.dumps(stats)
        for key, interval, budget in [("qwen4", "0-15", "10GiB"), ("bolt74_iq3", "0-40", "14221MiB")]:
            with self.subTest(key), patch("builtins.print"):
                source = guest.prepare_member(node, key)
                self.assertEqual(command.call_args.args[0],
                                 [node.binary, "prefetch", source, "--layers", interval,
                                  "--max-cache", budget, "--json"])
                self.assertIn(friends.w.MANIFEST["models"][key]["revision"], source)
                self.assertEqual(node.identity["prepared"]["tensor_bytes"], 98765)
        for key, value in [("tensor_bytes", 0), ("fetched_bytes", 1234), ("reused_bytes", 1)]:
            command.return_value.stdout = json.dumps({**stats, key: value})
            with self.assertRaisesRegex(RuntimeError, "empty cache"):
                guest.prepare_member(node, "bolt74_iq3")

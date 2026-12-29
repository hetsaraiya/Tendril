"""Offline harness checks. No provider accounts, network or GPU required."""
import base64
import contextlib
import copy
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from unittest import mock

import analyze
import bundle
import plan_sweep
import rpc_latency
import worker


def unpng(url):
    data = base64.b64decode(url.split(",", 1)[1], validate=True)
    assert data.startswith(b"\x89PNG")
    name = data.index(b"IDAT")
    n = struct.unpack_from(">I", data, name-4)[0]
    pixels = zlib.decompress(data[name+4:name+4+n])
    assert len(pixels) == 336 * (1 + 3*336)

    def get(x, y):
        offset = (336*3+1)*y + 1 + x*3
        return tuple(pixels[offset:offset+3])
    return get


class Fixtures(unittest.TestCase):
    def test_relay_counts_direction_changes_not_reads(self):
        trace = "to 3 5 0.01\nto 9 7 0.02\nfrom 4 8 0.03\nto 2 6 0.04\nfrom 5 9 0.05\n"
        self.assertEqual(rpc_latency.summarize_trace(trace, 0.032),
                         {"sent": 14, "received": 9, "delay_us": 7, "phases": 2, "post_phases": 1})
        with self.assertRaisesRegex(ValueError, "bidirectional"):
            rpc_latency.summarize_trace("to 1 0 1.00\n", 1)

    def test_rpc_images_need_streamed_answers_and_usage(self):
        questions = rpc_latency.image_tasks()
        self.assertEqual(len(questions), 6)
        self.assertEqual([x[1] for x in questions], ["2", "4", "1", "3", "red", "yellow"])
        reply = (b'data: {"choices":[{"delta":{"content":"2"},"finish_reason":"stop"}]}\n'
                 b'data: {"choices":[],"usage":{"prompt_tokens":205,"completion_tokens":2}}\n'
                 b'data: [DONE]\n')
        with mock.patch.object(worker, "post", return_value=io.BytesIO(reply)) as request:
            sample = rpc_latency.image_request(1, questions[0])
            self.assertTrue(sample["correct"])
            self.assertEqual(sample["prefill_n"], 205)
            self.assertEqual(sample["digest"], hashlib.sha256(b"2").hexdigest())
            self.assertFalse(request.call_args.args[2]["cache_prompt"])
        with (mock.patch.object(worker, "post", return_value=io.BytesIO(reply.splitlines()[0])),
              self.assertRaisesRegex(ValueError, "token counts")):
            rpc_latency.image_request(1, questions[0])

    def test_single_card_boundary_control_checks_offloaded_positions(self):
        rows = []
        gpu = {"name": "Tesla T4", "total": 15360, "used": 0}

        @contextlib.contextmanager
        def fake_engine(command, health, log):
            layers = command[command.index("-ngl")+1]
            self.assertIn("127.0.0.1", health)
            self.assertNotIn("--rpc", command)
            log.write_text(f"offloaded {layers}/25 layers\nCUDA0 model buffer size = 512.00 MiB\n")
            gpu["used"] = 800
            yield
            gpu["used"] = 0

        def capture(kind, **data):
            rows.append(copy.deepcopy({"kind": kind, **data}))

        sample = {"tokens": 12, "digest": "c"*64, "prefill_n": 15, "ttft_ms": 30, "elapsed_ms": 70}
        with (mock.patch.object(worker, "install_engine", return_value=("server", 1)),
              mock.patch.object(worker, "gpus", return_value=[gpu]),
              mock.patch.object(worker, "weights", return_value=("liquid", None)),
              mock.patch.object(worker, "launched", side_effect=fake_engine),
              mock.patch.object(worker, "complete", return_value=sample),
              mock.patch.object(worker, "answer", return_value=(True, "a"*64, "stop", True)),
              mock.patch.object(worker, "emit", side_effect=capture)):
            self.assertEqual(worker.run({"local_splits": True}), 0)
        reports = rpc_latency.local_control(rows)
        self.assertEqual([r["first"] for r in reports], [0, 20])
        self.assertEqual(reports[0]["identical_19_20"], 6)
        with self.assertRaises(ValueError):
            rpc_latency.local_control(rows[:-1])
        rows[2]["offload"] = "25/25"
        with self.assertRaisesRegex(ValueError, "offload"):
            rpc_latency.local_control(rows)

    def test_cpu_latency_rejects_unmatched_samples_or_deployments(self):
        rows = []
        for cut, trials in rpc_latency.schedule([19, 20]):
            samples = [{"index": i, "rtt_ms": ms, "delay_us": ms * 500 + 1,
                        "tokens": rpc_latency.TOKENS, "prefill_n": 10 + i, "digest": str(i)*64,
                        "ttft_ms": 20, "elapsed_ms": 100 if cut == 19 else 60, "sent": 4,
                        "received": 5, "phases": 2, "post_phases": 1} for i, ms in trials]
            rows.append({"cut": cut, "binary": "a"*64, "archive": rpc_latency.ARCHIVE["sha256"],
                         "model": rpc_latency.MODEL["sha256"], "context": rpc_latency.CONTEXT,
                         "offload": f"{25-cut}/25", "remote_mib": 512, "samples": samples,
                         "quality": [[True, "b"*64, "stop", True] for _ in worker.QA]})
        self.assertEqual([r["cut"] for r in rows], [19, 20, 20, 19])
        self.assertEqual([r["samples"][0]["rtt_ms"] for r in rows], [0, 10, 0, 10])
        reports = rpc_latency.compare(rows)
        self.assertEqual(len(reports), 4)
        for report in reports:
            self.assertTrue(report["quality_matched"])
            self.assertEqual(report["identical"], 6)
            self.assertEqual(report["reduction_pct"], 40)
        paired = [
            {**r, "cut": 19, "offload": "6/25", "peer": rpc_latency.PEER_HASH,
             "variant": "stock" if r["cut"] == 19 else "batched",
             "plugin": ("d" if r["cut"] == 19 else "e")*64}
            for r in rows
        ]
        self.assertEqual([r["first"] for r in rpc_latency.compare(paired)],
                         ["stock", "batched", "stock", "batched"])
        for key, value in (("plugin", "e"*64), ("peer", "c"*64), ("cut", 17), ("remote_mib", 3)):
            with self.assertRaises(ValueError):
                rpc_latency.compare([*paired[:3], {**paired[3], key: value}])
        with self.assertRaises(ValueError):
            rpc_latency.compare(rows[:3])
        for key, value in (("rtt_ms", 0), ("delay_us", 0), ("prefill_n", 1), ("elapsed_ms", float("inf"))):
            bad = copy.deepcopy(rows)
            bad[1]["samples"][0][key] = value
            with self.assertRaises(ValueError):
                rpc_latency.compare(bad)
        with self.assertRaises(ValueError):
            rpc_latency.compare([*rows[:3], {**rows[3], "offload": "5/25"}])
        rows[0]["quality"][1][0] = False
        rows[0]["samples"][0]["digest"] = "c"*64
        changed = rpc_latency.compare(rows)[0]
        self.assertFalse(changed["quality_matched"])
        self.assertEqual(changed["identical"], 5)

    def test_plan_inventory_maps_budgets_back_to_device_order(self):
        case = {"gpu": ["Tesla T4"]*2, "total_mib": [15360]*2,
                "stages": [{"machine": "head / CUDA1", "memory_free": 14221 << 20},
                           {"machine": "head / CUDA0", "memory_free": 14220 << 20}]}
        listing = plan_sweep.inventory(case).splitlines()
        self.assertIn("CUDA0: Tesla T4 (15360 MiB, 14820 MiB free)", listing[1])
        self.assertIn("CUDA1: Tesla T4 (15360 MiB, 14821 MiB free)", listing[2])
        case["stages"][0]["memory_free"] = 15500 << 20
        with self.assertRaisesRegex(ValueError, "budget"):
            plan_sweep.inventory(case)

    def test_plan_fixture_only_serves_bounded_prefixes_of_pinned_weights(self):
        spec = {"repo": "a/b", "revision": "sha",
                "files": {"one.gguf": {"bytes": 1024}, "mmproj-x.gguf": {"bytes": 256}}}
        mock_source = io.BytesIO(b"GGUF")
        mock_source.status = 206
        mock_source.headers = {"Content-Range": "bytes 0-3/1024"}
        with (plan_sweep.headers(spec) as root,
              mock.patch.object(plan_sweep.urllib.request, "urlopen", return_value=mock_source) as download):
            base = root + "/a/b/resolve/sha/"
            for _ in range(2):
                req = urllib.request.Request(base + "one.gguf", headers={"Range": "bytes=0-3"})
                with worker.OPENER.open(req, timeout=5) as response:
                    self.assertEqual(response.read(), b"GGUF")
            for name in ("unknown.gguf", "mmproj-x.gguf", "one.gguf"):
                with self.assertRaises(urllib.error.HTTPError) as exc:
                    worker.OPENER.open(base + name, timeout=5)
                exc.exception.close()
            download.assert_called_once()

    def test_cli_probe_compares_the_same_prompt_without_exporting_keys(self):
        for keyed in (False, True):
            turns = [{"turn": i, "routing": "keyed" if keyed else "rotating", "prompt_tokens": i * 512,
                      "cached_tokens": 511 if keyed and i == 2 else 0, "completion_tokens": 16,
                      "ttft_ms": 23, "total_ms": 35, "prompt_cache_key": "private-sentinel"}
                     for i in (1, 2)]
            report = {"rows": [{"requests": 1, "errors": 0}], "conversation": turns}
            with (mock.patch.object(worker.subprocess, "run") as run, mock.patch.object(worker, "emit") as emit):
                run.return_value.stdout = json.dumps(report)
                worker.cli_turns(Path("executable"), 8080, keyed)
                cmd = run.call_args.args[0]
                self.assertEqual("--rotate-replicas" in cmd, not keyed)
                self.assertEqual(cmd[cmd.index("--prompt-tokens")+1], "1024")
                self.assertEqual(emit.call_count, 2)
                self.assertNotIn("private-sentinel", str(emit.call_args_list))
                report["rows"][0]["errors"] = 1
                run.return_value.stdout = json.dumps(report)
                with self.assertRaisesRegex(RuntimeError, "throughput control"):
                    worker.cli_turns(Path("executable"), 8080, keyed)

    def test_long_prompts_use_four_distinct_tables_and_retrieval_depths(self):
        inputs = set()
        for index, row in enumerate((17, 407, 799, 1155)):
            prompt, answer = worker.inventory_question(index)
            heading, *entries, question = prompt.splitlines()
            self.assertEqual(heading, f"Inventory {index}")
            self.assertEqual(len(entries), 1200)
            key, value = entries[row].split("=")
            self.assertIn(key + "?", question)
            self.assertEqual(value, answer)
            inputs.add(tuple(entries))
        self.assertEqual(len(inputs), 4)

    def test_image_dialogues_ask_about_opposite_circles(self):
        seen = set()
        palette = {**worker.COLORS, "yellow": (255, 255, 0)}
        for index in range(6):
            (question, first), (followup, last) = worker.image_dialogue(index)
            image = question[0]["image_url"]["url"]
            seen.add(image)
            pixel = unpng(image)
            x, y = 84 + 168 * (index % 2), 84 + 168 * ((index // 2) % 2)
            self.assertEqual(pixel(x, y), palette[first])
            self.assertEqual(pixel(336-x, 336-y), palette[last])
            self.assertEqual(pixel(2, 2), (255, 255, 255))
            self.assertNotEqual(question[1]["text"], followup)
        self.assertEqual(len(seen), 6)

    def test_all_images_have_the_expected_answers(self):
        for rgb in worker.COLORS.values():
            for other in worker.COLORS.values():
                pixel = unpng(worker.color_image(rgb, other))
                self.assertEqual(pixel(1, 120), rgb)
                self.assertEqual(pixel(330, 125), other)
        items = list(worker.task_set(True))
        self.assertEqual(len(items), 36)
        for prompt, expected in items[24:]:
            pixel = unpng(prompt[0]["image_url"]["url"])
            count = sum(pixel(x, y) == (18, 18, 18) for x in (85, 254) for y in (85, 254))
            self.assertEqual(expected, str(count))

    def test_expected_answers(self):
        tasks = list(worker.task_set(False))
        self.assertEqual(len(tasks), 24)
        for i in range(6):
            n, m = 13 + 3*i, 4 + i
            scores = [str(n-m+3), str(sum([m, n, 6, 10][1::2])),
                      ["r21", "k52", "q42", "r24", "k49", "q45"][i],
                      str(sorted([m, n, n-m, 50, m-1])[2])]
            self.assertEqual([q[1] for q in tasks[4*i:4*i+4]], scores)

    def test_single_request_holdout(self):
        tasks = list(worker.holdout_tasks(True))
        self.assertEqual(len(tasks), 40)
        self.assertEqual(len({str(item[0]) for _, item in tasks}), 40)
        self.assertEqual(list(worker.holdout_tasks(False)), tasks[:32])
        for i in range(8):
            math, code, copy_task, lookup = [item for _, item in tasks[4*i:4*i+4]]
            self.assertEqual(int(math[1]), (9+i)*(6+i % 3)-13-2*i)
            self.assertEqual(int(code[1]), sum(x for x in [11+i, 3+i, 17-i, 5, 16, 2*i] if x % 2 == 0))
            self.assertEqual(copy_task[0].splitlines()[-1], copy_task[1])
            table = dict(line.split("=") for line in lookup[0].splitlines()[:-1])
            self.assertEqual(table[lookup[0].splitlines()[-1].split("?")[0][-6:]], lookup[1])
            prompt, expected = tasks[32+i][1]
            pixels = unpng(prompt[0]["image_url"]["url"])
            x = 252 if "right" in prompt[1]["text"] else 84
            y = 252 if "bottom" in prompt[1]["text"] else 84
            self.assertEqual(pixels(x, y), {**worker.COLORS, "yellow": (255, 255, 0)}[expected])

    def test_bundle_without_imports_or_login(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), mock.patch.object(sys, "argv", []):
            body = bundle.bundle(["--models", "qwen4"], save_output=True)
            ns = {"__name__": "offline_worker"}
            exec(compile(body, "worker.py", "exec"), ns)  # noqa: S102
            self.assertEqual(ns["MANIFEST"], worker.MANIFEST)
            self.assertEqual(sys.argv, ["worker.py", "--models", "qwen4"])
            with contextlib.redirect_stdout(io.StringIO()):
                ns["emit"]("test", value=4)
            self.assertEqual(json.loads(Path("results.jsonl").read_text()), {"kind": "test", "value": 4})

    def test_corrupt_download_is_never_used(self):
        info = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"example.gguf"
            dst.write_bytes(b"bad")
            with (
                mock.patch.object(worker, "ranged_download", side_effect=AssertionError),
                mock.patch.object(worker.urllib.request, "urlopen", side_effect=OSError),
                mock.patch.object(worker.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "failed to verify"),
            ):
                worker.fetch(Path(tmp), "https://example.com/example", dst.name, info)
            dst.write_bytes(b"abc")
            self.assertEqual(worker.fetch(Path(tmp), "unused", dst.name, info), dst)


class RecordedPlans(unittest.TestCase):
    def test_recorded_split_controls_and_client_only_change(self):
        folder = Path(__file__).with_name("results")

        def rows(name):
            return list(map(json.loads, (folder / name).read_text().splitlines()))

        local = rpc_latency.local_control(rows("single-t4.jsonl"))
        self.assertEqual([r["identical_19_20"] for r in local], [5, 5])
        shifts = rows("cpu-rpc.jsonl")
        for result in rpc_latency.compare(shifts):
            self.assertEqual(result["identical"], 5)
            self.assertFalse(result["quality_matched"])

        # Compare the stock module built from source to the official binary
        # at the same split before crediting any change to the patch.
        modules = rows("cpu-rpc-batched.jsonl")
        reference = shifts[0]
        self.assertEqual(reference["cut"], 19)
        expected = {s["index"]: s["digest"] for s in reference["samples"]}
        for row in modules:
            for key in ("archive", "binary", "model", "cut", "offload", "remote_mib", "quality"):
                self.assertEqual(row[key], reference[key])
            for s in row["samples"]:
                self.assertEqual(s["digest"], expected[s["index"]])
        reports = rpc_latency.compare(modules)
        self.assertTrue(all(r["identical"] == 6 and r["quality_matched"] for r in reports))
        self.assertTrue(all(r["worst_pct"] >= 15 for r in reports if r["rtt_ms"] == 10))
        self.assertTrue(any(r["worst_pct"] < 15 for r in reports if r["rtt_ms"] == 0))

    def test_recorded_rpc_images_match_answers_and_preserve_order(self):
        path = Path(__file__).with_name("results") / "cpu-rpc-vision.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        reports = rpc_latency.compare(rows)
        expected = ["2", "4", "1", "3", "Red", "Yellow"]
        for row in rows:
            for sample in row["samples"]:
                answer = expected[sample["index"]]
                self.assertEqual(sample["digest"], hashlib.sha256(answer.encode()).hexdigest())
                self.assertEqual(sample["finish"], "stop")
                self.assertTrue(sample["correct"])
        for result in reports:
            self.assertEqual(result["images_correct"], [6, 6])
            self.assertTrue(result["quality_matched"])
            self.assertEqual(result["identical"], 6)
            self.assertEqual(result["worst_pct"] >= 15, result["rtt_ms"] == 10)

    def test_replay_matches_measured_layers_and_long_context_answers(self):
        folder = Path(__file__).with_name("results")
        plans = {p["run"]: p for p in map(json.loads, (folder / "context-plans.jsonl").read_text().splitlines())}
        runs = {c["run"]: c for c in map(json.loads, (folder / "2026-12-28.jsonl").read_text().splitlines())
                if c["provider"] == "modal" and c["variant"] == "placed"}
        self.assertEqual(set(plans), set(plan_sweep.RUNS))
        for run, plan in plans.items():
            case = runs[run]
            self.assertTrue(plan["planning_only"])
            self.assertEqual((plan["model"], plan["revision"]), (case["model"], case["revision"]))
            cells = {(r["context"], r["slots"]): r for r in plan["rows"]}
            self.assertEqual(len(cells), len(plan["rows"]))
            self.assertEqual(set(cells), {(2048 << n, slots) for n in range(6) for slots in (1, 4)})
            self.assertEqual(cells[case["context"], case["slots"]]["stages"], case["stages"])

        long = runs["m54"]
        analyze.validate(long)
        self.assertEqual(long["binary"], plans["m4"]["binary"])
        replay, = (r for r in plans["m4"]["rows"] if r["context"] == long["context"] and r["slots"] == long["slots"])
        self.assertTrue(replay["fits"])
        self.assertEqual(replay["stages"], long["stages"])
        # Regenerate both sides of each exact lookup independently of the logged score.
        for row in long["long_context"]["requests"]:
            prompt, expected = worker.inventory_question(row["index"])
            self.assertEqual(row["input_sha256"], hashlib.sha256(prompt.encode()).hexdigest())
            self.assertEqual(row["digest"], hashlib.sha256(expected.encode()).hexdigest())


class Analysis(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.file = Path(self.dir.name) / "test.jsonl"
        self.rows = [
            {"kind": "start", "tag": worker.MANIFEST["llama"]["tag"],
             "gpu": [{"name": "fixture", "total": 2000, "driver": "test"}],
             "config": {"samples": 6, "tokens": 64, "widths": [1], "models": ["liquid"], "variants": ["base"]},
             **worker.provenance(["liquid"])},
            {"kind": "launch", "model": "liquid", "variant": "base", "slots": 1, "binary": "a"*64},
            {"kind": "allocation", "usage": [{"used": 987}], "layers": ["offloaded 3/3 layers to GPU"]},
            {"kind": "quality", "scores": [True]*6},
            *[{"kind": "sample", "tps": 100.0, "trial": i, "width": 1,
               "outputs": [{"tokens": 64, "digest": "b"*64, "ttft_ms": 15.0, "elapsed_ms": 640.0}]}
              for i in range(6)],
            {"kind": "served", "requests": 13},
            {"kind": "end", "failures": 0},
        ]

    def convert(self):
        self.file.write_text("".join(json.dumps(r)+"\n" for r in self.rows))
        return analyze.convert("local/offline", self.file)[0]

    def test_long_context_replay_requires_full_prompts_and_bounded_memory(self):
        def reply(port, path, data, timeout):
            self.assertFalse(data["cache_prompt"])
            prompt = data["messages"][0]["content"]
            index = int(prompt.splitlines()[0].split()[1])
            return io.BytesIO(json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": worker.inventory_question(index)[1]}}],
                "timings": {"prompt_n": 13421, "cache_n": 0, "predicted_n": 5},
                "usage": {"prompt_tokens": 13421},
            }).encode())

        with (mock.patch.object(worker, "post", side_effect=reply),
              mock.patch.object(worker, "gpus", return_value=[{"used": 1536}]),
              mock.patch.object(worker, "emit") as record):
            worker.long_context(8080)
        batch = record.call_args.kwargs
        self.assertTrue(all(r["correct"] for r in batch["requests"]))
        self.rows[0].update(worker.provenance(["qwen4"], context=16384))
        self.rows[0]["config"].update(models=["qwen4"], variants=["placed"], vision=["qwen4"], widths=[1, 4],
                                      long_context=True)
        self.rows[1].update(model="qwen4", variant="placed", slots=4)
        samples = [dict(x, width=4, outputs=x["outputs"]*4) for x in self.rows if x["kind"] == "sample"]
        self.rows[-2:-2] = samples + [{"kind": "image", "correct": True, "elapsed_ms": 60}]*3
        self.rows[-2]["requests"] = 64
        with self.assertRaisesRegex(ValueError, "incomplete long-context"):
            self.convert()
        batch["requests"][0]["private"] = "private-sentinel"
        self.rows.insert(-2, dict(kind="long_context", **batch))
        case = self.convert()
        self.assertNotIn("private-sentinel", json.dumps(case))
        case["long_context"]["requests"][0]["processed"] = 2048
        with self.assertRaisesRegex(ValueError, "invalid long-context usage"):
            analyze.validate(case)
        batch["peak_used_mib"] = [3000]
        self.rows[-3]["peak_used_mib"] = batch["peak_used_mib"]
        with self.assertRaisesRegex(ValueError, "invalid long-context memory"):
            self.convert()

    def test_offline_replay_rechecks_the_whole_job_manifest(self):
        case = self.convert()
        with contextlib.redirect_stdout(io.StringIO()):
            analyze.summarize([case])
        with (
            mock.patch.dict(analyze.MANIFEST["llama"]["files"], {"other": {}}),
            self.assertRaisesRegex(ValueError, "manifest mismatch"),
        ):
            analyze.summarize([case])
        case.update(worker.provenance(["liquid", "granite"]))
        with self.assertRaisesRegex(ValueError, "incomplete model set"):
            analyze.summarize([case])

    def test_strict_gate(self):
        a = self.convert()
        b = copy.deepcopy(a)
        b.update(variant="placed", binary="d"*64)
        for row in b["trials"]:
            row["tps"] = 120
        self.assertTrue(analyze.compare(a, b, 1)["gate"])
        b["trials"][0]["text_sha256"] = ["f"*64]
        self.assertFalse(analyze.compare(a, b, 1)["gate"])
        b["trials"][0]["text_sha256"] = ["b"*64]
        b["trials"][0]["tps"] = 114
        self.assertFalse(analyze.compare(a, b, 1)["gate"])
        b["binary"] = a["binary"]
        with self.assertRaisesRegex(ValueError, "same binary"):
            analyze.compare(a, b, 1)
        b["variant"] = "replay"
        self.assertEqual(analyze.compare(a, b, 1)["equal"], 6)

    def test_logs_reject_partial_or_mismatched_runs(self):
        for index, change, message in [
            (0, {"manifest_sha256": "0"*64}, "manifest has changed"),
            (1, {"slots": 2}, "concurrency"),
            (2, {"layers": ["offloaded 2/3 layers to GPU"]}, "partial offload"),
            (4, {"trial": 1}, "duplicate"),
            (4, {"tps": 0}, "throughput"),
            (-2, {"requests": 4}, "API workload"),
        ]:
            with self.subTest(message):
                original = self.rows[index]
                self.rows[index] = {**original, **change}
                with self.assertRaisesRegex(ValueError, message):
                    self.convert()
                self.rows[index] = original
        self.rows.pop(4)
        with self.assertRaisesRegex(ValueError, "missing trials"):
            self.convert()

    def test_missing_task_wave_rejected(self):
        case = self.convert()
        case["scored"] = True
        with self.assertRaisesRegex(ValueError, "missing answer batches"):
            analyze.validate(case)

    def test_expected_failover_must_complete(self):
        self.rows[0]["config"].update(check_failover=True, variants=["pooled"])
        self.rows[1]["variant"] = "pooled"
        with self.assertRaisesRegex(ValueError, "incomplete recovery"):
            self.convert()
        self.rows.insert(-2, {"kind": "failover", "survivors": 1, "completions": 3, "tokens": 47})
        with self.assertRaisesRegex(ValueError, "incomplete recovery"):
            self.convert()
        self.rows[-3]["tokens"] = 48
        self.assertTrue(self.convert()["check_failover"])

    def test_remote_and_local_allocations_require_both_gpus(self):
        case = self.convert()
        case["variant"] = "distributed"
        self.assertFalse(analyze.verified_offload(case))
        case["peer"] = {"distinct": True, "peak_mib": 1024, "offload": ["3/3"]}
        self.assertFalse(analyze.verified_offload(case))
        case["peer"]["offload"].append("3/3")
        self.assertTrue(analyze.verified_offload(case))
        case["variant"] = "sharded"
        self.assertFalse(analyze.verified_offload(case))
        case["remote_buffer"] = True
        self.assertTrue(analyze.verified_offload(case))
        case["variant"] = "tensor"
        with self.assertRaisesRegex(ValueError, "two active GPUs"):
            analyze.validate(case)
        case["variant"] = "replicas"
        with self.assertRaisesRegex(ValueError, "missing allocation"):
            analyze.validate(case)

    def test_matching_wrong_image_answers_do_not_pass(self):
        case = self.convert()
        case.update(vision=True, images=[True]*3, image_ms=[100, 100, 100])
        analyze.validate(case)
        case["images"][1] = "False"
        with self.assertRaisesRegex(ValueError, "image probes"):
            analyze.validate(case)
        case["images"][1] = True
        case["chat_ms"] = [10, 12]
        with self.assertRaisesRegex(ValueError, "chat_ms"):
            analyze.validate(case)
        case.update(holdout=[{"group": "quadrant", "correct": False}],
                    waves=[{"group": "count", "scores": [True, True, True, False]}])
        self.assertFalse(analyze.image_checks(case, 1))
        self.assertFalse(analyze.image_checks(case, 4))
        case["holdout"][0]["correct"] = True
        self.assertTrue(analyze.image_checks(case, 1))

    def test_private_launch_fields_are_not_exported(self):
        self.rows[0]["config"]["private_directory"] = "private-sentinel"
        self.rows[1]["commands"] = ["private-sentinel"]
        self.rows.insert(2, {"kind": "plan", "fits": True, "commands": ["private-sentinel"],
                             "stages": [{"machine": "head", "layers": [0, 2], "key": "private-sentinel"}]})
        self.assertNotIn("private-sentinel", json.dumps(self.convert()))

    def test_wave_and_long_answers(self):
        case = self.convert()
        case.update(scored=True, answer_audit=True)
        case["waves"] = [{"group": "text", "wave": i, "scores": [True, False, True, True],
                          "digests": ["a"*64]*4, "ms": 500, "nonempty": 4, "finish": ["stop"]*4}
                         for i in range(6)]
        case["long_answers"] = copy.deepcopy(case["waves"])
        analyze.validate(case)
        self.assertEqual(analyze.task_scores(case, "text"),
                         {"correct": 18, "total": 24, "correct_per_s": 6.0})
        missing = copy.deepcopy(case)
        missing["answer_audit"] = False
        with self.assertRaisesRegex(ValueError, "different answer limits"):
            analyze.compare(case, missing, 1)
        case["long_answers"][1]["digests"].pop()
        with self.assertRaisesRegex(ValueError, "partial task batch"):
            analyze.validate(case)
        case["long_answers"][1]["digests"].append("a"*64)
        case["waves"][0]["nonempty"] = 1
        with self.assertRaisesRegex(ValueError, "nonempty"):
            analyze.validate(case)

    def test_draft_requires_activity_and_verified_weights(self):
        base = self.convert()
        base.update(model="qwen4", variant="placed", revision=worker.MANIFEST["models"]["qwen4"]["revision"])
        candidate = copy.deepcopy(base)
        candidate.update(variant="mtp1", draft_sha256=worker.MANIFEST["drafts"]["qwen4"]["sha256"])
        for t in candidate["trials"]:
            t.update(drafted=60, accepted=45, tps=145)
        analyze.validate(candidate)
        self.assertTrue(analyze.compare(base, candidate, 1)["gate"])
        with self.assertRaisesRegex(ValueError, "same executable"):
            analyze.compare(base, dict(candidate, binary="3"*64), 1)
        with self.assertRaisesRegex(ValueError, "target placement"):
            analyze.compare(base, dict(candidate, stages=[{"machine": "different", "layers": [0, 2]}]), 1)
        candidate["trials"][0].update(drafted=0, accepted=0)
        self.assertFalse(analyze.compare(base, candidate, 1)["gate"])
        candidate["trials"][0].update(accepted=1)
        with self.assertRaisesRegex(ValueError, "speculative token"):
            analyze.validate(candidate)
        candidate["draft_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "draft weights"):
            analyze.validate(candidate)

    def test_each_draft_requires_its_own_pinned_weights_and_limit(self):
        for variant, limit in [("dflash2", 15), ("dspark", 9)]:
            draft = worker.MANIFEST["drafts"][variant]
            self.assertEqual(worker.DRAFTS[variant], (draft, limit))
            self.assertEqual(analyze.DRAFTS[variant], (draft, limit))
            case = self.convert()
            case.update(variant=variant, draft_limit=limit, draft_sha256=draft["sha256"])
            for t in case["trials"]:
                t.update(accepted=44, drafted=124)
            analyze.validate(case)
            with self.assertRaisesRegex(ValueError, "draft setting"):
                analyze.validate(dict(case, draft_limit=limit+1))
            with self.assertRaisesRegex(ValueError, "draft weights"):
                analyze.validate(dict(case, variant="dspark" if variant == "dflash2" else "dflash2"))

    def test_empty_offload_cannot_pass_and_broken_splits_are_rejected(self):
        a = self.convert()
        b = copy.deepcopy(a)
        b.update(variant="placed", binary="d"*64)
        b["allocation"][0]["offload"] = []
        for t in b["trials"]:
            t["tps"] = 130
        self.assertFalse(analyze.compare(a, b, 1)["gate"])
        b.update(fits=True, stages=[{"layers": [0, 4]}, {"layers": [3, 8]}])
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            analyze.validate(b)
        b["variant"] = "pooled"
        with self.assertRaisesRegex(ValueError, "partial replica"):
            analyze.validate(b)

    def test_capacity_controls_and_remote_evidence(self):
        case = self.convert()
        case.update(variant="sharded", stages=[{"layers": [0, 1]}, {"layers": [1, 2]}])
        case["allocation"][0]["delta_mib"] = [800]
        controls = {"oneplan": {"fits": False}}
        result = analyze.capacity(case, controls)
        self.assertTrue(result["full_offload"])
        self.assertFalse(result["one_gpu_fits"])
        self.assertIsNone(result["two_gpus_fit"])
        self.assertIsNone(result["active_gpus"])
        case.update(peer={"distinct": True, "peak_mib": 1200}, remote_buffer=True)
        self.assertEqual(analyze.capacity(case, controls)["active_gpus"], 2)
        case.update(remote_buffer=False)
        self.assertIsNone(analyze.capacity(case, controls)["active_gpus"])

    def test_context_memory_cannot_substitute_for_a_model_buffer(self):
        self.rows[0]["config"]["variants"] = ["placed"]
        self.rows[1]["variant"] = "placed"
        self.rows[2]["delta_mib"] = [850]
        self.rows[2]["layers"].append("CUDA0 compute buffer size = 850.0 MiB")
        self.rows.insert(2, {"kind": "plan", "fits": True,
                             "stages": [{"machine": "head / CUDA0", "layers": [0, 2]}]})
        with self.assertRaisesRegex(ValueError, "missing model buffer"):
            self.convert()
        self.rows[3]["layers"].append("CUDA0 model buffer size =   713.5 MiB")
        self.assertEqual(self.convert()["allocation"][0]["model_mib"], {"CUDA0": 713.5})

    def test_holdout_must_be_complete_and_preserve_each_answer(self):
        self.rows[0]["config"]["holdout"] = True
        with self.assertRaisesRegex(ValueError, "missing holdout"):
            self.convert()
        self.rows[-2:-2] = [{"kind": "holdout", "group": group, "index": i, "correct": True,
                             "digest": "e"*64, "finish": "stop", "nonempty": True, "ms": 20}
                            for i, (group, _) in enumerate(worker.holdout_tasks(False))]
        a = self.convert()
        b = copy.deepcopy(a)
        b.update(variant="placed", binary="d"*64)
        for t in b["trials"]:
            t["tps"] = 125
        self.assertTrue(analyze.compare(a, b, 1)["gate"])
        b["holdout"][-1]["correct"] = False
        self.assertFalse(analyze.compare(a, b, 1)["gate"])

    def test_paired_order_and_independent_reference(self):
        self.rows[0]["config"].update(holdout=True, paired_holdout=True, widths=[1, 2])
        self.rows[1]["slots"] = 2
        self.rows[-2]["requests"] = 90
        for i in range(6):
            self.rows[4+i]["outputs"][0]["digest"] = str(i)*64
        self.rows[-2:-2] = [{"kind": "sample", "width": 2, "trial": i, "tps": 150,
                              "outputs": [self.rows[4+(i+j) % 6]["outputs"][0] for j in range(2)]}
                             for i in range(6)]
        events = []
        with (
            mock.patch.object(worker, "emit", side_effect=lambda k, **r: events.append({"kind": k, **r})),
            mock.patch.object(worker, "answer", side_effect=lambda _p, q, _e, _limit:
                              (True, hashlib.sha256(q[1].encode()).hexdigest(), "stop", True)),
        ):
            worker.measure_holdout([8080], False, None, paired=True)
        for event in events:
            event["ms"] = 1
        self.rows[-2:-2] = events
        a = self.convert()
        b = copy.deepcopy(a)
        self.assertEqual(analyze.isolation(a, b)["stream_matches"], 12)
        self.assertEqual(analyze.isolation(a, b)["answer_matches"], 32)
        b["paired"][0]["digests"].reverse()
        self.assertEqual(analyze.isolation(a, b)["answer_matches"], 30)
        b["paired"].pop()
        with self.assertRaisesRegex(ValueError, "missing paired"):
            analyze.validate(b)

    def test_dialogues_use_actual_history_and_compare_complete_exchange(self):
        def exercise(keyed):
            requests, turns = [], []

            def chat(port, endpoint, data):
                requests.append(copy.deepcopy(data))
                i, t = divmod(len(requests) - 1, 2)
                dialogue = list(worker.cache_dialogue(i))
                expected = dialogue[t][1]
                if t:
                    self.assertEqual(data["messages"][1]["content"], dialogue[0][1])
                self.assertEqual(data.get("prompt_cache_key"), f"inventory-{i}" if keyed else None)
                cached = 1024 if t and keyed else 0
                return io.BytesIO(json.dumps({
                    "choices": [{"message": {"content": expected}, "finish_reason": "stop"}],
                    "timings": {"cache_n": cached, "prompt_n": 1060-cached, "predicted_n": 4},
                    "usage": {"prompt_tokens": 1060},
                }).encode())

            with (
                mock.patch.object(worker, "post", side_effect=chat),
                mock.patch.object(worker, "emit", side_effect=lambda k, **r: turns.append(r)),
            ):
                worker.cache_pairs(8080, 6, keyed)
            for t in turns:
                t["ms"] = 20 if keyed and t["turn"] else 100
            case = self.convert()
            case.update(variant="affinity" if keyed else "pooled", slots=2, widths=[1, 2],
                        dialogue=turns, served=100, gpu=["T4", "T4"])
            for row in case["trials"][:]:
                second = {k: (v*2 if isinstance(v, list) else v) for k, v in row.items()}
                case["trials"].append(dict(second, width=2))
            case.update(stages=[{"layers": [0, 2]}]*2, fits=True)
            case["allocation"][0].update(offload=["3/3"]*2, used_mib=[987]*2)
            analyze.validate(case)
            return case

        a, b = exercise(False), exercise(True)
        for case, mode in [(a, "rotating"), (b, "keyed")]:
            case["cli_turns"] = [{"turn": i, "routing": mode, "prompt_tokens": i*512, "cached_tokens": 0,
                                  "completion_tokens": 16, "ttft_ms": 4, "total_ms": 55} for i in (1, 2)]
            analyze.validate(case)
            for field, value in [("routing", "default"), ("cached_tokens", 600), ("completion_tokens", 8),
                                 ("ttft_ms", 60), ("turn", 2)]:
                invalid = copy.deepcopy(case)
                invalid["cli_turns"][0][field] = value
                with self.assertRaisesRegex(ValueError, "invalid CLI turn"):
                    analyze.validate(invalid)
        result = analyze.compare_dialogues(a, b)
        self.assertEqual(result["followup_reduction_pct"], 80)
        self.assertEqual(result["reduction_pct"], 40)
        self.assertTrue(result["gate"])
        b["dialogue"][0]["finish"] = "length"
        self.assertFalse(analyze.compare_dialogues(a, b)["gate"])
        b["dialogue"][0]["finish"] = "stop"
        b["quality"][0][0] = False
        self.assertFalse(analyze.compare_dialogues(a, b)["gate"])
        b["quality"][0][0] = True
        b["dialogue"][1]["input_sha256"] = "d"*64
        self.assertFalse(analyze.compare_dialogues(a, b)["gate"])
        b["dialogue"][1]["cached"] += 1
        with self.assertRaisesRegex(ValueError, "invalid cached"):
            analyze.validate(b)
        b["dialogue"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete conversations"):
            analyze.validate(b)

    def test_remote_replica_pair_must_load_both_workers_twice(self):
        # Build a private two-host job in the same order as the worker.
        cfg = self.rows[0]["config"]
        cfg.update(variants=["affinity", "pooled"], widths=[1, 2], cache_pairs=True,
                   remote_replicas=True, check_failover=True)
        start, launch, allocation, quality, *rest = self.rows
        allocation.update(peer_rtt_ms=1.4, layers=["offloaded 3/3 layers to GPU",
                                                  "CUDA0 model buffer size = 768 MiB"])
        self.rows = [start]
        for variant in cfg["variants"]:
            self.rows.extend([dict(launch, variant=variant, slots=2),
                              {"kind": "plan", "fits": True, "stages": [
                                  {"machine": name + " / CUDA0", "layers": [0, 2]} for name in ["peer", "head"]]},
                              allocation, quality, *rest[:6]])
            self.rows.extend(dict(t, width=2, outputs=t["outputs"]*2) for t in rest[:6])
            for i in range(12):
                keyed = variant == "affinity"
                cached = 64 if keyed and i % 2 else 0
                self.rows.append({"kind": "dialogue", "keyed": keyed, "index": i//2, "turn": i % 2,
                                  "cached": cached, "processed": 70-cached, "prompt_tokens": 70,
                                  "generated": 4, "correct": True, "nonempty": True, "finish": "stop",
                                  "digest": "e"*64, "input_sha256": "c"*64, "ms": 10 if cached else 100})
            if variant == "pooled":
                self.rows.append({"kind": "failover", "survivors": 1, "completions": 3, "tokens": 48})
            self.rows.append({"kind": "served", "requests": 50})
        peer = {"kind": "peer", "distinct": True, "peak_mib": 901, "offload": ["3/3", "3/3"]}
        self.rows.extend([peer, rest[-1]])
        self.convert()
        keyed, ordinary = analyze.convert("local/offline", self.file)
        self.assertTrue(ordinary["check_failover"])
        self.assertTrue(analyze.compare_dialogues(ordinary, keyed)["gate"])
        peer["offload"].pop()
        with self.assertRaisesRegex(ValueError, "remote replica offload"):
            self.convert()
        peer["offload"].append("3/3")
        peer["distinct"] = False
        with self.assertRaisesRegex(ValueError, "remote replica offload"):
            self.convert()


if __name__ == "__main__":
    unittest.main()

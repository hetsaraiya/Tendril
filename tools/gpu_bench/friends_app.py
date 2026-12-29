"""One ephemeral cross-cloud friends test. Costs money.

The only exposed port is an authenticated iroh relay behind TLS. All clients
(including the host) dial it via its external hostname. No private Modal
network, exposed inference endpoint, shared model volume, or public RPC.
"""

import contextlib
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

app = modal.App("tendril-friends-cross-cloud")
profile = os.environ.get("BENCH_FRIENDS", "text")
capacity_cases = {"granite", "qwen4", "bolt74_iq3"}
independent_profiles = {"lightning", "lightning-bolt", "lightning-wan", "lightning-qwen4",
                        "lightning-bolt-study", "lightning-bolt-cache"}
if profile not in {"text", "vision", "pair", "series"} | independent_profiles | capacity_cases:
    raise ValueError("unknown BENCH_FRIENDS profile")
image = modal.Image.from_registry("ubuntu:24.04", add_python="3.12").apt_install(
    "ca-certificates", "libgomp1", "libcurl4t64"
)
ROOT = Path("/opt/bench")
if modal.is_local():
    source = Path(__file__).resolve().parent
    for name in ("friends_run.py", "worker.py", "models.json"):
        image = image.add_local_file(source / name, str(ROOT / name))
    for name in ("tendril", "tendril-relay"):
        image = image.add_local_file(Path(os.environ["BENCH_BIN"]) / name, str(ROOT / name))
    if profile in {"lightning-wan", "lightning-bolt-study", "lightning-bolt-cache"} or (
            profile in {"lightning-bolt", "lightning-qwen4"} and os.getenv("BENCH_WAN")):
        image = image.add_local_file(source / "friends_wan.py", str(ROOT / "friends_wan.py"))
        for name in ("libggml-rpc.so", "libllama.so.1"):
            image = image.add_local_file(Path(os.environ["BENCH_WAN"]) / name, str(ROOT / "wan" / name))

# Limit each role to one GPU. Preemption can still replay the input,
# even with retries=0, so use one-shot admission before downloading.
limits = {
    "image": image,
    "cpu": (1, 2),
    "memory": (2048, 4096),
    "max_containers": 1,
    "scaledown_window": 2,
    "retries": 0,
}
if profile == "pair":
    limits["startup_timeout"] = 12
else:
    limits["region"] = "us-east" if profile == "text" else "us"
    limits["startup_timeout"] = 25
member_timeout = {"pair": 175, "series": 510}.get(profile, 180)
host_timeout = {"pair": 210, "series": 660}.get(profile, 240)
if profile == "lightning":
    member_timeout, host_timeout = 360, 810
if profile == "lightning-wan":
    member_timeout, host_timeout = 1730, 3150


def capacity_limits(case, independent, *, wan_prefetch=False):
    # The remote module may be imported without the operator's BENCH_FRIENDS.
    # Derive the per-round deadline from the call, using the same limits as
    # the decorators, even when that environment variable is absent.
    if wan_prefetch:
        if case != "bolt74_iq3" or not independent:
            raise ValueError("The smaller weight study requires an independent Bolt deployment")
        return 900, 1800
    if case == "granite":
        return 660, 840
    return 1920, 3390 if independent else 2340


def capacity_window(case, independent, host_elapsed, member_elapsed, *, wan_prefetch=False):
    """Time left to load or begin a round, reserving time to answer and shut down."""
    member, host = capacity_limits(case, independent, wan_prefetch=wan_prefetch)
    return min(member - member_elapsed - (125 if case == "granite" else 160),
               host - host_elapsed - (160 if case == "granite" else 210))


if profile in capacity_cases or profile in {"lightning-bolt", "lightning-qwen4"}:
    # Limit the bill even on slow cold starts and use one isolated disk per
    # machine. The largest file is ~32 GB and must fit on the host alone.
    limits.update(cpu=(1, 4), memory=(2048, 12288))
    member_timeout, host_timeout = capacity_limits(profile, profile in independent_profiles)
if profile == "lightning-bolt-study":
    # Separate explicit profile. Four full 74B deployments need more
    # time than one seven-round series, with the same number of GPUs.
    limits.update(cpu=(1, 4), memory=(2048, 12288))
    member_timeout, host_timeout = 2520, 3540
if profile == "lightning-bolt-cache":
    limits.update(cpu=(1, 4), memory=(2048, 12288))
    member_timeout, host_timeout = capacity_limits("bolt74_iq3", True, wan_prefetch=True)
host_limits = dict(limits)
a10_limits = dict(limits)
# This narrows only the third placement. The cloud and GPU checks still
# apply. Narrow regions have a higher price, so require explicit opt-in.
if os.getenv("BENCH_A10_REGION"):
    if profile not in independent_profiles or os.environ["BENCH_A10_REGION"] != "us-west":
        raise ValueError("BENCH_A10_REGION=us-west is only for independent trials")
    a10_limits["region"] = "us-west"
if profile in {"qwen4", "lightning-qwen4"}:
    # The lazy embedding table uses host memory and page cache. Keep
    # the planned GPU contribution at 8 GiB and allow more system RAM.
    host_limits["memory"] = (2048, 24576)
CLOUDS = ("AWS", "GCP", "OCI")
GPUS = ("T4", "L4", "A10")


def prepare(root, stack, index, overlap=False):
    sys.path.insert(0, str(ROOT))
    import friends_run as run
    import worker as w

    # No downloads until the placement is confirmed locally.
    cloud = os.environ.get("MODAL_CLOUD_PROVIDER", "").removeprefix("CLOUD_PROVIDER_")
    gpu = w.gpus()[0]["name"]
    print("Allocation", index, cloud, os.environ.get("MODAL_REGION"), gpu, flush=True)
    run.require(cloud == CLOUDS[index] and run.card_is(gpu, GPUS[index]), "unexpected placement")
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(2 << 30))
    model = None
    if overlap:
        pool = stack.enter_context(ThreadPoolExecutor(1))
        model = pool.submit(w.weights, root, "vision", True)
    server, devices = w.install_engine(root)
    run.require(devices == 1, "not exactly one GPU")
    exe = run.binary(root, ROOT / "tendril")
    node = run.Node(stack, root, index, exe, server, True)
    return run, w, node, server, model


def diagnostics(root, node=None):
    # Do not forward raw stdout, credentials, invitations or host addresses.
    keywords = (
        "handshake",
        "timed out",
        "cannot connect",
        "no direct path",
        "relay",
        "not installed",
        "failed",
        "out of memory",
        "device",
        "disconnect",
        "error",
        "cuda",
        "RPC",
        "ready",
        "joined",
        "invalid",
        "unsupported",
        "stopped",
    )
    result = {
        log.name: [k for k in keywords if k.lower() in log.read_text(errors="replace").lower()]
        for log in root.glob("*.log")
    }
    with contextlib.suppress(OSError, ValueError):
        group = Path("/sys/fs/cgroup")
        events = dict(line.split() for line in (group / "memory.events").read_text().splitlines())
        result["oom_kills"] = int(events["oom_kill"])
        result["peak_bytes"] = int((group / "memory.peak").read_text())
    if node is not None:
        with contextlib.suppress(Exception):
            state = node.status()["deployments"][0]
            result["roles"] = [
                {"state": r["state"], "exit": r["detail"] if re.fullmatch(r"exit code (?:\?|[0-9]+)",
                 r.get("detail", "")) else None}
                for r in state["roles"] if r["state"] in {"exited", "failed", "ready", "loading", "preparing"}
            ]
    # Engine diagnostics only. Private Tendril and relay logs can contain
    # invitations and must never be included here.
    for file in [root / "rpc.log", root / "baseline.log", *root.glob("engine-*.log")]:
        if file.is_file():
            result[file.name + "_tail"] = [
                re.sub(r"https?://\S+|[a-zA-Z0-9_=-]{32,}", "[redacted]", line)[:160]
                for line in file.read_text(errors="replace").splitlines()[-5:]
            ]
    return result


def guest(q, index):
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        root = Path(folder)
        inbox = str(index)
        try:
            config = q.get(block=False, partition="start-" + inbox)
            if config is None:
                raise RuntimeError("worker allocation already consumed")
            url, auth, invite, vision, slots, series, prefetch, scenario, compare, wan_prefetch = config
            run, w, node, _, _ = prepare(root, stack, index)
            spec = w.MANIFEST["models"][scenario] if scenario else run.VISION
            source = run.pinned_source(spec) if prefetch else None
            node.start(url, auth, invite, slots=slots, vision=vision, prefetch=source, case=scenario,
                       wan_prefetch=wan_prefetch)
            if compare:
                for trial in range(4):
                    sync, deployment = q.get(timeout=1000 if scenario else 640, partition=inbox)
                    run.require(node.status()["deployments"][0]["id"] == deployment, "wrong guest deployment")
                    answer = node.ask(index, sync)
                    q.put({"index": index, "identity": node.snapshot(), "answers": [answer],
                           "deployment": deployment}, partition="done")
                run.require(q.get(timeout=640, partition=inbox) == 0, "expected end of study")
                return True
            sync = q.get(timeout=1630 if scenario else (340 if series or profile == "lightning" else 148),
                         partition=inbox)
            data = []
            while sync:
                case = (index + len(data)) % 3 if vision or scenario else index
                data.append(node.ask(case, sync, vision=vision))
                q.put({"index": index, "identity": node.snapshot(), "answers": data}, partition="done")
                sync = q.get(timeout=360 if scenario else (150 if series or profile == "lightning" else 60),
                             partition=inbox)
            return True
        except Exception as e:  # noqa: BLE001 - redact errors before they leave the private job
            failure = {"error": type(e).__name__, "node": index, "log": diagnostics(root)}
            q.put(failure, partition="errors")
            q.put(failure, partition="done")
            print("Worker stopped", index, type(e).__name__, diagnostics(root), flush=True)
            return False


@app.function(gpu="L4", timeout=member_timeout, **limits)
def l4_member(q):
    return guest(q, 1)


@app.function(gpu="A10", timeout=member_timeout, **a10_limits)
def a10_member(q):
    return guest(q, 2)


@app.function(gpu="T4", timeout=host_timeout, **host_limits)
def coordinator(vision: bool, pair: bool, series: bool, prefetch: bool, scenario: str, external=None,
                *, compare=False, wan=False, wan_prefetch=False):
    start = time.monotonic()
    slots = 2 if pair else 3
    result = {"participants": slots, "no_warmup": pair, "series": series, "prefetch": prefetch, "case": scenario}
    if wan_prefetch:
        result["wan_prefetch"] = True
    if external is not None:
        result["provisioners"] = ["Modal", "Lightning AI", "Modal"]
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        root = Path(folder)
        pending = {}
        host = None
        try:
            if external is not None and external.get(block=False, partition="start") is not True:
                raise RuntimeError("host allocation already consumed")
            run, w, host, server, download = prepare(root, stack, 0, overlap=vision and not scenario and (pair or series))
            projector = None
            if scenario:
                weights, projector = w.weights(root, scenario, vision)
                run.require(vision == bool(projector), "missing capacity model projector")
            elif vision:
                weights, projector = download.result() if download else w.weights(root, "vision", True)
                run.require(projector, "missing vision projector")
            else:
                model = run.SLM
                weights = w.fetch(
                    root,
                    f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['file']}",
                    model["file"],
                    model,
                )
            relay_exe = run.binary(root, ROOT / "tendril-relay")
            port = w.free_port()
            auth = run.relay(stack, root, relay_exe, port, ingress=True)
            relay = stack.enter_context(modal.forward(port))
            # Stand up and authenticate the relay before requesting guest GPUs.
            invite = host.start(relay.url, auth, slots=slots, vision=vision, case=scenario)
            print("Host connected to private TLS relay", flush=True)
            q = stack.enter_context(modal.Queue.ephemeral())
            members = (l4_member,) if pair else (l4_member, a10_member)
            if external is not None:
                external.put({"relay": relay.url, "auth": auth, "invite": invite}, partition="session")
                # The independent worker connects first. Only then rent the
                # second Modal GPU. The provider API keys stay on the client.
                # GPU queueing and image creation both precede the guest
                # command's timeout. Keep the A10 unallocated during them.
                # The L4 can prepare its own pinned range before joining.
                # Only the traffic after this step requires the A10.
                until = time.monotonic() + (2120 if scenario else (1200 if compare else 365))
                if wan_prefetch:
                    # Reserve the final round and cleanup even if provisioning
                    # is slow. The provider's hard stop cannot notify the L4.
                    _, host_limit = capacity_limits(scenario, True, wan_prefetch=True)
                    until = start + host_limit - 210
                while not host.connected(2):
                    run.require(time.monotonic() < until, "independent member did not join")
                    time.sleep(0.5)
            spawned = time.monotonic()
            if wan_prefetch:
                run.require(capacity_window(scenario, True, spawned - start, 0, wan_prefetch=True) > 0,
                            "no time left for another GPU")
            for i, fn in enumerate(members, 1):
                if i == 1 and external is not None:
                    continue
                q.put((relay.url, auth, invite, vision, slots, series, prefetch, scenario, compare, wan_prefetch),
                      partition=f"start-{i}")
                pending[i] = fn.spawn(q)
            until = time.monotonic() + (120 if scenario else 68)
            while not host.connected(slots):
                issue = q.get(block=False, partition="errors")
                if issue:
                    result["issue"] = issue
                    raise RuntimeError("member could not join")
                run.require(time.monotonic() < until, "group formation timeout")
                time.sleep(0.45)
            elapsed = time.monotonic() - start
            result["admitted_s"] = round(elapsed, 3)
            print("All participants admitted after", round(elapsed, 2), "seconds", flush=True)
            if compare:
                from friends_wan import compare as measure
                from friends_wan import summarize

                def simultaneous(trial, deployment):
                    sync = time.time() + 1.5
                    q.put((sync, deployment), partition="2")
                    answer = host.ask(0, sync)
                    west = q.get(timeout=100, partition="done")
                    run.require("error" not in west, "remote chat failed")
                    east = external.get(timeout=100, partition="answer")
                    run.require(west["deployment"] == east["deployment"] == deployment, "stale guest answer")
                    return [{"index": 0, "identity": host.snapshot(), "answers": [answer]}, east, west]

                study = measure(host, weights, ROOT / "wan", simultaneous,
                                on_trial=lambda i, data: emit_evidence(data, trial=i),
                                deadline=min(spawned + (2400 if scenario else 1610),
                                             start + (3420 if scenario else 3050)))
                q.put(0, partition="2")
                run.require(pending[2].get(timeout=12), "guest did not exit cleanly")
                del pending[2]
                study.update(admitted_s=result["admitted_s"], elapsed_s=round(time.monotonic() - start, 3))
                print("Comparison", json.dumps(summarize(study)), flush=True)
                emit_evidence(study)
                return study
            deadline = 290 if series else min(122 if vision else 105, 170 - elapsed)
            if scenario:
                deadline = 420 if scenario == "granite" else 1420
                if wan_prefetch:
                    now = time.monotonic()
                    deadline = capacity_window(scenario, True, now - start, now - spawned, wan_prefetch=True)
                    run.require(deadline > 0, "no time left to load the shared model")
            elif external is not None:
                deadline = 150
            if wan:
                from friends_wan import loaded_files, select_client
                selected = select_client(host, "wan", ROOT / "wan")
            result["layout"] = host.load(weights, deadline, projector)
            if wan:
                result["wan_files"], _ = loaded_files(host, selected)
            result["ready_links"] = host.snapshot()["links"]
            print("Sent bytes through readiness", sum(m["sent_bytes"] for m in result["ready_links"]), flush=True)
            print("One GGUF loaded on all participants", json.dumps(result["layout"]), flush=True)
            if scenario == "qwen4":
                # Distinguish text decoding from multimodal batch setup. This
                # request is counted separately from the simultaneous rounds.
                result["text_probe"] = host.ask(0)
                run.check_answer(result["text_probe"], 0)
                print("Probing text succeeded in", result["text_probe"]["wall_s"], "seconds", flush=True)
            answers = []
            for turn in range(7 if series else (1 if pair or external is not None else 2)):
                if scenario:
                    now = time.monotonic()
                    if turn and capacity_window(scenario, external is not None, now - start, now - spawned,
                                                wan_prefetch=wan_prefetch) <= 0:
                        break
                elif turn and time.monotonic() - start > (425 if series else (153 if vision else 145)):
                    break
                sync = time.time() + 1.25
                for i in pending:
                    q.put(sync, partition=str(i))
                answers.append(host.ask(turn % 3 if vision or scenario else 0, sync, vision=vision))
                guests = []
                for _ in pending:
                    guest_result = q.get(timeout=350 if scenario else (125 if series else 40), partition="done")
                    if "error" in guest_result:
                        result["issue"] = guest_result
                        raise RuntimeError("remote chat failed")
                    guests.append(guest_result)
                if external is not None:
                    guests.append(external.get(timeout=85, partition="answer"))
                result["nodes"] = [
                    {"index": 0, "identity": host.snapshot(), "answers": answers.copy()},
                    *sorted(guests, key=lambda m: m["index"]),
                ]
                run.validate(result, pair=pair)
                print("Completed simultaneous chat round", turn + 1, flush=True)
            for i in pending:
                q.put(0, partition=str(i))
            for i, call in list(pending.items()):
                run.require(call.get(timeout=10), "guest did not exit cleanly")
                del pending[i]
            run.validate(result, pair=pair)
            result["verified"] = True
            # Collect the reference after releasing the guest GPUs. A slow
            # cold start on the control must not mask a working split.
            if scenario in ("", "granite") and (
                (series and time.monotonic() - start < (650 if scenario else 480)) or
                (not vision and time.monotonic() - start < 172)
            ):
                try:
                    host.proc.send_signal(run.signal.SIGINT)
                    host.proc.wait(timeout=8)
                    result["control"] = host.baseline(server, weights, projector, timeout=142 if series else 47)
                    result["matches_control"] = run.matches_control(result)
                except Exception as exc:  # noqa: BLE001
                    result["control_error"] = type(exc).__name__
        except Exception as e:  # noqa: BLE001 - redact errors before they leave the private job
            result["verified"] = False
            result["error"] = type(e).__name__
            if isinstance(e, (TimeoutError, RuntimeError)) and re.fullmatch(r"[a-zA-Z0-9 ._-]{1,85}", str(e)):
                result["detail"] = str(e)
            result["logs"] = diagnostics(root, host)
            print("FRIENDS_DIAG", json.dumps({k: result["logs"][k] for k in
                  ("roles", "oom_kills", "peak_bytes") if k in result["logs"]}), flush=True)
            if root.exists():
                result["partial_buffers"] = [
                    s.strip()[:200]
                    for p in root.glob("engine-*.log")
                    for s in p.read_text(errors="replace").splitlines()
                    if re.search(r"model buffer size|offloaded [0-9]+/", s)
                ][:8]
        finally:
            if external is not None:
                # Release a client waiting for an invitation after a failed allocation.
                with contextlib.suppress(Exception):
                    external.put(None, partition="session")
                    external.put(True, partition="closed")
            for call in pending.values():
                with contextlib.suppress(Exception):
                    call.cancel(terminate_containers=True)
        result["elapsed_s"] = round(time.monotonic() - start, 3)
        # The local client can vanish during a long, detached load. Keep
        # only validated public benchmark data in the coordinator's logs.
        # Short records survive providers that cap individual log lines.
        if (scenario or external is not None) and result["verified"]:
            emit_evidence(result)
        return result


def emit_evidence(result, *, trial=None):
    # Log each completed deployment separately in case the rental ends
    # early. The evidence reader accepts only a fully validated study.
    label = "FRIENDS_EVIDENCE" if trial is None else f"FRIENDS_TRIAL {trial}"
    record = json.dumps(result, sort_keys=True)
    for offset in range(0, len(record), 1200):
        print(label, offset, json.dumps(record[offset:offset + 1200]), flush=True)


@app.local_entrypoint()
def main(vision: bool = False, pair: bool = False, series: bool = False, prefetch: bool = False, case: str = "",
         lightning: bool = False, compare: bool = False, wan: bool = False, wan_prefetch: bool = False):
    if wan_prefetch != (profile == "lightning-bolt-cache") or (wan_prefetch and not wan):
        raise ValueError("Use --wan-prefetch and --wan together with lightning-bolt-cache")
    if lightning or compare or wan or profile in independent_profiles:
        smoke = profile == "lightning" and not (series or prefetch or case)
        capacity = series and prefetch and (profile, case) in {
            ("lightning-bolt", "bolt74_iq3"), ("lightning-qwen4", "qwen4"), ("lightning-bolt-cache", "bolt74_iq3")}
        study = (profile == "lightning-wan" and not (series or prefetch or case)) or (
            profile == "lightning-bolt-study" and series and prefetch and case == "bolt74_iq3")
        if wan and compare:
            raise ValueError("Choose either a single WAN run or a comparison")
        if wan and not (capacity and os.getenv("BENCH_WAN")):
            raise ValueError("--wan requires a two-provider capacity trial and BENCH_WAN")
        if not lightning or vision != (case == "qwen4") or pair or compare != study or not (smoke or capacity or study):
            raise ValueError("Match --lightning to the profile. For capacity use --series --case MODEL --prefetch "
                             "and --vision only for qwen4. Compare only with lightning-wan or lightning-bolt-study.")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from friends_lightning import run_once
        with modal.Queue.ephemeral() as external:
            result = run_once(coordinator, external, Path(os.environ["BENCH_BIN"]), case,
                              compare=compare, wan=wan, wan_prefetch=wan_prefetch)
    elif profile in capacity_cases or case:
        if case != profile or case not in capacity_cases or not series or pair or vision != (case == "qwen4"):
            raise ValueError("Set BENCH_FRIENDS to the --case, pass --series and enable --vision only for qwen4")
        if case != "granite" and not prefetch:
            raise ValueError("Large paid runs require --prefetch to limit host egress")
    else:
        if series != (profile == "series") or pair != (profile == "pair") or (not series and vision != (profile != "text")):
            raise ValueError("Match BENCH_FRIENDS to --vision, --vision --pair, or --series [--vision]")
        if prefetch and not (series and vision):
            raise ValueError("Direct fetch comparison requires --series --vision --prefetch")
    if not lightning:
        result = coordinator.remote(vision, pair, series, prefetch, case)
    print("FRIENDS_RESULT", json.dumps(result, sort_keys=True), flush=True)
    if not result["verified"]:
        raise RuntimeError("Cross-cloud evidence incomplete")

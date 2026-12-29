"""The independent participant. It needs a session invitation, never a cloud API key."""

import contextlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import friends_run as run
import worker

# First worker's expected blocks under the pinned three-person budgets.
# Never take executable arguments or cache paths from the host.
EARLY = {"bolt74_iq3": (0, 41), "qwen4": (0, 16)}


def prepare_member(node, case, *, wan_prefetch=False):
    """Do the slow public download before the group allocates its final GPU."""
    source = run.pinned_source(worker.MANIFEST["models"][case])
    lo, hi = EARLY[case]
    budget = run.CAPACITY[case]["caps"][node.index]
    start = time.monotonic()
    proc = subprocess.run(
        [node.binary, "prefetch", source, "--layers", f"{lo}-{hi - 1}", "--max-cache", budget, "--json",
         *(["--wan"] if wan_prefetch else [])],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, env=node.env, timeout=1300, check=True,
    )
    stats = json.loads(proc.stdout)
    run.require(set(stats) == {"tensor_bytes", "fetched_bytes", "reused_bytes"} and
                all(type(n) is int and n >= 0 for n in stats.values()) and
                stats["tensor_bytes"] == stats["fetched_bytes"] > 0 and stats["reused_bytes"] == 0,
                "expected an isolated empty cache")
    # Fail before joining and triggering a third rental if the member
    # accidentally used the stock 10 MiB threshold.
    if wan_prefetch:
        run.require(case == "bolt74_iq3" and stats["tensor_bytes"] == run.BOLT_WAN_CACHE[0][1],
                    "unexpected pre-join WAN weight cache")
    stats.update(layers=[lo, hi], seconds=round(time.monotonic() - start, 3))
    node.identity["prepared"] = stats
    print("FRIENDS_PREPARED", stats["tensor_bytes"], stats["seconds"], flush=True)
    return source


def join_round(node, timeout, turn=0, *, other_than=None, vision=False):
    """Use the read-only member API to join an active three-client round."""
    until = time.monotonic() + timeout
    previous = 3 * turn + int(vision)  # the Qwen4 host sends a text probe first
    while time.monotonic() < until:
        node.alive()
        try:
            state = node.status()
        except OSError:
            # The local loopback proxy isn't up during the initial handshake.
            time.sleep(0.25)
            continue
        run.require(state.get("member"), "expected a read-only member")
        deployments = state["deployments"]
        if deployments:
            run.require(len(deployments) == 1, "expected one shared model")
            d = deployments[0]
            if other_than is not None and d["id"] == other_than:
                time.sleep(2)
                continue
            run.require(d["status"] != "failed", "model failed")
            if d["status"] == "ready" and d["requests"] > previous:
                run.require(d["requests"] <= previous + 2, "unexpected prior requests")
                question = (1 + turn) % 3
                answer = node.ask(question, vision=True) if vision else node.ask(question)
                run.check_answer(answer, question, vision)
                return {"index": 1, "turn": turn, "identity": node.snapshot(), "answers": [answer],
                        **({"deployment": d["id"]} if other_than is not None else {})}
        time.sleep(0.1)
    raise TimeoutError("host did not start chat")


def hardware_vendor():
    # Never report a requested cloud as an observed placement.
    try:
        vendor = Path("/sys/class/dmi/id/sys_vendor").read_text().strip().lower()
    except OSError:
        return None
    if vendor in {"google", "google llc", "google inc."}:
        return "GCP"
    if vendor == "amazon ec2":
        return "AWS"
    return None


def main():
    config = json.loads(os.environ.pop("TENDRIL_ROUND"))
    # The worker downloads only public pinned files. Keep
    # environment credentials out of all Tendril/llama.cpp subprocesses.
    for key in list(os.environ):
        if key.startswith(("LIGHTNING_", "AWS_", "GOOGLE_", "HF_", "MODAL_", "AZURE_")):
            del os.environ[key]
    with tempfile.TemporaryDirectory() as work, contextlib.ExitStack() as stack:
        root = Path(work)
        devices = worker.gpus()
        run.require(len(devices) == 1 and run.card_is(devices[0]["name"], "L4"), "unexpected accelerator")
        server, count = worker.install_engine(root)
        run.require(count == 1, "expected one working GPU")
        binary = run.binary(root, Path(__file__).with_name("tendril"))
        node = run.Node(stack, root, 1, binary, server, True)
        node.identity.update(provisioner="Lightning AI", cloud=hardware_vendor())
        case = config.get("case", "")
        run.require(case in ("", "bolt74_iq3", "qwen4"), "unexpected model")
        wan_prefetch = config.get("wan_prefetch", False)
        run.require(not wan_prefetch or case == "bolt74_iq3", "unexpected cache policy")
        source = prepare_member(node, case, wan_prefetch=wan_prefetch) if case else None
        node.start(config["relay"], config["auth"], config["invite"], case=case, prefetch=source,
                   wan_prefetch=wan_prefetch)
        compare = config.get("compare", False)
        previous = ""
        for turn in range(4 if compare else (7 if case else 1)):
            if compare:
                # Each load starts with a simultaneous round, followed by
                # sequential host measurements. Ignore those extra requests.
                result = join_round(node, 1000 if case else 640, other_than=previous)
                previous = result["deployment"]
                result["turn"] = turn
            else:
                result = join_round(node, 1630 if case and not turn else 360, turn, vision=case == "qwen4")
            # Keep records short enough for the provider's log line limit.
            print("FRIENDS_GUEST", json.dumps(result, separators=(",", ":")), flush=True)
        # Other streams still need this shard. Wait for the host to end
        # the session or release the GPU at a bounded deadline.
        until = time.monotonic() + (600 if compare else 100)
        while time.monotonic() < until:
            time.sleep(1)
            try:
                if not node.status()["deployments"]:
                    break
            except (OSError, RuntimeError):
                break


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - never put invitations in job tracebacks
        print("FRIENDS_GUEST_FAILED", type(error).__name__, flush=True)
        raise SystemExit(1) from None

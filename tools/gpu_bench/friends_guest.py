"""The independent participant. It needs a session invitation, never a cloud API key."""

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path

import friends_run as run
import worker


def join_round(node, timeout, turn=0, *, other_than=None):
    """Use the read-only member API to join an active three-client round."""
    until = time.monotonic() + timeout
    previous = 3 * turn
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
                answer = node.ask(question)
                run.check_answer(answer, question)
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
    # The worker only downloads public, pinned llama.cpp packages. Keep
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
        run.require(case in ("", "bolt74_iq3"), "unexpected model")
        source = run.pinned_source(worker.MANIFEST["models"][case]) if case else None
        node.start(config["relay"], config["auth"], config["invite"], case=case, prefetch=source)
        compare = config.get("compare", False)
        previous = ""
        for turn in range(4 if compare else (7 if case else 1)):
            if compare:
                # Each load starts with a simultaneous round, followed by
                # sequential host measurements. Ignore those extra requests.
                result = join_round(node, 640, other_than=previous)
                previous = result["deployment"]
                result["turn"] = turn
            else:
                result = join_round(node, 1500 if case and not turn else 360, turn)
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

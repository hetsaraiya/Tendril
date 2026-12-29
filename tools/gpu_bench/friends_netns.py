"""Exercise friends mode on three Linux IP networks without touching the host network.

Requires iproute2, iptables, util-linux, user namespaces, Tendril, both
llama.cpp executables and a small GGUF. Optional measurements cover CPU
execution on simulated links. Physical GPU trials use friends_app.py.
"""

import argparse
import concurrent.futures
import contextlib
import ctypes
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from friends_run import (
    COLORS,
    PROMPTS,
    SLM,
    VISION,
    VISION_PROMPT,
    correct,
    pinned_source,
)
from worker import chat_options, color_image, digest, observe_engine

HOST = "198.18.0.2"
PORT = 18080
HTTP = """
import json, sys, urllib.request, urllib.error
endpoint, payload = sys.argv[1], sys.stdin.buffer.read()
request = urllib.request.Request("http://127.0.0.1:18080"+endpoint,
    data=payload or None, headers={"Content-Type":"application/json"})
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=180) as r:
        print(json.dumps([r.status,r.read().decode()]))
except urllib.error.HTTPError as e:
    print(json.dumps([e.code,e.read().decode()]))
"""


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def network(stack, index, ms):
    child = stack.enter_context(subprocess.Popen(["unshare", "--net", "sleep", "1200"]))
    stack.callback(stop, child)
    peer = f"/proc/{child.pid}/ns/net"
    own = os.stat("/proc/self/ns/net").st_ino
    deadline = time.monotonic() + 5
    while os.stat(peer).st_ino == own:
        if time.monotonic() > deadline:
            raise RuntimeError("child did not start an isolated network")
        time.sleep(0.01)
    ns = ["nsenter", "-t", str(child.pid), "-n", "--"]
    outside, inside = f"uplink{index}", f"link{index}"
    subnet = f"198.18.{index}"
    command("ip", "link", "add", outside, "type", "veth", "peer", "name", inside)
    command("ip", "addr", "add", subnet + ".1/24", "dev", outside)
    command("ip", "link", "set", outside, "up")
    command("ip", "link", "set", inside, "netns", str(child.pid))
    command(*ns, "ip", "link", "set", "lo", "up")
    command(*ns, "ip", "addr", "add", subnet + ".2/24", "dev", inside)
    command(*ns, "ip", "link", "set", inside, "up")
    if index:
        command(*ns, "ip", "route", "add", HOST + "/32", "via", subnet + ".1")
        if ms:
            command("tc", "qdisc", "add", "dev", outside, "root", "netem", "delay", f"{ms}ms")
    return ns


def request(ns, endpoint, body=None):
    raw = subprocess.check_output(
        [*ns, sys.executable, "-c", HTTP, endpoint],
        text=True,
        input=json.dumps(body) if body is not None else "",
        timeout=190,
    )
    code, payload = json.loads(raw)
    return code, json.loads(payload) if payload.startswith("{") else payload


def ready(processes, ns, deadline, *, recovering=False):
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("a participant stopped before loading")
        _, state = request(ns, "/api/status")
        if state["deployments"]:
            model = state["deployments"][0]
            if model["status"] == "ready":
                return state
            if model["status"] == "failed" and not recovering:
                raise RuntimeError(model.get("reason"))
        time.sleep(0.25)
    raise TimeoutError("group did not become ready")


def installed_client(parent):
    """Verify the serving process, including which library won the loader search."""
    children = {int(p) for path in Path(f"/proc/{parent.pid}/task").glob("*/children")
                for p in path.read_text().split()}
    servers = []
    for pid in children:
        proc = Path("/proc") / str(pid)
        try:
            exe = (proc / "exe").resolve(strict=True)
        except FileNotFoundError:
            continue
        if exe.name == "llama-server":
            servers.append((proc, exe))
    if len(servers) != 1:
        raise RuntimeError("expected one local llama-server")
    proc, exe = servers[0]
    mappings = {line.split(maxsplit=5)[-1] for line in (proc / "maps").read_text().splitlines()}
    paths = [exe.parent / n for n in ("libggml-rpc.so", "libllama.so.1")]
    if not exe.parent.name.startswith("llama-b13733-wan-") or not all(str(p) in mappings for p in paths):
        raise RuntimeError("wrong WAN libraries")
    return {p.name: digest(p) for p in [exe, *paths]}


def prepare_weights(args, root):
    """Fetch members' pinned ranges before isolating the three networks."""
    name = "LFM3-VL-2B-Q4_K_M.gguf"
    projector = "mmproj-LFM3-VL-2B-F16.gguf"
    files = VISION["files"]
    if (args.model.name != name or digest(args.model) != files[name]["sha256"]
            or digest(args.model.with_name(projector)) != files[projector]["sha256"]):
        raise ValueError("use the pinned LFM3-VL Q4_K_M and F16 projector")
    wan = args.prepared == "wan"

    def prepare(i):
        # These are the two CPU worker ranges. Check the actual cuts and
        # owners at readiness, even if a different split would also fit.
        interval = ("1-12", "13-23")[i - 1]
        expected = ((423714816, 396509184) if wan else (64512000, 77414400))[i - 1]
        cmd = [args.binary, "prefetch", pinned_source(VISION), "--layers", interval,
               "--max-cache", str(expected) + "B", "--json"]
        if wan:
            cmd.append("--wan")
        env = dict(os.environ, TENDRIL_CACHE=str(root / f"cache{i}"))
        info = json.loads(subprocess.check_output(cmd, env=env, stdin=subprocess.DEVNULL, timeout=420))
        if info != {"tensor_bytes": expected, "fetched_bytes": expected, "reused_bytes": 0}:
            raise RuntimeError("wrong member cache contents")
        return expected

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(2) as workers:
        sizes = list(workers.map(prepare, (1, 2)))
    return {"prepared": args.prepared, "prepared_bytes": sizes,
            "prepare_s": round(time.monotonic() - started, 4),
            "binary_sha256": digest(args.binary), "projector_sha256": files[projector]["sha256"]}


def run(args, root, stack):
    prep = prepare_weights(args, root) if args.prepared else {}
    # Only execute router commands in the new, disposable user and network namespaces.
    own = os.stat("/proc/self/ns/net").st_ino
    # Always create the network namespace here, even if invoked by hand.
    if ctypes.CDLL(None).unshare(0x40000000) != 0 or own == os.stat("/proc/self/ns/net").st_ino:
        raise RuntimeError("refusing to configure the host network")
    command("ip", "link", "set", "lo", "up")
    ns = [network(stack, i, args.delay_ms * i) for i in range(3)]
    if args.upload_mbps:
        # A single shared host uplink for both peers. Never configure a
        # physical interface or separate full-rate buckets per worker.
        command(*ns[0], "tc", "qdisc", "add", "dev", "link0", "root", "tbf",
                "rate", f"{args.upload_mbps}mbit", "burst", "64kb", "latency", "250ms")
    command("iptables", "-P", "FORWARD", "DROP")
    command("iptables", "-A", "FORWARD", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT")
    # Only outbound UDP from either member to the invitation port. The
    # coordinator cannot open a TCP connection to a member, even by IP.
    command(
        "iptables", "-A", "FORWARD", "-o", "uplink0", "-d", HOST, "-p", "udp", "--dport", "17421", "-j", "ACCEPT"
    )
    command("iptables", "-t", "nat", "-A", "POSTROUTING", "-o", "uplink0", "-j", "MASQUERADE")
    Path("/proc/sys/net/ipv4/ip_forward").write_text("1\n")
    invite = root / "invitation"
    token = secrets.token_hex(32)
    processes = []
    measure = args.measure_server or args.installed_wan

    def start(i):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("TENDRIL_TOKEN", "HF_TOKEN", "TENDRIL_INVITE"))
        }
        env.update(TENDRIL_CACHE=str(root / f"cache{i}"), XDG_CONFIG_HOME=str(root / f"config{i}"))
        if i == 0:
            if args.measure_server:
                server = observe_engine(root, args.measure_server,
                                        ("--no-warmup" if args.skip_warmup else "--warmup",))
                env["TENDRIL_LLAMA_SERVER"] = str(server)
            opts = [
                str(args.binary),
                "serve",
                "--friends",
                "3",
                "--direct",
                HOST + ":17421",
                "--invite-file",
                str(invite),
                "--context",
                "512",
                str(args.model),
            ]
            env["TENDRIL_TOKEN"] = token
            if args.installed_wan:
                opts.append("--wan")
            if args.text_only:
                opts.append("--text-only")
            if args.auto_recover:
                opts.append("--auto-recover")
        else:
            opts = [str(args.binary), "join", "--invite-file", str(invite)]
            if args.auto_recover or args.drop_during_load:
                opts.append("--resume")
            if args.verify_prepared:
                # These networks have no route to the model repository.
                # Both the tensor locations and the weights must be local.
                opts.extend(["--prefetch", pinned_source(VISION)])
                if args.prepared == "wan":
                    opts.append("--wan")
        opts += ["--name", f"machine-{i}", "--port", str(PORT), "--max-memory", args.max_memory]
        log = stack.enter_context((root / f"{i}.log").open("a"))
        child = stack.enter_context(
            subprocess.Popen(
                [*ns[i], *opts], stdin=subprocess.DEVNULL, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        )
        stack.callback(stop, child)
        if i == 0:
            deadline = time.monotonic() + 15
            while not invite.exists() or not invite.stat().st_size:
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("host didn't issue an invite")
                time.sleep(0.1)
            assert invite.stat().st_mode & 0o077 == 0
        return child

    def admin(*options):
        subprocess.run(
            [*ns[0], str(args.binary), *options, "--url", f"http://127.0.0.1:{PORT}"],
            check=True, env=dict(os.environ, TENDRIL_TOKEN=token), stdout=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, timeout=60,
        )

    def interrupt(model, *, cut_link=False):
        leaving = time.monotonic()
        if cut_link:
            # The router lives inside this test's disposable network namespace.
            # Leave the original join process running through a silent outage.
            command("ip", "link", "set", "uplink2", "down")
        else:
            stop(processes[-1])
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            _, view = request(ns[0], "/api/status")
            if view["deployments"][0]["status"] == "failed" and len(view["machines"]) == 2:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("host did not report a disconnected worker")
        assert request(ns[1], "/v1/chat/completions", {"model": model["name"]})[0] == 503
        return round(time.monotonic() - leaving, 4)

    def reconnect(previous, *, cut_link=False):
        if args.recover:
            admin("unload")
            assert not request(ns[0], "/api/status")[1]["deployments"]
        started_again = time.monotonic()
        if cut_link:
            command("ip", "link", "set", "uplink2", "up")
        else:
            processes[-1] = start(2)
        deadline = time.monotonic() + 45
        while len(request(ns[0], "/api/status")[1]["machines"]) != 3:
            if processes[-1].poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("returning member did not reconnect")
            time.sleep(0.15)
        if args.recover:
            admin("load", str(args.model), "--yes", *(["--text-only"] if args.text_only else []))
        state = ready(processes, ns[0], time.monotonic() + 180, recovering=args.auto_recover)
        [reloaded] = state["deployments"]
        assert reloaded["id"] != previous["id"] and reloaded["name"] == previous["name"]
        assert len(reloaded["plan"]["stages"]) == 3
        assert all(s["memory_needed"] <= s["memory_free"] for s in reloaded["plan"]["stages"])
        return state, round(time.monotonic() - started_again, 4)

    started = time.monotonic()
    for i in range(3):
        processes.append(start(i))
    if args.drop_during_load:
        # Interrupt an actual upload, after both workers started. Never count
        # a disconnect after readiness as a successful startup test.
        while time.monotonic() - started < 90:
            _, initial = request(ns[0], "/api/status")
            if initial["deployments"]:
                [loading] = initial["deployments"]
                if loading["status"] != "loading":
                    raise RuntimeError("missed the first load")
                sent = sum(m["sent_bytes"] for m in initial["machines"] if not m["local"])
                if sent >= 1 << 20:
                    break
            time.sleep(0.05)
        else:
            raise TimeoutError("no model transfer")
        cut_link = args.drop_during_load == "network"
        loss_s = interrupt(loading, cut_link=cut_link)
        if " is ready (" in (root / "0.log").read_text(errors="replace"):
            raise RuntimeError("model became ready before disconnect")
        print("Interrupted first load after", sent, "bytes", file=sys.stderr, flush=True)
        state, elapsed = reconnect(loading, cut_link=cut_link)
        assert {m["key"] for m in initial["machines"]} == {m["key"] for m in state["machines"]}
        assert processes[-1].poll() is None
        prep.update(startup_drop_bytes=sent, startup_restart_to_ready_s=elapsed,
                    startup_host_commands=0 if args.auto_recover else 2, startup_outage_http=503,
                    startup_drop_to_503_s=loss_s, interruption=args.drop_during_load,
                    binary_sha256=digest(args.binary))
    else:
        state = ready(processes, ns[0], time.monotonic() + (690 if args.upload_mbps else 180))
    loaded = time.monotonic()
    model = state["deployments"][0]
    assert len(model["plan"]["stages"]) == 3 and model["plan"]["concurrency"] == 3
    if args.prepared:
        stages = [(s["machine"], s["layers"]) for s in model["plan"]["stages"]]
        if stages != [("machine-0", [0, 1]), ("machine-1", [1, 13]), ("machine-2", [13, 24])]:
            raise RuntimeError(f"wrong cache owners: {stages}")
        [bucket] = json.loads(command(*ns[0], "tc", "-j", "-s", "qdisc", "show", "dev", "link0"))
        if (bucket["kind"] != "tbf" or bucket["options"]["rate"] != args.upload_mbps * 125000
                or not bucket["bytes"] or not bucket["overlimits"]):
            raise RuntimeError("host traffic did not exercise the shared link limit")
        prep.update(upload_mbps=args.upload_mbps, uplink_bytes=bucket["bytes"], drops=bucket["drops"])
        if args.verify_prepared:
            prep["verified_without_origin"] = True
    assert all(s["memory_needed"] <= s["memory_free"] for s in model["plan"]["stages"])
    if args.require_pooled:
        assert all(model["plan"]["weight_bytes"] > s["memory_free"] for s in model["plan"]["stages"])
    if args.text_only:
        assert not model["vision"]
    assert len([m for m in state["machines"] if not m["local"] and m["connection"] == "direct"]) == 2
    def check_networks():
        for i, namespace in enumerate(ns):
            listeners = command(*namespace, "ss", "-H", "-ltn").splitlines()
            assert listeners and all(row.split()[3].startswith("127.0.0.1:") for row in listeners), listeners
            if i:
                code, guest = request(namespace, "/api/status")
                assert code == 200 and guest["member"] and "commands" not in str(guest)
                assert token not in str(guest) and str(args.model) not in str(guest)
                assert request(namespace, "/api/stop", {})[0] == 404

    def chat(item):
        i, namespace = item
        prompt = PROMPTS[i][0] if measure else f"Count from {i} to {i + 3}."
        if args.prepared:
            rgb = tuple(255 if j == i else 0 for j in range(3))
            prompt = [{"type": "image_url", "image_url": {"url": color_image(rgb)}},
                      {"type": "text", "text": VISION_PROMPT}]
        code, result = request(
            namespace,
            "/v1/chat/completions",
            {
                "model": model["name"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 10 if measure else 8,
                "temperature": 0,
                "seed": 17,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert code == 200 and result["choices"], result
        if measure:
            text = result["choices"][0]["message"]["content"]
            assert correct(text, i, bool(args.prepared)), (i, text)
            answers[i] = text
        return result["usage"]["completion_tokens"]

    answers = [None] * 3
    timing = {}
    with concurrent.futures.ThreadPoolExecutor(3) as workers:
        counts = list(workers.map(chat, enumerate(ns)))
        completed = time.monotonic()
        if measure:
            first = answers.copy()
            warm_counts = list(workers.map(chat, enumerate(ns)))
            finished = time.monotonic()
            assert answers == first and counts == warm_counts
            timing = {
                **prep, "cpu_only": True, "model_sha256": (
                    VISION["files"][args.model.name]["sha256"] if args.prepared else SLM["sha256"]
                ), "warmup": not args.skip_warmup,
                "delay_ms": [args.delay_ms, args.delay_ms * 2],
                "load_s": round(loaded - started, 4), "cold_s": round(completed - started, 4),
                "warm_s": round(finished - completed, 4), "answers": answers,
                "first_load_bytes_sent": [m["sent_bytes"] for m in state["machines"] if not m["local"]],
            }
            if args.installed_wan:
                timing["wan_files"] = installed_client(processes[0])
    assert min(counts) > 0
    check_networks()
    visual = []
    if args.prepared:
        assert model["vision"]
        visual = [answer.strip().lower() for answer in answers]
    elif args.vision:
        assert model["vision"], "missing projector"
        for i, color in enumerate(COLORS):
            rgb = tuple(255 if j == i else 0 for j in range(3))
            body = {"model": model["name"], "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": color_image(rgb)}},
                {"type": "text", "text": VISION_PROMPT}
            ]}], "temperature": 0, "seed": 42, "cache_prompt": False, **chat_options(None, 64)}
            code, result = request(ns[i], "/v1/chat/completions", body)
            assert code == 200, result
            text = result["choices"][0]["message"]["content"].lower()
            assert re.findall(r"\b(?:red|blue|green)\b", text) == [color], (
                color, text, result["choices"][0].get("finish_reason"), result.get("usage")
            )
            visual.append(color)
    loss_s = interrupt(model)
    if args.drop_during_load:
        timing["stop_to_503_s"] = loss_s
    resumed = None
    if args.recover or args.auto_recover:
        _, elapsed = reconnect(model)
        timing.update(recovery="auto" if args.auto_recover else "manual", host_commands=0 if args.auto_recover else 2,
                      restart_to_ready_s=elapsed)
        check_networks()
        before = answers.copy()
        with concurrent.futures.ThreadPoolExecutor(3) as workers:
            after = list(workers.map(chat, enumerate(ns)))
        assert min(after) > 0 and answers == before
        if args.installed_wan:
            assert installed_client(processes[0]) == timing["wan_files"]
        timing["recovered_chats"] = after
        resumed = after[2]
    print(
        json.dumps(
            {
                "networks": 3,
                "loopback_only": True,
                "udp_only": True,
                "chats": counts,
                "visual": visual,
                "weight_bytes": model["plan"]["weight_bytes"],
                "budget_bytes": [s["memory_free"] for s in model["plan"]["stages"]],
                "lost_member_http": 503,
                "resumed_tokens": resumed,
                "layers": [s["layers"] for s in model["plan"]["stages"]],
                **timing,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/debug/tendril"))
    parser.add_argument("--delay-ms", type=int, default=2)
    parser.add_argument("--prepared", choices=("stock", "wan"),
                        help="prefetch the two LFM3-VL member ranges before network isolation")
    parser.add_argument("--verify-prepared", action="store_true",
                        help="repeat --prefetch at join with the public repository unreachable")
    parser.add_argument("--upload-mbps", type=int, help="shared host egress rate for --prepared, 20 to 200 Mbit/s")
    parser.add_argument("--max-memory", default="2GiB")
    parser.add_argument("--require-pooled", action="store_true",
                        help="assert that weights exceed each individual configured budget")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--recover", action="store_true", help="unload, rejoin, reload and chat again")
    recovery.add_argument("--auto-recover", action="store_true", help="restart one join and wait for automatic reload")
    parser.add_argument("--drop-during-load", choices=("join", "network"),
                        help="interrupt the first SmolLM2 upload by stopping a join or cutting its link")
    server = parser.add_mutually_exclusive_group()
    server.add_argument("--measure-server", type=Path, help="path to CPU llama-server for paired SmolLM2 trials")
    server.add_argument("--installed-wan", action="store_true", help="exercise tendril setup --wan")
    parser.add_argument("--skip-warmup", action="store_true", help="disable the dummy pass in a measured trial")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text-only", action="store_true")
    mode.add_argument("--vision", action="store_true", help="send a different color to each chat endpoint")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.drop_during_load and not ((args.auto_recover or args.recover) and (args.measure_server or args.installed_wan)):
        parser.error("--drop-during-load needs a measured SmolLM2 run with --recover or --auto-recover")
    if (args.prepared or args.verify_prepared or args.upload_mbps is not None) and not (
            args.prepared and args.installed_wan and args.vision and args.max_memory == "2GiB"
            and not (args.recover or args.auto_recover or args.require_pooled)
            and 20 <= (args.upload_mbps or 0) <= 200):
        parser.error("use --installed-wan --vision --prepared stock|wan --upload-mbps 20..200 with 2GiB")
    if args.skip_warmup and not args.measure_server:
        parser.error("--skip-warmup requires --measure-server")
    if not args.inner:
        os.execvp("unshare", ["unshare", "--user", "--map-root-user", "--", sys.executable, *sys.argv, "--inner"])
    args.binary, args.model = args.binary.resolve(strict=True), args.model.resolve(strict=True)
    if args.measure_server:
        args.measure_server = args.measure_server.resolve(strict=True)
    if (args.measure_server or args.installed_wan) and not args.prepared and (
            args.vision or digest(args.model) != SLM["sha256"]):
        parser.error("measure the pinned SmolLM2 text GGUF")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # Host logs can contain private control tokens and invitations.
        with contextlib.ExitStack() as stack:
            run(args, root, stack)


if __name__ == "__main__":
    main()

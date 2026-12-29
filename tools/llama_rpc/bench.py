"""Time client plugins against stock b13733 CPU peers behind a delayed link.

Linux only. Everything runs on this computer, in a disposable user and network
namespace. The kernel delays the RPC ports in both directions. HTTP requests to
llama-server are not delayed. Needs unshare, ip and tc, but no root.
"""

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from statistics import median

HTTP = 18099
RPC = 18100
PLUGIN = "libggml-rpc.so"
TEXT = """The history of the city begins with a small village near the river, where people repaired
boats and sold fish to travelers. A wooden bridge was built later, and the market soon moved to the
other side, because the ground was higher there and"""
# Every length gives a different batch size, and thus new tensor layouts.
PROMPTS = [" ".join(TEXT.split()[:n]) for n in (16, 9, 23, 6, 30, 12, 39, 19)]


def sh(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


class Link:
    """One netem queue per direction. Other loopback traffic is unaffected."""

    def __init__(self, peers, mbit):
        self.rate = ["rate", f"{mbit}mbit"] if mbit else []
        sh("ip", "link", "set", "lo", "up")
        bands = ["prio", "bands", "3", "priomap", *["0"] * 16]
        sh("tc", "qdisc", "add", "dev", "lo", "root", "handle", "1:", *bands)
        for band, field in (("2", "dport"), ("3", "sport")):
            sh("tc", "qdisc", "add", "dev", "lo", "parent", "1:" + band, "netem", "limit", "100000")
            for i in range(peers):
                match = ["match", "ip", field, str(RPC + i), "0xffff", "flowid", "1:" + band]
                sh("tc", "filter", "add", "dev", "lo", "parent", "1:", "protocol", "ip", "u32", *match)

    def delay(self, rtt):
        for band in "23":
            netem = ["netem", "delay", f"{rtt / 2}ms", *self.rate, "limit", "100000"]
            sh("tc", "qdisc", "change", "dev", "lo", "parent", "1:" + band, *netem)

    def sent(self):
        """Bytes toward and from the peers, with TCP/IP headers and acknowledgements."""
        stats = {q.get("parent"): q["bytes"] for q in json.loads(sh("tc", "-s", "-j", "qdisc", "show", "dev", "lo"))}
        return stats["1:2"], stats["1:3"]


class Turns:
    """Count switches from peer data to client data, at most one for each wait for a reply.

    Replies that arrive while later requests are still being sent also count, so
    this overstates the waits of a client that sends ahead.
    """

    def __init__(self, peers):
        self.ports = range(RPC, RPC + peers)
        self.count = 0
        self.last = "from"
        self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, socket.htons(0x0800))
        self.sock.bind(("lo", 0))
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        self.stop = threading.Event()
        self.sock.settimeout(0.25)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.sock.close()

    def run(self):
        while not self.stop.is_set():
            try:
                packet = self.sock.recv(128)
            except TimeoutError:
                continue
            if packet[9] != socket.IPPROTO_TCP:
                continue
            ip = (packet[0] & 15) * 4
            source, target = struct.unpack_from("!HH", packet, ip)
            size = struct.unpack_from("!H", packet, 2)[0]
            # Large loopback segments can report a zero length.
            if size and size <= ip + (packet[ip + 12] >> 4) * 4:
                continue  # An acknowledgement without data.
            if target in self.ports or source in self.ports:
                side = "to" if target in self.ports else "from"
                self.count += side == "to" and self.last == "from"
                self.last = side

    def check(self):
        if not self.thread.is_alive():
            raise RuntimeError("the packet counter exited early")
        _, dropped = struct.unpack("II", self.sock.getsockopt(263, 6, 8))  # SOL_PACKET, PACKET_STATISTICS
        if dropped:
            raise RuntimeError("the packet counter fell behind")


@contextlib.contextmanager
def process(args, log, engine, plugin=None):
    libraries = f"{plugin}:{engine}" if plugin else str(engine)
    env = {"PATH": os.defpath, "HOME": str(log.parent), "LD_LIBRARY_PATH": libraries}
    with log.open("wb") as out:
        child = subprocess.Popen([str(a) for a in args], env=env, stdout=out, stderr=out, stdin=subprocess.DEVNULL)
        try:
            yield child
        finally:
            child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def client(engine, libraries, folder):
    """Backends load from the directory of the executable, so link a private copy."""
    folder.mkdir()
    for f in engine.iterdir():
        if f.name not in {library.name for library in libraries}:
            # A symlinked executable would resolve back to the original directory.
            if f.name == "llama-server":
                (folder / f.name).write_bytes(f.read_bytes())
                (folder / f.name).chmod(0o755)
            else:
                (folder / f.name).symlink_to(f.resolve())
    for library in libraries:
        (folder / library.name).write_bytes(library.read_bytes())
    return folder


def ready(child, url, log):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError("process exited early:\n" + log.read_text(errors="replace")[-2000:])
        with contextlib.suppress(OSError):
            urllib.request.urlopen(url, timeout=5).close()
            return
        time.sleep(0.02)
    raise TimeoutError(url)


def complete(prompt, tokens, probs, turns):
    body = {"prompt": prompt, "n_predict": tokens, "temperature": 0, "seed": 1, "cache_prompt": False}
    body.update(ignore_eos=True, stream=True, return_tokens=True, n_probs=probs)
    req = urllib.request.Request(
        f"http://127.0.0.1:{HTTP}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    text, ids, scores, first = "", [], [], None
    turns_start = turns_first = turns.count
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("stop"):
                break
            if first is None:
                first, turns_first = time.perf_counter(), turns.count
            text += event["content"]
            ids += event.get("tokens", [])
            scores += event.get("completion_probabilities", [])
    end = time.perf_counter()
    if len(ids) != tokens or first is None:
        raise RuntimeError(f"expected {tokens} tokens, got {len(ids)}")
    if (len(scores) != tokens
            or any(entry.get("id") != token or len(entry.get("top_logprobs", [])) != probs
                   for entry, token in zip(scores, ids, strict=True))):
        raise RuntimeError("missing or misaligned token probabilities")

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]

    return {
        "first_ms": round((first - start) * 1000, 1),
        "decode_ms": round((end - first) * 1000 / (tokens - 1), 2),
        "total_ms": round((end - start) * 1000, 1),
        "first_turns": turns_first - turns_start,
        "turns": turns.count - turns_start,
        "load_average": os.getloadavg()[0],
        "text": text,
        "ids": digest(ids),
        "probs": digest(scores),
    }


def deployment(args, variant, order, root):
    link = Link(args.peers, args.mbit)
    folder = root / f"client-{order}"
    if variant in ("local", "release"):
        libraries = [args.engine / PLUGIN]
    else:
        # "wan-plugin" leaves out the patched main library.
        name = variant.removesuffix("-plugin")
        libraries = sorted((args.build / name).iterdir()) if name == variant else [args.build / name / PLUGIN]
    engine = client(args.engine, libraries, folder)
    endpoints = [f"127.0.0.1:{RPC + i}" for i in range(args.peers)]
    with contextlib.ExitStack() as stack:
        for i, endpoint in enumerate(endpoints):
            host, port = endpoint.split(":")
            cmd = [args.engine / "ggml-rpc-server", "-H", host, "-p", port, "-t", args.threads]
            stack.enter_context(process(cmd, root / f"peer-{order}-{i}.log", args.engine))
        # Connecting would occupy the server, which handles one client at a time.
        for _ in range(500):
            listening = sh("ss", "-Hltn")
            if all(e in listening for e in endpoints):
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("RPC startup")
        # Loading mostly uploads weights, which no variant changes. Keep it short.
        link.delay(min(args.rtt))
        cmd = [engine / "llama-server", "-m", args.model, "--host", "127.0.0.1", "--port", HTTP, "-np", "1"]
        cmd += ["-c", args.context, "-t", args.threads, "--fit", "off", "--no-webui"]
        if variant == "local":
            cmd += ["-ngl", "0"]
        else:
            cmd += ["--rpc", ",".join(endpoints), "-ngl", args.ngl]
            if args.tensor_split:
                cmd += ["--tensor-split", args.tensor_split]
        cmd += args.server_args.split()
        log = root / f"server-{order}.log"
        start = time.perf_counter()
        server = stack.enter_context(process(cmd, log, engine))
        ready(server, f"http://127.0.0.1:{HTTP}/health", log)
        load = time.perf_counter() - start
        maps = Path(f"/proc/{server.pid}/maps").read_text()
        if not all(str(engine / library.name) in maps for library in libraries):
            raise RuntimeError("the libraries under test were not loaded")
        flash = [x for x in log.read_text(errors="replace").splitlines() if "Flash Attention" in x]
        base = {
            "variant": variant,
            "order": order,
            "libraries": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in libraries},
            "flash_disabled": any("disabled" in x for x in flash),
            "command": " ".join(c.name if isinstance(c, Path) else str(c) for c in cmd),
        }
        rows = [dict(base, phase="load", rtt=min(args.rtt), total_ms=round(load * 1000, 1))]

        def request(phase, prompt, rtt, rep):
            link.delay(rtt)
            before = link.sent()
            row = complete(PROMPTS[prompt], args.tokens, args.probs, turns)
            up, down = (b - a for a, b in zip(before, link.sent()))
            rows.append(dict(base, phase=phase, prompt=prompt, rtt=rtt, rep=rep, up=up, down=down, **row))

        turns = Turns(args.peers)
        stack.callback(turns.close)

        request("cold", 0, max(args.rtt), 0)
        # Ordinary chats rarely repeat a batch size, so this is the common case.
        for prompt in range(1, args.prompts):
            request("new", prompt, max(args.rtt), 0)
        for rep in range(args.repeat):
            for prompt in range(min(2, args.prompts)):
                for rtt in args.rtt if (rep + prompt) % 2 else args.rtt[::-1]:
                    request("warm", prompt, rtt, rep)
        turns.check()
        return rows


def summarize(rows):
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    base = variants[0]
    out = []

    def pick(variant, phase, rtt):
        return [r for r in rows if (r["variant"], r["phase"], r["rtt"]) == (variant, phase, rtt)]

    keys = dict.fromkeys((r["phase"], r["rtt"]) for r in rows)
    for phase, rtt in sorted(keys, key=lambda k: (["load", "cold", "new", "warm"].index(k[0]), k[1])):
        for v in variants:
            group = pick(v, phase, rtt)
            row = {"phase": phase, "rtt": rtt, "variant": v, "n": len(group)}
            for field in ("first_ms", "decode_ms", "total_ms", "first_turns", "turns", "up", "down", "load_average"):
                if field in group[0]:
                    row[field] = round(median(r[field] for r in group), 1)
            if v != base:
                # Pair the same request in the matching deployments, then report the median and worst.
                for field in ("first_ms", "total_ms"):
                    if field in row:
                        pairs = zip(pick(base, phase, rtt), group, strict=True)
                        saved = [100 * (1 - b[field] / a[field]) for a, b in pairs]
                        name = field.replace("ms", "saved")
                        row.update({name: round(median(saved), 1), name + "_worst": round(min(saved), 1)})
            out.append(row)
    answers = {}
    for r in rows:
        if r["phase"] != "load":
            answers.setdefault(r["prompt"], {}).setdefault(r["variant"], set()).add((r["ids"], r["probs"]))
    for v in variants:
        same = [p for p in answers.values() if len(p[v]) == 1 and p[v] == p[base]]
        tokens = [p for p in answers.values() if len({i for i, _ in p[v] | p[base]}) == 1]
        flash = any(r["flash_disabled"] for r in rows if r["variant"] == v)
        out.append(
            {"phase": "output", "variant": v, "prompts": len(answers), "same_tokens": len(tokens),
             "same_probabilities": len(same), "flash_attention_disabled": flash}
        )  # fmt: skip
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, help="summarize an existing JSONL and exit")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--engine", type=Path, help="extracted b13733 CPU release")
    parser.add_argument("--build", type=Path, help="output directory of build.sh")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, help="new JSONL file")
    parser.add_argument("--variants", default="batched,wan", help="also stock, wan-plugin, release or local. First is the base")
    parser.add_argument("--ngl", type=int, default=99, help="layers on the peers, plus one for the output")
    parser.add_argument("--peers", type=int, default=1)
    parser.add_argument("--tensor-split", help="layers per peer")
    parser.add_argument("--rtt", type=float, nargs="+", default=[10, 60], help="added round trips in ms")
    parser.add_argument("--mbit", type=float, help="limit each direction, shared by all peers")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--prompts", type=int, default=5, choices=range(1, len(PROMPTS) + 1))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--once", action="store_true", help="skip the reversed pass, to compare outputs only")
    parser.add_argument("--probs", type=int, default=5, help="top probabilities to compare")
    parser.add_argument("--server-args", default="", help="more llama-server arguments, as one string")
    args = parser.parse_args()
    if args.report:
        rows = [json.loads(line) for line in args.report.read_text().splitlines()]
    else:
        if not all((args.engine, args.build, args.model, args.out)):
            parser.error("provide --engine, --build, --model and --out, or use --report")
        names = args.variants.split(",")
        if len(set(names)) != len(names) or set(names) - {"batched", "stock", "wan", "wan-plugin", "local", "release"}:
            parser.error("unknown or repeated client variant")
        if args.tokens < 2 or min(args.probs, args.threads, args.context, args.repeat, args.peers) < 1:
            parser.error("need at least two tokens and positive counts")
        if not all(math.isfinite(rtt) and rtt >= 0 for rtt in args.rtt) or len(set(args.rtt)) != len(args.rtt):
            parser.error("expected distinct nonnegative RTTs")
        if args.mbit is not None and not (math.isfinite(args.mbit) and args.mbit > 0):
            parser.error("expected a positive bandwidth")
        for name in ("engine", "build", "model", "out"):
            setattr(args, name, getattr(args, name).resolve())
        if not args.inner:
            os.execvp("unshare", ["unshare", "--user", "--map-root-user", "--", sys.executable, *sys.argv, "--inner"])
        # Always create a fresh network namespace before running tc, even if
        # someone supplied the internal flag by hand.
        net = os.stat("/proc/self/ns/net").st_ino
        if ctypes.CDLL(None).unshare(0x40000000) or os.stat("/proc/self/ns/net").st_ino == net:
            raise RuntimeError("refusing to configure the host network")
        # Stop the servers and remove their files when a timeout ends this process.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
        rows = []
        with args.out.open("x") as out, tempfile.TemporaryDirectory() as tmp:
            # Reversing the second pass cancels slow drifts, such as a warming CPU.
            for order, variant in enumerate(names + (names[::-1] if not args.once else [])):
                for row in run_isolated(args, variant, order, Path(tmp)):
                    rows.append(row)
                    print(json.dumps(row), file=out, flush=True)
                print("finished", variant, file=sys.stderr, flush=True)
    for row in summarize(rows):
        print(json.dumps(row))


def run_isolated(args, variant, order, root):
    try:
        return deployment(args, variant, order, root)
    finally:
        subprocess.run(["tc", "qdisc", "del", "dev", "lo", "root"], capture_output=True, check=False)


if __name__ == "__main__":
    main()

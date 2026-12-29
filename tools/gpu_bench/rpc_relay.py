"""Loopback-only delay line for rpc_latency.py. Keep payloads out of the trace."""

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


async def pipe(src, dst, side, root, trace):
    # Schedule by arrival time. A sleep per chunk would throttle large transfers
    # in proportion to the number of socket reads, even within a single write.
    queue = asyncio.Queue(maxsize=64)

    async def receive():
        while True:
            data = await src.read(65536)
            now = time.perf_counter()
            rtt_ms = int((root / "rtt").read_text())
            await queue.put((data, now, rtt_ms))
            if not data:
                break

    reader = asyncio.create_task(receive())
    try:
        while True:
            data, arrival, rtt_ms = await queue.get()
            if not data:
                break
            delay = arrival + rtt_ms / 2000 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            dst.write(data)
            now = time.perf_counter()
            if (root / "recording").exists():
                print(side, len(data), round((now - arrival) * 1e6), now, file=trace)
            await dst.drain()
    finally:
        reader.cancel()
        dst.close()


async def relay(proc, inner, outer, root, trace):
    async def bridge(reader, writer):
        try:
            rx, tx = await asyncio.open_connection("127.0.0.1", inner)
            await asyncio.gather(pipe(reader, tx, "to", root, trace), pipe(rx, writer, "from", root, trace))
        except OSError:
            pass  # Includes the short-lived readiness probes.
        finally:
            writer.close()

    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError("RPC process exited early")
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", inner)
            writer.close()
            break
        except OSError:
            await asyncio.sleep(0.02)
    else:
        raise TimeoutError("RPC startup")
    async with await asyncio.start_server(bridge, "127.0.0.1", outer):
        while proc.poll() is None:
            await asyncio.sleep(0.2)


def main(args):
    root = Path(os.environ["TRIAL"])
    server = os.environ["REAL_RPC"]
    # The RPC peer always uses its original release libraries. Only the
    # process running llama-server may use the plugin under test.
    os.environ["LD_LIBRARY_PATH"] = str(Path(server).parent)
    if "-p" not in args:
        os.execv(server, [server, *args])
    if args[args.index("-H") + 1] != "127.0.0.1":
        raise ValueError("expected a loopback RPC server")
    index = args.index("-p") + 1
    outer = int(args[index])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        inner = sock.getsockname()[1]
    args[index] = str(inner)
    with (root / "trace").open("x", buffering=1) as trace:
        proc = subprocess.Popen([server, *args])
        try:
            (root / "peer-pid").write_text(str(proc.pid))
            asyncio.run(relay(proc, inner, outer, root, trace))
        finally:
            if proc.poll() is None:
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(4)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main(sys.argv[1:])

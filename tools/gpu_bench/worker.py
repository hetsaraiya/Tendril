"""Reproducible llama.cpp controls for Tendril. Only localhost is used for inference."""
import argparse
import base64
import concurrent.futures
import contextlib
import hashlib
import json
import lzma
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from itertools import permutations
from pathlib import Path

# bundle.py fills this in when a provider accepts only a single Python file.
EMBEDDED = None
BINARIES = {}
SAVE_OUTPUT = False
MANIFEST = EMBEDDED or json.loads(Path(__file__).with_name("models.json").read_text())
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FRONTENDS = set()
DRAFTS = {v: (d, n) for d in MANIFEST["drafts"].values() for v, n in d["variants"].items()}
POOLED = {"pooled", "affinity"}

PROMPTS = [
    "Explain why the daytime sky is blue and the sunset is red. Be precise.\nAnswer:",
    "Write a concise Python function for merging two sorted lists.\nAnswer:",
    "A library lends 8 of its 23 novels and buys 5 more. Explain the calculation.\nAnswer:",
    "List four practical ways to reduce latency in an inference service.\nAnswer:",
    "Write a paragraph about an engineer preparing a telescope for a clear night.\nAnswer:",
    "Explain how to check a triangle for a right angle using three side lengths.\nAnswer:",
]


def emit(kind, **record):
    line = json.dumps({"kind": kind, **record}, separators=(",", ":"))
    if SAVE_OUTPUT:
        with open("results.jsonl", "a", encoding="utf-8") as out:
            print(line, file=out)
    print("TENDRIL " + line, flush=True)


def provenance(models, context=2048):
    """Identify every pinned file, including the image projector and engine."""
    spec = {"llama": MANIFEST["llama"], "models": {k: MANIFEST["models"][k] for k in models}}
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "context": context,
            "revisions": {k: v["revision"] for k, v in spec["models"].items()}}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ranged_download(url, tmp, size):
    """Fetch large shards with bounded concurrency. Retry only failed spans."""
    chunk = 1 << 30
    with tmp.open("wb") as f:
        f.truncate(size)

    def span(start):
        end = min(start + chunk, size) - 1
        for attempt in range(3):
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "tendril-bench/1"})
            try:
                with urllib.request.urlopen(req, timeout=75) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("server does not support ranges")
                    with tmp.open("r+b") as f:
                        f.seek(start)
                        shutil.copyfileobj(response, f, 4 << 20)
                        if f.tell() != end + 1:
                            raise OSError("incomplete range")
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(span, range(0, size, chunk)))


def fetch(root, url, name, info):
    """Never run or load a file until its pinned digest matches."""
    dst = root / name
    if dst.is_file() and dst.stat().st_size == info["bytes"] and digest(dst) == info["sha256"]:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    emit("fetch", file=name, size=info["bytes"])
    start = time.monotonic()
    if info["bytes"] > 6 << 30:
        try:
            ranged_download(url, tmp, info["bytes"])
            if tmp.stat().st_size != info["bytes"] or digest(tmp) != info["sha256"]:
                raise ValueError("size or hash mismatch")
            tmp.replace(dst)
            emit("fetched", file=name, seconds=round(time.monotonic() - start, 2))
            return dst
        except (OSError, ValueError) as exc:
            tmp.unlink(missing_ok=True)
            emit("range_fallback", file=name, code=getattr(exc, "code", type(exc).__name__))
    for attempt in range(3):
        try:
            offset = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "tendril-bench/1"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=75) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("unexpected range")
                else:
                    offset = 0
                with tmp.open("ab" if offset else "wb") as f:
                    shutil.copyfileobj(response, f, 4 << 20)
            if tmp.stat().st_size != info["bytes"] or digest(tmp) != info["sha256"]:
                tmp.unlink()
                raise ValueError("size or hash mismatch")
            tmp.replace(dst)
            emit("fetched", file=name, seconds=round(time.monotonic() - start, 2))
            return dst
        except (OSError, ValueError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                tmp.unlink(missing_ok=True)
            emit("download_error", file=name, code=getattr(exc, "code", type(exc).__name__))
            if attempt == 2:
                raise RuntimeError("failed to verify " + name) from None
            time.sleep(attempt + 1)


def install_engine(root):
    release = MANIFEST["llama"]
    bindir = root / "bin"
    bindir.mkdir(exist_ok=True)
    libs = [p for p in ("/usr/local/cuda/lib64", "/usr/local/cuda-12.8/lib64") if Path(p).is_dir()]
    for prefix in ["llama-", "cudart-llama-"]:
        name = prefix + release["tag"] + "-bin-ubuntu-cuda-12.8-x64.tar.gz"
        archive = fetch(root, f"https://github.com/ggml-org/llama.cpp/releases/download/{release['tag']}/{name}",
                        name, release["files"][name])
        with tarfile.open(archive) as tf:
            tf.extractall(bindir, filter="data")
        server = next(bindir.rglob("llama-server"))
        libdirs = sorted({str(p.parent) for p in bindir.rglob("*.so*")})
        os.environ["LD_LIBRARY_PATH"] = ":".join(libdirs + libs + [os.environ.get("LD_LIBRARY_PATH", "")])
        os.environ["PATH"] = str(server.parent) + ":" + os.environ["PATH"]
        probe = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, timeout=60,
                               check=False)
        msg = probe.stdout + probe.stderr
        devices = [s.strip() for s in msg.splitlines() if re.search(r"^\s*CUDA\d+:", s)]
        emit("devices", available=devices, rc=probe.returncode, detail=msg[-800:] if not devices else "")
        if devices:
            return server, len(devices)
        if "GLIBC_" in msg or "GLIBCXX_" in msg:
            break
    raise RuntimeError("no CUDA devices visible to llama.cpp")


def weights(root, key, vision):
    spec = MANIFEST["models"][key]
    d = root / key
    d.mkdir(exist_ok=True)
    files = [(name, info) for name, info in spec["files"].items()
             if vision or not name.startswith("mmproj")]
    needed = sum(info["bytes"] for name, info in files if not (d / name).exists())
    if shutil.disk_usage(d).free < needed + (512 << 20):
        raise RuntimeError("insufficient disk for " + key)
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(lambda pair: fetch(d, url + pair[0], *pair), files))
    main = min(p for p in paths if not p.name.startswith("mmproj"))
    projector = next((p for p in paths if p.name.startswith("mmproj")), None)
    return main, projector


def gpus():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                                   "--format=csv,noheader,nounits"], text=True, timeout=15)
    return [{"name": name, "total": int(total), "used": int(used), "driver": driver}
            for name, total, used, driver in (s.split(", ") for s in raw.strip().splitlines())]


def post(port, endpoint, data, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{endpoint}", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    return OPENER.open(req, timeout=timeout)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def launched(cmd, health, log, timeout=240, env=None, graceful=False):
    with log.open("wb") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=out, env=env)
        try:
            until = time.monotonic() + timeout
            while time.monotonic() < until and p.poll() is None:
                try:
                    with OPENER.open(health, timeout=2) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"service failed to start (exit {p.poll()})")
            yield p
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT if graceful else signal.SIGTERM)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def complete(port, prompt, tokens, timeout=120):
    query = {"prompt": prompt, "n_predict": tokens, "temperature": 0, "seed": 42,
             "ignore_eos": True, "cache_prompt": False, "stream": True, "return_tokens": True}
    endpoint = "completion"
    if port in FRONTENDS:
        endpoint = "v1/completions"
        query.update(model="test", max_tokens=tokens, stream_options={"include_usage": True})
    start = time.perf_counter()
    first = None
    text, ids, timings = [], [], None
    with post(port, endpoint, query, timeout=timeout) as r:
        for raw in r:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            event = json.loads(raw[6:])
            if event.get("choices"):
                event["content"] = event["choices"][0].get("text", "")
            if event.get("content") or event.get("tokens"):
                if first is None:
                    first = time.perf_counter()
                text.append(event.get("content", ""))
                ids.extend(event.get("tokens", []))
            if event.get("timings"):
                timings = event["timings"]
    end = time.perf_counter()
    if not first or not timings or timings.get("predicted_n") != tokens or not "".join(text):
        raise ValueError("incomplete generation")
    return {"tokens": tokens, "decode_tps": round(timings["predicted_per_second"], 3),
            "prefill_n": timings["prompt_n"], "ttft_ms": round((first - start) * 1000, 2),
            "elapsed_ms": round((end - start) * 1000, 2),
            "digest": hashlib.sha256("".join(text).encode()).hexdigest(),
            "token_digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest() if len(ids)==tokens else None,
            "drafted": timings.get("draft_n", 0), "accepted": timings.get("draft_n_accepted", 0)}


COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}


def png_data(size, pixels):
    """Encode RGB scanlines with a leading zero filter byte on each row."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def color_image(rgb, right=None):
    # Counterfactual inputs with the same question and no color label in the input.
    size = 336
    return png_data(size, (b"\0" + bytes(rgb) * (size // 2) + bytes(right or rgb) * (size // 2)) * size)


def chat_options(effort, limit):
    # Some models support an off switch, others require an explicit effort.
    if effort:
        return {"max_tokens": 256, "chat_template_kwargs": {"reasoning_effort": effort}}
    return {"max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False}}


def visual(port, label, rgb, right=None, side=None, effort=None):
    target = f"the {side} half of this image" if side else "this image"
    req = {"model": "test", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": color_image(rgb, right)}},
        {"type": "text", "text": f"Which solid color fills {target}? Reply with one word: red, green or blue."}]}],
           "temperature": 0, "seed": 42, "cache_prompt": False, **chat_options(effort, 64)}
    start = time.perf_counter()
    with post(port, "v1/chat/completions", req, timeout=300) as res:
        result = json.load(res)
    answer = (result["choices"][0]["message"].get("content") or "").lower().strip()
    found = re.findall(r"\b(?:red|blue|green)\b", answer)
    return {"expected": label, "colors": found, "correct": found == [label],
            "elapsed_ms": round(1000 * (time.perf_counter() - start), 2),
            "finish": result["choices"][0].get("finish_reason"), "nonempty": bool(answer),
            "prompt_n": result["usage"]["prompt_tokens"]}


QA = [
    ("What is 18 + 27? Reply with the number only.", "45"),
    ("Copy the last code from this list: K12, R81, B04. Output only the code.", "b04"),
    ("What is the capital of Japan? Answer in one word.", "tokyo"),
    ("What is the next integer in this sequence: 3, 6, 9, 12? Reply with the integer only.", "15"),
    ("Translate the English word 'blue' into French. Reply with one word.", "bleu"),
    ("Which is larger, 205 or 152? Answer with just the number.", "205"),
]


def matches(text, expected):
    return text.strip().strip("*.! `\n").lower() == expected


def answer(port, question, effort, limit=48, *, timeout=120):
    prompt, expected = question
    data = {"model": "test", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "cache_prompt": False, **chat_options(effort, limit)}
    with post(port, "v1/chat/completions", data, timeout=timeout) as r:
        choice = json.load(r)["choices"][0]
    text = choice["message"].get("content") or ""
    return (matches(text, expected), hashlib.sha256(text.encode()).hexdigest(),
            choice.get("finish_reason"), bool(text.strip()))


def batch_checks(ports, width, effort):
    questions = QA + [
        ("Return only the fourth letter of the English alphabet.", "d"),
        ("Which word is longer: lake or mountain? Reply with that word only.", "mountain"),
        ("Reply with the number only. How many minutes are in two hours?", "120"),
        ("Copy the word immediately before 'moon' in 'red silver moon'. One word only.", "silver"),
        ("What is 7 multiplied by 9? Return only the integer.", "63"),
        ("Which is smallest: 30, 50, 2, 40? Reply with the number only.", "2"),
    ]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
        for off in range(0, len(questions), width):
            jobs = [pool.submit(answer, ports[i % len(ports)], q, effort)
                    for i, q in enumerate(questions[off:off+width])]
            results.extend(j.result() for j in jobs)
    emit("batch_quality", width=width, scores=[x[0] for x in results], digests=[x[1] for x in results],
         finish=[x[2] for x in results], nonempty=sum(x[3] for x in results))


def task_set(vision):
    """Six waves of text and optionally three waves of image questions."""
    for i in range(6):
        a, b = 13 + 3*i, 4 + i
        yield (f"A tray holds {a} pears. I sell {b} and put back 3. How many remain? Just the number.",
               str(a - b + 3))
        yield (f"Run this Python mentally: print(sum([{b}, {a}, 6, 10][1::2])). Output the integer only.",
               str(a + 10))
        codes = [f"R{21+i}", f"K{53-i}", f"Q{40+i}"]
        table = f"name,id\nAda,{codes[0]}\nLin,{codes[1]}\nSam,{codes[2]}"
        yield (f"Look up {['Ada', 'Lin', 'Sam'][i%3]} in this CSV. Reply with the ID only.\n{table}",
               codes[i%3].lower())
        yield (f"Order {b}, {a}, {a-b}, 50 and {b-1} numerically. Give only the middle value.", str(a-b))
    if vision:
        # Vary count and location independently. No filenames, text or metadata
        # identify how many squares are present in a given PNG.
        for i, n in enumerate((2, 4, 1, 3, 4, 2, 3, 1, 3, 1, 4, 2)):
            occupied = {(i+j) % 4 for j in range(n)}
            pixels = bytearray()
            for y in range(336):
                pixels.append(0)
                for x in range(336):
                    cell = 2 * (y // 168) + x // 168
                    inside = cell in occupied and 34 <= x % 168 < 134 and 34 <= y % 168 < 134
                    pixels.extend(b"\x12\x12\x12" if inside else b"\xff\xff\xff")
            yield ([{"type": "image_url", "image_url": {"url": png_data(336, pixels)}},
                    {"type": "text", "text": "How many black squares are shown? Return only the digit."}], str(n))


def scored_workload(ports, vision, effort, audit=False):
    # Measure end-to-end useful answers per second, including natural stops.
    # Build all test fixtures outside the timed region.
    tasks = list(task_set(vision))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for off in range(0, len(tasks), 4):
            t0 = time.perf_counter()
            jobs = [pool.submit(answer, ports[i % len(ports)], q, effort)
                    for i, q in enumerate(tasks[off:off+4])]
            results = [j.result() for j in jobs]
            elapsed = time.perf_counter() - t0
            emit("scored", group="text" if off < 24 else "count", wave=off//4,
                 ms=round(elapsed*1000, 2), scores=[x[0] for x in results],
                 digests=[x[1] for x in results], nonempty=sum(x[3] for x in results),
                 finish=[x[2] for x in results])
        # Keep prompts, decoding, concurrency and chat template unchanged.
        # Run the entire set again so the long cap cannot select only failures.
        if audit:
            for off in range(0, 24, 4):
                jobs = [pool.submit(answer, ports[i % len(ports)], q, effort, 256)
                        for i, q in enumerate(tasks[off:off+4])]
                results = [j.result() for j in jobs]
                emit("long_answers", wave=off//4, scores=[x[0] for x in results],
                     digests=[x[1] for x in results], nonempty=sum(x[3] for x in results),
                     finish=[x[2] for x in results])


def holdout_tasks(vision):
    """Separate, single-request examples with known answers and natural stops."""
    for i in range(8):
        units, size, sold = 9 + i, 6 + i % 3, 13 + 2*i
        math_prompt = (f"I have {units} unopened boxes of {size} pens. I sell {sold} pens in total. "
                       "How many pens are left? Return only the number.")
        yield "math", (math_prompt, str(units * size - sold))
        items = [11 + i, 3 + i, 17 - i, 5, 16, 2*i]
        code_prompt = ("What does this Python code print? Return just the number.\n"
                       f"xs = {items}\nprint(sum(x for x in xs if x % 2 == 0))")
        yield "code", (code_prompt, str(sum(x for x in items if x % 2 == 0)))
        labels = [f"m{(173*j + 11*i + 89) % 997:03}" for j in range(14)]
        output = " ".join(labels)
        yield "copy", ("Repeat the following identifiers in the original order. "
                       "Separate them by single spaces. No other text.\n" + output, output)
        rows = [f"bay-{j:02}=v{(41*j + 71*i + 13) % 1013:04}" for j in range(64)]
        key, value = rows[(31*i+9) % len(rows)].split("=")
        yield "lookup", ("\n".join(rows) + f"\nWhat is the value for {key}? Output only the value.", value)
    if vision:
        # Two independent axes and four different colors in each image.
        colors = [*COLORS, "yellow"]
        rgb = {**COLORS, "yellow": (255, 255, 0)}
        for i in range(8):
            shift = (i + i//4) % 4
            names = colors[shift:] + colors[:shift]
            quadrant = i % 4
            pixels = b"".join((b"\0" + bytes(rgb[names[j]]) * 168 + bytes(rgb[names[j+1]]) * 168) * 168
                              for j in (0, 2))
            side = ("top left", "top right", "bottom left", "bottom right")[quadrant]
            yield "quadrant", ([{"type": "image_url", "image_url": {"url": png_data(336, pixels)}},
                                {"type": "text", "text": f"What color is in the {side} quadrant? "
                                 "Reply with one word, red, blue, yellow or green."}], names[quadrant])


def measure_holdout(ports, vision, effort, paired=False):
    tasks = list(holdout_tasks(vision))
    for index, (group, task) in enumerate(tasks):
        start = time.perf_counter()
        correct, sha, finish, nonempty = answer(ports[0], task, effort, 128)
        emit("holdout", index=index, group=group, correct=correct, digest=sha, finish=finish, nonempty=nonempty,
             ms=round((time.perf_counter()-start)*1000, 2))
    if paired:
        # Submit the exact same inputs, two at a time, after the isolated
        # reference. Include the slower response in the wall time for each pair.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(0, len(tasks), 2):
                start = time.perf_counter()
                jobs = [pool.submit(answer, ports[j % len(ports)], tasks[i+j][1], effort, 128)
                        for j in range(2)]
                values = [job.result() for job in jobs]
                emit("paired", index=i, scores=[x[0] for x in values], digests=[x[1] for x in values],
                     finish=[x[2] for x in values], nonempty=sum(x[3] for x in values),
                     ms=round((time.perf_counter()-start)*1000, 2))


def cache_dialogue(index):
    """A fresh table for every conversation. Ask about two different rows."""
    table = [f"bay-{j:03}=v{(3517*j + 1831*index + 373) % 10000:04}" for j in range(128)]
    for turn, row in enumerate(((23*index + 17) % 128, (23*index + 74) % 128)):
        key, expected = table[row].split("=")
        context = "" if turn else f"Inventory {index}\n" + "\n".join(table) + "\n"
        yield context + f"What is the value for {key}? Return just the value.", expected


def image_dialogue(index):
    """Two distinct questions about a new image, including it in the replayed history."""
    palette = {**COLORS, "yellow": (255, 255, 0)}
    colors = list(permutations(palette))[(7*index + 5) % 24]
    locations = ("top left", "top right", "bottom left", "bottom right")
    pixels = bytearray()
    for y in range(336):
        pixels.append(0)
        for x in range(336):
            q = 2*(y//168) + x//168
            inside = (x % 168 - 84)**2 + (y % 168 - 84)**2 <= 58**2
            pixels.extend(palette[colors[q]] if inside else (255, 255, 255))
    first = index % 4
    question = "What color is the {} circle? Reply with just the color name."
    yield ([{"type": "image_url", "image_url": {"url": png_data(336, pixels)}},
            {"type": "text", "text": question.format(locations[first])}], colors[first])
    yield question.format(locations[3-first]), colors[3-first]


def cache_pairs(port, samples, keyed, *, images=False):
    """Replay actual assistant replies. Hash inputs too, so unequal histories cannot pass."""
    kind = "image_dialogue" if images else "dialogue"
    for index in range(samples):
        messages = []
        tasks = image_dialogue(index) if images else cache_dialogue(index)
        for turn, (prompt, expected) in enumerate(tasks):
            messages.append({"role": "user", "content": prompt})
            data = {"model": "test", "messages": messages, "temperature": 0, "seed": 42,
                    "cache_prompt": True, **chat_options(None, 48)}
            if keyed:
                data["prompt_cache_key"] = f"circles-{index}" if images else f"inventory-{index}"
            fingerprint = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            start = time.perf_counter()
            with post(port, "v1/chat/completions", data) as reply:
                result = json.load(reply)
            ms = round((time.perf_counter() - start) * 1000, 2)
            choice, timing = result["choices"][0], result["timings"]
            content = choice["message"].get("content") or ""
            messages.append({"role": "assistant", "content": content})
            emit(kind, index=index, turn=turn, keyed=keyed, input_sha256=fingerprint,
                 digest=hashlib.sha256(content.encode()).hexdigest(), finish=choice.get("finish_reason"),
                 correct=matches(content, expected), nonempty=bool(content.strip()),
                 cached=timing["cache_n"], processed=timing["prompt_n"], generated=timing["predicted_n"],
                 prompt_tokens=result["usage"]["prompt_tokens"], ms=ms)


def cli_turns(binary, port, keyed):
    """Exercise the actual streaming client independently of the scored dialogues."""
    cmd = [str(binary), "bench", "--url", f"http://127.0.0.1:{port}", "--json", "--runs", "1",
           "--concurrency", "1", "--prompt-tokens", "1024", "--output-tokens", "16", "--turns", "2"]
    if not keyed:
        cmd.append("--rotate-replicas")
    result = subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    report = json.loads(result.stdout)
    if len(report["rows"]) != 1 or report["rows"][0]["errors"] or report["rows"][0]["requests"] != 1:
        raise RuntimeError("CLI throughput control failed")
    if len(report["conversation"]) != 2:
        raise RuntimeError("CLI conversation incomplete")
    for item in report["conversation"]:
        emit("cli_turn", **{k: item[k] for k in (
            "turn", "routing", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_ms", "total_ms")})


def inventory_question(index):
    """Unique tables with retrieval targets spread across the prompt."""
    row = (17, 407, 799, 1155)[index]
    table = [f"bay-{j:03}=v{(3517*j + 1831*index + 373) % 10000:04}" for j in range(1200)]
    key, answer = table[row].split("=")
    text = f"Inventory {index}\n" + "\n".join(table) + f"\nWhat is the value for {key}? Return just the value."
    return text, answer


def long_context(port):
    """Submit four long requests together and sample whole-device memory while they run."""
    def lookup(index):
        prompt, expected = inventory_question(index)
        body = dict(model="test", messages=[{"role": "user", "content": prompt}], seed=42,
                    temperature=0, cache_prompt=False, **chat_options(None, 48))
        start = time.perf_counter()
        with post(port, "v1/chat/completions", body, timeout=360) as response:
            result = json.load(response)
        choice, timing = result["choices"][0], result["timings"]
        text = choice["message"].get("content") or ""
        return {"index": index, "input_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "digest": hashlib.sha256(text.encode()).hexdigest(), "correct": matches(text, expected),
                "nonempty": bool(text.strip()), "finish": choice["finish_reason"],
                "prompt_tokens": result["usage"]["prompt_tokens"], "cached": timing["cache_n"],
                "processed": timing["prompt_n"], "generated": timing["predicted_n"],
                "ms": round((time.perf_counter()-start)*1000, 2)}

    peak = [0] * len(gpus())
    count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        start = time.perf_counter()
        pending = [pool.submit(lookup, i) for i in range(4)]
        while True:
            peak = [max(high, gpu["used"]) for high, gpu in zip(peak, gpus(), strict=True)]
            count += 1
            if not concurrent.futures.wait(pending, timeout=0.5).not_done:
                break
        rows = [task.result() for task in pending]
    emit("long_context", requests=rows, peak_used_mib=peak, polls=count,
         wall_ms=round((time.perf_counter()-start)*1000, 2))


def workloads(ports, samples, tokens, concurrency, projector, extended=False, effort=None, scored=False,
              audit=False, holdout=False, paired=False):
    for port in ports:
        # Loading weights can precede CUDA kernel compilation. A cold
        # container can take minutes to answer its first request.
        emit("warming", phase="text")
        warmup = complete(port, "The capital of Finland is", 12, timeout=480)
        emit("warmed", elapsed_ms=warmup["elapsed_ms"], ttft_ms=warmup["ttft_ms"])
        # The chat template can exercise different CUDA kernels from raw
        # completion. Record its first response separately as well.
        results = []
        for i, question in enumerate(QA):
            emit("warming", phase="chat", index=i)
            start = time.monotonic()
            results.append(answer(port, question, effort, timeout=480))
            emit("chat_ready", index=i, elapsed_ms=round(1000 * (time.monotonic() - start), 2))
        emit("quality", scores=[x[0] for x in results], finish=[x[2] for x in results],
             nonempty=sum(x[3] for x in results))
    if projector:
        emit("warming", phase="vision")
        for label in ("red", "blue", "green"):
            emit("image", **visual(ports[0], label, COLORS[label], effort=effort))
        if extended:
            for left, right in [("blue", "red"), ("green", "blue"), ("red", "green")]:
                for side, target in [("left", left), ("right", right)]:
                    emit("spatial", side=side, **visual(ports[0], target, COLORS[left], COLORS[right], side, effort))
    if extended:
        batch_checks(ports, max(concurrency), effort)
    for width in concurrency:
        with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
            for i in range(samples):
                start = time.perf_counter()
                jobs = [pool.submit(complete, ports[j % len(ports)], PROMPTS[(i+j) % len(PROMPTS)], tokens)
                        for j in range(width)]
                outputs = [j.result() for j in jobs]
                secs = time.perf_counter() - start
                emit("sample", width=width, trial=i, outputs=outputs, tps=round(width*tokens/secs, 3))
    if scored:
        scored_workload(ports, bool(projector), effort, audit)
    if holdout:
        measure_holdout(ports, bool(projector), effort, paired)


def control(port, path, token, payload=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
    with OPENER.open(req, timeout=90) as r:
        return json.load(r)


def offload_logs(root):
    lines = []
    for log in sorted(root.glob("engine-*.log")):
        lines += [line.strip()[:220] for line in log.read_text(errors="replace").splitlines()
                  if re.search(r"offloaded \d+/|(?:RPC|CUDA)\S*.*(?:model|KV|compute|recurrent).*buffer size|lazy.*tensor", line)]
    return lines


def check_failover(root, server, frontend, port, token):
    """Stop one of this benchmark's two children, then check new requests."""
    logs = sorted(root.glob("engine-*.log"))
    if len(logs) != 2:
        raise RuntimeError("expected two local server processes")
    pid = int(logs[0].stem.split("-")[1])
    proc = Path("/proc") / str(pid)
    if (not (proc / "exe").samefile(server)
            or int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1]) != frontend.pid
            or not (proc / "fd/1").samefile(logs[0])):
        raise RuntimeError("unexpected benchmark process")
    os.kill(pid, signal.SIGTERM)
    check_survivor(port, token)


def check_survivor(port, token):
    """Require the frontend to stay ready and generate fresh completions."""
    for _ in range(200):
        state = control(port, "status", token)["deployments"][0]
        if state["status"] == "ready" and sum(r["state"] == "ready" for r in state["roles"]) == 1:
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("surviving replica not available")
    outputs = [complete(port, prompt, 16) for prompt in PROMPTS[:3]]
    emit("failover", survivors=1, completions=len(outputs), tokens=sum(o["tokens"] for o in outputs))


def observe_engine(root, server, extra=(), *, library_dir=None):
    # Leave discovery untouched, capture just the serving process's diagnostics.
    for old in root.glob("engine-*.log"):
        old.unlink()
    wrapper = root / "observe-engine"
    exe = shlex.quote(str(server.resolve()))
    libraries = (f'export LD_LIBRARY_PATH={shlex.quote(str(library_dir))}${{LD_LIBRARY_PATH:+":$LD_LIBRARY_PATH"}}\n'
                 if library_dir else "")
    wrapper.write_text(f'#!/bin/sh\n{libraries}if [ "$1" = "-m" ]; then\n'
                       f'  exec {exe} "$@" {shlex.join(extra)} --verbosity 4 --log-colors off >{shlex.quote(str(root))}/engine-$$.log 2>&1\n'
                       f'fi\nexec {exe} "$@"\n')
    wrapper.chmod(0o700)
    return wrapper


def via_tendril(root, server, key, model, projector, variant, cfg):
    """Run the actual cluster, planner, process manager and streaming API."""
    baseline = variant in ("base", "oldplan", "replay")
    binary = Path(os.environ.get("BENCH_BIN", "/opt/bench")) / ("base" if baseline else "candidate")
    if binary.name in BINARIES:
        sha, data = BINARIES[binary.name]
        binary = root / (binary.name + "-bin")
        if not binary.exists():
            binary.write_bytes(lzma.decompress(base64.b64decode(data, validate=True)))
        if digest(binary) != sha:
            raise RuntimeError("invalid benchmark executable")
        binary.chmod(0o700)
    elif not os.access(binary, os.X_OK):
        binary = Path(shutil.copyfile(binary, root / (binary.name + "-bin")))
        binary.chmod(0o700)
    port, ctl = free_port(), free_port()
    while ctl == port:
        ctl = free_port()
    token = secrets.token_hex(32)
    home = root / "bench-home"
    home.mkdir(exist_ok=True)
    # Test an engine flag before considering it as a product default. Keep
    # the verified draft separate from the directory of the target model.
    extra = []
    if variant in DRAFTS:
        draft, max_draft = DRAFTS[variant]
        if draft["model"] != key:
            raise ValueError("draft does not match target")
        spec = MANIFEST["models"][key]
        repo = draft.get("repo", spec["repo"])
        revision = draft.get("revision", spec["revision"])
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{draft['file']}"
        path = fetch(root, url, draft["file"], draft)
        extra = ["--spec-type", "draft-" + draft["type"], "--spec-draft-n-max", str(max_draft),
                 "--spec-draft-model", str(path), "--spec-draft-ngl", "all"]
    wrapper = observe_engine(root, server, extra)
    env = dict(os.environ, HOME=str(home), TENDRIL_TOKEN=token, TENDRIL_CACHE=str(root / "cache"),
               TENDRIL_LLAMA_SERVER=str(wrapper), LLAMA_ARG_LOG_VERBOSITY="4", NO_COLOR="1")
    if variant in ("rpc", "oneplan"):
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif variant == "twoplan":
        env["CUDA_VISIBLE_DEVICES"] = "0,1"
    cmd = [str(binary), "serve", "--host", "127.0.0.1", "--port", str(port),
           "--cluster-port", str(ctl), "--name", "head"]
    if not baseline:
        cmd += ["--cluster-bind", "127.0.0.1"]
    slots = max(cfg["widths"])
    request = {"engine": "llama.cpp", "model": str(model.resolve()), "context": cfg.get("context", 2048),
               "concurrency": slots}
    if variant in POOLED:
        request["replicas"] = 2
    if variant == "pinned":
        request["replicas"] = 1
    if variant == "rpc":
        request["min_machines"] = 2
    before = gpus()
    emit("launch", model=key, variant=variant, slots=slots, binary=digest(binary))
    if variant in DRAFTS:
        emit("draft", sha256=draft["sha256"], max_tokens=max_draft)
    with contextlib.ExitStack() as stack:
        frontend = stack.enter_context(launched(cmd, f"http://127.0.0.1:{port}/health", root / "tendril.log",
                                                env=env, graceful=True))
        if variant == "rpc":
            peer = subprocess.Popen([str(binary), "join", f"127.0.0.1:{ctl}", "--name", "worker"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    env=dict(env, CUDA_VISIBLE_DEVICES="1"))

            def stop_peer():
                if peer.poll() is None:
                    peer.send_signal(signal.SIGINT)
                    try:
                        peer.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        peer.kill()
                        peer.wait()
            stack.callback(stop_peer)
        for _ in range(240):
            state = control(port, "status", token)
            if len(state["machines"]) == (2 if variant == "rpc" else 1):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("Tendril agent detection timed out")
        preview = control(port, "plan", token, request)
        emit("plan", fits=preview["fits"], reason=preview.get("reason"),
             stages=[{k: s[k] for k in ("machine", "layers", "memory_needed", "memory_free", "weight_bytes")}
                     for s in preview["stages"]], commands=[s[1][:450] for s in preview["commands"]])
        if variant in ("oldplan", "oneplan", "twoplan"):
            return
        if not preview["fits"]:
            raise RuntimeError("model rejected by planner")
        control(port, "models", token, dict(request, expect_version=preview["pool_version"]))
        for _ in range(1200):
            deps = control(port, "status", token)["deployments"]
            if deps and deps[0]["status"] == "ready":
                break
            if deps and deps[0]["status"] == "failed":
                for log in root.glob("engine-*.log"):
                    emit("engine_error", tail=log.read_text(errors="replace")[-1200:].replace(token, "[redacted]"))
                emit("load_error", detail=(deps[0].get("reason") or "")[:260].replace(token, "[redacted]"))
                raise RuntimeError("Tendril model load failed")
            time.sleep(0.25)
        else:
            raise RuntimeError("Tendril model load timed out")
        after = gpus()
        delta = [b["used"]-a["used"] for a, b in zip(before, after)]
        roles = deps[0]["roles"]
        layers = offload_logs(root)
        emit("allocation", usage=after, delta_mib=delta, layers=layers, roles=[r["id"] for r in roles])
        fractions = [m for line in layers if (m := re.search(r"offloaded (\d+)/(\d+)", line))]
        if not fractions or any(m[1] != m[2] for m in fractions):
            raise RuntimeError("full layer offload unconfirmed")
        if sum(max(0, d) for d in delta) < 512:
            raise RuntimeError("no substantial VRAM allocation")
        if variant == "rpc" and not any("RPC" in l and "model buffer size" in l for l in layers):
            raise RuntimeError("no RPC model buffer")
        if variant != "rpc" and sum(d >= 256 for d in delta) < len(preview["stages"]):
            raise RuntimeError("fewer active GPUs than planned")
        FRONTENDS.add(port)
        try:
            workloads([port], cfg["samples"], cfg["tokens"], cfg["widths"], projector, cfg.get("extended"),
                      cfg.get("reasoning_effort"), cfg.get("scored"), cfg.get("answer_audit"), cfg.get("holdout"),
                      cfg.get("paired_holdout"))
            if cfg.get("cache_pairs"):
                cache_pairs(port, cfg["samples"], variant == "affinity")
            if cfg.get("image_dialogues"):
                cache_pairs(port, cfg["samples"], variant == "affinity", images=True)
            if cfg.get("cli_turns"):
                cli_turns(binary, port, variant == "affinity")
            if cfg.get("long_context"):
                long_context(port)
            if cfg.get("check_failover") and variant in POOLED:
                check_failover(root, server, frontend, port, token)
        finally:
            FRONTENDS.discard(port)
        state = control(port, "status", token)["deployments"][0]
        emit("served", requests=state["requests"])
        control(port, "stop", token, {})
        # Give the pool time to stop each process group before leaving the VM.
        for _ in range(80):
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=1):
                    pass
            except OSError:
                break
            time.sleep(0.1)


def run_case(root, server, ngpu, key, model, projector, variant, cfg):
    if variant in DRAFTS or variant in POOLED or variant in ("base", "replay", "placed", "pinned", "rpc", "oldplan", "oneplan", "twoplan"):
        return via_tendril(root, server, key, model, projector, variant, cfg)
    if variant in ("replicas", "split", "tensor") and ngpu < 2:
        return
    widths = cfg["widths"]
    count = 2 if variant == "replicas" else 1
    slots = max(widths) // count
    if max(widths) % count:
        raise ValueError("slots must divide evenly across replicas")
    ports = []
    with contextlib.ExitStack() as stack:
        for i in range(count):
            port = free_port()
            ports.append(port)
            log = root / f"{key}-{variant}-{i}.log"
            cmd = [str(server), "--host", "127.0.0.1", "--port", str(port), "-m", str(model),
                   "-c", str(2048*slots), "-np", str(slots), "-ngl", "999", "--alias", "test",
                   "--jinja", "--no-webui", "--verbosity", "4", "--log-colors", "off"]
            if projector:
                cmd += ["--mmproj", str(projector)]
            if variant in ("solo", "replicas", "lookup"):
                cmd += ["--device", f"CUDA{i}"]
            if variant == "split":
                cmd += ["--device", "CUDA0,CUDA1", "--split-mode", "layer", "--tensor-split", "1,1"]
            if variant == "tensor":
                # Run the stock engine directly. Tensor mode requires flash
                # attention and floating point KV, and disables automatic fit.
                cmd += ["--device", "CUDA0,CUDA1", "--split-mode", "tensor", "--flash-attn", "on",
                        "--cache-type-k", "f16", "--cache-type-v", "f16", "--fit", "off"]
            if variant in ("lookup", "lookup-split"):
                cmd += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4",
                        "--spec-ngram-simple-size-m", "8"]
            emit("launch", model=key, variant=variant, slots=slots, index=i)
            before = gpus()
            try:
                stack.enter_context(launched(cmd, f"http://127.0.0.1:{port}/health", log))
            except RuntimeError:
                emit("startup_error", detail=log.read_text(errors="replace")[-1600:])
                raise
            report = log.read_text(errors="replace").splitlines()
            allocation = [l.strip()[:180] for l in report if re.search(
                r"offloaded \d+/|CUDA\d+.*(?:model|KV|compute|recurrent).*buffer size", l)]
            after = gpus()
            deltas = [b["used"] - a["used"] for a, b in zip(before, after)]
            emit("allocation", usage=after, delta_mib=deltas, layers=allocation[-22:],
                 tail=[] if allocation else report[-6:])
            fractions = [re.search(r"offloaded (\d+)/(\d+)", l) for l in allocation]
            if not any(fractions) or any(f and f[1] != f[2] for f in fractions):
                raise RuntimeError("full layer offload unconfirmed")
            if sum(max(0, d) for d in deltas) < 512:
                raise RuntimeError("no substantial VRAM allocation")
            if variant in ("solo", "replicas", "lookup") and deltas[i] < 512:
                raise RuntimeError("wrong GPU selected")
            if variant in ("split", "tensor") and min(deltas[:2]) < 256:
                raise RuntimeError("two active GPUs not confirmed")
        workloads(ports, cfg["samples"], cfg["tokens"], widths, projector, cfg.get("extended"),
                  cfg.get("reasoning_effort"), cfg.get("scored"), cfg.get("answer_audit"), cfg.get("holdout"),
                  cfg.get("paired_holdout"))


def local_splits():
    """Single-T4 control for rpc_latency.py. No peer, tunnel or delay relay."""
    with tempfile.TemporaryDirectory(prefix="tendril-") as folder:
        root = Path(folder)
        server, ngpu = install_engine(root)
        gpu = gpus()
        if ngpu != 1 or len(gpu) != 1 or gpu[0]["name"].split()[-1] != "T4":
            raise RuntimeError("the local offload control requires one T4")
        model, _ = weights(root, "liquid", False)
        emit("local_start", gpu=gpu[0], tag=MANIFEST["llama"]["tag"], **provenance(["liquid"], 1024))
        cuts = [0, 18, 19, 20]
        for trial, cut in enumerate(cuts + cuts[::-1]):
            port = free_port()
            log = root / f"local-{trial}.log"
            cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                   "-c", "1024", "-np", "1", "-ngl", str(25-cut), "--alias", "test",
                   "--jinja", "--no-webui", "--verbosity", "4", "--log-colors", "off"]
            before = gpus()[0]["used"]
            with launched(cmd, f"http://127.0.0.1:{port}/health", log):
                details = log.read_text(errors="replace")
                buffer = re.search(r"CUDA0\s+model buffer size\s*=\s*([0-9.]+) MiB", details)
                delta = gpus()[0]["used"] - before
                offload = f"{25-cut}/25"
                if not buffer or f"offloaded {offload} layers" not in details or delta < 256:
                    raise RuntimeError("missing evidence of the requested local split")
                # The paired CPU test uses the OpenAI-compatible endpoint too.
                FRONTENDS.add(port)
                try:
                    complete(port, "Hello, the capital of Finland is", 12)
                    samples = []
                    for i, prompt in enumerate(PROMPTS):
                        complete(port, prompt, 12)
                        samples.append({"index": i, **complete(port, prompt, 12)})
                    quality = [answer(port, q, None) for q in QA]
                finally:
                    FRONTENDS.discard(port)
                emit("local_split", trial=trial, cut=cut, offload=offload, delta_mib=delta,
                     gpu_mib=float(buffer[1]), samples=samples, quality=quality)
        emit("local_end", deployments=8)


def run(cfg):
    if cfg.pop("local_splits", False):
        local_splits()
        return 0
    emit("start", config=cfg, platform=platform.libc_ver(), gpu=gpus(), tag=MANIFEST["llama"]["tag"],
         **provenance(cfg["models"], cfg.get("context", 2048)))
    failures = 0
    with tempfile.TemporaryDirectory(prefix="tendril-") as folder:
        root = Path(folder)
        server, ngpu = install_engine(root)
        for key in cfg["models"]:
            try:
                main, projector = weights(root, key, key in cfg["vision"])
                for variant in cfg["variants"]:
                    try:
                        run_case(root, server, ngpu, key, main, projector, variant, cfg)
                    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
                        emit("error", model=key, variant=variant, code=getattr(error, "code", type(error).__name__),
                             detail=str(error)[:240] if isinstance(error, (RuntimeError, ValueError)) else "")
                        failures += 1
            except (OSError, ValueError, RuntimeError) as error:
                emit("error", model=key, code=type(error).__name__, detail=str(error)[:160])
                failures += 1
            finally:
                if (root / key).exists():
                    shutil.rmtree(root / key)
    emit("end", failures=failures)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-splits", action="store_true",
                        help="run only the fixed single-T4 LFM3 CPU/GPU boundary experiment")
    parser.add_argument("--models", nargs="+", choices=MANIFEST["models"], default=["liquid"])
    parser.add_argument("--vision", nargs="*", default=["vision"])
    parser.add_argument("--variants", nargs="+", choices=["auto", "solo", "split", "tensor", "replicas", "lookup", "lookup-split", "base", "replay", "placed", *sorted(POOLED), "pinned", "rpc", "oldplan", "oneplan", "twoplan", *DRAFTS], default=["auto"])
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--check-failover", action="store_true")
    parser.add_argument("--extended", action="store_true", help="also test spatial vision and concurrent QA")
    parser.add_argument("--scored", action="store_true", help="time four-way answer and image counting tasks")
    parser.add_argument("--answer-audit", action="store_true", help="repeat the scored text tasks with a 256-token cap")
    parser.add_argument("--holdout", action="store_true", help="run 32 single-request tasks plus 8 for vision")
    parser.add_argument("--paired-holdout", action="store_true", help="replay the holdout with two active requests")
    parser.add_argument("--cache-pairs", action="store_true", help="measure two-turn cache reuse with two replicas")
    parser.add_argument("--cli-turns", action="store_true", help="also check tendril bench --turns on both layouts")
    parser.add_argument("--long-context", action="store_true", help="test four 16,384-token slots on Qwen4")
    parser.add_argument("--image-dialogues", action="store_true", help="add a two-turn test with a shared image")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"],
                        help="set the chat template's reasoning effort and use a 256-token QA cap")
    args = parser.parse_args()
    if min(args.samples, args.tokens, *args.widths) < 1 or (args.scored and max(args.widths) != 4):
        parser.error("Use positive dimensions and four slots for --scored")
    if args.answer_audit and (not args.scored or args.reasoning_effort):
        parser.error("--answer-audit requires --scored and the default 48-token answer limit")
    if args.paired_holdout and (not args.holdout or args.widths != [1, 2] or args.samples != 6):
        parser.error("--paired-holdout requires --holdout, --widths 1 2 and --samples 6")
    if (args.cache_pairs or "affinity" in args.variants) and (
            not args.cache_pairs or set(args.variants) != POOLED or args.widths != [1, 2]
            or args.reasoning_effort or args.samples < 5):
        parser.error("--cache-pairs requires pooled and affinity, widths 1 2, five or more samples and default effort")
    if args.image_dialogues and (not args.cache_pairs or set(args.models) - set(args.vision) or args.samples > 24):
        parser.error("--image-dialogues requires --cache-pairs, 5–24 samples and --vision for all selected models")
    if args.cli_turns and not args.cache_pairs:
        parser.error("--cli-turns requires --cache-pairs")
    if args.long_context:
        if (args.models != ["qwen4"] or args.vision != ["qwen4"] or args.widths != [1, 4]
                or "placed" not in args.variants or set(args.variants) - {"placed", "oneplan", "oldplan"}):
            parser.error("--long-context needs Qwen4 with vision, placed, optional plans and --widths 1 4")
        args.context = 16384
    for variant in DRAFTS.keys() & set(args.variants):
        draft, _ = DRAFTS[variant]
        if args.models != [draft["model"]]:
            parser.error(f"{variant} requires --models {draft['model']}")
        if draft["type"] != "mtp" and (args.widths != [1] or "placed" not in args.variants):
            parser.error(f"{variant} requires --widths 1 and a placed control")
    if run(vars(args)):
        raise SystemExit(1)

# Grouping value-cache reads over llama.cpp RPC

This experiment changes the RPC client for **llama.cpp b13733 on Linux
x86-64**. Tendril's default engine selection is unchanged. The
[CPU measurements](../../docs/gpu-benchmarks.md#remote-cache-reads) use
controlled extra delay. The [GPU comparison](../../docs/friends.md#time-to-first-token-on-three-networks)
uses three different networks and two compute providers.

## What changes

When llama.cpp saves a context checkpoint, it can read many disjoint rows of
one [transposed value cache](https://github.com/ggml-org/llama.cpp/blob/b13733/src/llama-kv-cache.cpp).
The generic [tensor batch reader](https://github.com/ggml-org/llama.cpp/blob/b13733/ggml/src/ggml-backend.cpp)
can handle a whole batch with a single regular stride. A checkpoint may contain
several different tensors. On the tested release, the RPC backend falls back to
individual reads for that mixed batch.

The [patch](ggml-rpc-b13733.patch) implements the optional RPC buffer
`get_tensor_n` callback. It finds adjacent entries for one tensor with
equal row sizes, a constant positive source stride, no overlap and contiguous
output. It sends each group through the existing
[`GET_TENSOR_2D` operation](https://github.com/ggml-org/llama.cpp/blob/b13733/ggml/src/ggml-rpc/ggml-rpc.cpp).
Each grouped response is limited to 4 MiB. Other rows retain scalar reads.
Checkpoint contents, model layers and the wire protocol stay the same.
The peer keeps the official release module.

The callback runs before the generic batch reader. A batch with a regular
gap between **destination** rows can use one upstream two-dimensional read.
This prototype issues scalar reads for those gaps. The byte checks cover
gaps, but the LFM3 timing results apply to contiguous destinations only.
Measure other checkpoint formats before using this module for them.

## Build and check

To run the patched client on the host, use
[`tendril setup --wan`](../../docs/friends.md#reduce-the-wait-for-a-new-prompt).
It uses the same build script in `--wan-only` mode. The steps below build
all three Linux clients for comparisons and low-level checks.

Use Git, a C++17 compiler, CMake, Ninja, GNU patch, tar and Python 3.12.
Run from the Tendril repository root. Use a fresh directory on a filesystem
that allows executables, including the Python temporary directory.

```bash
umask 077
work=$(mktemp -d)
git clone --depth 1 --branch b13733 https://github.com/ggml-org/llama.cpp.git "$work/llama.cpp"
tools/llama_rpc/build.sh "$work/llama.cpp" "$work/compare"
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13733/llama-b13733-bin-ubuntu-x64.tar.gz \
  -o "$work/cpu.tar.gz"
python3 tools/llama_rpc/check.py "$work/cpu.tar.gz" "$work/compare" --prepare "$work/client"
```

The build extracts the pinned Git commit into the new output directory and
compiles the original and modified modules with the same settings. It also
builds the main llama.cpp library for the [second patch](#fewer-round-trips-on-slow-links).
Set `CMAKE_BUILD_PARALLEL_LEVEL=1` on a small computer. The check
verifies the CPU archive's hash before extraction. It starts a temporary RPC
server on loopback and verifies the bytes returned by both modules against
known tensors. Cases include mixed tensors, 512 short rows, gaps, changing
strides, zero-byte reads, overlapping destinations and a transfer larger
than the grouping limit. Omit `--prepare` to run the check alone. Add
`--variant wan` to prepare the client with both patches.

## Try it with Tendril

The optional prepared directory contains a separate copy of the CPU release
with the tested client plugin. Use it on the host serving the model. Keep a
matching stock b13733 RPC server on the peer. A local GGUF on the serving
host makes that host the client. The [CPU experiment](../gpu_bench/README.md#test-a-layer-boundary-on-cpu)
shows how to download the exact weights.

```bash
TENDRIL_LLAMA_SERVER="$work/client/llama-server" tendril serve
```

Once a second CPU agent has joined, run the following in a second terminal
on the serving host, with `work` set to the same directory.

```bash
tendril load "$work/liquid/LFM3-1.7B-Q4_K_M.gguf" --context 1024 --concurrency 1 --split-at 19
```

Restart Tendril without that environment override to return to the previous
engine. Keep the RPC server private and let Tendril open its authenticated
tunnel. The [upstream RPC documentation](https://github.com/ggml-org/llama.cpp/blob/b13733/tools/rpc/README.md)
describes the experimental status of this backend. The GPU comparison
used the b13733 Linux CUDA 12.8 release. Other versions, RDMA and
production workloads remain untested.

## Fewer round trips on slow links

The [second patch](ggml-rpc-b13733-wan.patch) applies on top of the first.
It changes the client only. Peers keep the stock b13733 server, and the wire
protocol stays the same.

The client asks for cached weights above 1 MiB, down from 10 MiB.
The existing server already handles these lookups. Only weight buffers
qualify. Live activations and the KV cache remain outside the disk cache.
Use [member prefetch](../../docs/friends.md#reduce-the-hosts-upload) with
`--wan` to prepare the smaller tensors. Each extra lookup can add a round
trip on a miss. The earlier GPU latency trials used the original 10 MiB
threshold. SmolLM2-135M Q4_K_M had no eligible block tensors under either
threshold.

Three further changes address latency during inference.

1. **Questions about each new batch size.** For every tensor layout that it has
   not seen, the client asks each peer whether it supports the operation and how
   much memory it needs, one question per round trip. Layouts depend on the number of
   prompt tokens, so most new messages ask again. llama.cpp has a hook
   to fetch these answers together, but only calls it while loading. The patch
   also calls it before each new graph. The client sends all questions
   at once, first for support and then for sizes. Answers are still
   cached by exact layout. This part needs the patched `libllama.so.1`.
2. **Attention on the wrong side of a split.** The cache of a layer stays on
   the machine that has the layer. llama.cpp's scheduler can still give
   the attention of the last layer before a split to the next machine.
   This happens in LFM3 when that layer uses attention. The cache then crosses the
   network for every token, and the result needs another round trip. It also
   makes llama.cpp turn flash attention off for the whole model. The patched client refuses
   operations that read a cache stored elsewhere, so they run next to it.
3. **Checkpoint reads.** The first patch still waits for each group of rows.
   The second sends the requests ahead and reads the replies in order. To
   avoid blocking both sides, at most 16 KiB is in flight in one of the two directions.

A split needs one round trip per peer for each token. The patch does not go
below that.

### Measurements

We compared the client with the first patch and the client with both. The server used release b13733
in every run. Everything ran on one four-thread laptop CPU, with 60 ms of round trip
added to the RPC ports by the kernel. These are synthetic links with small models.
Each client was loaded twice, in the order first, both, both, first. Values
are medians. Each request generated 12 tokens with greedy sampling.

First token for a **new prompt length**, the usual case in a chat:

| Model and split | First patch | Both patches | Time saved | Worst pair | Turns |
|---|---:|---:|---:|---:|---:|
| SmolLM2 135M, 11 layers here, 19 + output on a peer | 4,565 ms | 1,098 ms | 75% | 72% | 68 → 13 |
| SmolLM2 135M, two peers, friends mode options | 4,093 ms | 1,898 ms | 55% | 35% | 59 → 24 |
| LFM3 1.7B, 19 layers here, 5 + output on a peer | 6,423 ms | 3,009 ms | 49% | 32% | 83 → 28 |
| LFM3 1.7B, 20 layers here, 4 + output on a peer | 5,531 ms | 3,350 ms | 45% | 25% | 67 → 28 |

The first request after loading saved 50 to 54% of the time to the first token.

A turn is a switch from replies to requests on the wire. Turns do not
depend on the load of the computer. With the second patch they overstate the waits, because
early replies overlap with later requests.

**Later tokens.** The second patch saves time here only if the split hits the attention
problem. In the 19 + 5 split of LFM3, each later token went from two turns to one and data sent to the
peer fell from 18.6 to 1.8 MB per request. In the other three setups,
turns per token did not change. Do not expect faster generation there.

**Repeated prompts of a known length** saved less, and some pairs were slower. Other
programs were using the computer during these runs, so small differences in time are
not reliable. With 5 ms, repeated LFM3 requests even took longer with both patches
in this series. We then kept both clients loaded without added delay and alternated between
them. Median processor time per request was 8.25 and 8.61 s for LFM3 (8 pairs) and
0.98 and 0.96 s for SmolLM2 (20 pairs), within the variation between runs.

**Output.** Tokens and the top five probabilities matched the first patch exactly in the three
setups without the attention problem. In the 19 + 5 split the first patch runs without flash attention,
so its probabilities differ slightly from a single computer, and one of
four completions differed. With both patches, all four matched a run without RPC exactly.
With `-fa off` for all, the three agreed exactly on all four.

The hook runs only on new graphs. These comparisons used CPU peers and
synthetic delays, without added packet loss.

### Check against the official release

In a separate [two-peer test](results/rpc-two-peers-2026-12-29.jsonl)
we changed the first client to the official b13733 release and used
the same 10 + 10 split of SmolLM2-135M Q4_K_M. At 60 ms of added
round-trip delay, the median time to the first token for new lengths
fell from 4.23 to 1.82 s. Across eight paired prompts, the median
saving was 55.5%, with at least 43.3% saved in every pair. The turn
count fell from 59 to 24. All five prompt texts produced identical
token IDs and top-five log probabilities throughout both passes.
Repeated lengths still took two turns to the first token. Those
requests took 7.3% longer overall in the median pair at 60 ms.

The [end-to-end CPU test](results/tendril-netns-2026-12-29.jsonl)
used the Tendril CLI, three chat endpoints, UDP connections and separate
Linux networks. We added one-way delays of 25 and 50 ms on the two
links. With 3 × 512 context, 8/14/8 blocks and three simultaneous
eight-token answers, the median time from launch to the last answer
fell from 23.85 to 19.25 s (19.3%). Load time fell from 14.39 to
12.82 s. A second round took 7.68 and 5.42 s respectively. Only two
deployments per build were measured. Concurrent requests can produce
different batch sizes even with repeated prompts. Every reply matched.

### Installed host and automatic recovery

The [installation check](results/installed-wan-2026-12-29.jsonl) used
`tendril setup --wan` with an existing CPU release. The source fetch
and two-job build took 301.1 s on this laptop. Repeating setup took
0.11 s. The checksums of both release executables and both original
client libraries stayed the same.

Four Linux namespace trials used the patched, release, release and
patched clients with 25 and 50 ms one-way delays, 8/14/8 blocks and three
512-token slots. We stopped one worker after two simultaneous rounds,
restarted it and sent another round after automatic recovery. On each
patched deployment we verified the loaded files before and after reload.
All 36 eight-token answers matched. The median time from launch to
the last first-round reply went from 23.59 to 19.37 s, saving 16.2% and
19.6% in the two pairs. The warm round varied from 50.5% slower to
37.3% faster. Recovery took a median 18.87 and 17.33 s respectively.
These are CPU measurements with simulated delays.

### Repeat the measurements

This needs Linux with user namespaces, `ip`, `tc` and `ss`. It does not need
root and does not change the host network. Extract the CPU archive to `$work/cpu` first.

```bash
mkdir "$work/cpu" && tar -xzf "$work/cpu.tar.gz" -C "$work/cpu" --strip-components=1
python3 tools/llama_rpc/bench.py --engine "$work/cpu" --build "$work/compare" \
  --model SmolLM2-135M-Instruct-Q4_K_M.gguf --ngl 20 --rtt 5 60 --out smol.jsonl
# LFM3 with the attention problem. Use --ngl 5 for the split without it.
python3 tools/llama_rpc/bench.py --engine "$work/cpu" --build "$work/compare" \
  --model LFM3-1.7B-Q4_K_M.gguf --ngl 6 --prompts 4 --rtt 5 60 --out lfm3.jsonl
# Two peers with the options of friends mode.
python3 tools/llama_rpc/bench.py --engine "$work/cpu" --build "$work/compare" \
  --model SmolLM2-135M-Instruct-Q4_K_M.gguf --peers 2 --ngl 20 --tensor-split 10,10 --rtt 5 60 \
  --server-args="--fit off --ctx-checkpoints 0 --cache-ram 0 --ubatch-size 128" --out friends.jsonl
# Compare outputs with a run without RPC.
python3 tools/llama_rpc/bench.py --engine "$work/cpu" --build "$work/compare" \
  --model LFM3-1.7B-Q4_K_M.gguf --ngl 6 --prompts 4 --rtt 5 --once --variants local,batched,wan --out output.jsonl
```

For the release comparison, add `--variants release,wan` to the two-peer
command. To repeat the end-to-end test, prepare a separate client with
`--variant wan`, keep the stock RPC server on PATH, unset
`LD_LIBRARY_PATH` and run the [CPU warm-up experiment](../gpu_bench/README.md#shared-model-across-different-networks).
Use the stock, WAN, WAN and stock server paths in that order with warm-up
enabled in all four trials. The client patches are opt-in.

Upstream code is covered by the [ggml MIT license](LICENSE-ggml).

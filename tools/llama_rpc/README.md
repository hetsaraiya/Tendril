# Grouping value-cache reads over llama.cpp RPC

This experiment changes the client RPC module for the **Linux x86-64 CPU
release of llama.cpp b13733**. Tendril's default engine selection is unchanged.
The [measurements](../../docs/gpu-benchmarks.md#remote-cache-reads) use two
Tendril agents on one computer with controlled extra delay.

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
compiles the original and modified modules with the same settings. The check
verifies the CPU archive's hash before extraction. It starts a temporary RPC
server on loopback and verifies the bytes returned by both modules against
known tensors. Cases include mixed tensors, 512 short rows, gaps, changing
strides, zero-byte reads, overlapping destinations and a transfer larger
than the grouping limit. Omit `--prepare` to run the check alone.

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
describes the experimental status of this backend. Mixing library builds,
other versions, RDMA, GPU plugins and production networks remain untested.

Upstream code is covered by the [ggml MIT license](LICENSE-ggml).

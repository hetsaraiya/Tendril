#!/usr/bin/env bash
# Build two RPC plugins from a pinned upstream tree, leaving it untouched.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 <llama.cpp git repository with b13733> <new output directory>" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
commit=fa786e7e98e32a671afe3bdae7fefb98f21f2d8c
git -C "$1" cat-file -e "$commit^{commit}"
mkdir -- "$2"
out=$(cd "$2" && pwd)
mkdir "$out"/{src,stock,batched}
git -C "$1" archive "$commit" | tar -x -C "$out/src"
cmake -S "$out/src" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF \
    -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF
for variant in stock batched; do
    if [[ $variant == batched ]]; then
        patch --batch --forward --fuzz=0 -d "$out/src" -p1 < "$here/ggml-rpc-b13733.patch"
    fi
    cmake --build "$out/build" --target ggml-rpc --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
    cp "$out/build/bin/libggml-rpc.so" "$out/$variant/"
done
if cmp -s "$out/stock/libggml-rpc.so" "$out/batched/libggml-rpc.so"; then
    echo "The two plugins are identical" >&2
    exit 1
fi
sha256sum "$out"/{stock,batched}/libggml-rpc.so

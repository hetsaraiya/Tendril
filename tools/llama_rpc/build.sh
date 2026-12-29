#!/usr/bin/env bash
# Build from a pinned upstream tree, leaving it untouched. The CLI uses
# --wan-only to skip the comparison plugins and install just the host pair.
set -euo pipefail
wan_only=0
if [[ ${1:-} == --wan-only ]]; then
    wan_only=1
    shift
fi
if [[ $# != 2 ]]; then
    echo "Usage: $0 [--wan-only] <llama.cpp git repository with b13733> <new output directory>" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
commit=fa786e7e98e32a671afe3bdae7fefb98f21f2d8c
git --no-replace-objects -C "$1" cat-file -e "$commit^{commit}"
mkdir -- "$2"
out=$(cd "$2" && pwd)
mkdir "$out"/{src,wan}
git --no-replace-objects -C "$1" archive "$commit" | tar -x -C "$out/src"
rpc=libggml-rpc.so
llama=libllama.so.1
flags=(-DCMAKE_INSTALL_RPATH='$ORIGIN' -DGGML_BACKEND_DL=ON -DGGML_CPU=OFF)
if [[ $(uname -s) == Darwin ]]; then
    # The arm64 release links the RPC dylib directly alongside Metal.
    [[ $wan_only == 1 && $(uname -m) == arm64 ]] || { echo "Use --wan-only on Apple Silicon" >&2; exit 2; }
    rpc=libggml-rpc.1.dylib
    llama=libllama.1.dylib
    flags=(-DCMAKE_INSTALL_RPATH=@loader_path -DGGML_BACKEND_DL=OFF -DGGML_CPU=ON
           -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_ACCELERATE=ON)
fi
cmake -S "$out/src" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "${flags[@]}" \
    -DBUILD_SHARED_LIBS=ON -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF \
    -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF
for variant in stock batched wan; do
    # Each variant adds one patch to the previous one.
    case $variant in
        batched) patch=ggml-rpc-b13733.patch ;;
        wan) patch=ggml-rpc-b13733-wan.patch ;;
        *) patch= ;;
    esac
    if [[ $patch ]]; then
        patch -f -F 0 -d "$out/src" -p1 < "$here/$patch"
    fi
    if [[ $wan_only == 1 && $variant != wan ]]; then continue; fi
    if [[ $variant != wan ]]; then mkdir "$out/$variant"; fi
    cmake --build "$out/build" --target ggml-rpc --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
    cp -L "$out/build/bin/$rpc" "$out/$variant/"
done
# The last patch also changes one caller in the main library.
cmake --build "$out/build" --target llama --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cp -L "$out/build/bin/$llama" "$out/wan/"
if [[ $wan_only == 1 ]]; then exit 0; fi
if [[ $(sha256sum "$out"/{stock,batched,wan}/libggml-rpc.so | cut -d' ' -f1 | sort -u | wc -l) != 3 ]]; then
    echo "Some plugins are identical" >&2
    exit 1
fi
sha256sum "$out"/{stock,batched,wan}/*.so*

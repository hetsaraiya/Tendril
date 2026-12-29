// Validate batched reads against known bytes through a real loopback RPC peer.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Slice {
    size_t tensor;
    size_t offset;
    size_t size;
    size_t output;
};

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    ggml_backend_t remote = ggml_backend_rpc_init(argv[1], 0);
    GGML_ASSERT(remote);
    constexpr size_t len = 5 * 1024 * 1024;
    ggml_context * ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    GGML_ASSERT(ctx);
    std::array<ggml_tensor *, 2> tensors;
    std::array<std::vector<uint8_t>, 2> source;
    for (auto & t : tensors) {
        t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, len);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, remote);
    GGML_ASSERT(buffer);
    for (size_t k = 0; k < tensors.size(); ++k) {
        source[k].resize(len);
        for (size_t i = 0; i < len; ++i) {
            source[k][i] = static_cast<uint8_t>(i * 17 + i / 251 + 83 * k);
        }
        ggml_backend_tensor_set(tensors[k], source[k].data(), 0, len);
    }

    auto check = [&](const std::vector<Slice> & rows) {
        std::vector<const ggml_tensor *> ts;
        std::vector<size_t> offsets, sizes, outputs;
        size_t needed = 0;
        for (auto r : rows) {
            GGML_ASSERT(r.tensor < tensors.size() && r.offset + r.size <= len);
            ts.push_back(tensors[r.tensor]);
            offsets.push_back(r.offset);
            sizes.push_back(r.size);
            outputs.push_back(r.output);
            needed = std::max(needed, r.output + r.size);
        }
        // Guard bytes before, after and between destination slices.
        std::vector<uint8_t> expected(needed + 32, 0xa5);
        auto actual = expected;
        for (auto r : rows) {
            std::copy_n(source[r.tensor].data() + r.offset, r.size, expected.data() + 16 + r.output);
        }
        ggml_backend_tensor_get_n(ts.data(), actual.data() + 16, offsets.data(), sizes.data(),
                                  outputs.data(), ts.size());
        GGML_ASSERT(actual == expected);
    };
    check({});
    check({{0, len - 7, 7, 0}});
    // This is the pattern seen in a short LFM3 checkpoint. Other tensors
    // surrounding the rows prevent the generic whole-batch 2D fast path.
    std::vector<Slice> cache = {{0, 4, 9, 0}};
    for (size_t i = 0; i < 512; ++i) {
        cache.push_back({1, i * 1536, 28, 9 + i * 28});
    }
    cache.push_back({0, 19, 7, 9 + 512 * 28});
    check(cache);
    // Mixed sizes, changing strides, decreasing offsets, gaps, duplicate
    // reads, overlapping destinations and a zero-byte row.
    check({{1, 1, 4, 0}, {1, 10, 4, 4}, {1, 23, 4, 8}, {1, 23, 4, 12},
           {1, 12, 4, 16}, {0, 24, 3, 21}, {0, 27, 3, 23}, {1, 12, 0, 29},
           {0, 50, 8, 32}, {0, 100, 8, 48}, {0, 150, 8, 64}});
    // Exercise the response bound both at the limit and one row over it.
    std::vector<Slice> large;
    for (size_t i = 0; i < 65; ++i) {
        large.push_back({0, i * 65536, 65536, i * 65536});
    }
    check(large);
    // More requests and more response bytes than the sockets can hold. A client
    // that sends without reading, or mixes up the order, fails here.
    std::vector<Slice> many;
    size_t output = 0;
    for (size_t i = 0; i < 400; ++i) {
        const size_t size = 1 + (i * 7919) % 65536;
        many.push_back({i % 2, (i * 104729) % (len - size), size, output});
        output += size;
    }
    check(many);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(remote);
    ggml_free(ctx);
    std::puts("6 RPC read cases passed");
}

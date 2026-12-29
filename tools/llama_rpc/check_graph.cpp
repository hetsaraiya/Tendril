// Check where the client allows attention to run, and that prefetched answers match direct ones.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <vector>

struct Graph {
    ggml_context * ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * softmax;
    ggml_tensor * out;
    ggml_tensor * flash;
    ggml_tensor * write;

    // The tail of one layer: KQ, soft max and KQV from cache views, then a product with a weight.
    Graph(ggml_tensor * cache, ggml_tensor * weight, int64_t tokens) {
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, tokens, 4);
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, tokens);
        auto * k = ggml_permute(ctx, ggml_view_3d(ctx, cache, 32, 4, 64, cache->nb[1], 4 * cache->nb[1], 0), 0, 2, 1, 3);
        auto * v = ggml_view_3d(ctx, cache, 64, 32, 4, 2 * cache->nb[1], 64 * cache->nb[1], 0);
        auto * kq = ggml_mul_mat(ctx, k, q);
        softmax = ggml_soft_max_ext(ctx, kq, mask, 1.0f, 0.0f);
        auto * kqv = ggml_mul_mat(ctx, v, softmax);
        auto * joined = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), 128, tokens);
        out = ggml_mul_mat(ctx, weight, joined);
        flash = ggml_flash_attn_ext(ctx, q, k, k, mask, 1.0f, 0.0f, 0.0f);
        write = ggml_cpy(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 32), ggml_view_1d(ctx, cache, 32, 0));
        for (auto * t : {out, flash, write, ggml_add(ctx, out, out)}) {
            ggml_build_forward_expand(graph, t);
        }
    }
    ~Graph() { ggml_free(ctx); }
};

struct Memory {
    ggml_context * ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor * tensor;
    ggml_backend_buffer_t buffer;

    Memory(ggml_backend_t backend, ggml_type type, int64_t cols, int64_t rows, ggml_backend_buffer_usage usage) {
        tensor = ggml_new_tensor_2d(ctx, type, cols, rows);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer, usage);
    }
    ~Memory() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
};

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t remote = ggml_backend_rpc_init(argv[1], 0);
    GGML_ASSERT(cpu && remote);
    auto * dev = ggml_backend_get_device(remote);
    auto * preprocess = (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_graph_preprocess");
    GGML_ASSERT(preprocess);
    const auto state = GGML_BACKEND_BUFFER_USAGE_ANY;
    const auto weights = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    {
        Memory host(cpu, GGML_TYPE_F16, 32, 256, state), own(remote, GGML_TYPE_F16, 32, 256, state);
        Memory weight(remote, GGML_TYPE_F32, 128, 128, weights);
        auto supports = [&](const ggml_tensor * t) { return ggml_backend_dev_supports_op(dev, t); };
        // Each size is a new layout. Ask directly for odd ones and prefetch even ones.
        for (int64_t tokens = 1; tokens <= 12; ++tokens) {
            Graph away(host.tensor, weight.tensor, tokens), here(own.tensor, weight.tensor, tokens);
            if (tokens % 2 == 0) {
                preprocess(dev, away.graph);
                preprocess(dev, here.graph);
            }
            // The host has the cache, so it must compute everything up to the weight.
            GGML_ASSERT(!supports(away.softmax) && !supports(away.softmax->src[0]) && !supports(away.flash));
            GGML_ASSERT(!supports(away.out->src[1]));
            GGML_ASSERT(supports(away.out));
            for (int i = 0; i < ggml_graph_n_nodes(here.graph); ++i) {
                GGML_ASSERT(supports(ggml_graph_node(here.graph, i)));
            }
            // Sizes are cached per layout, so prefetched ones must equal the peer's CPU sizes.
            auto * flash = here.flash;
            GGML_ASSERT(ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(remote), flash) ==
                        ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(cpu), flash));
        }
    }
    ggml_backend_free(remote);
    ggml_backend_free(cpu);
    std::puts("12 graph sizes passed");
}

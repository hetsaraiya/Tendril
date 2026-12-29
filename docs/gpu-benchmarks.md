# Tendril GPU experiments

December 27–29, 2026 UTC · [main GPU measurements](../tools/gpu_bench/results/2026-12-28.jsonl) · [reproduction steps](../tools/gpu_bench/README.md)

We collected **1,812 timed trials** across 42 Modal and five Colab jobs.
We tested eight models, including two quantizations of Bolt 74B. Seven of
the nine configurations received images. The total includes 48 trials in a separate
[single-T4 control](../tools/gpu_bench/results/single-t4.jsonl). CPU tests
and memory estimates are separate. The original multi-host measurements used private Modal workers.
They measure performance within that network only.

## What to run

For friends on different networks, see the [cross-cloud tests](friends.md#evidence)
and [shared model instructions](friends.md). The measurements below use the
earlier benchmark app. Its replica and multi-GPU suggestions apply to local
or private clusters.

- For a large GGUF, try **a layer split within one host**. A model can also span
  separate hosts over Tendril's encrypted tunnels when each machine has less VRAM.
  [Qwen4 on two T4s](#four-long-requests-on-two-t4s) answered four concurrent
  lookups with over 13,000 input tokens each. The single-card plan rejected
  the same configuration.
- For one conversation, the fastest layout depends on the model. With two T4s,
  text-only LFM3-1.7B Q4_K_M ran faster on one card. Granite 4.2 and Bolt E4B
  got slower when pinned. Preserve native placement on unmeasured configurations
  and use `--replicas 1` to test compact placement explicitly.
- For concurrent users, `--replicas 2` can increase aggregate throughput when
  both cards have room for a full copy. It changes batching and can change answers.
  Keep it opt-in and check the target workload before deployment.
- For a conversation with a long shared prefix, use one opaque
  `prompt_cache_key` for its lifetime. When the replicas are equally busy,
  Tendril prefers the same one. This reduced two-turn latency by about 44%
  on Granite and 31–35% on Qwen4. The dashboard and interactive CLI supply
  the key automatically with llama.cpp replicas.

Tendril owns device selection, memory budgets, launch coordination and API
routing. The [llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
explains how contiguous layer splits keep KV state on the card that owns a layer.
Each token still passes through those layers in order. Separate replicas can
process two requests independently. The [Petals paper](https://arxiv.org/abs/2312.08361)
discusses the additional network and failure costs of splitting a model across
machines. The [llama.cpp RPC backend](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md)
is experimental and lacks authentication. Tendril keeps its RPC processes on
loopback and carries traffic through authenticated tunnels.

## Capacity and vision

These are real Modal allocations. The throughput columns show median wall-clock
tokens per second for one request and four concurrent requests, respectively.
The latter includes all four streams. VRAM is the increase in used MiB from
before load to readiness, in device order. It can grow during inference.
The numbers in the layer column count transformer blocks. The output head is
one additional offloaded position.

| Model and quantization | Hardware | Blocks | VRAM increase (MiB) | 1 stream | 4 streams | Run |
|---|---|---|---|---:|---:|---|
| [Qwen4-35B-A3B](https://huggingface.co/blog/qwen4) Q4_K_M | 2 T4 | 19 + 21 | 10,564 / 11,224 | 35.6 | 89.7 | m4 |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) Q4_K_M | 2 T4 | 23 + 29 | 9,642 / 10,606 | 12.7 | 33.4 | m12 |
| [Nemotron 3.5 Bolt 74B A9B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) 24GB | 2 T4 | 44 + 44 | 11,976 / 11,806 | 27.4 | 45.7 | m16 |
| [Bolt 74B A9B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF) UD-IQ3_XXS | 3 T4 | 29 + 32 + 27 | 10,910 / 11,027 / 11,362 | 14.8 | 36.5 | m37 |
| [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) MXFP4 | 3 L4 | 13 + 12 + 15 | 19,107 / 17,109 / 17,957 | 35.0 | 82.6 | m17 |

The original planner rejected the models tested on two T4s and three L4s.
For Glimmer the planning controls are in m8.
The new single-card plans rejected all five at 2,048 tokens per slot and four slots.
The multi-card runs loaded all offloadable layers, used a real image projector
and answered all six basic questions and all available image color probes.
Single-card rejection is a planning result. There was no forced out-of-memory
test. CPU offload, shorter contexts and lower quants can change what fits.

Across these five runs, llama.cpp reported a model buffer on every one of the
12 selected devices. The planned peak on each device exceeded its measured
VRAM increase at readiness by 554–2,591 MiB (median 785 MiB). A snapshot at
readiness cannot establish the actual peak during generation.

- Qwen4 has a large per-layer embedding table. Tendril passes `--lazy-mode on`
  and keeps that table disk-backed. All three GGUF parts, about 32.9 GB in total,
  and the 614 MB projector must still be available locally. Expect host memory,
  disk and page-cache effects even when the log says `41/41`.
- Glimmer returned empty text for all 12 batched questions in the first short
  chat test (m8). Its score was also zero on the individual and image probes.
  With low reasoning effort **and** a 256-token answer budget (m12), it passed
  6/6 basic questions, 12/12 batched questions and 9/9 color and position probes.
  Changing two variables together leaves their separate contributions unknown.
- Bolt and NemoChonk combine several layer types. Per-layer accounting for
  recurrent history, stateless blocks and index keys avoids treating every
  layer as a full context-length KV cache. Their respective runs reported
  `89/89` and `41/41` offloaded positions.
- The larger Bolt quant has a 31.56 GB GGUF and a 1.73 GB BF16 projector.
  Both the one- and two-T4 plans rejected it. All three cards held layers
  in m37. It scored 12/12 on batched questions, 22/24 on the harder text
  set and 12/12 on image counts. Earlier runs timed out during warm-up
  (m24) and chat (m32). Tracking each phase and extending the cold-start
  timeout revealed 30.6 s for the first completion, 125.9 s for the first
  chat and 21.3 s for the first image. Subsequent simple chat responses
  took 0.81–1.04 s. The throughput table excludes those cold starts.

### How context changes the memory plan

We replayed the recorded device budgets with the pinned model headers and
projector sizes. All five plans at 2,048 tokens and four slots reproduced
the original layer ranges and peak memory estimates exactly. We then varied
the number of slots and context length. The
[60 planning results](../tools/gpu_bench/results/context-plans.jsonl) use
the revised client and require no GPU.

These are **memory estimates**. Each cell shows the largest estimated
allocation on any single card in GiB with four slots. A dash means the
planner rejected the configuration. The token count is **per slot**.

| Hardware and model | 2,048 | 16,384 | 32,768 | 65,536 |
|---|---:|---:|---:|---:|
| 2 T4 · Qwen4 Q4_K_M | 11.54 | 12.39 | — | — |
| 2 T4 · Glimmer Q4_K_M | 11.95 | 11.95 | 12.09 | 13.01 |
| 2 T4 · Bolt 74B 24GB | 12.24 | 12.58 | 12.83 | — |
| 3 T4 · Bolt 74B IQ3 | 11.75 | 11.88 | 12.00 | 12.25 |
| 3 L4 · NemoChonk MXFP4 | 19.48 | 19.48 | 19.61 | 20.07 |

With one slot the planner accepted every size through 65,536 on the
corresponding hosts. A memory plan does not test long-context quality,
the model's supported context limit or actual runtime allocation.
Glimmer used the Q8_0 projector. A different projector can change the cut.

### Four long requests on two T4s

In m54 we tested the 16,384-token Qwen4 plan on two real 15 GiB T4s.
The one-card plan rejected it. The two-card plan matched the replay exactly,
including the device budgets and the 20 + 20 block split. llama.cpp reported
`41/41` offloaded, with the same disk-backed embeddings described above.

To inspect this layout on a running Tendril server, use the exact revision.
The CLI asks for confirmation before it downloads the weights. The layer cut
depends on the free memory reported on your cards.

```bash
tendril load ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd686ae33d406931faf76db98fc6cb9c06:Q4_K_M \
  --context 16384 --concurrency 4
```

Each request searched a different 1,200-row inventory for a value. We sent
all four together with prompt caching disabled. All four answers were
correct, used six generated tokens each and stopped naturally.

| Lookup key | Uncached input tokens | Time to complete |
|---|---:|---:|
| `bay-017` | 13,443 | 52.66 s |
| `bay-407` | 13,443 | 69.28 s |
| `bay-799` | 13,443 | 69.46 s |
| `bay-1155` | 13,444 | 36.78 s |

The batch took **69.47 s** for 53,773 input tokens and 24 output tokens.
This tests about 82% of each slot's configured context. It is one batch
of lookups, so it cannot establish quality across 16,384-token conversations.
The largest **total** device usage across 128 samples was 11,953 and
11,511 MiB. At readiness the increases over the pre-load baseline were
11,822 and 11,484 MiB. Sampling can miss a transient peak.

Separate short-prompt controls on this deployment reached 43.6 tok/s with
one request and 85.1 tok/s with four, with median times to first token of
177 and 491 ms. The controls passed 6/6 basic, 12/12 simultaneous and 9/9
image probes. The long requests used non-streaming chat and recorded only
total response time.

## Placement and speed

Each row compares the same model and prompts on the same machine, with two
GPUs visible. The original is Tendril at `90d3256`. A positive change is faster.
Changes are medians of paired ratios and can differ from ratios of medians.
These rows use one 64-token stream. All six generated texts in each row matched
their controls byte for byte.

| Model on two T4s | Run | Original tok/s | One GPU tok/s | Paired change | Worst pair |
|---|---|---:|---:|---:|---:|
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) Q4_K_M | m5 | 93.0 | 118.7 | +27.6% | +26.0% |
| LFM3-1.7B, release | m21 | 88.1 | 108.1 | +22.5% | +21.2% |
| LFM3-1.7B, revised release | m27 | 90.7 | 107.7 | +18.0% | +14.0% |
| [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) Q4_K_M | m5 | 100.4 | 119.3 | +19.1% | +18.0% |
| LFM3-VL-2B, release | m21 | 102.9 | 109.9 | +7.7% | +5.7% |
| LFM3-VL-2B, explicit pin on revised release | m27 | 98.1 | 108.0 | +9.7% | +9.1% |
| [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) Q4_K_M | m19 | 85.3 | 79.1 | −6.7% | −8.0% |
| [Nemotron 3.5 Bolt E4B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) UD-Q4_K_XL | m19 | 50.7 | 48.5 | −4.1% | −5.2% |

The small-model controls in m2 compared llama.cpp directly. They motivated
the first Tendril placement change. The candidate ran before the original in
m5 and after it in m21. In m27 four of the six text trials passed 15%.
The median repeated above the target. The strict all-trials criterion missed
on that run. The candidate no longer automatically pins the vision model.
These early placement tests used a text model with 24 layers, hidden size
2,048 and Q4_K weights on two T4s with four slots of 2,048 tokens each.

**Longer responses.** With 192 output tokens and the candidate first (m33),
one LFM3 stream increased from 94.3 to 116.4 tok/s. The paired median was
+23.2% and the worst pair was +16.9%. Time to first token fell from 48.4 to
28.9 ms. All six streams and all 32 separate chat answers matched byte for
byte. Only 10/32 met the exact answer requirement. In the four-stream test
only 16/24 matched, so that result fails the strict check. The unchanged
single-stream replay was itself 7.8% slower than the original.

The four-stream test also changed text in m5, m21 and m27. Respectively,
19, 18 and 15 of the 24 outputs matched the original. These are the reasons
for keeping native placement when concurrent users can share a server.
`--replicas 1` still requests compact placement explicitly.

### One slot on two T4s

The revised default selects one card for text-only LFM3 Q4_K with 24 layers,
hidden size 2,048, one slot, a context of at most 2,048 and exactly two T4s.
We tested it at 2,048 tokens with six 192-token responses per run. The original
spread the weights across both GPUs (450 and 590 MiB). The candidate used a
1,041 MiB model buffer on CUDA0. Both jobs replayed the original last.

| First layout | Run | Original → automatic (tok/s) | Paired gain | Worst pair | First token (ms) | Original replay (tok/s) |
|---|---|---|---:|---:|---|---:|
| Original | m48 | 94.6 → 120.3 | +26.8% | +21.6% | 39.7 → 30.4 | 88.1 |
| Automatic | m49 | 86.4 → 120.9 | +39.9% | +33.0% | 65.5 → 28.9 | 95.8 |

Even against the replays, the smallest gains were 25.9% and 23.9%.
The candidate matched the original byte for byte on all six generated texts,
12 batched answers and 32 holdout responses in each run. Both versions
scored only 2/6 on basic questions, 3/12 on batched questions and 10/32
on the holdout. Reversing the order repeated the test on the same prompts.
It did not add new questions.

**Four slots as a control.** In m50, the revised default and original both
put 450 and 590 MiB of model buffers on the two GPUs. Median throughput
with four requests was 150.4 tok/s on the original, 156.7 on the revised
default and 227.1 with explicit `--replicas 1`. The last two matched 15/24
original texts each. All three scored 6/24 on the concurrent tasks. Even
the unchanged layout produced different text under batching. The +51.1%
paired gain with a single pinned copy did not pass the strict quality check.

### Tensor parallelism

In m39 we tested llama.cpp's [experimental tensor mode](https://github.com/ggml-org/llama.cpp/blob/b13733/docs/multi-gpu.md)
directly on two T4s. It partitions work within a layer across cards. The test
used flash attention and F16 KV on both cards. Each row shows six single-stream
trials of 64 tokens. TTFT is the median time to first token.

| Model | Native → tensor (tok/s) | Paired change | TTFT (ms) | Identical streams | Pinned to one card (tok/s) |
|---|---:|---:|---:|---:|---:|
| LFM3 | 94.8 → 128.7 | +35.8% | 34.0 → 46.5 | 2/6 | 119.3 |
| Granite 4.2 | 86.1 → 108.9 | +26.6% | 27.5 → 38.7 | 3/6 | 81.2 |
| LFM3-VL | 112.9 → 127.5 | +14.2% | 27.5 → 48.7 | 4/6 | 119.9 |

Tensor mode increased raw throughput while delaying the first token on all
three models. LFM3-VL answered the same seven of 24 text tasks correctly.
Its separate batched QA score fell from 9/12 to 8/12. It got all 12 counting images right
in both layouts. None passed the strict test, so tensor mode stays in the
benchmark harness. The one-card LFM3 control again passed all six trials
with identical text and a worst gain of 24.1%.

### Replication and correctness

| Four concurrent requests | Hardware | Run | Original → replicas (tok/s) | Paired change | Same text | Correct text tasks |
|---|---|---|---|---:|---:|---|
| LFM3-1.7B | 2 T4 | m21 | 140.7 → 318.3 | +125.7% | 13/24 | 6/24 → 6/24 |
| LFM3-1.7B | 2 T4 | m27 | 143.2 → 329.2 | +128.8% | 11/24 | 6/24 → 6/24 |
| Qwen4 | 2 A100 40 GB | m22 | 218.4 → 309.7 | +46.3% | 6/24 | 18/24 → 15/24 |
| Qwen4 | 2 A100 40 GB | m25 | 231.2 → 304.6 | +31.7% | 6/24 | 18/24 → 15/24 |

The two Qwen4 runs agreed on which category suffered. Numeric ordering fell
from six correct to three. Both layouts passed all 12 square-counting images.
In m25, repeating the exact text prompts with a 256-token limit instead of
48 preserved both scores. That run also had two throughput trials below the
target. Neither Qwen4 result supports enabling replication by default.

Replaying the **unchanged original** on the same A100 pair reproduced only
10/24 raw streams in m22 and 12/24 in m25. The exact-answer score stayed
18/24. Differences in [batch execution and floating-point rounding](https://github.com/ggml-org/llama.cpp/issues/7228)
can change greedy generation. A hash mismatch establishes that the text changed.
It cannot establish whether the answer got worse. The strict test treats it
as a failure and separately reports objective scores.

The harness terminated an owned llama-server child after the local replica
measurements. Each successful recovery check required the deployment to stay
ready and return three fresh 16-token completions through the surviving copy.
A client must retry an interrupted stream. Reload the model to replace the
lost replica. The check does not cover migration of live KV state.

### Two requests at a time

We also gave two replicas one slot each. The fixed-length test below uses
two simultaneous requests for both the original and the replicas. The final
columns measure a separate test with answers allowed to stop naturally.
Each pair starts together and the next pair waits for both answers.

| Model | GPUs | Run | Original → replicas (tok/s) | Paired change | Identical streams | Correct answers | Seconds for all pairs |
|---|---|---|---:|---:|---:|---:|---:|
| LFM3 | 2 T4 | m34 | 130.4 → 236.2 | +81.3% | 8/12 | 11 → 10 of 32 | 9.43 → 8.27 |
| Bolt E4B | 2 T4 | m34 | 91.7 → 95.8 | +4.3% | 7/12 | 32 → 32 of 40 | 14.54 → 11.64 |
| Qwen4 | 2 A100 40 GB | m36 | 161.0 → 201.5 | +25.7% | 3/12 | 31 → 32 of 40 | 19.80 → 11.48 |
| Bolt 74B 24GB | 2 A100 40 GB | m38 | 133.0 → 165.8 | +25.8% | 6/12 | 33 → 33 of 40 | 16.24 → 11.12 |
| Bolt 74B 24GB, replicas first | 2 A100 40 GB | m40 | 125.3 → 166.7 | +33.0% | 6/12 | 33 → 33 of 40 | 17.50 → 11.99 |

The reference for the next check is the original serving each question
**alone**. With two LFM3 replicas, 32/32 answers matched that reference
exactly, up from 25/32 with the original serving pairs. Agreement with the
isolated answers rose from 39 to 40 for Bolt E4B, 31 to 32 for Qwen4 and
39 to 40 for Bolt 74B. Matching the reference can still mean repeating an
incorrect answer. Qwen4's isolated reference scored 31/40.

Bolt 74B on A100 illustrates the trade-off. Two copies used about 23,679 MiB
per GPU, up from about 12,000 MiB per GPU for the split model. They preserved
the correct/incorrect result for every question and served the set faster.
The fixed-length streams still differed from the two-request control, so
the strict speed test failed. Pinning a single copy changed single-request
throughput by −0.1%.

In m40 we ran the replicas first on a fresh A100 pair. The worst throughput
gain was 26.7% (24.0% in m38). With normal stopping, 19/20 pairs finished
sooner (20/20 in m38), and all 40 answers matched the single-request
reference again. The unchanged original, replayed last, reproduced 12/12
fixed-length outputs. Killing one replica left the other able to serve
three more requests in both runs. These two runs used 128 output tokens
for the fixed-length workload.

### Prompt reuse across turns

Without a key, two successive requests to idle replicas go to different
servers. With a key, both can reach the same server. llama.cpp still
[compares prompt tokens](https://github.com/ggml-org/llama.cpp/discussions/29001)
before reusing its local KV cache. The caller supplies the full history on
every request. A key never forces work onto a busier machine.

We compared the same executable, two replicas, one slot per copy, and six
fresh conversations in each layout. Each starts with a 128-row inventory
and a lookup. The next request includes the model's actual first answer
and asks for another row. We recorded the input and output digests of both
turns. Times include the full response to the first question, then the full
response to the follow-up. A lower total is better. Each row uses two T4s
on one host except Qwen4, which uses two A100 40 GB cards. Every row below
starts with the rotating result and shows the keyed result second, regardless
of the order we ran the variants.

| Model | Run | Cached follow-up tokens | Follow-up ms | Both turns ms | Paired reduction | Worst pair | Same text | Correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Granite 4.2 | m41 | 10 → 1,060 | 536 → 71 | 1,058 → 592 | 43.5% | 34.1% | 12/12 | 12 → 12 |
| Granite 4.2, keyed first | m42 | 10 → 1,060 | 528 → 70 | 1,044 → 587 | 43.7% | 31.9% | 12/12 | 12 → 12 |
| Granite 4.2, revised CLI | m51 | 10 → 1,060 | 550 → 72 | 1,065 → 589 | 44.5% | 40.7% | 12/12 | 12 → 12 |
| Granite 4.2, keyed first | m52 | 10 → 1,060 | 525 → 71 | 1,039 → 591 | 44.0% | 34.1% | 12/12 | 12 → 12 |
| LFM3-VL | m41 | 1 → 1,056 | 283 → 69 | 561 → 350 | 39.9% | 32.8% | 12/12 | 12 → 12 |
| LFM3-VL, repeat | m43 | 1 → 1,056 | 288 → 77 | 552 → 342 | 38.6% | 29.5% | 12/12 | 12 → 12 |
| LFM3 | m41 | 1 → 1,049 | 397 → 139 | 712 → 461 | 29.2% | 4.8% | 11/12 | 1 → 2 |
| Bolt E4B, keyed first | m42 | 1 → 1,569 | 746 → 203 | 1,428 → 892 | 37.0% | 34.6% | 12/12 | 2 → 2 |
| Bolt E4B, repeat | m43 | 1 → 1,569 | 737 → 181 | 1,425 → 901 | 37.2% | 33.7% | 12/12 | 2 → 2 |
| Qwen4, keyed first | m44 | 13 → 1,456 | 543 → 182 | 1,054 → 720 | 31.0% | 28.7% | 12/12 | 12 → 12 |
| Qwen4, rotating first | m46 | 13 → 1,456 | 584 → 175 | 1,165 → 752 | 35.4% | 28.1% | 12/12 | 12 → 12 |

These are sequential requests. Cache reuse can be lower with concurrent
users, long gaps, changes to the prefix, or a failed replica. The fast
replies on Bolt E4B illustrate why matched output and task accuracy should
both be reported. A wrong answer served faster is still wrong.

Qwen4 used 21,907 MiB per card at readiness in both runs. Each layout passed
the separate 6/6 basic, 12/12 concurrent and 9/9 vision checks. The latency
result is specific to long, repeated prefixes. In the ordinary single-stream
control, caching was off in both variants. Running the keyed deployment
first gave 63.7 versus 98.1 tok/s. Reversing the order gave 49.1 for the
rotating deployment versus 92.3 for the keyed deployment. Both times, the
first deployment was slower regardless of the layout. These workloads ran
before the inventory questions. They provide no evidence of a change in
ordinary generation speed.

#### Streaming CLI check

In m51 and m52 we also ran `tendril bench --turns 2` using the actual
streaming completions API. We used one 16-token answer per turn. The
second request had 877 prompt tokens. On both runs, the rotating control
reused 2 and the keyed client reused 862. Follow-up time to first token
fell from 411 to 43 ms and from 395 to 44 ms. These two conversations
exercise the CLI, including parsing cache counters in streamed responses.
The repeated inventory test above uses the chat API and its own prompts.

#### Two questions about one image

In m43, each of six new images contained four different colored circles.
The follow-up asked for the color diagonally opposite the first circle.
The caller replayed the image, first question and actual reply. Both models
got all 12 questions right in each layout with identical replies. The
prefixes were much shorter than the inventory tables.

| Two T4s | Cached follow-up tokens | Follow-up ms | Both turns ms | Paired reduction | Worst pair | Pairs at least 15% faster |
|---|---:|---:|---:|---:|---:|---:|
| LFM3-VL | 1 → 130 | 106 → 77 | 198 → 180 | 10.2% | −18.9% | 3/6 |
| Bolt E4B | 1 → 102 | 206 → 107 | 370 → 279 | 24.3% | 13.9% | 5/6 |

Neither model met the repeatability requirement for total latency. We kept
the larger Qwen4 speed experiment focused on text lookups.

**Recovery between turns.** We also tested LFM3-VL locally with its F16
projector. Two real llama.cpp CPU processes ran behind Tendril. A test
wrapper advertised two devices for planning, removed the CUDA selection
at launch and set GPU offload to zero. Three image conversations reused
130 prompt tokens on the follow-up and both answers were correct in each.
We started a fourth conversation, identified the process serving it by
its CPU usage and stopped that child after its first answer. With the
image and history sent again, the survivor answered the new follow-up
correctly with zero cached tokens. It also reproduced the previous three
follow-up answers byte for byte, with one cached token each. This local
check covers recovery from the caller's history. The KV cache stayed
with the original process and was lost when it exited.

### LFM3 speculative decoding

Liquid published [DFlash2 and DSpark drafters](https://www.liquid.ai/blog/lfm3-dflash2)
in December. In m53 we tested both with text-only LFM3-1.7B Q4_K_M on a
single T4. Each draft also used Q4_K_M. The harness applied the draft
after planning. llama.cpp reported 25/25 target layers and 6/6 draft layers
offloaded. Each speed test used six 128-token completions, one at a time.

| Decoder | Accepted proposals | VRAM increase (MiB) | Tok/s | Paired gain | Worst pair | Same text | Holdout correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | — | 1,241 | 114.8 | — | — | — | 10/32 |
| [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/tree/d061c25fbbc1c516a1e0ff077e0195bf860d2277), up to 15 | 504/3,665 | 1,751 | 118.5 | +4.2% | −58.3% | 2/6 | 11/32 |
| [DSpark](https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF/tree/b97c93b75ee67b3dc0d59aa81f30026581e99475), up to 9 | 491/2,377 | 1,991 | 115.2 | +1.4% | −24.6% | 2/6 | 11/32 |

Both drafts matched 26 of the 32 holdout answers. The ordinary, DFlash2 and
DSpark runs took 11.14, 8.85 and 9.60 seconds respectively for those short
tasks. Neither draft passed the fixed-length speed and output checks.
We kept both in the experiment harness. File selection for normal loads
skips draft files even when they share the target's quantization tag.

### Qwen4 speculative decoding

The [Qwen4 release](https://huggingface.co/blog/qwen4) includes a multi-token
prediction (MTP) drafter. We tested the separate Q4_0 draft weights in the
harness on two T4s with the same Q4_K_M target and projector. The engine
accepted 169/207 proposed tokens with one-token drafting and 238/406 with
three-token drafting in each set of six single-stream trials.

| Order | Ordinary tok/s | One draft token | Three draft tokens | Worst pair, three draft tokens |
|---|---:|---:|---:|---:|
| Ordinary first, m26 | 27.3 | 48.6 (+71.8%) | 46.8 (+75.4%) | +13.4% |
| Ordinary last, m30 | 44.0 | 46.3 (+7.7%) | 50.9 (+23.0%) | −9.2% |

Only 2/6 fixed-length completions matched the ordinary run in each comparison.
The reversed test added 40 new single-request tasks. All three layouts got the
same 31 correct, including 8/8 image quadrants. Three-token drafting took
38.09 s versus 46.41 s, and 38/40 actual responses matched. With four requests,
throughput dropped from 91.7 to 86.5 tok/s and text accuracy from 15/24 to
14/24. Engine warm-up, hardware variation and run order can all affect these
figures. The benchmark injects the draft after planning. In m26 and m30 the
second card used 455–461 MiB above the target-only peak estimate. Any future
planner support must reserve memory for the draft too. Leave MTP experimental.

## Separate machines

### Follow-up questions

We placed one Granite replica on each of two private T4 hosts and repeated
the inventory experiment with the run order reversed. Both runs used the
same executable. Each worker reported `41/41` offloaded in each layout.

| First layout tested | Run | Round trip (ms) | Follow-up ms | Both turns ms | Paired reduction | Worst pair | Identical and correct |
|---|---|---:|---:|---:|---:|---:|---:|
| Rotating | m45 | 1.08–1.11 | 528 → 71 | 1,043 → 590 | 43.7% | 37.2% | 12/12 |
| Keyed | m47 | 1.94–3.06 | 524 → 73 | 1,038 → 584 | 43.5% | 43.4% | 12/12 |

Columns show rotating → keyed. Median follow-up reuse rose from 10 to
1,060 tokens in both runs. The first deployment took 61.6 s to load.
The second took 2.3–2.8 s on the same machines. Timings exclude model
startup and CUDA warm-up.

With prompt caching disabled, the median paired changes for one and two
streams ranged from −0.6% to +0.6%. All generated texts matched. The speed
benefit comes from reusing work when a conversation continues. After
Tendril removed the peer in each run, the remaining worker completed
three more requests.

### Splitting a large model

On two separate private T4 workers (m20), Qwen4 used 18 and 22 blocks. The
head read the GGUF and sent the peer its layers over Tendril. The engine
confirmed a remote model buffer and all 41 offloadable positions. Measured
head-to-peer round-trip time was 1.28 ms, load time 334.8 s, head VRAM increase
12,570 MiB and sampled peer usage peaked at 9,388 MiB. It generated 22.9 tok/s
for one request and 51.6 tok/s for four. It passed 6/6 individual, 12/12
batched and 9/9 image checks. The single-host m4 result used another machine
and build, so the difference is descriptive.

### Splitting or replicating a small model

In an earlier two-host small-model control (m11), a forced LFM3 layer split
slowed one stream from 119.0 to 93.7 tok/s. Independent copies increased
four-stream throughput from 233.6 to 362.8 tok/s. Only 14/24 streams matched.
The early run lacked complete layer logs. It is diagnostic only.

In the release repeat (m31), both hosts served the full LFM3 model separately
at 118.5 and 116.5 tok/s. Forcing a 1 + 23 block split slowed a single stream to
87.7 tok/s (−26.1% paired). With two independent copies, four concurrent streams
increased from 226.6 to 354.6 tok/s (+56.9% paired). The slowest pair improved
52.3%, 11/24 generated texts matched, and the exact-answer result stayed at
6/24. After the harness removed the entire peer through the control API, the
remaining worker completed three new requests. Both machines had separate
private addresses. The measured round trip was 1.6–1.9 ms.

### Comparing adjacent layer splits

On December 29 we tested LFM3-1.7B Q4_K_M in two additional settings.
Both used one slot, context 1,024, six prompts, forced 12-token completions,
greedy decoding and prompt caching disabled. Each run order used fresh
processes. The layer counts exclude the output head.

**One free Colab T4.** In the [single-machine control](../tools/gpu_bench/results/single-t4.jsonl)
(c6), one llama.cpp process placed the first N blocks on its local CPU and
the rest on the GPU. Each cell is median end-to-end milliseconds.

| Order | All on T4 | CPU 18 + T4 6 | CPU 19 + T4 5 | CPU 20 + T4 4 |
|---|---:|---:|---:|---:|
| Full GPU first | 123 | 2,476 | 3,067 | 2,942 |
| Full GPU last | 125 | 2,671 | 2,681 | 3,159 |

The 19 → 20 change increased paired latency by 2.7% and 8.6% respectively.
The direction of a median of paired ratios can differ from a ratio of
medians. Five of six timed texts matched. Both layouts passed the same
two of six short-answer checks. This separate control adds one Colab job
and 48 trials outside the main GPU archive.

**Two CPU agents on one laptop.** We varied the first-stage count through
Tendril's `split_at` API. Each deployment used the real encrypted tunnel,
the stock b13733 CPU engine on both ends and a loopback relay. We added
either 0 ms or 5 ms in each direction after load. The relay scheduled
chunks by arrival time with no bandwidth limit. Delay order alternated by
prompt and deployment. [The 48 measurements](../tools/gpu_bench/results/cpu-rpc.jsonl)
include relay and local scheduling overhead. They describe this setup only.

| Added round trip | First cut tested | 19 + 5 ms | 20 + 4 ms | Paired time saved | Worst pair | Identical |
|---|---:|---:|---:|---:|---:|---:|
| 0 ms | 19 | 3,725 | 2,619 | 29.1% | 8.8% | 5/6 |
| 0 ms | 20 | 3,729 | 2,750 | 28.0% | 20.1% | 5/6 |
| 10 ms | 19 | 10,107 | 2,907 | 71.5% | 68.5% | 5/6 |
| 10 ms | 20 | 10,148 | 2,758 | 72.8% | 67.3% | 5/6 |

At a fixed split, all repeated texts matched across delays and load order.
Changing the boundary changed the fifth timed answer and one of the six
separate chat responses. Both scored 2/6. This comparison failed the strict
output check. The boundary remains an explicit option. For example,
`--split-at 20` puts the first 20 blocks on the first machine in the plan.

### Remote cache reads

Keeping the 19 + 5 split exposed a different way to save time. In a debug
trace, one checkpoint read 512 rows of a transposed value cache. Each row
contained only 28 bytes, but the client requested them one at a time.
The [optional b13733 client patch](../tools/llama_rpc/README.md) uses one
existing two-dimensional read for that group. It keeps the other 29 reads
and the stock RPC server. A separate byte comparison checked both versions
against known tensor contents, including cases that cannot be grouped.

We repeated the [text experiment](../tools/gpu_bench/results/cpu-rpc-batched.jsonl)
with two builds of the client RPC module, using the same compiler and flags.
Only the module changed. The harness checked the loaded libraries on both
processes. Each run placed five blocks and the output head on the peer,
which reported a 386.24 MiB model buffer. Times below are medians for six
prompts, in milliseconds. Time saved uses the six paired ratios.

| Added round trip | First module | Stock → grouped | First token | Time saved | Worst pair |
|---|---|---:|---:|---:|---:|
| 0 ms | Stock | 3,907 → 2,823 | 2,181 → 1,289 | 23.75% | 19.52% |
| 0 ms | Grouped | 3,616 → 2,935 | 2,144 → 1,268 | 18.38% | 8.37% |
| 10 ms | Stock | 10,139 → 3,243 | 8,327 → 1,443 | 68.45% | 60.88% |
| 10 ms | Grouped | 10,126 → 3,219 | 8,246 → 1,379 | 68.05% | 65.16% |

All 24 paired completions matched exactly. The six separate chat answers
also matched across all four deployments, though only two were correct.
With 10 ms added, every pair saved over 60%. With zero added delay, the
slowest improvement fell below the 15% threshold.

The median number of uninterrupted groups of writes toward the peer fell
from 541 to 30. After the first token both versions had 22 such groups.
Total traffic changed little, from about 25.04 to 24.88 MB per request.
Most savings came before the first token, when the client waited for
checkpoint data.

**Vision at the same split.** We repeated the test with
[LFM3-VL 2B Q4_K_M and its F16 projector](../tools/gpu_bench/results/cpu-rpc-vision.jsonl).
We timed four questions about counts and two about colors. Each image
received one warm-up request and one timed request at each delay per
deployment. We let generation stop naturally, up to 48 tokens. All 48
responses stopped after two or three tokens and matched the expected
answers exactly. The six separate text answers were identical across
deployments, with four correct.

| Added round trip | First module | Total ms, stock → grouped | Time saved | Worst pair |
|---|---|---:|---:|---:|
| 0 ms | Stock | 13,706 → 12,324 | 11.60% | 3.98% |
| 0 ms | Grouped | 13,397 → 11,999 | 10.85% | 6.45% |
| 10 ms | Stock | 26,145 → 12,231 | 53.27% | 50.96% |
| 10 ms | Grouped | 25,752 → 12,312 | 52.95% | 47.70% |

Median groups of writes toward the peer fell from 1,042 to 20, with two
after the first token in both cases. The 10 ms tests cleared the 15%
threshold in both orders. The zero-delay tests did not. The six images
were reused, so these results test repeatability on a small set.

Both module comparisons used CPU processes on one laptop with artificial
delay. GPU RPC and real wide-area links remain untested with the patch.
Tendril continues to use the standard engine by default.

## Models and reproducibility

The eight target models were released in the second half of 2026.
IBM released [Granite 4.2](https://research.ibm.com/blog/introducing-granite-4-2)
on August 25. NVIDIA released [Bolt 74B and E4B](https://blogs.nvidia.com/blog/nemotron-3-5-super-vl/)
on October 15 and 23. Liquid announced [LFM3](https://www.liquid.ai/blog/lfm3)
on October 27, including text and vision models. December releases included
[Qwen4](https://huggingface.co/blog/qwen4),
[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
and [NemoChonk Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

The [manifest](../tools/gpu_bench/models.json) pins the files, projectors
and optional drafts by hash. The table lists the Hugging Face `lastModified`
dates for the nine tested GGUF revisions. Bolt 74B appears at two quantizations.
The worker downloads only the selected files into a separate directory per
model. When repeating a vision test manually, place the matching projector
next to the GGUF with no other projectors in that directory. In particular,
LFM3-VL used F16, Bolt E4B used Q8_0 and Glimmer used Q8_0. Requesting just
a quantization from these repositories can select a different projector.

| Model files | Revision date (UTC) | Input tested |
|---|---|---|
| [Granite 4.2 3B](https://huggingface.co/lmstudio-community/granite-4.2-3b-GGUF/tree/97367efee19ac11999c59d2eea65e261b482dfcf) | 2026-08-25 | Text |
| [Bolt 74B 24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/tree/e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246) | 2026-10-15 | Text, images |
| [Bolt 74B IQ3](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF/tree/34841e360524d421c564cc3ed247aa04a865473b) | 2026-10-16 | Text, images |
| [Bolt E4B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/tree/b738967d6da3441a7d1c71fcec15e49e32e16ecd) | 2026-10-24 | Text, images |
| [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) | 2026-11-03 | Text |
| [LFM3-VL 2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849) | 2026-11-03 | Text, images |
| [Qwen4 35B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) | 2026-12-13 | Text, images |
| [Muse Glimmer 1.5 30B](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/tree/4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa) | 2026-12-18 | Text, images |
| [NemoChonk Nano 95B](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b) | 2026-12-19 | Text, images |

## Method and limitations

- The original Modal benchmark app cost **$14.51418**, including CPU,
  memory and network egress. Colab used free sessions. We stopped its paid
  jobs before the local RPC tests.
- The [archive](../tools/gpu_bench/results/2026-12-28.jsonl) covers 42 Modal
  and four Colab jobs. The 171 cases include 16 planning controls and three
  excluded failures (m3 RPC, m24 and m32 timeouts). The other 152 cases
  contain 1,764 timed trials and 3,825 individual generated streams. All
  41 recorded recovery checks completed three new requests on a surviving
  replica. These counts exclude provisioning and connection attempts that
  ended before the worker could produce a complete report.
- All GPU runs used llama.cpp
  [b13733](https://github.com/ggml-org/llama.cpp/releases/tag/b13733).
- The worker warms the server, then issues greedy requests with seed 42,
  prompt caching disabled and EOS ignored for the fixed token workload.
  Six prompts rotate across trials. For width four, all four clients start
  together. Wall time includes prefill, network and time to the last byte.
  Model download, startup and warm-up are separate. Most runs use six trials,
  64 tokens per stream and 2,048 tokens per slot. Colab c2 uses five trials.
- The single-host capacity runs used multiple builds. The planning sweep
  above uses the same revised executable across the five configurations.
  After the GPU runs, we corrected the CLI and dashboard to count only
  API roles whose published state is `ready`. We repeated all 60 planning
  cases with the rebuilt client and obtained identical results. In a local
  test with two CPU llama.cpp processes and a simulated GPU inventory,
  `--rotate-replicas` worked with both processes and was rejected after
  one exited. The surviving process served fresh requests. This test
  contributes no GPU measurements.
- The final CLI checks that the preview honors an explicit split or
  replica count, even with `-y`. A simulated older server ignored both
  fields. The CLI stopped before submitting either load. With two local
  CPU agents it rejected cuts at 0 and 24, loaded the 19 + 5 split and
  reproduced the first archived 12-token response. We replayed all 60
  memory plans again with this release build and they matched. The
  original build hashes remain in the measurement files.
- A strict pass requires at least five matched trials, **every** paired gain
  at least 15%, verified layer offload, identical generated text, matching
  applicable per-question scores and successful image probes. Runs are grouped
  by placement and host. This small repeated set cannot establish a general
  performance or task quality guarantee.
- Basic chat checks require short, exact answers after case and punctuation
  normalization. Extra explanations can fail even with the correct number.
  Concurrent tests cover arithmetic, Python slicing, CSV lookup and ordering.
  The vision checks use generated PNGs with known colors, spatial relationships
  and counts. They provide evidence that the projector works on these inputs.
  Complex images, video, audio and long conversations remain untested.
- c2, c3 and m2 are direct controls. Early Tendril experiments through m20
  used development builds. c4 and subsequent Modal experiments used release
  builds. Executable hashes in the JSONL distinguish the builds. Only compare
  variants within a run for the paired speed test.
- Colab used one T4 and stayed local to the notebook under the
  [Colab resource rules](https://research.google.com/colaboratory/faq.html).
  Direct single-stream controls were 114.6 tok/s for LFM3, 77.4 for Granite,
  114.3 for LFM3-VL and 46.8 for Bolt E4B. The LFM3-VL release comparison (c4)
  recorded 112.1 → 104.7 tok/s on one card. Both versions answered all 12
  counting images. The reversed run (c5) omitted the redundant single-card
  device flag. It measured 107.7 → 110.9 tok/s (+4.3% paired, worst −2.5%),
  with 6/6 identical streams, 12/12 image counts and the same 24/40 holdout
  score. Replaying the original produced 98.8 tok/s. There is no demonstrated
  one-card speedup.
- Mixed GPU workers on different underlying clouds failed the private
  connection check, even with [regional placement](https://modal.com/docs/guide/region-selection).
  Those attempts provide no throughput measurements. These results cover
  the private-network benchmark app only.
- Both private Kaggle notebook versions were still queued on December 29
  at 03:58 UTC, about 34 hours after submission. They had no GPU allocation
  or output files at that check and contribute no measurements. Version 1
  requests five timing samples and omits text QA. Version 2 requests six
  samples and checks text accuracy. Only the latter can pass the quality
  requirement. Kaggle has
  [reported long GPU queue times](https://www.kaggle.com/discussions/product-feedback/766456).

# Tendril

**Run one model across computers you and your friends already own.**

## Share a GGUF across different networks

Each person [installs Tendril](#install) from the same revision, then runs `tendril setup`.
It installs a matching build of llama.cpp for the current user. Keep all three
terminals open. Only the host needs the full GGUF.

```bash
# On the host, check the file against example budgets for an Air and two T4s
tendril plan --friends --cluster examples/friends.toml /path/to/model.gguf

# Start the host, counting this machine as one of the three
tendril serve --friends 3 --name air --max-memory 8GiB /path/to/model.gguf

# On the second computer, paste the private invitation at the hidden prompt
tendril join --invite --name east --max-memory 16GiB

# On the third computer
tendril join --invite --name west --max-memory 16GiB
```

Send **only the invitation** to friends you trust. Keep the host control token
private. Once all three have joined and the model is ready, everyone can open
**http://127.0.0.1:8080** on their own computer or run `tendril chat`.
The group runs one model with a different range of layers on each machine.
For a text chat without a vision projector, add `--text-only` to both
`plan --friends` and `serve --friends`.
Tendril checks free memory, context, temporary buffers and a margin before
starting. On Apple Silicon, set a single budget for unified memory.

For [automatic recovery](docs/friends.md#reload-automatically-when-a-friend-comes-back),
add `--auto-recover` on the host and `--resume` on both members from
their first join. If a friend disconnects during loading or chat, the host
can reload once the same group returns. Resend any interrupted prompts.

For slow network links, the host can opt into [the WAN client](docs/friends.md#reduce-the-wait-for-a-new-prompt)
with `tendril setup --wan` and `tendril serve --friends 3 --wan …`.
In a [controlled three-network trial](docs/friends.md#time-to-first-token-on-three-networks)
with SmolLM2, the median wait for first text on new prompt lengths fell
from 3.38 to 1.36 seconds. On [Bolt 74B](docs/friends.md#does-the-speedup-hold-on-bolt-74b)
it fell from 10.35 to 3.00 seconds. Repeated lengths saw little change.
Both comparisons used short replies on the same three GPUs within each study.

For a pinned public GGUF, members can
[download their assigned weights directly](docs/friends.md#reduce-the-hosts-upload)
with `tendril join --invite --prefetch "$model"`. To [check how much is
missing](docs/friends.md#prepare-a-slow-member-before-the-group-meets)
first, run `tendril prefetch "$model" --layers 0-40 --estimate` with
your own block range from the plan. If the host uses
`--wan`, members can add `--wan` to fetch smaller weights as well.
This saves host upload but can slow startup on a fast local link.

In a [three-network test](docs/friends.md#a-3156-gb-model-on-three-separate-networks),
an AWS T4 and Oracle Cloud A10 on Modal joined a Google Cloud L4 on
Lightning AI to serve **one 31.56 GB Bolt 74B model**. The GPU weight
buffers exceeded the largest card's capacity by 6,637 MiB. All three
people got correct answers simultaneously. The slowest cold reply
took 122 seconds.

This mode is experimental. The host sees prompts, workers receive weights,
and a slow connection can limit every reply. See [the friends guide](docs/friends.md)
for blocked UDP, a private relay, memory limits, and what has been tested.

## Other engines on a local network

Tendril finds your machines, plans where a model goes, starts the engine you pick on them
(llama.cpp, vLLM, SGLang, Ollama, MLX-LM, exo, ComfyUI, stable-diffusion.cpp, whisper.cpp),
encrypts the traffic between them, and serves one OpenAI-compatible API: chat (with images
for vision models), image generation and speech-to-text.

```bash
tendril serve                                            # 1. open a cluster (this machine shares its compute)
tendril join --token XXXX-XXXX-XXXX-XXXX                 # 2. on each other machine
tendril load Qwen/Qwen2.5-14B-Instruct-GGUF:Q4_K_M -e llama.cpp   # 3. plan → confirm → run
tendril chat
```

## Install

```bash
git clone https://github.com/hetsaraiya/Tendril && cd Tendril
cargo install --locked --path crates/tendril-cli
tendril setup          # for groups sharing a GGUF
tendril engines        # which engines this machine has, and how to install the others
```

Requires Rust 1.91+. Install at least one engine on each
machine that should compute. `tendril engines` (and the dashboard) show what is missing per
machine with the command that installs it.

## Engines

| Engine | `--engine` | Runs | Across machines | Traffic between machines |
|---|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `llama.cpp` | GGUF chat models, vision with mmproj; Mac, NVIDIA, AMD, CPU | splits layers across **any** mix of machines (`ggml-rpc-server`) | 🔒 encrypted by Tendril |
| [vLLM](https://github.com/vllm-project/vllm) | `vllm` | HuggingFace models on NVIDIA | pipeline-parallel across identical GPU machines | ⚠ trusted network only |
| [SGLang](https://github.com/sgl-project/sglang) | `sglang` | HuggingFace models on NVIDIA | pipeline-parallel across identical GPU machines | ⚠ trusted network only |
| [Ollama](https://ollama.com) | `ollama` | models by name (`llama3.2:3b`, `hf.co/…`) | one machine per model | — |
| [MLX-LM](https://github.com/ml-explore/mlx-lm) | `mlx` | MLX models on Apple Silicon | one machine per model | — |
| [exo](https://github.com/exo-explore/exo) | `exo` | MLX models; forms its own cluster | the engine splits | ⚠ trusted network only |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | `comfyui` | SD / SDXL / Flux checkpoints → images | one machine per model | — |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | `sd.cpp` | image models in C++ | one machine per model | — |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | `whisper.cpp` | Whisper speech-to-text | one machine per model | — |

Each engine is one Rust type implementing the `Engine` trait
(`crates/tendril-engines`): what it needs installed, what it can run, whether and how it
spans machines, how its traffic is protected, how to start it, and how to talk to it.
Tendril finds programs on `PATH` (or `TENDRIL_<PROGRAM>`, e.g. `TENDRIL_LLAMA_SERVER`),
Python packages in the active Python (`TENDRIL_PYTHON`), and ComfyUI in `~/ComfyUI`
(`TENDRIL_COMFYUI_DIR`).

### How traffic is protected

- **Friends** use a session invitation, encrypted QUIC and a separate authenticated
  control stream. Chat, the dashboard and RPC listen only on loopback.
- **LAN clusters** use a cluster token over an authenticated, encrypted link
  (Noise `NNpsk0`). The server reaches each local engine API through an encrypted tunnel.
- **llama.cpp splits:** llama.cpp's RPC protocol is unencrypted and unauthenticated, so each
  `ggml-rpc-server` listens on localhost and `llama-server` reaches it through Tendril's
  tunnels. Nobody else on the network can reach it.
- **vLLM, SGLang, exo across machines:** their own traffic (NCCL / torch.distributed, zenoh)
  uses ports chosen at run time that Tendril can't wrap. Tendril shows the risk and loads
  such a split only after you confirm the machines share a private network you trust
  (`--trusted-network`, or the checkbox in the dashboard). On one machine they need nothing.

## Load a model: plan first

`tendril load` (or **Add model** in the dashboard) shows the plan before anything downloads:
which machines take part, which layers and how much of the weights each one holds, the
memory it needs out of what is free, what it downloads or receives, and how the traffic is
protected. Machines without the engine are listed with what to install.

```text
$ tendril load Qwen/Qwen2.5-14B-Instruct-GGUF:Q4_K_M --engine llama.cpp
Plan · Qwen/Qwen2.5-14B-Instruct-GGUF:Q4_K_M with llama.cpp · chat · 48 layers · 8.4 GiB · 8192 ctx × 4
  MACHINE          LAYERS  WEIGHTS   SHARE  MEMORY                   MOVES
  laptop (Metal)   0–17    3.1 GiB   37%    3.9 GiB of 10.7 GiB free  receives 3.1 GiB of layers from the serving machine over Tendril's encrypted link
  studio ★ (Metal) 18–47   5.3 GiB   63%    6.6 GiB of 21.0 GiB free  downloads the GGUF (8.4 GiB) and sends each machine its layers over Tendril's encrypted link
  ✓ ~14.2 tok/s predicted · ★ serves the API

  Load it? [Y/n]
```

(Illustrative numbers.) The plan shown is the plan that runs: the engine class reorders
Tendril's split to how the engine really lays layers out (llama.cpp puts RPC devices first
and the serving machine's GPU last, with exact `--tensor-split` values).

Models come as each engine expects them:

```bash
tendril load bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M -e llama.cpp   # or org/repo/file.gguf, or a .gguf path on the server
tendril load Qwen/Qwen2.5-7B-Instruct -e vllm
tendril load llama3.2:3b -e ollama
tendril load mlx-community/Qwen2.5-7B-Instruct-4bit -e mlx
tendril load stabilityai/sdxl-turbo/sd_xl_turbo_1.0_fp16.safetensors -e sd.cpp
tendril load large-v3-turbo -e whisper.cpp
```

Options: `--quantize`, `--context 32k`, `--concurrency 8`, `--machines a,b`,
`--min-machines 2`, `--split-at 20`, `--replicas 2`, `--trusted-network`, `-y`.

To test a specific llama.cpp boundary, select two eligible machines and use
`--split-at N`. The first machine in the **plan** gets the first N transformer
blocks and the other gets the rest. The serving CPU comes first on a CPU
split. A serving GPU comes last. Check the preview before loading. Tendril
checks both memory budgets. Leave `--replicas` unset for this experiment.
The [CPU measurements](docs/gpu-benchmarks.md#remote-cache-reads) also compare
an [optional llama.cpp RPC patch](tools/llama_rpc/README.md) at a fixed split.
It requires a separate client build and leaves the peer unchanged.

### Multiple NVIDIA GPUs with llama.cpp

Use a recent CUDA build of llama.cpp. Tendril reads the device IDs and free memory
reported by `llama-server --list-devices`. The plan shows the selected cards, layer
ranges, memory estimates and launch commands. The dashboard offers the same controls
under **Add model → Options**.

```bash
# One model spread over the GPUs it needs
tendril load ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --context 2048 --concurrency 4

# Two independent copies for concurrent requests
tendril load LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --replicas 2 --context 2048 --concurrency 4
```

Run each example separately. A layer split increases capacity. Each replica needs
a whole model on its own GPU. Four slots across two replicas give each copy two slots
and each conversation the full context. The replica count must divide concurrency
evenly. Use a repository ID to replicate across hosts. A local path can only be
replicated on the server. Use `--min-machines 2` without `--replicas` to force a
layer split across machines.

Leaving replicas unset lets Tendril choose placement. Set `--replicas 1` to try a
single GPU first, allowing a split within one host when needed. On two T4s,
Tendril automatically uses one card for text-only LFM3-1.7B Q4_K with a single
slot and context up to 2,048. See the [GPU benchmarks](docs/gpu-benchmarks.md)
before picking a layout.

Interactive `tendril chat` and the dashboard use a fresh cache key per conversation
when you load multiple llama.cpp replicas. Clearing the chat resets the key.
In your own client, send the same opaque `prompt_cache_key` in each chat request
with the full conversation history and `"cache_prompt": true`. For example, add
`"prompt_cache_key": "session-42"` to the JSON body. Among equally busy replicas,
Tendril prefers the same server so llama.cpp can reuse a matching prompt prefix.
A busy or unavailable server can change the destination. Without a key, ties rotate.
Use `"cache_prompt": false` to disable reuse and ignore the hint.

To check reuse on a running deployment, try a short conversation and inspect
the cached tokens and time to first token on the second turn.

```bash
tendril bench --runs 1 --concurrency 1 --prompt-tokens 1024 --output-tokens 16 --turns 2
```

With two or more ready llama.cpp replicas, add `--rotate-replicas` to run the
same conversation without a routing key. Both modes enable prompt caching.
Use freshly loaded replicas for each comparison so previous prompts cannot
warm the cache. Add `--json` for machine-readable results.

## The dashboard

`tendril serve` prints its address. It shows every machine (chip, backend, memory free and
promised to models, which engines it has), every model and what each of its processes is
doing (downloading, loading, ready, or failed with the engine's output). Controls unlock with
the cluster token: add a model (pick an engine → see per machine what's missing and how to
install it → model → plan → load), unload, remove a machine, stop the cluster.

![The dashboard: models, the processes each one runs, machines and their engines](docs/images/dashboard.png)

![Adding a model: each engine, and per machine what is missing and how to install it](docs/images/add-model.png)

![The plan before anything downloads: layers, weights and memory per machine, and how traffic is protected](docs/images/plan.png)

The **Chat** tab adapts to the model: chat with image attachments for vision models, a
prompt box and size picker for image models, audio upload for speech models.

## API

One OpenAI-compatible API at `http://<server>:8080/v1`, whatever the engine:

| Endpoint | Engines |
|---|---|
| `POST /v1/chat/completions` (streaming, `image_url` parts for vision) | llama.cpp, vLLM, SGLang, Ollama, MLX-LM, exo |
| `POST /v1/completions`, `POST /v1/embeddings` | engines that serve them |
| `POST /v1/images/generations` (`b64_json`) | sd.cpp (passed through), ComfyUI (translated to a workflow; send `workflow` for your own) |
| `POST /v1/audio/transcriptions` (multipart `file`) | whisper.cpp (translated) |
| `GET /v1/models` | all |

`"model"` picks the model when several are loaded. Control endpoints take
`Authorization: Bearer <cluster token>`: `POST /api/plan`, `POST /api/models`
(`{"engine", "model", "quantize"?, "context"?, "concurrency"?, "replicas"?, "split_at"?, "machines"?, "min_machines"?,
"trusted_network"?, "expect_version"?}`), `POST /api/models/unload`, `POST /api/machines/remove`,
`POST /api/machines/detect` (look for newly installed engines), `POST /api/stop`.
`GET /api/status` and `GET /api/engines` need no token.

**Stopping:** Ctrl+C on the server (or **Stop cluster**) stops every engine, and every joined
machine says why and exits. Ctrl+C on a joined machine makes only that machine leave.

## Planning without running

```bash
tendril plan gemma-2-9b --node air=m4:16 --node mini=m5:16 --link thunderbolt   # would it run, and how?
tendril fit llama-3.1-70b --node studio=m2-ultra:192                             # which quantizations and contexts fit
tendril inspect Qwen/Qwen2.5-7B-Instruct                                         # what a model contains, no download
```

## How the planner works

1. **Inspect** the model: layer count, attention layout (including sliding-window layers
   that cap KV growth), tied embeddings, and — when tensor headers are available — the
   exact bytes of every component.
2. **Budget** each machine honestly. On Apple Silicon the GPU may only wire about ⅔ of RAM
   by default (Tendril tells you how to raise it). A plan fits only when
   `weights + KV cache + activation scratch + transport buffers + runtime + safety margin`
   fits every machine, including load-time peaks. Two 16 GB Macs are not a 32 GB GPU.
3. **Search** every ordered subset of machines and, for each, solve an exact dynamic
   program over all contiguous layer cuts (millions of cuts in milliseconds). A machine
   is left out when including it would slow things down — and Tendril says so.
4. **Predict** decode speed (memory-bandwidth bound: each token streams the stage's
   weights), chunked, pipelined prefill, and the per-token network hop plus the sampled
   token's trip back.
5. **Rank** by goal and **advise**: shortest context that fits, quantizations that fit
   (with quality notes), macOS GPU limits, network upgrades, how much memory to add.

Predictions come from hardware specs (CPUs are measured once per hardware setup); they are
estimates, clearly labelled as such. Each engine's real speed differs.

## Project docs

- [Architecture: crates, the engine trait, deployments, tunnels and security](docs/architecture.md)
- [GPU benchmarks and reproducible experiments](docs/gpu-benchmarks.md)

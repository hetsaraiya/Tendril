# Tendril architecture

Tendril runs no models itself. It finds machines, measures them, plans where a model goes,
moves files, secures the network, starts the inference engine the user picked on the right
machines, and serves one OpenAI-compatible API in front of all of them.

## Crates

| Crate | What it does |
|---|---|
| `tendril-core` | Hardware detection and measurement, model inspection (GGUF, safetensors, HF configs) and the planner: memory per machine, layer splits, predicted speed. No I/O beyond reading headers. |
| `tendril-engines` | The `Engine` trait and one type per engine (llama.cpp, vLLM, SGLang, Ollama, MLX-LM, exo, ComfyUI, sd.cpp, whisper.cpp): detection, model resolution, launch recipes, API translation. |
| `tendril-cluster` | Encrypted links and tunnels, the agent on every machine, the pool on the server, downloads, LAN discovery, the HTTP API and dashboard. |
| `tendril-cli` | The `tendril` command. |

## The engine trait

Each engine is a class that decides its own behaviour (`crates/tendril-engines/src/engine.rs`):

- `info()` — name, tasks (chat / image generation / transcription), input and output
  modalities, how it spans machines (`Single`, `Layers`, `Homogeneous`, `EngineManaged`),
  how its traffic between machines is protected (`Security`), requirements with install
  commands per OS.
- `locate()` / `detect()` — run on every machine: is it installed, which version, which
  accelerators, what is missing and how to install it. Shown per machine in the dashboard.
- `resolve()` — turn what the user typed into a `ResolvedModel`: files to download, a memory
  model for the planner (real layers for GGUF/HF models; a one-block spec for image, audio
  and registry models), whether it takes images.
- `arrange()` — adjust Tendril's placement to how the engine really lays the model out, so
  the plan shown is the plan that runs. llama.cpp puts RPC devices first and the serving
  machine's GPU last (or its CPU layers first), and gets exact `--tensor-split` values.
- `roles()` — the processes to start: program, arguments with placeholders (`{port}`,
  `{file:N}`, `{peer:ROLE}`, …), environment, readiness check, ordering (`after`,
  `after_started`).
- `prepare()` — work after the process is up (Ollama pulls the model, exo places it).
- `api()`, `images()`, `transcribe()` — OpenAI-compatible engines are proxied as they are;
  ComfyUI and whisper.cpp are translated.

`Security` is the per-engine answer to "who encrypts the traffic between machines":

| Kind | Meaning | Engines |
|---|---|---|
| `LocalOnly` | one machine per model; only the API leaves it, through Tendril | Ollama, MLX-LM, ComfyUI, sd.cpp, whisper.cpp |
| `TendrilTunnel` | plain TCP on known ports: bound to localhost, carried by Tendril | llama.cpp |
| `EngineEncrypted` | the engine encrypts and authenticates itself | (none yet) |
| `TrustedNetworkOnly` | dynamic ports Tendril can't wrap: needs the user's consent | vLLM, SGLang, exo |

## Life of a model

1. **Machines join.** `tendril serve` starts the pool and an agent for this machine;
   `tendril join` starts an agent elsewhere. Each agent sends its hardware profile and its
   engine detections.
2. **Plan.** `POST /api/plan`: the engine resolves the model; machines without the engine are
   set aside with what they miss; memory other models were promised is subtracted; the core
   planner splits the layers (one machine for `Single` engines; every machine for
   `EngineManaged`); `arrange()` and `roles()` produce the final placement and commands. The
   preview carries the pool version.
3. **Confirm.** `POST /api/models` repeats the plan and refuses if the pool changed
   (`expect_version`) or if the split needs a trusted network the user didn't confirm.
4. **Run.** The pool sends each role to its machine in dependency order. The agent downloads
   the role's files (parallel ranges, resumable), picks free ports, opens tunnel ends for the
   roles it talks to, expands placeholders, starts the process in its own process group,
   waits for readiness, runs `prepare()`, and reports every step (shown live in the dashboard).
5. **Serve.** The pool waits for all API roles, then opens a forwarder to each one.
   HTTP requests go to a server with the fewest active requests. Ties rotate. The
   reservation lasts until the response body completes or the client disconnects.
6. **Stop.** Unload stops the process groups and releases reservations. A missing
   shard, a failure during startup or loss of the final API role fails the deployment.
   When an independent replica fails after startup, surviving replicas keep serving
   new requests. The dashboard shows the reduced capacity. Interrupted requests
   must be retried by the client. Reload to restore the replica count.

## Sharing one GGUF across networks

The [friends workflow](friends.md) has a fixed group size of two to eight.
The host reserves one seat and also runs the llama.cpp head. The first
agent to connect cannot claim that seat. Every remote machine gets a
distinct authenticated QUIC endpoint, one loopback RPC worker and a local
chat proxy. An invite is scoped to this host process. The administrative
token stays with the host.

In `tendril-cluster/src/friends.rs`, both ends contact an iroh relay for
rendezvous and wait for a direct path before accepting control messages.
A specific `--direct` socket skips rendezvous. An explicit private
`--relay` removes IP transports and keeps all traffic on that relay.
A separate Noise handshake authenticates possession of the invitation.
Each RPC stream names a live deployment and role. The member resolves it
against a local allowlist, checks its launch recipe and selects its own
device. Reverse HTTP streams terminate on the host's inference-only router.
That router exposes a reduced status view and no model controls or logs.

In `tendril-core/src/planner/shared.rs`, a dynamic program chooses the order
of the workers and the contiguous, nonempty block range on each. Its state
is the set of assigned machines and the number of assigned blocks. The cost
minimizes the highest fraction of any one machine's available memory in use.
The accelerator host must come last in llama.cpp device order. A CPU host
keeps the first blocks. The host pays for input embeddings and the image
projector. The last device pays for the output head. Tied embeddings can
still require two physical copies. Unified-memory machines have one budget.

The offline preview and live group share this calculation. The live group
also checks build compatibility and confirms the arrangement with the engine.
Each agent checks its current free memory and device again just before launch.
The head disables automatic placement, context checkpoints and the host prompt
cache to limit large remote KV reads. A missing participant invalidates the
whole split. The owner can unload, wait for everyone to rejoin, then reload.

## Explicit llama.cpp splits

For exactly two eligible machines, `split_at` fixes the number of transformer
blocks in the first stage. It implies two stages and excludes `replicas`.
After the engine orders the stages, the pool recomputes the memory cost of
both ranges, including per-layer state, scratch, transport and transient
memory during loading. Both ranges must fit with the planner's safety margin
and the pool's reservation overhead. The preview omits speed estimates for
this case because the selected boundary can differ from the optimized plan.

## CUDA placement

Tendril reads CUDA device IDs from llama.cpp in the agent's own environment. A
partial listing falls back to machine-level planning. For pinned placements each
GPU has a separate memory budget. The planner subtracts CUDA overhead and current
reservations, then checks the host's aggregate `--max-memory` limit. Free memory
is a detection snapshot. Use **Check engines again** after other workloads change.

The pool first considers whole copies. If one cannot fit, it searches contiguous
layer cuts on a host, trying fewer GPUs first. The engine passes the chosen order
to `--device` and accounts for the output layer in `--tensor-split`. Automatic
placement can still use the multi-machine planner. A forced `min_machines` above
one always takes that path. When a full copy fits on each card, the default
usually preserves native placement. In that case the preview shows the smallest
validated CUDA budget, leaves the exact device map to llama.cpp and omits the
speed estimate. The [measured exception](gpu-benchmarks.md#placement-and-speed)
is a text-only LFM3 Q4_K model with 24 layers and a hidden size of 2,048 on
exactly two T4s. With one slot and a context up to 2,048, Tendril prefers
one card. This rule uses the model metadata and device names.

Explicit `replicas` selects independent CUDA servers. Each replica gets an equal
share of the slots and keeps its own KV state. Replicas on one host reuse model
files. A repository ID allows another host to fetch its own copy.

The router counts each request until its last response byte or disconnect.
It selects the least busy surviving server and rotates ties. When a chat or
completion request supplies a `prompt_cache_key` of 1–256 bytes, rendezvous
hashing over the key and role ID breaks ties instead. A random seed lasts for
one deployment. The router retains neither keys nor prompt text. It removes
the hint before forwarding to llama.cpp, which checks the actual token prefix
for a [local cache hit](https://github.com/ggml-org/llama.cpp/discussions/29001).
The key grants no access to another conversation. A client still sends the
history and can opt out with `cache_prompt: false`. For replicated llama.cpp
deployments, interactive CLI and dashboard chats generate an opaque key for
the conversation and discard it on reset. One-shot CLI prompts omit the key.
`tendril bench --turns` applies the same policy to its conversation only.
The optional `--rotate-replicas` control removes the hint while keeping caching
enabled. Reports show the routing policy, cached tokens and timings for each
turn. They omit the key and generated text.
The scheduler does not move live sequences, share KV pages or restart a
failed process.

GGUF planning distinguishes full and sliding attention, fixed recurrent history,
feed-forward blocks without state, and extra indexer keys. Qwen4 and Gemma 4 GGUFs
with a per-layer embedding table use `--lazy-mode on`. The table remains on local
storage and is read as needed. It still counts toward downloads and disk space.
Mixture-of-experts deployments omit the dense speed estimate.

## Tunnels

Each LAN agent runs a tunnel listener. A tunnel is a Noise-encrypted connection that names a
target `deployment/role`; the listener forwards it to that role's localhost port only if it
runs the role, and refuses everything else. The other side is a `Forwarder`: a 127.0.0.1
listener whose connections each open a tunnel. llama-server's `--rpc` list and the pool's API
route both point at forwarders, so engines only ever talk to localhost.

## Security

- One cluster token (generated on first `serve`, stored 0600). Every TCP connection performs
  a Noise `NNpsk0_25519_ChaChaPoly_BLAKE2s` handshake keyed by the token; frames are bounded
  before allocation.
- Engines bind 127.0.0.1. Only `TrustedNetworkOnly` engines spanning machines open LAN ports,
  and only after explicit consent; each such deployment gets its own namespace derived from
  the token (exo) — isolation between honest clusters, not authentication.
- A machine's HuggingFace token is sent only to its configured HuggingFace endpoint.
- Control endpoints need the cluster token; the inference API is open to the network the
  server listens on (bind `--host 127.0.0.1` to keep it local).
- Machines in a cluster see what they process. Encryption protects the network, not a
  participant: only join machines you trust.

## Discovery

The default IPv4 listener broadcasts a beacon with a fingerprint of the token so
`tendril join --token T` finds it on the same network. An explicit private interface
or IPv6 bind disables discovery. With the same `TENDRIL_TOKEN` in both environments,
run `tendril serve --host 127.0.0.1 --cluster-bind ::` on the head and
`tendril join '[fd00::1]:7420' --cluster-bind ::` on the peer, substituting the
head's private address. Set a specific interface IP in place of `::` to restrict
the listener. The dashboard and HTTP API use `--host` separately.

## Testing

- Unit tests per crate (tensor-split math checked against llama.cpp's own assignment rule,
  placeholder expansion, tunnels, downloads, planner).
- `tests/pool.rs` uses a stand-in `exo` to check the trusted-network gate and that unloading
  stops every process.
- `tests/engines.rs` runs real llama.cpp: a tiny GGUF (`tools/make_tiny_gguf.py`) on one
  machine, then split across two agents with RPC through the tunnels; the answers must match.
  CI builds llama.cpp with RPC for it.

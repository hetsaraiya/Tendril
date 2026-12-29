# Share one model with friends

Two to eight people can run one GGUF together. Each machine holds a
different range of transformer blocks. Every prompt uses the entire group.
Each person gets a local dashboard and OpenAI-compatible chat endpoint.
The host controls the model and sees all requests.

This feature is experimental. Use it with people you trust and weights
you have permission to share. Use a small model to test the route first.

## Start a group

Install from the **same revision** on every computer with Rust 1.91 or newer.
From the project root, run the following commands on each machine.

```bash
cargo install --locked --path crates/tendril-cli
tendril setup
```

Setup verifies the SHA-256 hashes of the [llama.cpp b13733 packages](https://github.com/ggml-org/llama.cpp/releases/tag/b13733)
and installs them for the current user. It supports Apple Silicon with
Metal, Linux x86-64 with CUDA 12.8, Linux arm64 with CUDA 13.5 and Linux
CPU builds. Supply a compatible GPU driver on NVIDIA machines. Verify the
listed accelerator before continuing. If several NVIDIA devices are visible,
choose one with `export CUDA_VISIBLE_DEVICES=0` before starting Tendril.

The host needs disk space for the entire model. A worker needs space
for its own large cached tensors. Run `tendril doctor` to see the cache
drive. To use another drive, set `TENDRIL_CACHE` on that machine before
running Tendril, for example `export TENDRIL_CACHE=/Volumes/Models/tendril`.

On Linux and macOS, the live group checks the host's available disk space
before asking anyone to start. It counts the known sizes of missing GGUF
shards and the vision projector together, allowing for space already
allocated to partial downloads. A member using `--prefetch` also checks
its own drive before fetching missing tensors. These checks cannot
reserve space. Leave room for metadata, repairs and other programs.
Unknown sizes and volumes that cannot report free space are skipped.

Start with a local file, the first shard of a split GGUF, or a pinned
Hugging Face file. For example, the following is a small text model.

```bash
model=bartowski/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q4_K_M.gguf@09816acd5d99df7be770d85ea30822623dab342c
tendril plan --friends --cluster examples/friends.toml "$model" --explain
tendril serve --friends 3 --name air --max-memory 8GiB "$model"
```

Count the host in `--friends 3`. Send only the private invitation to
the other two participants. Keep the host control token to yourself.
On the first friend's machine, run the following and paste the invite
when prompted. The input is hidden.

```bash
tendril join --invite --name east --max-memory 16GiB
```

On the second friend's machine, use a different name.

```bash
tendril join --invite --name west --max-memory 16GiB
```

Keep all terminals open. The host waits for the full group, checks each
machine and loads the model once. When ready, each person can open
**http://127.0.0.1:8080** on their own machine, use
`http://127.0.0.1:8080/v1` in an OpenAI client or run the following.

```bash
tendril status
tendril chat -p "What is the capital of France?"
```

Use `--port 8081` if the local port is taken, then pass
`--url http://127.0.0.1:8081` to the local CLI client. There are three
shared chat slots by default. They are available to any participant.
Extra requests can queue. The host can start without a model and run
`tendril load MODEL` to review the real plan before downloading weights.

### Reduce the wait for a new prompt

On the **host only**, you can try a client that batches requests for
information about each new prompt shape. This helps most when round trips
are slow. See the [measured benefit and limits](#time-to-first-token-on-three-networks).
Members keep the usual `tendril setup`. They can also
[fetch smaller weights](#reduce-the-hosts-upload) when joining.

Use the same model and memory limits as above. Building requires Git,
Bash, CMake, Ninja, tar, patch and a C++17 compiler. Set
`CMAKE_BUILD_PARALLEL_LEVEL=1` to reduce compiler memory use.

```bash
tendril setup --wan
tendril serve --friends 3 --wan --name air --max-memory 8GiB "$model"
```

The first command builds two client libraries from the pinned b13733
commit and checks that the resulting server can see the accelerator.
It keeps the original installation for workers and normal sessions.
If you already have the llama.cpp Git repository with that commit, add
`--llama-source /path/to/llama.cpp` to the setup command. The build reads
the committed source and leaves the checkout alone.

Unset any `TENDRIL_LLAMA_SERVER` override before selecting `--wan`.
Omit `--wan` when starting the host to return to the stock release.
Both clients use the same model files and member disk caches. This is
experimental. We tested the installer on Linux x86-64 CPU and the two
libraries on CUDA. The Apple Silicon and Linux arm64 build paths still
need hardware testing.

### Resume a host download

For a large Hugging Face file, include its full 40-character commit
in the model reference as above. If the host stops during the download,
repeat the same load with the same cache directory. Tendril checks saved
32 MiB chunks against local SHA-256 receipts and downloads missing or
damaged chunks again. Keep the `.part` and `.source` files together.
Changing revisions or using a moving branch such as `main` starts an
interrupted file from the beginning. These checks protect partial
downloads against local corruption. The original bytes still come from
the configured model repository.

## How much fits

Copy [the example](../examples/friends.toml) and enter each person's
available memory. The first machine is the host. The offline preview reads
GGUF headers and uses the same layer planner as the live group. Use
`--offline` with an existing local file to avoid network lookups.

- An Air contributing 8 GiB has one 8 GiB budget. Both Apple Silicon and
  the [GB10 in a DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
  share memory between the CPU and GPU. See the
  [Spark example](../examples/friends-spark.toml).
- A nominal 16 GB T4 cannot usually donate all 16 GB. Our test T4 reported
  14,821 MiB free. The example deducts 600 MiB for CUDA before planning.
  Check both cards on the actual machines.
- `--max-memory` is a planning ceiling. Tendril uses the lower of that
  ceiling and the available budget. It accounts for per-chat context,
  the output head, load buffers, workspace and a margin. It cannot impose
  a hard OS limit on an external engine. Close memory-heavy applications
  if a machine is short.

For example, on the Air and two T4 budgets, preview the 31.56 GB
quantization of Bolt 74B for three 2,048-token conversations.

```bash
model=unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf@34841e360524d421c564cc3ed247aa04a865473b
tendril plan --friends --cluster examples/friends.toml --text-only "$model"
```

The header-based estimate places blocks 0–40 and 41–76 on the T4s and
77–87 on the Air. The estimated first upload is 25.34 GB. At a sustained
20 Mbit/s upstream that alone takes about 2 hours 49 minutes before
protocol overhead. The vision projector exceeds this group's budget.
Use `--text-only` on the host's `serve` or `load` command to skip it.
To use images, select a smaller compatible vision model and its matching
`mmproj` file, or give the host a larger budget. The host handles image
encoding. These are capacity estimates. No Apple hardware contributed
to the measurements below.

### An Air, a T4 and a DGX Spark

The [Spark example](../examples/friends-spark.toml) budgets 8 GiB on
the Air, 14,221 MiB on the T4 and 100 GiB on the Spark. We read the
headers for three quantizations of [Nemotron 3.5 Super VL 120B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF/tree/75a5829055f69a0359085ae6bbd0a81b60bc05c6).
These are [estimates](../tools/gpu_bench/results/friends-spark-members.jsonl)
for three 2,048-token chats, including the 1.73 GB vision projector.
We have yet to run this group on the actual hardware.

| Quantization | Total weights | Estimated fit | Blocks on T4 | Blocks on Spark | Blocks on Air |
| --- | ---: | --- | ---: | ---: | ---: |
| UD-Q4_K_XL | 88.63 GB | Yes | 81–87 | 0–80 | 88 |
| UD-Q5_K_XL | 112.43 GB | Yes | 0–9 | 10–87 | 88 |
| UD-Q6_K_XL | 122.71 GB | No | — | — | — |

The middle option exceeds the Spark's **100 GiB contribution** by
itself. The host has only 210 MiB to spare after the planner's reserves
in both fitting plans. Check its available memory again before loading.
It needs disk space for all the shards and the projector.

To check the 88.63 GB option, use the first of its three shards.

```bash
model=unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-Q4_K_XL-00001-of-00003.gguf@75a5829055f69a0359085ae6bbd0a81b60bc05c6
tendril plan --friends --cluster examples/friends-spark.toml --wan \
  --context 2048 --concurrency 3 --upload-mbps 40 --explain "$model"

# On the Spark, using the same model value
tendril prefetch "$model" --wan --layers 0-80 --estimate
# On the T4
tendril prefetch "$model" --wan --layers 81-87 --estimate
```

The estimates use the optional [WAN client](#reduce-the-wait-for-a-new-prompt).
With empty caches, the Spark would download 74.31 GB of eligible weights
and the T4 would download 8.30 GB. We checked the two workers' estimates
independently against the host plan. The 112.43 GB option changes the
ranges and raises those figures to 95.43 GB and 10.98 GB respectively.
Use the ranges in your own plan if any settings or memory limits differ.

## Reduce the host's upload

For a **public** Hugging Face GGUF, the members can each download large
weight tensors from the repository. This is useful when the host's upload
speed is the bottleneck. The host still needs a full copy on disk.
Each member chooses the file locally. The host cannot supply a download
URL through an invitation.

First use `tendril plan --friends` to see how many bytes are eligible.
Use the exact model file and commit from the host, including the same
quantization. For example, a member joining the text-only Bolt group above
can set the same `model` variable and then run the following.

```bash
model=unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf@34841e360524d421c564cc3ed247aa04a865473b
tendril join --invite --name east --max-memory 16GiB --prefetch "$model"
```

The stock host checks its members' caches for weights over 10 MiB.
The optional WAN host checks weights over 1 MiB. For that host, add
`--wan` to the plan and to each member's direct download commands.
Workers still use the stock RPC server. For example, on the first member
in the Bolt group, use the following.

```bash
tendril join --invite --wan --name east --max-memory 14221MiB --prefetch "$model"
```

Each member chooses this option independently. Omitting it leaves
smaller weights for the host to send on a cache miss. Selecting it with
a stock host downloads extra weights that the host will send again.
The WAN client can also add round trips on an empty member cache.

The worker reads up to four shard headers at once, then fetches up to
six ranges at once within its assigned blocks. Nearby tensors share a
request. Skipped data between tensors is limited to 1 MiB or 10% of the
next tensor, whichever is smaller. If a transfer breaks, the worker
resumes at the first unfinished tensor. It uses the standard llama.cpp
b13733 cache. A SHA-256 receipt verifies the local copy before
reuse. The first download trusts HTTPS and the selected public revision.
No Hugging Face token is sent. Smaller tensors, other cache misses and
inference traffic still cross the group link. Each member needs internet
access and disk space for the cached tensors. If the source does not
support ranges, rejoin without `--prefetch` and reload on the host.

For the text-only Bolt example with 41 and 36 remote blocks, members
can fetch 24.82 GB of the 25.34 GB with the stock client or 25.32 GB
with the WAN client. The [WAN header estimates](../tools/gpu_bench/results/friends-plans-wan.jsonl)
leave 21.72 MB of weights for the host to send. Transfer overhead and actual cache hits
determine the real saving. Direct downloads can take longer on fast local
links and for models with few eligible tensors, so each member opts in.

### Estimate transfer time on a home connection

Give the host's total upload speed in whole Mbit/s. Both friends share
that connection. For the pinned Bolt model above, try the same plan
with and without `--wan`.

```bash
tendril plan --friends --cluster examples/friends.toml --text-only --upload-mbps 40 "$model"
tendril plan --friends --cluster examples/friends.toml --text-only --upload-mbps 40 --wan "$model"
```

At a steady 40 Mbit/s the 25.34 GB assigned to friends would take
**84.5 minutes** to upload to empty caches. Preparing all eligible
weights in advance leaves about 105 seconds of weight transfer with
the stock client or 4.34 seconds with the WAN client. The estimates
exclude member downloads, transport overhead, round trips and engine
startup. Allow additional time for the group to become ready.

For a fitting plan, `--json` includes `host_upload.mbps`,
`host_upload.cold_weight_s` and `host_upload.prepared_weight_s` when
you supply a rate. The rate does not change the layer assignments.

### Prepare a slow member before the group meets

Run `tendril plan --friends --cluster examples/friends.toml --explain`
with the pinned model and the intended chat settings. Each eligible
worker gets a suggested command and a cache budget. The range is inclusive,
following the human-readable plan. For the text-only Bolt example, the
first T4 can prepare its own 41 blocks before receiving an invitation.

```bash
model=unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf@34841e360524d421c564cc3ed247aa04a865473b
# Check what is missing before downloading weights
tendril prefetch "$model" --layers 0-40 --estimate
# Prepare the cache if the estimate fits your budget
tendril prefetch "$model" --layers 0-40 --max-cache 13GiB
# Later, when the host is online
tendril join --invite --name east --max-memory 16GiB --prefetch "$model"
```

`--estimate` reads the public shard headers as needed and saves the
tensor locations. It verifies existing files without downloading or
repairing weights. The terminal shows free space when available. With
`--json`, `missing_bytes` includes any damaged
tensors and `reused_bytes` counts only verified data. For the download,
use the full `tensor_bytes` as the minimum `--max-cache` budget. The
estimate excludes header requests, transfer overhead and unrelated files.
Neither command needs a GPU reservation.

Keep the same `TENDRIL_CACHE` setting for both commands. When the live
plan changes, Tendril can reuse overlapping blocks. It fetches any
missing eligible weights for the actual range. Previously cached
blocks remain available on disk.

Tendril saves the tensor locations for each pinned shard alongside
the member's cache. If all the locations and weights are intact,
`join --prefetch` can verify the assignment without contacting the
model repository again. The member still needs a route to the host.
A missing or damaged index triggers a fresh header lookup. Changes
to the model revision use separate indexes. An index larger than
16 MiB is read from the repository on each join.

When the host uses `--wan`, include it on `plan --friends`, `prefetch`
and `join --prefetch`. The larger eligible set may need a larger budget.
Use the byte limit printed by the matching plan.

`--max-cache` limits the total eligible tensor bytes for the requested
range, including cache hits. It excludes headers, retries, gaps between
tensors and existing files outside the range. A budget that is too small
stops before tensor downloads. Use `--json` to see payload bytes fetched
and reused. The planner's JSON layer intervals have an exclusive end.
For example, `[0,41]` corresponds to `--layers 0-40`.

### Run the three-person Bolt example

Use the pinned `model` value above on all three machines and run
`tendril setup` on each one first. This example uses the planning limits
from [friends.toml](../examples/friends.toml). The 8 GiB host needs
enough **disk** space for the entire 31.56 GB file. Each worker needs
about 12.5 GB of cache space plus headroom. Check your actual budgets
with `tendril plan` first. The Apple Silicon example is a projection.

Start the host, then privately share the invitation it prints.

```bash
tendril serve --friends 3 --name air --max-memory 8GiB --text-only \
  --context 2048 --concurrency 3 --auto-recover "$model"
```

Run one of these commands per worker. Paste the invitation when
prompted. The optional pre-join download above uses the same cache.

```bash
# First worker
tendril join --invite --resume --name east --max-memory 14221MiB --prefetch "$model"

# Second worker
tendril join --invite --resume --name west --max-memory 14221MiB --prefetch "$model"
```

Each person can now use `tendril chat` in a second terminal once
`tendril status` shows the model is ready. For the optional faster
client, follow [the host installation steps](#reduce-the-wait-for-a-new-prompt)
and add `--wan` to the host and each participating member's prefetch commands.

## Network options

1. **Default.** Both ends use iroh rendezvous to find a direct encrypted
   UDP path. If a direct path cannot be established, Tendril stops that
   connection. A public relay is never selected for bulk model transfers.
2. **Reachable private address.** If everyone is on a VPN, add, for
   example, `--direct 100.64.0.4:7421` to the host command. Replace the IP
   with the host's own reachable interface. Members use the invitation as
   usual. Allow UDP to that port from the group.
3. **Private relay.** If direct UDP is blocked, use a trusted HTTPS
   relay with WebSocket support. Add the same `--relay https://relay.example.org`
   to the host and each join command. This mode forces relay traffic.
   Budget for relay bandwidth, egress cost and latency on every token.

To run your own relay, build the optional binary on the relay machine.
Run it behind an HTTPS reverse proxy which forwards WebSocket upgrades
to `127.0.0.1:7443`. Use a dedicated hostname and a valid certificate.

```bash
cargo build --release --locked -p tendril-cluster --features relay --bin tendril-relay
umask 077
mkdir -p "$HOME/.config/tendril"
export TENDRIL_RELAY_TOKEN_FILE="$HOME/.config/tendril/relay-token"
test -e "$TENDRIL_RELAY_TOKEN_FILE" || openssl rand -hex 32 > "$TENDRIL_RELAY_TOKEN_FILE"
target/release/tendril-relay 7443
```

Give each participant a private copy of the relay token file and export
`TENDRIL_RELAY_TOKEN_FILE` pointing at that copy on each computer. Keep the
relay token separate from the group invitation and host controls.
The relay can observe connection metadata and traffic volume. The
QUIC sessions terminate on the participants' machines.

## Control, privacy and recovery

- Keep the dashboard, engine and [experimental RPC service](https://github.com/ggml-org/llama.cpp/blob/b13733/tools/rpc/README.md)
  on loopback. Never forward their TCP ports. Local applications with
  access to those ports can use them. Avoid shared, untrusted systems.
- Workers receive weights and intermediate activations. Large tensors can
  remain in the worker's cache after exit. The host can read requests,
  including images. The invitation grants access for one host session.
  Restart the host to invalidate it. Use a new `--invite-file PATH` for
  non-interactive hosting. On a member, `--invite-file PATH` replaces
  `--invite`. Transfer that file privately and remove it when finished.
- If a participant disappears, the model becomes unavailable. After
  detection, chat returns HTTP 503. On the host run `tendril unload`,
  reconnect the missing participant, then run `tendril load "$model"`
  with the same options. Running requests and the KV cache do not survive.
  Reuse the same participant names. With unchanged inputs, the planner
  breaks equal-cost ties by name so joining in a different order keeps
  each worker's cached blocks useful.
  If the host restarted, everyone needs its new invitation.
- If the plan fails, review its per-machine shortfalls. A smaller
  quantization, a different host, `--context 1024`, `--concurrency 1`
  or omitting the projector can help. Recheck the plan before loading.

### Reload automatically when a friend comes back

Add `--auto-recover` to the host command. Each friend who may restart
their process should use `--resume` from the **first** join onward.
For example, use the following on the host and one member respectively.

```bash
tendril serve --friends 3 --auto-recover --name air --max-memory 8GiB "$model"
tendril join --invite --resume --name east --max-memory 16GiB
```

The other friend should choose a different name. Use the same invitation
and name when rejoining. An uninterrupted join process reconnects with
its existing identity. With `--resume`, Tendril saves a private key under
the user's configuration directory in `tendril/friends`, scoped to this
host session and member name. Keep it private. A replacement machine
with just the name and invitation cannot trigger a reload. If the key is
lost, use the manual unload and load steps above.

This also covers a friend dropping out while the model loads for the
first time. If their connection breaks during a weight transfer, the
engine can fail before the host notices the disconnect. Once the host
engine has started, a departure within 60 seconds of that failure can
trigger recovery. An engine error on its own does not trigger an initial
retry. A failed worker setup before the host engine starts still needs
the host's attention.

The original group must be complete and stable for six seconds. Each
machine checks its available memory again and the host recalculates
placement. The host compares model metadata and local file sizes and
modification times. Pin remote model revisions to avoid changes under
a moving branch. Recovery does not hash the entire local model.

Recovery retries after 15 and 45 seconds and stops after three attempts.
Ten minutes of uninterrupted service restores the retry allowance.
Removing a member or unloading the model cancels automatic recovery.
Requests made during an outage can fail with HTTP 503. Clients must
resend interrupted prompts. A host restart still requires a new invitation.
On a normal Ctrl+C, the member signals the host before exiting. A
silent network outage can take longer to detect.

In [five Linux CPU checks](../tools/gpu_bench/results/friends-startup-recovery-cpu.jsonl),
we stopped a member process or cut its network link during the first
SmolLM2 load, then stopped it again after two rounds of chat. All
45 answers matched. Automatic recovery needed zero host commands
per interruption. Manual recovery needed two. With the optional WAN
client, the host noticed the outage after 28.6 seconds and the model
was ready 12.2 seconds after the link returned. These were simulated
links on one machine. Recovery time on a large model depends on how
much data must be transferred again.

## Evidence

### Two services and three cloud networks

In the [cross-provider test](../tools/gpu_bench/results/friends-lightning-2026-12-29.json),
Lightning AI supplied an L4 on Google Cloud. Modal supplied the T4
host on AWS and an A10 on Oracle Cloud. Each machine ran the same
Tendril executable. The L4 connected with the invitation and used only
its own local member API. All three GPUs held weights of one SmolLM2
135M Q4_K_M. The model had three 512-token slots.

Group formation took 340.92 seconds, including cloud provisioning. The
load then took 78.15 seconds and the host sent 77.26 MB. The three
overlapping requests answered Paris, Tokyo and Rome correctly in
39.82–40.56 seconds, eight generated tokens each. The slow cold start
includes initial GPU work and wide-area round trips. This small test
demonstrates shared inference across two services with separate network
paths. It had no speed control or consumer hardware.

### Time to first token on three networks

We kept one [three-GPU group](../tools/gpu_bench/results/friends-wan-2026-12-29.json)
running while switching the host between stock llama.cpp b13733 and the
[optional RPC client](../tools/llama_rpc/README.md#fewer-round-trips-on-slow-links).
The AWS T4 ran the host and the last block. The Lightning AI L4 on Google
Cloud held 14 blocks and the Oracle Cloud A10 held 15. Modal supplied the
T4 and A10. Round-trip times at readiness were 70–73 ms and 40–42 ms.

We used SmolLM2-135M-Instruct Q4_K_M, three 512-token slots and four
deployments in release, patched, patched, release order. Each began with
three overlapping chats. Then the host sent five different prompt lengths
one at a time, followed by two repeats. All **40 replies** matched across
deployments in text and generated token count.

| New lengths, 10 matched pairs | Stock median | Patched median | Median time saved per pair | Least time saved |
| --- | ---: | ---: | ---: | ---: |
| First text | 3.376 s | 1.361 s | 59.7% | 59.3% |
| Complete reply | 4.253 s | 2.214 s | 47.9% | 46.9% |

Both passes saved 59.7% to first text. Full replies saved 47.9% and
47.7% in the two passes. On the four **repeated lengths**, the median
paired saving for a full reply was only 0.9%, and one pair took 3.2%
longer. There were only eight or nine generated tokens per answer.
These figures describe short prompts on a split model. They do not
measure steady token generation or compare with a single GPU. The first
deployment also paid cold startup costs, so load time and the opening
chat round are excluded from those comparisons.

To [reproduce the comparison](../tools/gpu_bench/README.md#compare-two-rpc-clients-on-the-same-three-gpus)
or check it without cloud access, run the offline report from the repository root.

```bash
python3 tools/gpu_bench/friends_wan.py --report tools/gpu_bench/results/friends-wan-2026-12-29.json
```

### Does the speedup hold on Bolt 74B?

We repeated the [four deployments on Bolt 74B UD-IQ3_XXS](../tools/gpu_bench/results/friends-bolt74-wan-2026-12-29.json)
using one AWS T4, Google Cloud L4 and Oracle Cloud A10. Modal supplied
the T4 and A10 and Lightning AI supplied the L4. The three machines
stayed connected for all four deployments. The L4 held 41 blocks, the
A10 held 36 and the T4 held 11. Link round trips at readiness were
13–14 ms and 40–41 ms. The GPU weight buffers exceeded every card's
physical memory in all four deployments.

The two clients used the same 10 MiB weight lookup threshold. Each
participant had a 2,048-token slot. All **40 replies** matched in text
and token count. The five serial prompts had 23, 24, 56, 36 and 44
tokens. Replies used 2–10 tokens.

| New lengths, 10 matched pairs | Stock median | Patched median | Median time saved per pair | Least time saved |
| --- | ---: | ---: | ---: | ---: |
| First text | 10.354 s | 3.004 s | 70.8% | 68.8% |
| Complete reply | 10.606 s | 3.341 s | 69.0% | 64.6% |

The two passes saved 70.1% and 71.2% to first text, and 67.8% and
69.6% for complete replies. On the four **repeated lengths**, median
paired savings for a complete reply fell to 0.6%. One pair took 4.1%
longer. The comparison excludes loading and the three simultaneous
opening chats. It measures short questions on a split model. Long
answers and single-GPU speed would require separate tests.

The first two attempts ended when the controller stopped and when
the A10 was reclaimed. The table uses only the subsequent complete
session. To check the numbers offline, run the following.

```bash
python3 tools/gpu_bench/friends_wan.py --report tools/gpu_bench/results/friends-bolt74-wan-2026-12-29.json
```

### A 31.56 GB model on three separate networks

In the [two-provider Bolt 74B run](../tools/gpu_bench/results/friends-bolt74-lightning-2026-12-29.json),
Lightning AI supplied the Google Cloud L4. Modal supplied the AWS T4
host and Oracle Cloud A10. Each participant ran one copy of Tendril
with one GPU. They shared a single text-only UD-IQ3_XXS GGUF. The
machines contributed 41, 11 and 36 transformer blocks respectively.
All 89 layers including the output layer were offloaded. The 29,671.49
MiB of GPU weight buffers exceeded the largest card by 6,637.49 MiB.

The L4 prepared 12.40 GB in 36.80 s before joining. The two workers
cached 24.82 GB of eligible tensors. The T4 sent **555.88 MB** through
readiness. Provisioning, downloading and joining took 507.51 s and
loading took 308.75 s. The serving process used the same two patched
libraries as the small-model comparison above.

All three local endpoints answered concurrently in the first round.
Paris, Tokyo and Rome matched the earlier three-cloud run in text
and token count. Cold replies took 119.05–121.61 s. The runner read
a shorter default time limit inside the remote process and stopped
after one round. There is no warm result from this run. The runner
now derives the deadline from the requested case and providers.

#### Earlier seven-round result

In the [Bolt 74B trial](../tools/gpu_bench/results/friends-bolt74-2026-12-29.json),
one text-only UD-IQ3_XXS GGUF served all three people. Modal provisioned
three machines in different clouds, with no shared disk. The team used
an authenticated internet relay. The T4 hosted the group and contributed
8 GiB to the plan. Its memory limit simulated a smaller participant.

| Machine | Physical GPU memory | Planning limit | Transformer blocks | GPU memory in use at final sample |
| --- | ---: | ---: | ---: | ---: |
| Google Cloud L4, eastern US | 23,034 MiB | 14,221 MiB | 0–40 | 12,642 MiB |
| Oracle Cloud A10, eastern US | 23,028 MiB | 14,221 MiB | 41–76 | 12,661 MiB |
| AWS T4, western US | 15,360 MiB | 8,192 MiB | 77–87 | 5,759 MiB |

llama.cpp reported **89/89 layers offloaded**, including the output layer.
The GPU model buffers alone totaled **29,671.49 MiB**. They exceeded
the largest card by 6,637.49 MiB. The last column includes runtime
memory as well. No Apple device took part.

The workers fetched 224 large tensors (24.82 GB) directly. The host sent
550.67 MB through readiness, including overhead. Loading took 414.15 s
after group formation. Initial downloads and joining took another 268.08 s.
With three 2,048-token slots, **21 of 21 short answers were correct**.
Each round contained one simultaneous request from each local endpoint.
The slowest reply per round took 170.71, 57.05, 29.55, 2.69, 3.66, 3.03
and 2.69 seconds. The model answered simple geography questions with a
city name. Longer answers will take more time. There was no single-card
speed comparison for this run.

### Qwen4 vision on two providers

The [Qwen4-35B-A3B Q4_K_M run](../tools/gpu_bench/results/friends-qwen4-lightning-2026-12-29.json)
used one sharded GGUF and a Q8 vision projector. A Lightning AI L4 on
Google Cloud held blocks 0–15. Modal supplied the Oracle Cloud A10
with blocks 16–31 and the AWS T4 with blocks 32–39 and the projector.
The group had three 2,048-token slots and used the same host client
libraries as the two-provider Bolt run.

Each local endpoint submitted a different solid-color image per round.
The colors rotated among endpoints. All **21 of 21** answers were
correct across seven overlapping rounds. The slowest answer took 67.45 s
in the first image round. The median of the slowest replies in the other
six rounds was 5.14 s. A separate initial text question took 78.46 s.
These one-word checks exercise the image path and shared access. They
provide little information about complex visual reasoning.

Group formation, including downloads, took 484.88 s. Loading took
another 276.67 s. The two members fetched 129 tensors totaling 15.30 GB
directly. The host sent 967.53 MB through readiness. The engine reported
41/41 layers offloaded. Its 19,861.46 MiB of GPU weight buffers exceeded
the configured 8/10/10 GiB shares but fit within the largest physical
card. Some weights remained on disk. This run had no single-GPU control.

### Smaller text and image controls

The [three-cloud text run](../tools/gpu_bench/results/friends-2026-12-29.json)
used a T4 on AWS, an L4 on Google Cloud and an A10 on Oracle Cloud.
Modal provisioned all three machines. Connections used an external
authenticated relay. One SmolLM2 Q4_K_M file loaded across the three GPUs
in 64.32 seconds. Three overlapping eight-token responses matched the
single-T4 reference exactly. The cold requests took 33.85–34.04 seconds
each. This small model fits on one GPU. The test establishes distributed
execution and shared access. It does not establish a speed gain.

The [three-cloud vision run](../tools/gpu_bench/results/friends-series-2026-12-29.json)
then placed eight blocks of LFM3-VL-2B Q4_K_M on each GPU. The T4
and F16 projector ran on AWS in the western US. The L4 and A10 ran
on Google Cloud and Oracle Cloud in the eastern US. All **21 color
answers** across seven overlapping rounds matched the single T4
reference byte for byte. The first load sent 599 MB to the two
members. Loading took 145.96 seconds. The slowest request in the first
round took 125.02 seconds, with a 7.02 second median across the next
six rounds. These are simple image tests with a small model. The
reference used serial requests and does not give a concurrency baseline.

In a [second seven-round run](../tools/gpu_bench/results/friends-prefetch-2026-12-29.json)
using `--prefetch`, the two workers fetched seven large tensors directly.
The L4 and A10 exchanged block ranges between these two runs. The ranges,
budgets and total assigned bytes stayed the same.
The host sent **507.0 MB** through readiness, down from **598.9 MB**
(15.3% less). The same 21 answers matched. Load times were similar,
146.16 s with direct downloads and 145.96 s without. The
[local CPU comparison](../tools/gpu_bench/results/friends-prefetch-cpu.jsonl)
also reduced host bytes but added 31 seconds to startup. These
measurements count host traffic only. Every worker still has to download
its weights from somewhere.

In a [four-run local test](../tools/gpu_bench/results/friends-cache-wan-cpu.jsonl)
we kept the same WAN client, LFM3-VL model, F16 projector, 1/12/11
block split and three 512-token slots. We changed only which weights
members downloaded directly. With the 1 MiB threshold, the two members
fetched 115 tensors instead of 11. **Median host upload fell 74.2%**,
from 939.95 MB to 242.69 MB through readiness. All 12 image answers
matched and the final cache sizes were identical. Median loading took
95.73 s with the smaller threshold and 62.37 s with the default.
This test used one Linux CPU machine and fresh caches. Use the smaller
threshold when host upload is scarce, or prepare the weights in advance.

We then [limited the host to 40 Mbit/s](../tools/gpu_bench/results/friends-uplink-40mbit-cpu.jsonl)
shared between both members. Each prepared its assigned blocks in advance
from the pinned public file. The three CPU processes used separate Linux
networks with direct connections and 25 and 50 ms of added one-way delay.
Both settings used the same WAN host, 1/12/11 split and LFM3-VL image prompts.

| Median of two runs per member setting | Over 10 MiB | Over 1 MiB |
| --- | ---: | ---: |
| Both members preparing in parallel | 30.93 s | 96.81 s |
| Host launch to group ready | 217.49 s | 75.28 s |
| Preparation plus launch to ready | 248.42 s | 172.09 s |
| Bytes on the shared uplink through readiness | 962.67 MB | 247.56 MB |

The smaller threshold cut the wait after launch by **65.4%**. It also
saved time in both orders when counting public downloads, which ran
over the local internet connection and varied between trials. All 24
image replies matched. This measures startup on simulated home links.
It cannot predict token speed or another household's download rate.

In a [separate join test](../tools/gpu_bench/results/friends-prefetch-offline-cpu.json),
both members ran `join --prefetch` after losing access to the repository.
They verified 820 MB of prepared tensors, loaded the model and served
two correct image replies each. The host also answered twice. When
one member disconnected, the other received HTTP 503.

The [Granite 4.2 3B run](../tools/gpu_bench/results/friends-granite-2026-12-29.json)
limited the T4 to 2 GiB and the L4 and A10 to 1,675 MiB each. This put
the 2.24 GB of weights above each planning budget. The same cards can
fit the model individually with the limits removed. Both this run and
[the direct-download run](../tools/gpu_bench/results/friends-granite-prefetch-2026-12-29.json)
used the same binary, 14/14/12 blocks, three 1,024-token slots and all
41 GPU layers including the output layer. In each run, all **21 replies**
to three short geography questions matched the single-T4 control.

Direct downloads of 84 tensors cut the host's upload through readiness
from **1,343.52 MB to 261.84 MB** (80.5% less). Loading took 131.45 s
and 102.06 s respectively. The T4 moved from the eastern to the western
US and the link latencies changed. This pair measures a large upload
saving. It cannot isolate how much of the timing change came from the
download option. The slowest cold request still took 78–82 seconds.

The [namespace tests](../tools/gpu_bench/results/friends-netns-cpu.jsonl)
ran on a single Linux CPU machine on three isolated IP networks.
All three clients received replies from a 1.47 GB LFM3-VL model
with each planning limit set to 1,200 MiB. The color probes returned
red, green and blue. With vision disabled, the 1.09 GB text tensors
exceeded each 960 MiB limit. After a worker left, the remaining clients
lost access and the returning worker could chat after reload.
The [header sweep](../tools/gpu_bench/results/friends-plans.jsonl)
records all twelve projected layouts, including ones that failed.

The [first Qwen4-35B-A3B Q4_K_M image trial](../tools/gpu_bench/results/friends-qwen4-cold-2026-12-29.json)
reached readiness in 359.62 s with 16/16/8 blocks, three 2,048-token
slots and a Q8 projector. The engine reported all 41 layers offloaded
but the first image response stream was incomplete. We excluded it
from quality and speed measurements. Qwen4 kept part of the model on
disk. Its 19,861.46 MiB of GPU weight buffers fit on the largest
physical card, even though they exceeded any one configured budget.

Two earlier image tests were incomplete. The [three-way trial](../tools/gpu_bench/results/friends-vision-2026-12-29.json)
reached warm-up before the readiness deadline. In the
[US–Europe trial](../tools/gpu_bench/results/friends-pair-2026-12-29.json)
the model loaded in 101.60 seconds and the remote worker hit its time
limit before a complete reply. Both attempts are excluded from quality
and speed comparisons. See [the reproduction guide](../tools/gpu_bench/README.md).

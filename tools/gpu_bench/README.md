# Tendril GPU experiments

The [results and limits](../../docs/gpu-benchmarks.md) cover small model controls,
multimodal inference, separate machines, and forced failures. The analysis and
unit tests run offline with Python 3.12 and the standard library.

```bash
python3 -m unittest discover -s tools/gpu_bench
python3 tools/gpu_bench/analyze.py tools/gpu_bench/results/2026-12-28.jsonl
```

## Shared model across different networks

Read the [friends guide](../../docs/friends.md) for deployment. Build both
executables before running the checks. The plan sweep reads the pinned
public headers in [models.json](models.json) and prints twelve estimates.
These estimates are independent of the GPU measurements.

```bash
cargo build --release --locked --workspace --features tendril-cluster/relay
python3 tools/gpu_bench/friends_plans.py > /tmp/tendril-friends-plans.jsonl
python3 tools/gpu_bench/friends_plans.py --wan > /tmp/tendril-friends-plans-wan.jsonl
export BENCH_BIN="$PWD/target/release"
```

To check the [Air, T4 and Spark estimates](results/friends-spark-members.jsonl),
read the pinned Nemotron 3.5 Super VL 120B headers and run each worker's
own `prefetch --estimate` in an empty temporary cache. The script compares
the bytes to the host plan, verifies that no tensor data was cached and
skips worker requests for plans that exceed the budgets. These commands
use public header requests and no GPU time.

```bash
python3 tools/gpu_bench/friends_plans.py --wan --spark-members
```

For a free relay rehearsal on Linux, put the CPU version of b13733
on PATH, including both llama-server and ggml-rpc-server. Supply the
pinned SmolLM2 file from [friends_run.py](friends_run.py) as `$smol`.
The vision tests use the LFM3-VL-2B Q4_K_M file and its F16 projector
from the manifest. Set `$vision` to the main file and `$mm` to the projector
in the same directory. Only the host is passed model paths.

```bash
python3 tools/gpu_bench/friends_run.py --bin "$BENCH_BIN" "$smol"
python3 tools/gpu_bench/friends_run.py --bin "$BENCH_BIN" "$smol" --external
python3 tools/gpu_bench/friends_run.py --bin "$BENCH_BIN" "$vision" --projector "$mm"
python3 tools/gpu_bench/friends_run.py --bin "$BENCH_BIN" "$vision" --projector "$mm" --pair
```

The namespace tests use three separate Linux networks on one CPU machine.
They require unprivileged user and network namespaces, iproute2, iptables,
and util-linux. The disposable router admits only member-initiated UDP to
the host. Tests check loopback listeners, role isolation, three concurrent
chats, unavailable chat after disconnect and optional recovery.
`--require-pooled` checks that the model weights exceed **every configured
planning budget**. This is a functional check, with no physical GPU claim.

```bash
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$vision" \
  --delay-ms 1 --max-memory 960MiB --require-pooled --text-only --recover
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$vision" \
  --delay-ms 1 --max-memory 1200MiB --require-pooled --vision
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$vision" \
  --delay-ms 1 --max-memory 960MiB --require-pooled --text-only --auto-recover
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$smol" \
  --delay-ms 1 --measure-server "$(command -v llama-server)" --auto-recover
```

To check the actual optional installation, use a Linux CPU machine
and keep the same per-user data directory between the two commands.
This checks which libraries the serving process mapped, sends two
rounds of simultaneous questions and verifies the same client and
answers after a worker restarts.

```bash
unset TENDRIL_LLAMA_SERVER TENDRIL_GGML_RPC_SERVER
"$BENCH_BIN/tendril" setup --wan
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$smol" \
  --delay-ms 25 --installed-wan --auto-recover
```

The [recovery checks](results/friends-recovery-2026-12-29.jsonl)
stop one member, require HTTP 503 while it is away, then restart its
join process. For the manual control use `--recover` in place of
`--auto-recover`. In the SmolLM2 test the number of host commands
fell from two to zero. All three answers matched before and after. Measured
from restarting the member, automatic reload took 9.79 s including
the six-second settling period. The scripted manual control took 3.02 s
excluding the initial unload. These are functional recovery tests on
one CPU machine. The text-only LFM3-VL test used the same network
delay with a 960 MiB planning limit on each participant.

The [first-load checks](results/friends-startup-recovery-cpu.jsonl)
interrupt a SmolLM2 transfer after the host has sent at least 1 MiB and
before the model is ready. `join` stops a member process. `network` takes
down its link on the disposable router while leaving the member running.
Both members use `--resume` so the test can compare the identities before
and after recovery.

```bash
for outage in join network; do
    for mode in --recover --auto-recover; do
        python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$smol" \
            --delay-ms 8 --measure-server "$(command -v llama-server)" \
            "$mode" --drop-during-load "$outage"
    done
done
```

Every run uses three 512-token slots, a 2 GiB budget per machine, 8 and
16 ms of added one-way delay, and greedy decoding with seed 17. After
two rounds of three simultaneous questions, the test stops the member
again and repeats the questions after it returns. Both outages must
produce HTTP 503 on the other member. Times to readiness start when
the link is restored or the member restarts, excluding the manual
unload. Automatic recovery includes a six-second wait on the first
attempt and 15 seconds on the second. These CPU tests count the host
actions needed for recovery. Each interruption took two host commands
in manual mode and zero in automatic mode. All 36 replies matched
across the four runs. Timings vary with CPU load.

The fifth run repeated the automatic link test with the installed WAN
client. All nine answers matched. The harness checks the mapped
libraries after each reload. To reproduce this run after `setup --wan`,
use `--installed-wan` in place of `--measure-server` and its path.

For the [CPU warm-up experiment](results/friends-warmup-cpu.jsonl), run
the following once per setting in order on, off, off, on, on, off, off,
on. Append `--skip-warmup` for off. The three clients ask the same prompts
as the three-GPU check, twice per trial. Both rounds must agree.

```bash
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$smol" \
  --delay-ms 25 --measure-server "$(command -v llama-server)"
```

The first member has 25 ms of added delay and the other has 50 ms,
on one direction only. The cold measurement includes startup and all
three initial answers. Median cold times were 22.35 s with normal warm-up
and 23.33 s with it disabled. The public CLI keeps the engine default.

### Member download benchmark

For a controlled image test, use a Linux CPU b13733 release on PATH.
Build the [WAN libraries](../llama_rpc/README.md#build-and-check) once
and keep that same host client for both settings. These commands require
the public pinned model source and create fresh temporary member caches.

```bash
for mode in --wan-prefetch '' '' --wan-prefetch; do
    python3 tools/gpu_bench/friends_run.py --bin "$BENCH_BIN" "$vision" --projector "$mm" \
        --client "$work/compare/wan" --prefetch ${mode:+"$mode"}
done
```

The [four local trials](results/friends-cache-wan-cpu.jsonl) used the
same two host libraries. The host checks weights over 1 MiB in both cases.
Members fetch only
weights above 10 MiB by default. With `--wan-prefetch`, each member
passes `--wan` to `tendril join --prefetch` and fetches weights over
1 MiB. Compare the host's bytes through readiness, including transport
overhead. Direct downloads come from the public repository and can take
longer than a local transfer.

To test a constrained upload, use the installed WAN client from the
namespace test above. Keep the pinned LFM3-VL GGUF and its F16 projector
in the same directory. These trials fetch the two member ranges into
fresh caches **before** starting the group. Stock and WAN here refer
only to the member download threshold. The host uses the same executable
and WAN libraries in every trial.

```bash
for mode in wan stock stock wan; do
    python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$vision" \
        --delay-ms 25 --installed-wan --vision --prepared "$mode" --upload-mbps 40
done
```

In the [four measured trials](results/friends-uplink-40mbit-cpu.jsonl),
the two peers share one Linux traffic control bucket on the host's
disposable network interface. The test checks that the rate limit took
effect and records its byte counter and drops. Only the host-to-member
paths have 25 and 50 ms of added delay. `prepare_s` measures concurrent
public downloads on the local internet connection. `load_s` runs from
host launch to readiness, and `cold_s` includes both loading and the first
three image replies. Add `prepare_s` once to include advance preparation.
Each participant asks a second time, then one disconnects and the
remaining member must receive HTTP 503.

For a [separate offline verification](results/friends-prefetch-offline-cpu.json), ask each joining process to
recheck its public source. At this point both member networks can
reach only the host's UDP port. The initial preparation still needs
internet access. This test exercises the saved tensor directories and
weight receipts. Both members verified their assigned portions of
820,224,000 bytes of weights. All six image replies matched. The
record is independent of the timing comparison above.

```bash
python3 tools/gpu_bench/friends_netns.py --binary "$BENCH_BIN/tendril" "$vision" \
    --delay-ms 25 --installed-wan --vision --prepared wan --upload-mbps 40 --verify-prepared
```

For the [command-line cache test](results/friends-prepare-2026-12-29.jsonl),
use a new directory. The first command must fail before downloading tensors.
The file is the pinned LFM3-VL-2B Q4_K_M used in the image checks.

```bash
export TENDRIL_CACHE="$(mktemp -d)"
src=LiquidAI/LFM3-VL-2B-GGUF/LFM3-VL-2B-Q4_K_M.gguf@1add221a5ea6c047fcf1eaaf2d247939d7cf8849
"$BENCH_BIN/tendril" prefetch "$src" --layers 0-10 --max-cache 64511999B --json
for range in 0-10 0-10 0-15 0-15; do
    budget=64512000B
    if [ "$range" = 0-15 ]; then budget=170000000B; fi
    "$BENCH_BIN/tendril" prefetch "$src" --layers "$range" --max-cache "$budget" --json
done
unset TENDRIL_CACHE
```

Five large tensors totaled 64,512,000 bytes. Repeating the range fetched
zero tensor bytes. Expanding to seven tensors reused all five and fetched
25,804,800 bytes. Repeating that range fetched zero tensor bytes again.
The tests include header lookups and local verification. Times measure a
single Linux client and depend on the public repository and link.

The [local HTTP measurements](results/friends-prefetch-http-2026-12-29.json)
use generated GGUF files with 384 MiB of eligible tensors and an HTTP
redirect per range. The test server simulates a 100 ms round trip, except
for the unlimited case. The original implementation was taken from
`d833f86` with the same test server and benchmark added. Each trial starts
empty and repeats with a verified cache. Three trials per implementation
ran in the order old, new, new, old, old, new on one CPU machine.

| Simulated download | Median cold before | Median cold after | Tensor requests before / after |
| --- | ---: | ---: | ---: |
| 32 × 12 MiB, 100 Mbit/s per connection | 18.95 s | 9.32 s | 32 / 16 |
| Same with a 300 Mbit/s total limit | 19.11 s | 12.30 s | 32 / 16 |
| Same with only a 300 Mbit/s total limit | 13.82 s | 11.80 s | 32 / 16 |
| 8 × 48 MiB, 100 Mbit/s per connection | 18.61 s | 11.64 s | 8 / 8 |
| 8 shards × 4 × 12 MiB, 100 Mbit/s per connection | 23.48 s | 9.78 s | 32 / 16 |
| 32 × 12 MiB, no pacing | 2.06 s | 1.96 s | 32 / 16 |

The warm runs made zero tensor requests. The eight-shard warm median
fell from 6.69 s to 2.96 s. Some single-shard warm medians regressed by
up to 0.30 s. The highest resident memory sample for the whole test
process, including its HTTP server, rose from 36,664 KiB to 52,460 KiB.
The grouped 32-tensor cases transferred 65,536 extra bytes. This measures
member cache preparation only. It excludes public CDN behavior, model
loading by the inference engine, and token generation.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
  cargo test --release --locked --all-features -p tendril-cluster --lib \
  prefetch::tests::bench -- --ignored --nocapture
```

The current test also measures [reusing the tensor directory](results/friends-prefetch-headers-cpu.jsonl).
For eight shards with four 12 MiB tensors each, it runs four warm checks
with the directory present, removed, removed, then present. Removing
only the directory forces fresh header requests while keeping every
weight file and receipt intact. All four checks verify the same 384 MiB.
At 100 ms simulated RTT and 100 Mbit/s per connection, both controls
made 16 HTTP requests including redirects and fetched 32 MiB of headers.
Both cached checks made zero requests. Median verification time fell from
3.48 s to 2.22 s. The other five workloads also made zero requests with
the directory present. The Rust test asserts the transfer counts.

### Paid cross-cloud runs

[friends_app.py](friends_app.py) rents independent GPUs through Modal.
It checks the reported cloud **and** GPU model before downloading
anything on that node. The three allocations must be AWS T4, Google
Cloud L4 and Oracle Cloud A10. Modal may schedule a different mix or
queue an allocation. A placement mismatch fails the test. The external
[TLS tunnel](https://modal.com/docs/guide/tunnels) carries authenticated
relay traffic only. No inference, RPC or dashboard port is published.
Protect the local job log. Store only the sanitized `FRIENDS_RESULT`
object as evidence.

These commands cost money. Choose one run, check the
[GPU prices](https://modal.com/pricing) and
[region multipliers](https://modal.com/docs/guide/region-selection)
and review the function timeouts and network egress before launching.
The harness disables retries and limits each function to one container.

```bash
# SmolLM2, short test, three US East networks
modal run tools/gpu_bench/friends_app.py
# LFM3-VL, one cold plus up to six warm rounds, then a one-T4 reference
BENCH_FRIENDS=series modal run tools/gpu_bench/friends_app.py --series --vision
# Repeat the profile with direct public range downloads on the two workers
BENCH_FRIENDS=series modal run tools/gpu_bench/friends_app.py --series --vision --prefetch
```

### Two compute providers in one session

The `--external` rehearsal above tests the independent participant on
loopback. The paid version rents a T4 (AWS) and A10 (Oracle Cloud)
through Modal and a single L4 (Google Cloud) through Lightning AI. It
requires both authenticated SDKs on the local operator's machine. Tested
with Python 3.12, `modal==1.7.1` and `lightning-sdk==2026.12.23`.
Choose an authorized teamspace with access to Lightning's public GCP
compute location. When more than one is visible, set `BENCH_TEAMSPACE`
to the intended teamspace ID locally. Use your providers' credential
stores. Never put API keys in a script, job argument or benchmark record.

```bash
BENCH_FRIENDS=lightning modal run tools/gpu_bench/friends_app.py --lightning
python3 tools/gpu_bench/friends_evidence.py tools/gpu_bench/results/friends-lightning-2026-12-29.json
```

The controller uploads only the listed worker files and executable,
checks the copy against a SHA-256 digest, and removes the upload on exit.
The L4 receives a temporary job secret with a relay address, relay token
and member invitation. There is no Modal SDK on that participant. It
observes the first active request through its local member API and sends
its own question. Each participant must return a correct overlapping
answer. The offline check also verifies the GPU types and placement.

Budget for setup, storage, traffic and time on both platforms. The
Lightning command has a 480-second timeout with one attempt. The T4
and A10 have 810- and 360-second timeouts. Keep the local controller
running. After interruption, check both services for outstanding jobs
and remove any temporary upload for this run.

### Large models across two providers

These trials use the same authenticated operator setup. The L4 first
runs `tendril prefetch` on its own disk. It downloads only eligible
tensors in the initial block range, then joins with the same pinned
source. The coordinator requests an A10 only after the L4 joins.
The offline checks compare the prepared range, payload and final cache
with the live placement. No provider API credentials go to a peer.

Use the [two patched host libraries](../llama_rpc/README.md#build-and-check)
from the Linux x86-64 build. To use the stock client, omit `--wan` and
unset `BENCH_WAN`. The optional `BENCH_A10_REGION=us-west` restricts
the A10 alone to the western US and incurs the higher
[narrow region rate](https://modal.com/docs/guide/region-selection).
Omit that variable to allow the whole US. Neither option guarantees
the requested cloud. The trial rejects an A10G on AWS or a T4 on GCP.

```bash
export BENCH_WAN="$work/compare/wan"
export BENCH_A10_REGION=us-west
BENCH_FRIENDS=lightning-bolt modal run tools/gpu_bench/friends_app.py \
  --lightning --series --case bolt74_iq3 --prefetch --wan
BENCH_FRIENDS=lightning-qwen4 modal run tools/gpu_bench/friends_app.py \
  --lightning --series --case qwen4 --prefetch --vision --wan
```

Run one at a time. Each can use a T4 for up to 3,390 seconds and an
A10 for up to 1,920 seconds. The Lightning job command has a 1,920-second
timeout, excluding provider startup. The host verifies the active
executable and libraries before chat. Each series attempts seven
three-person rounds within its time limits. Check the reported
`overlapping_rounds` before quoting the number of replies. The Qwen4
trial records a separate text probe before the first image round.

### Measure host upload with smaller cached tensors on Bolt 74B

Use the current WAN libraries built from the pinned b13733 source.
The host checks weights over 1 MiB. The L4 prepares blocks 0–40 before
joining, then both workers use `join --prefetch --wan`. The workload
keeps three 2,048-token slots, a 41/36/11 split and the public
UD-IQ3_XXS file. The workers download more data directly so the host
has less to send.

Check the assignments without renting GPUs. From an empty cache the two
`--wan` estimates are 12,652,068,864 and 12,670,509,056 bytes. Omitting
`--wan` gives 12,398,837,760 and 12,421,734,400 bytes. These commands
read the pinned header and verify any weights already in the cache.

```bash
model=unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-IQ3_XXS.gguf@34841e360524d421c564cc3ed247aa04a865473b
for blocks in 0-40 41-76; do
    "$BENCH_BIN/tendril" prefetch "$model" --layers "$blocks" --estimate --json
    "$BENCH_BIN/tendril" prefetch "$model" --layers "$blocks" --estimate --json --wan
done
```

The next command starts a **paid run**. Keep the log private. Compare
the traffic with the [previous 10 MiB run](results/friends-bolt74-lightning-2026-12-29.json)
only after a successful chat round.

```bash
export BENCH_WAN="$work/compare/wan"
BENCH_A10_REGION=us-west BENCH_FRIENDS=lightning-bolt-cache \
    modal run tools/gpu_bench/friends_app.py --lightning --series --case bolt74_iq3 \
    --prefetch --wan --wan-prefetch > "$work/bolt-cache.log"
python3 tools/gpu_bench/friends_evidence.py "$work/bolt-cache.log" \
    --upload-baseline tools/gpu_bench/results/friends-bolt74-lightning-2026-12-29.json
```

The Modal limits are 1,800 seconds for the T4 and 900 seconds for
the A10. The L4 command has a 1,920-second limit plus provider startup.
The runner reserves 160 seconds on the A10 and 210 seconds on the T4
to answer and shut down. It checks the L4's downloaded byte count before
letting it join and trigger the A10 allocation.
Check `direct_tensors_per_member` for the number of download receipts,
`member_cache_bytes` for stored weights and `host_bytes_until_ready`
for traffic sent to both peers. The pinned split requires 172 and 157
direct receipts. Disk totals alone cannot prove how data reached a member.

Four attempts on December 29 did not yield a completed chat round with
this cache policy. One placement supplied an AWS A10G and was rejected.
The other three logged preemptions during joining or loading. On the last
attempt the L4 prepared 12,652,068,864 bytes in 40.78 seconds and both
workers reached readiness. The host failed while loading. No end-to-end
upload saving or inference time can be inferred from those attempts.
The [paired latency study](results/friends-bolt74-wan-2026-12-29.json)
uses the earlier 10 MiB threshold for both clients.

### Compare two RPC clients on the same three GPUs

Use the [pinned b13733 build](../llama_rpc/README.md#build-and-check)
on Linux x86-64. The two files in `$work/compare/wan` go on the host.
The peers keep the release builds. For a local rehearsal, point
`BENCH_BIN` at the directory with `tendril` and `tendril-relay`, put the
CPU release on PATH and set `smol` to the pinned SmolLM2 GGUF above.

```bash
export BENCH_WAN="$work/compare/wan"
python3 tools/gpu_bench/friends_wan.py --bin "$BENCH_BIN" --model "$smol" --libraries "$BENCH_WAN"
```

For a paid trial, use the two-provider setup above. The T4 and A10
timeouts are 3,150 and 1,730 seconds. The Lightning L4 command can run
for up to 1,920 seconds. There is one job per participant. Keep the
local controller running throughout the trial.

```bash
umask 077
BENCH_FRIENDS=lightning-wan modal run tools/gpu_bench/friends_app.py --lightning --compare > "$work/study.log"
python3 tools/gpu_bench/friends_wan.py --report "$work/study.log"
```

To repeat this comparison with **Bolt 74B UD-IQ3_XXS**, use the
three-machine budgets and text-only GGUF in the capacity trial below.
The L4 prepares its first 41 blocks before joining. All four deployments
run within one allocation. The T4 and A10 timeouts are 3,540 and
2,520 seconds. The L4 command runs for at most 2,700 seconds plus
provider startup. The series uses 2,048 tokens per slot and up to 32
tokens per reply. Set a separate spending limit before renting GPUs.

Set `llama_src` to the local llama.cpp Git repository containing b13733.
The original comparison uses the client before the 1 MiB weight-cache
change. To isolate inference changes, build that version for this test
from commit `ef646f6`. Both clients will check weights above 10 MiB.
Keep the L4 and A10 on their stock member download settings.

```bash
mkdir "$work/ten-mib"
git archive ef646f6 tools/llama_rpc | tar -x -C "$work/ten-mib"
bash "$work/ten-mib/tools/llama_rpc/build.sh" --wan-only "$llama_src" "$work/study-build"
BENCH_WAN="$work/study-build/wan" BENCH_FRIENDS=lightning-bolt-study BENCH_A10_REGION=us-west \
    modal run tools/gpu_bench/friends_app.py --lightning --series --case bolt74_iq3 \
    --prefetch --compare > "$work/bolt-study.log"
python3 tools/gpu_bench/friends_wan.py --report "$work/bolt-study.log"
```

The west region option uses the higher narrow placement rate. The controller
must stay online to relay the independent worker's acknowledgments. Each
completed deployment emits separate `FRIENDS_TRIAL` log fragments. They
are diagnostic only. The verifier requires a complete four-deployment
study and rejects overlapping serial requests and reused deployment IDs.
If Modal [reclaims a GPU](https://modal.com/docs/guide/preemption),
it can replay the function even with application retries disabled. The
two-provider host and each worker consume their launch messages once,
before downloading weights. A replacement cannot resume a comparison
on different hardware. Check both providers for stopped jobs before
starting another paid trial.

The host starts four deployments in one group, in the order release,
patched, patched, release. The runner checks the executable and both
loaded libraries in the serving process. Each deployment starts with
an overlapping request from every endpoint. Then the host asks five
questions with different prompt lengths, followed by two repeats. Each
question uses greedy sampling, seed 17, a limit of ten generated tokens
for SmolLM2 or 32 for Bolt and
`cache_prompt=false`. Compare identical questions in the first two
deployments and again in the last two. The report separates time to the
first text chunk and time through the end of the stream. It rejects
different output hashes, token counts, model splits or accelerator types.

### Capacity trials

The capacity tests set a separate limit on each participant. Start with
Granite 4.2 3B. Its 2.24 GB of weights exceed each **configured** budget
(2 GiB on the T4, 1,675 MiB each on the L4 and A10). The solo reference
removes that limit. The second command changes how the weights arrive.
Keep the binary, model revision, number of slots, context and assignments
fixed. Compare bytes at readiness separately from the time to load.

```bash
BENCH_FRIENDS=granite modal run tools/gpu_bench/friends_app.py --series --case granite
BENCH_FRIENDS=granite modal run tools/gpu_bench/friends_app.py --series --case granite --prefetch
```

For the larger runs use a host with room for the entire file on disk.
Bolt uses text only and budgets of 8 GiB, 14,221 MiB and 14,221 MiB.
The check requires the measured GPU weight buffers together to exceed the
physical memory on **every** card. Qwen4 uses a vision projector, budgets
of 8, 10 and 10 GiB and lazy loading. Its disk size alone does not establish
a physical GPU capacity result. Neither large run starts a solo control.

```bash
BENCH_FRIENDS=bolt74_iq3 modal run tools/gpu_bench/friends_app.py --series --case bolt74_iq3 --prefetch
BENCH_FRIENDS=qwen4 modal run tools/gpu_bench/friends_app.py --series --case qwen4 --vision --prefetch
```

The host and two workers have separate timeouts. Granite allows 840 s
on the host and 660 s per worker. Each large test allows 2,340 s on
the host and 1,920 s per worker. The harness checks the host's relay
traffic during loading and stops on excessive uploads. These timeouts
and transfer checks do not impose a provider spending cap.

### Verify a recorded run without renting GPUs

Pass a result JSON file or a private client log to the verifier. It checks
the complete layer count in llama.cpp, every member's device, relay traffic,
the overlap of all requests, their answer digests and the control when
present. It reports the sum of the physical **model buffers** separately
from the GGUF file size and planning budgets. CUDA runtime, KV and work
buffers are excluded from that sum.

```bash
python3 tools/gpu_bench/friends_evidence.py tools/gpu_bench/results/friends-granite-prefetch-2026-12-29.json
```

For long capacity tests, `modal run --detach` keeps the job running if
the local client disconnects. The GPU timeouts still apply. Before retrying
an interrupted run, check its status and pipe the original app's logs into
the verifier. Keep the app identifier and raw logs private.

```bash
modal app logs "$APP_ID" --tail 300 | python3 tools/gpu_bench/friends_evidence.py
```

Only complete verified capacity results produce server-side fragments.
The verifier rejects missing or conflicting fragments. Its output contains
the summary only.

The earlier `BENCH_FRIENDS=vision` with `--vision` allowed all US regions.
The `pair` profile with `--vision --pair` used a 4,096 MiB host budget
and a 900 MiB worker budget. It skipped the empty engine warm-up.
The two short image runs timed out and do not count as successful trials.
Each participant in a completed trial must hold weights, increase GPU
memory use and answer through its local chat endpoint. The test checks
for overlapping requests, complete layer coverage, nonzero physical
buffers and relay traffic. A reference is compared by exact answer bytes.

To compare initial host traffic offline, supply both records. For
example, the Granite runs saved 1,081,677,785 host bytes (80.51%)
with 21 matching answers.

```bash
results=tools/gpu_bench/results
python3 tools/gpu_bench/friends_evidence.py "$results/friends-granite-prefetch-2026-12-29.json" \
    --upload-baseline "$results/friends-granite-2026-12-29.json"
```

The comparison sums `ready_links[].sent_bytes` through model readiness.
This includes protocol overhead and excludes member downloads from Hugging
Face. Both records must pass validation and have the same model, layer
assignments, budgets, context, slots, GPU types and allocation services.
Every shared round must match in question, answer text and token count.
If one run ended earlier, `matched_answers` covers only the common rounds.
Check the build and library flags before attributing the difference to
one change. Startup times also depend on placement and network conditions.

## Earlier private-cluster benchmarks

Each line of the exported JSONL is a model and placement from a single job.
Keep the run ID when comparing two variants. The analyzer prints both single
request and aggregate throughput, median time to first token, paired changes,
the slowest relative change, response matches and the strict pass flag. It marks
failed variants as excluded. A missing allocation or workload invalidates a
successful run. Cases without layer offload evidence cannot pass the speed gate.
Keep every model in a job together. On replay, the analyzer recomputes each
job's manifest hash from the pinned engine archives, model files and projectors
before printing comparisons.

## Rebuild the paired clients

Use a Linux x86-64 checkout with the Rust toolchain and GNU binutils. Build the
old and new clients in separate target directories. Verify that the two files
differ before uploading them to a private worker. The following commands run
from the repository root.

```bash
umask 077
work=$(mktemp -d)
mkdir -p "$work/original" "$work/bin"
git archive 90d325694d9be968592bd060acc79f8b8af23ec9 | tar -x -C "$work/original"
cargo build --locked --release -p tendril-cli --manifest-path "$work/original/Cargo.toml" --target-dir "$work/old"
cargo build --locked --release -p tendril-cli --target-dir "$work/new"
cp "$work/old/release/tendril" "$work/bin/base"
cp "$work/new/release/tendril" "$work/bin/candidate"
strip "$work/bin/base" "$work/bin/candidate"
"$work/bin/candidate" load --help | grep -- --replicas
if cmp -s "$work/bin/base" "$work/bin/candidate"; then echo "Builds are identical" >&2; exit 1; fi
sha256sum "$work/bin/"*
export BENCH_BIN="$work/bin"
```

The tests use the [pinned manifest](models.json). The worker verifies every
GGUF, projector, optional draft and CUDA distribution archive by byte count and
SHA-256. It needs network access to GitHub releases and public Hugging Face
files, temporary disk for one model at a time, and a compatible NVIDIA driver.
It mounts no persistent model volume. A release pair is only needed for
Tendril measurements. Direct controls can run without a checkout on the GPU.

For a manual comparison, the worker can also fetch the exact weights and
projector into a new local directory. Here is the LFM3-VL example. Run it
on the host serving your local model. The Python command downloads the
files. The `load` command previews the placement and asks before starting.

```bash
mkdir "$work/weights"
PYTHONPATH=tools/gpu_bench python3 -c \
  'import sys, worker; from pathlib import Path; worker.weights(Path(sys.argv[1]), "vision", True)' \
  "$work/weights"
"$BENCH_BIN/candidate" load "$work/weights/vision" --context 2048 --concurrency 4
```

## Replay memory plans without a GPU

On Linux, the following command runs the real planner on the CUDA budgets
from m4, m12, m16, m37 and m17. It queries the public, revision-pinned GGUF
headers over HTTPS using bounded byte ranges. A temporary loopback fixture
limits the file listing to the measured weights and projectors. A device
probe supplies the recorded inventory and refuses to start an engine.

```bash
python3 tools/gpu_bench/plan_sweep.py "$BENCH_BIN/candidate" \
  tools/gpu_bench/results/2026-12-28.jsonl > "$work/plans.jsonl"
```

The script first checks that the original 2,048-token, four-slot plan still
matches the archived layers and memory estimates. It reports the plans for
six context sizes at one and four slots. The separate
[planning output](results/context-plans.jsonl) includes the binary hash and
is independent of the GPU measurement file. The optional `--runs m4` selects
only Qwen4.

## Test a layer boundary on CPU

This separate Linux experiment starts two loopback Tendril agents. The
benchmark runs through the real encrypted tunnel. A relay adds either
zero or five milliseconds in each direction on the peer's local connection
to its RPC process, after model loading. There is no bandwidth limit.
Each direction schedules chunks by arrival time, so a large transfer can
have multiple chunks in flight.

Use the release build and temporary directory from above. The benchmark
checks the two input files against the manifest before extracting the CPU
archive and loading the model. Replaying a report only needs Python.

~~~bash
PYTHONPATH=tools/gpu_bench python3 - "$work" <<'PY'
from pathlib import Path
import sys
import worker
root = Path(sys.argv[1])
worker.weights(root, "liquid", False)
tag = worker.MANIFEST["llama"]["tag"]
name = f"llama-{tag}-bin-ubuntu-x64.tar.gz"
url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}"
worker.fetch(root, url, name, worker.MANIFEST["llama"]["files"][name])
PY
python3 tools/gpu_bench/rpc_latency.py --binary "$BENCH_BIN/candidate" \
  --archive "$work/llama-b13733-bin-ubuntu-x64.tar.gz" \
  --model "$work/liquid/LFM3-1.7B-Q4_K_M.gguf" \
  --cuts 19 20 --out "$work/cpu-rpc.jsonl"
python3 tools/gpu_bench/rpc_latency.py --report "$work/cpu-rpc.jsonl"
~~~

Both numbers specify how many blocks the serving CPU keeps. Each
deployment checks the preview, active plan, remote model buffer and
the engine's offloaded layer count. A new process pair runs each layout
twice, in opposite order. Within a deployment, six fixed prompts each
get a warm-up and two timed 12-token completions with prompt caching
disabled. The delay order alternates by prompt and deployment. Six
separate short-answer checks run at zero added delay on each deployment.

Report columns follow the requested cut order even in the reversed run.
The relay records byte counts, timing and direction only. A phase counts
one uninterrupted group of writes toward the RPC server. Several socket
reads can belong to one phase. Post-first-token counts use the client's
first streaming response as an approximate boundary. These measurements
include local scheduling and relay overhead. Keep them separate from the
GPU archive and from any results on a real wide-area link.

### Compare RPC modules at one boundary

Follow [the RPC build instructions](../llama_rpc/README.md) to produce
`$work/compare` and `$work/cpu.tar.gz`. Use the Tendril release build and
verified weights from the examples above. To test the vision model, use
the directory with the matching F16 projector. Run the commands one at a
time on an otherwise idle machine.

```bash
python3 tools/gpu_bench/rpc_latency.py --binary "$BENCH_BIN/candidate" \
  --archive "$work/cpu.tar.gz" --plugins "$work/compare" --at 19 \
  --model "$work/liquid/LFM3-1.7B-Q4_K_M.gguf" --out "$work/rpc-text.jsonl"
python3 tools/gpu_bench/rpc_latency.py --binary "$BENCH_BIN/candidate" \
  --archive "$work/cpu.tar.gz" --plugins "$work/compare" --at 19 \
  --model "$work/weights/vision" --out "$work/rpc-images.jsonl"
```

The control and modified modules come from the same compiler. Both use
the pinned release's server binary, CPU kernels and unmodified RPC peer.
The harness checks the mapped plugin paths in Linux `/proc` and stores their
hashes. Reports compare stock → batched even when the modified module ran
first. Use `--report FILE` to replay a completed JSONL without either module.
The vision workload replaces fixed text generation with streaming chat
about four square counts and two colored circles. Chat stops naturally
with a 48-token limit. Image preparation occurs outside the timed request.

Replay the archived comparisons offline from the repository root. These
commands start no model processes and require no provider credentials.

```bash
cd tools/gpu_bench
python3 rpc_latency.py --report results/cpu-rpc.jsonl
python3 rpc_latency.py --report results/cpu-rpc-batched.jsonl
python3 rpc_latency.py --report results/cpu-rpc-vision.jsonl
python3 rpc_latency.py --local-report results/single-t4.jsonl
cd ../..
```

### Single-machine CPU and T4 control

To isolate the effect of a local CPU/GPU boundary, run the following
standalone script in a single T4 notebook. It starts one local llama.cpp
process at a time with the same context, prompts and output length. It
requires no Tendril binary or cluster connection. It loads the full model on
the GPU first, then keeps 18, 19 and 20 blocks on the CPU and repeats the
sequence in reverse order. The GPU position count includes the output head.

~~~bash
python3 tools/gpu_bench/bundle.py --save-output "$work/local-splits.py" --local-splits
# After running the notebook in an empty directory and retrieving results.jsonl
python3 tools/gpu_bench/rpc_latency.py --local-report "$work/results.jsonl" \
  --out "$work/local-splits.jsonl"
~~~

The offline check accepts either the notebook's JSONL or its console log.
It requires a single T4, matching model and engine manifests, the correct
offloaded count and a GPU model buffer on every load. Its optional output
keeps just the control records. This is deliberately separate from the
full-offload throughput analysis.

## Launch one job

The next examples consume compute. Pick a single experiment at a time, check
provider availability, and account for any outstanding jobs before launching
another. The timeouts bound each function invocation. Queuing, image builds,
egress and provider rates vary. These scripts do not enforce an account-wide
spend limit.

For a local NVIDIA host, use a private log directory and a recent Linux userland.
The worker prints machine-readable lines beginning with `TENDRIL `.

```bash
python3 tools/gpu_bench/worker.py --models liquid vision --vision vision \
  --variants base placed pinned pooled replay --widths 1 4 --samples 6 \
  --tokens 64 --extended --scored --answer-audit --check-failover > "$work/local.log"
python3 tools/gpu_bench/analyze.py --save "$work/local.jsonl" "local/r1=$work/local.log"
```

For Modal, use an authenticated CLI in a private workspace. The tested client
version was 1.7.1. Package the worker, point the app at only the needed binaries,
and use an ephemeral `modal run`. The single-host app allows one container,
no automatic retries and a two-second scale-down window.

```bash
python3 tools/gpu_bench/bundle.py "$work/qwen.py" --models qwen4 --vision qwen4 \
  --variants oldplan oneplan placed --widths 1 4 --samples 6 --tokens 64 --extended
BENCH_PROFILE=capacity modal run tools/gpu_bench/modal_app.py --script "$work/qwen.py" > "$work/qwen.log"
python3 tools/gpu_bench/analyze.py --save "$work/qwen.jsonl" "modal/r2=$work/qwen.log"
```

To reproduce m54, use four slots of 16,384 tokens each. The one-card
control only requests a plan. The two-card worker runs the usual short
tests first, then sends four long prompts at once with prompt caching
disabled. The response includes the number of tokens actually processed.
The long batch records end-to-end time and sampled total VRAM separately
from the throughput trials and startup allocations.

```bash
python3 tools/gpu_bench/bundle.py "$work/long.py" --models qwen4 --vision qwen4 \
  --variants oneplan placed --widths 1 4 --samples 6 --tokens 64 --extended --long-context
BENCH_PROFILE=capacity-short modal run tools/gpu_bench/modal_app.py --script "$work/long.py" > "$work/long.log"
python3 tools/gpu_bench/analyze.py --save "$work/long.jsonl" "modal/m54=$work/long.log"
```

| Profile | GPU allocation | Function limit |
|---|---|---|
| `t4-solo` | 1 × T4 | 720 s |
| `t4` | 2 × T4 | 900 s |
| `t4-short` | 2 × T4 | 540 s |
| `capacity` | 2 × T4 | 1,800 s |
| `capacity-short` | 2 × T4 | 960 s |
| `t4x3` | 3 × T4 | 1,800 s |
| `l4` | 2 × L4 | 900 s |
| `l4x3` | 3 × L4 | 1,800 s |
| `a100` | 2 × A100 40 GB | 1,050 s |
| `a100-short` | 2 × A100 40 GB | 720 s |

For two private machines, `BENCH_NETWORK=t4` uses one T4 per machine and
compares the head, peer, forced split and two full replicas. The harness removes
the peer at the end of the replica trial and checks three new requests.
`BENCH_NETWORK=capacity` tests Qwen4 with the GGUF only on the head. This app
requires [Modal private IPv6 networking](https://modal.com/docs/guide/private-networking).
Region selection costs extra. A peer that cannot reach the head ends the run.
The API stays on loopback and no RPC listener is exposed publicly.

```bash
BENCH_NETWORK=t4 modal run tools/gpu_bench/cluster_app.py > "$work/pair.log"
python3 tools/gpu_bench/analyze.py --save "$work/pair.jsonl" "modal/r3=$work/pair.log"
```

Use `BENCH_NETWORK=cache` for a two-machine Granite conversation test
or `cache-reverse` for the opposite order. Each worker gets one T4.
The head has a 600 s limit and the peer has 480 s. Each variant starts new
replicas. After the final conversation, the head removes the peer and checks
three fresh completions. The analyzer requires separate machines and offload
evidence from both launches on each worker.

For the equivalent single-host test with images, use two T4s as follows.

```bash
python3 tools/gpu_bench/bundle.py "$work/chats.py" --models vision bolt --vision vision bolt \
  --variants pooled affinity --widths 1 2 --samples 6 --tokens 64 --extended \
  --cache-pairs --image-dialogues --check-failover
BENCH_PROFILE=t4 modal run tools/gpu_bench/modal_app.py --script "$work/chats.py" > "$work/chats.log"
python3 tools/gpu_bench/analyze.py --save "$work/chats.jsonl" "modal/r5=$work/chats.log"
```

For the larger lookup experiment use `--models qwen4 --vision qwen4`,
omit `--image-dialogues` and select the A100 profile. The ordinary color
and position probes still use the projector. Reverse the two variants to
repeat the test on a fresh host.

To check the streaming CLI as in m51 and m52, use the single-host T4 app
with `--models granite --variants pooled affinity --widths 1 2 --samples 6
--tokens 64 --extended --cache-pairs --cli-turns --check-failover`. Reverse
the variants to test the other order. The command-level control uses a
synthetic document, separately from the six scored chat conversations.

### Reproduce a placement comparison

To test the original four-slot LFM3 placement experiment (m33) with the
current client, request `pinned` explicitly. The default placement rules
changed after that experiment. The original and replay variants must use
the same binary. Compare the one-stream and four-stream results separately.

```bash
python3 tools/gpu_bench/bundle.py "$work/lfm.py" --models liquid \
  --variants pinned base replay --widths 1 4 --samples 6 --tokens 192 \
  --extended --scored --holdout
BENCH_PROFILE=t4 modal run tools/gpu_bench/modal_app.py --script "$work/lfm.py" > "$work/lfm.log"
python3 tools/gpu_bench/analyze.py --save "$work/lfm.jsonl" "modal/r6=$work/lfm.log"
```

For one slot, use `--widths 1`, drop `--scored` and compare
`--variants base placed replay` with `--variants placed base replay`
in separate jobs. Both jobs should use the same two executables.

For m53 use the `t4-solo` profile with `--models liquid --variants placed
dflash2 dspark --widths 1 --samples 6 --tokens 128 --extended --holdout`.
The three variants share one target binary. The analysis checks the model,
draft digest, proposal limit and placement before comparing results.

### Notebook controls

For a single private notebook, generate a self-contained Python script locally.
Run it in a GPU runtime with internet enabled. Use an empty working directory
because `--save-output` appends to `results.jsonl`. The example runs direct
controls and contains no Tendril binaries. Use `--bin-dir "$BENCH_BIN"` before
the output filename only when testing the private executables. Never include
provider credentials in the bundle. Keep Colab runs local to the notebook and
follow the [Colab resource rules](https://research.google.com/colaboratory/faq.html).

```bash
python3 tools/gpu_bench/bundle.py --save-output "$work/control.py" \
  --models liquid granite vision --vision vision --variants auto solo replicas \
  --widths 1 4 --samples 6 --tokens 64
# After retrieving results.jsonl from the private Kaggle job
python3 tools/gpu_bench/analyze.py --save "$work/control.jsonl" "kaggle/r4=$work/results.jsonl"
```

## Experiment options

| Option | Effect |
|---|---|
| `auto`, `solo`, `split`, `replicas` | Direct llama.cpp controls for native placement, one GPU, an even split, or two independent processes |
| `tensor` | Experimental llama.cpp tensor parallelism across CUDA0 and CUDA1 with flash attention, F16 KV and auto-fit disabled |
| `base`, `replay` | The original Tendril binary twice to measure run-to-run variation |
| `placed`, `pinned`, `pooled` | The new Tendril binary with default placement, one compact copy or two independent replicas |
| `oldplan`, `oneplan`, `twoplan` | Plan only, using the original client or limiting visible devices to one or two on the new client |
| `mtp1`, `mtp3` | Experimental Qwen4 multi-token prediction with one or three draft tokens. A harness wrapper adds the flags and a separate verified draft file |
| `dflash2`, `dspark` | Experimental LFM3-1.7B speculative decoding with a separate Q4_K_M draft and a limit of 15 or 9 proposed tokens. Use `--models liquid --variants placed dflash2 dspark --widths 1` |
| `--extended` | Add 12 concurrent short questions and, with a projector, six image position tests |
| `--scored` | Six four-request text batches and, with vision, three image counting batches. Records time to natural stop |
| `--answer-audit` | Repeat the same 24 text questions with a 256-token limit, holding the chat template fixed |
| `--holdout` | 32 separate single-request arithmetic, code, copying and retrieval tasks, plus eight quadrant questions with vision |
| `--paired-holdout` | Repeat those same tasks two at a time, with `--holdout --widths 1 2 --samples 6`. Compare each answer to a request served alone |
| `--cache-pairs` | Compare `--variants pooled affinity --widths 1 2 --samples 6`. Both use the same two-replica executable. Only `affinity` sends a stable `prompt_cache_key` on each two-turn conversation |
| `--cli-turns` | With `--cache-pairs`, run the streaming `tendril bench --turns 2` command on both fresh deployments. The rotating control adds `--rotate-replicas`. The additional two turns are a functional check, excluded from the repeated chat results |
| `--long-context` | For Qwen4 with vision and `--widths 1 4`, provision 16,384 tokens per slot. After the normal trials, submit four different 1,200-row inventory lookups at once. Record actual prompt lengths, scores and sampled total VRAM per device |
| `--image-dialogues` | Also ask about two opposite circles in one image, including the first assistant reply and the image in the next request. Requires `--cache-pairs` and `--vision` for every model |
| `--check-failover` | Verify ownership of one local benchmark child, terminate it, and require three new 16-token responses from the remaining replica |

Use `--vision` to include the projector for each named vision model. Omit mixed
variants that require more GPUs than the profile provides. Use `--reasoning-effort low`
for Glimmer and NemoChonk as in the report. This also increases the chat answer
limit to 256. The fixed-length throughput tests keep their own token budget.

The exported data keeps digests and scores. Raw provider logs can include
private URLs, account details or machine identifiers. Keep those logs outside
version control. Verify shutdown and billing with the provider after each run.

The fixed-length throughput tests disable prompt caching. The separate
two-turn test enables it in both variants and compares the end-to-end
latency of each pair of questions. For a pass, every pair must take at
least 15% less time, reuse more tokens on the follow-up, and have matching
input histories, nonempty outputs, response digests and scores. Both replies
must stop naturally. The image version also requires every circle answer to
be correct. Repeat with variant order reversed to check for warm-up bias.

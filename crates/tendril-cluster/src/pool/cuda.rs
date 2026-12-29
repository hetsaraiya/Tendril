//! Single-host layer splits and independent CUDA replicas. Use llama.cpp's
//! device numbers, since an agent can have a restricted CUDA_VISIBLE_DEVICES.
use super::{budget, describe_role, LoadRequest, PlanPreview, StageView};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use tendril_core::cluster::{Cluster, Link};
use tendril_core::hardware::{Backend, NodeProfile};
use tendril_core::planner::{plan, Goal, Plan, PlanOptions, Workload};
use tendril_core::presets::match_detected;
use tendril_core::Bytes;
use tendril_engines::engines::llamacpp::{self, LlamaCpp};
use tendril_engines::{CudaDevice, Engine, Machine, Placement, ResolvedModel, Role, Stage};

type Layout = (Vec<Role>, Vec<(String, u64)>);

const CUDA_RESERVE: u64 = 600 << 20;

/// The dashboard reports the host's aggregate inventory. Placement still
/// has to satisfy every individual card and the shared host cap.
pub(super) fn host_memory(engines: &[tendril_engines::Detection]) -> Option<(u64, u64)> {
    let d = engines
        .iter()
        .find(|d| d.engine == llamacpp::ID && d.ready && d.cuda_devices.len() > 1)?;
    let (total, usable) = d
        .cuda_devices
        .iter()
        .fold((0u64, 0u64), |(total, usable), gpu| {
            (
                total.saturating_add(gpu.total),
                usable.saturating_add(gpu.free.saturating_sub(CUDA_RESERVE)),
            )
        });
    Some((total, usable.min(d.cuda_budget.unwrap_or(u64::MAX))))
}

struct Candidate {
    machine: usize,
    plan: Plan,
    /// The full model fits even the smallest device. Let llama.cpp
    /// choose the split without pretending to know its device map.
    native: bool,
}

/// A card can only hold its own contiguous slice. Adding VRAM together
/// would overlook large layers, KV, the output head and per-GPU workspaces.
pub(super) fn profile(host: &NodeProfile, gpu: &CudaDevice) -> NodeProfile {
    let mut p = host.clone();
    p.name = gpu.id.clone();
    p.chip = gpu.model.clone();
    p.backend = Backend::Cuda;
    let preset = match_detected(&gpu.model);
    p.chip_key = preset.map(|s| s.key.to_owned());
    if p.unified_cuda() {
        p.accel_memory = None;
    } else {
        p.accel_memory = Some(Bytes(gpu.total));
        p.available_memory = None;
    }
    p.measured_bandwidth_gbs = None;
    p.measured_tflops = None;
    if let Some(spec) = preset {
        p.bandwidth_gbs = spec.bandwidth_gbs;
        p.tflops = spec.tflops;
    }
    p.recompute_usable();
    p.usable_memory = p
        .usable_memory
        .min(Bytes(gpu.free.saturating_sub(CUDA_RESERVE)));
    p
}

pub(super) fn applies(req: &LoadRequest, model: &ResolvedModel, machines: &[Machine]) -> bool {
    req.replicas.is_some()
        || (model.engine == llamacpp::ID
            && req.min_machines.unwrap_or(1) <= 1
            && machines.iter().any(|m| {
                // A connected peer must not make the head's second card
                // disappear. Still honor a forced split across machines.
                (m.local || model.local_path.is_none())
                    && LlamaCpp.can_head(&m.detection)
                    && m.detection.cuda_devices.len() >= if machines.len() == 1 { 1 } else { 2 }
            }))
}

// Only change a working native layout for measured configurations. The
// two-T4 controls in docs/gpu-benchmarks.md found opposite effects for
// LFM3 and Granite. With four streams, the LFM3 responses also diverged.
// Other workloads can request compact placement explicitly.
fn prefer_one(model: &ResolvedModel, cards: &[CudaDevice], preview: &PlanPreview) -> bool {
    !model.vision
        && model.spec.model_type == "lfm3"
        && model.spec.num_layers == 24
        && model.spec.hidden_size == 2048
        && model.spec.repr == tendril_core::Quant::Q4K
        && cards.len() == 2
        && cards
            .iter()
            .all(|c| c.model.split_whitespace().last() == Some("T4"))
        && preview.context <= 2048
        && preview.concurrency == 1
}

/// Return None when we still need the planner for a multi-machine split.
pub(super) fn layout(
    req: &LoadRequest,
    preview: &mut PlanPreview,
    model: &ResolvedModel,
    machines: &[Machine],
    profiles: &[NodeProfile],
) -> Result<Option<Layout>> {
    let replicas = req.replicas.unwrap_or(1);
    ensure!(
        model.engine == llamacpp::ID,
        "replicas require llama.cpp with CUDA"
    );
    ensure!(
        req.min_machines.unwrap_or(1) <= 1,
        "replicas and a minimum layer split across machines are separate layouts"
    );
    ensure!(
        preview.concurrency.checked_rem(replicas) == Some(0),
        "Choose a positive replica count that divides concurrency ({}) evenly",
        preview.concurrency
    );
    let slots = preview.concurrency / replicas;
    let work = Workload::new(preview.context.max(512) as u64, slots as u64);
    let link = Link::preset("local").expect("local preset");
    let mut candidates = Vec::new();
    for (i, m) in machines.iter().enumerate() {
        if (model.local_path.is_some() && !m.local) || !LlamaCpp.can_head(&m.detection) {
            continue;
        }
        let cards = &m.detection.cuda_devices;
        let nodes: Vec<_> = cards.iter().map(|c| profile(&profiles[i], c)).collect();
        if nodes.is_empty() {
            continue;
        }
        let limit = m.detection.cuda_budget.unwrap_or(u64::MAX);
        let valid = |p: &Plan| {
            let mut total = 0u64;
            for s in &p.stages {
                let reserve = budget(s.mem.peak.0);
                if reserve > s.mem.usable.0 {
                    return false;
                }
                total = total.saturating_add(reserve);
            }
            total <= limit
        };
        // A full copy on one GPU avoids sending activations across PCIe or
        // the network. Independent copies divide slots, never the context.
        let start = candidates.len();
        for (j, node) in nodes.iter().enumerate() {
            let cluster = Cluster::new(vec![node.clone()], link.clone());
            if let Some(mut p) = plan(&model.spec, &cluster, &work, &PlanOptions::default())
                .selected
                .filter(&valid)
            {
                p.stages[0].node = j;
                candidates.push(Candidate {
                    machine: i,
                    plan: p,
                    native: false,
                });
            }
        }
        if req.replicas.is_none()
            && cards.len() > 1
            && candidates.len() - start == cards.len()
            && m.detection.cuda_budget.is_none()
            && !prefer_one(model, cards, preview)
        {
            // Keep the validated CUDA budget. Falling back to the generic
            // host profile here could substitute system RAM for device memory.
            candidates[start..].sort_by_key(|c| c.plan.stages[0].mem.usable);
            candidates.truncate(start + 1);
            candidates[start].native = true;
        }
        if replicas > 1 || candidates.len() > start {
            continue;
        }
        let cluster = Cluster::new(nodes, link.clone());
        // Minimize the number of devices first, then balance the peak memory.
        for n in 2..=cards.len().min(PlanOptions::default().max_stages) {
            let opts = PlanOptions {
                goal: Goal::Memory,
                min_stages: n,
                max_stages: n,
                ..Default::default()
            };
            let result = plan(&model.spec, &cluster, &work, &opts);
            if let Some(p) = result
                .selected
                .into_iter()
                .chain(result.alternatives)
                .find(&valid)
            {
                candidates.push(Candidate {
                    machine: i,
                    plan: p,
                    native: false,
                });
                break;
            }
        }
    }
    // Automatic placement can still use the regular multi-machine planner
    // (including CPU or Metal workers) if no CUDA host fits on its own.
    if candidates.is_empty() && req.replicas.is_none() && machines.len() > 1 {
        return Ok(None);
    }
    candidates.sort_by(|a, b| {
        a.plan
            .stages
            .len()
            .cmp(&b.plan.stages.len())
            .then_with(|| a.plan.decode_ms.total_cmp(&b.plan.decode_ms))
            .then_with(|| a.plan.max_pressure.total_cmp(&b.plan.max_pressure))
    });
    let mut reserved = BTreeMap::<String, u64>::new();
    let mut roles = Vec::new();
    for candidate in candidates {
        let m = &machines[candidate.machine];
        let plan = candidate.plan;
        let need = plan
            .stages
            .iter()
            .map(|s| budget(s.mem.peak.0))
            .sum::<u64>();
        let used = reserved.get(&m.key).copied().unwrap_or(0);
        if need
            > m.detection
                .cuda_budget
                .unwrap_or(u64::MAX)
                .saturating_sub(used)
        {
            continue;
        }
        let placement = Placement {
            stages: vec![Stage {
                machine: m.key.clone(),
                layers: (0, model.spec.num_layers),
                weight_bytes: model.spec.weight_bytes().0,
            }],
            head: 0,
            total_layers: model.spec.num_layers,
            context: preview.context,
            concurrency: slots,
        };
        let mut role = LlamaCpp
            .roles(model, &placement, machines)?
            .pop()
            .context("missing llama.cpp server")?;
        let cards = &m.detection.cuda_devices;
        let assignment = plan
            .stages
            .iter()
            .map(|s| (cards[s.node].id.as_str(), s.layers()))
            .collect::<Vec<_>>();
        // A single visible card needs no override. Retain the native command
        // in that case unless the user requested an explicit placement.
        if !candidate.native && (cards.len() > 1 || req.replicas.is_some()) {
            llamacpp::pin_cuda(&mut role.launch, &assignment);
        }
        if replicas > 1 {
            role.id = format!("replica-{}", roles.len() + 1);
            // An agent downloads one file set. Wait for the first process
            // to finish that download before reusing its local cache.
            if let Some(first) = roles.iter().find(|r: &&Role| r.machine == m.key) {
                role.after_started.push(first.id.clone());
            }
        }
        let total = plan
            .stages
            .iter()
            .map(|s| s.mem.weights.0)
            .sum::<u64>()
            .max(1);
        for (i, s) in plan.stages.iter().enumerate() {
            let card = &cards[s.node];
            preview.stages.push(StageView {
                machine: if candidate.native {
                    m.name.clone()
                } else {
                    format!("{} / {}", m.name, card.id)
                },
                key: m.key.clone(),
                device: (!candidate.native).then(|| card.id.clone()),
                backend: "CUDA".into(),
                layers: (s.layer_start, s.layer_end),
                weight_bytes: s.mem.weights.0,
                weight_pct: 100.0 * s.mem.weights.0 as f64 / total as f64,
                memory_needed: s.mem.peak.0,
                memory_free: s.mem.usable.0,
                serves_api: i == 0,
                transfer: if i > 0 {
                    "local layer split".to_string()
                } else if used > 0 {
                    "reuses the model files on this host".into()
                } else {
                    LlamaCpp.transfer_note(model, &placement, 0)
                },
            });
        }
        if !candidate.native && replicas == 1 && model.spec.moe.is_none() {
            preview.tokens_per_sec = Some(plan.tokens_per_sec);
            preview.ttft_ms = Some(plan.ttft_ms);
        }
        preview
            .commands
            .push((m.name.clone(), describe_role(&role)));
        roles.push(role);
        reserved.insert(m.key.clone(), used + need);
        if roles.len() == replicas {
            break;
        }
    }
    if roles.len() < replicas {
        preview.stages.clear();
        preview.commands.clear();
        if replicas == 1 {
            bail!("No CUDA layer split fits the detected free memory and host limit. Check the device list, context and concurrency.");
        }
        bail!("Only {} of {replicas} full CUDA replicas fit. Each needs its own GPU. Local model files can only be served on their host.", roles.len());
    }
    preview.notes.push(if preview.stages[0].device.is_none() {
        "Fits on each GPU. Showing the smallest available budget. llama.cpp chooses the split. Set replicas to 1 to pin a full copy.".into()
    } else if replicas == 1 {
        format!("{} CUDA device(s) selected using per-device free memory.", preview.stages.len())
    } else {
        format!("{replicas} independent CUDA replicas, {slots} slots per copy. Each request goes to a least-busy replica.")
    });
    preview.security =
        "Each server listens on localhost. Tendril encrypts remote API traffic.".into();
    preview.fits = true;
    Ok(Some((roles, reserved.into_iter().collect())))
}

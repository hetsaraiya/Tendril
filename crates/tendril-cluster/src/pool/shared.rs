//! One coordinator, one model, one nonempty layer range per person.
use super::{cuda, describe_role, LoadRequest, PlanPreview, StageView};
use anyhow::{ensure, Context, Result};
use tendril_core::hardware::{Backend, NodeProfile};
use tendril_core::planner::shared::{fit_hint, partition, workload, PREFILL_CHUNK};
use tendril_core::Bytes;
use tendril_engines::engines::llamacpp;
use tendril_engines::{
    Detection, Engine, EngineInfo, Machine, Placement, ResolvedModel, Role, Stage,
};

type Layout = (Vec<Role>, Vec<(String, u64)>);

pub(super) fn preflight(
    req: &LoadRequest,
    info: &EngineInfo,
    size: usize,
    count: usize,
    vacant: bool,
) -> Result<()> {
    ensure!(
        info.id == llamacpp::ID,
        "friends share one GGUF with llama.cpp"
    );
    ensure!(
        req.replicas.is_none()
            && req.split_at.is_none()
            && req.machines.is_none()
            && req.min_machines.unwrap_or(1) <= size,
        "friends mode automatically divides one model across all {size} machines"
    );
    ensure!(
        count == size,
        "{count}/{size} participants connected. Wait for everyone before loading the model"
    );
    ensure!(
        vacant,
        "unload the current shared model before loading another"
    );
    Ok(())
}

/// Prefer the engine's device and free VRAM over a generic OS snapshot.
/// A unified-memory device contributes one budget, never RAM plus VRAM.
pub(crate) fn apply_device(node: &mut NodeProfile, det: &Detection) {
    if let [card] = det.cuda_devices.as_slice() {
        let mut gpu = cuda::profile(node, card);
        gpu.name.clone_from(&node.name);
        gpu.usable_memory = gpu
            .usable_memory
            .min(Bytes(det.cuda_budget.unwrap_or(u64::MAX)));
        *node = gpu;
    } else if let Some(metal) = &det.metal_device {
        // Metal reports its recommended working set. The OS, other apps,
        // wired limit and the owner's cap may leave even less available.
        node.usable_memory = node.usable_memory.min(Bytes(metal.free));
    } else if det.devices == 0 && node.backend != Backend::Cpu {
        node.use_backend(Backend::Cpu);
    }
    if let Some(current) = det.shared_budget {
        node.usable_memory = node.usable_memory.min(Bytes(current));
    }
}

pub(super) fn layout(
    preview: &mut PlanPreview,
    model: &ResolvedModel,
    machines: &[Machine],
    mut nodes: Vec<NodeProfile>,
    engine: &dyn Engine,
    size: usize,
) -> Result<Layout> {
    ensure!(
        machines.len() == size,
        "Not everyone has RPC-enabled llama.cpp ready. Check {} and run engine detection again.",
        preview
            .unavailable
            .iter()
            .map(|x| x.machine.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    ensure!(
        model.layered && model.spec.num_layers >= size as u64,
        "need at least {size} transformer blocks so each machine can contribute"
    );
    let host = machines
        .iter()
        .position(|m| m.local)
        .context("the coordinator has disconnected")?;
    let version = machines[host].detection.version.as_deref();
    for (i, m) in machines.iter().enumerate() {
        let d = &m.detection;
        ensure!(
            if i == host {
                engine.can_head(d)
            } else {
                engine.can_join(d)
            },
            "{} needs {} installed",
            m.name,
            if i == host {
                "llama-server"
            } else {
                "ggml-rpc-server"
            }
        );
        ensure!(
            version.is_some() && d.version.as_deref() == version,
            "{} needs the host's llama.cpp build ({}) for compatible RPC",
            m.name,
            version.unwrap_or("unknown")
        );
        ensure!(d.devices <= 1, "{} has multiple accelerators. Select one device per group member (e.g. CUDA_VISIBLE_DEVICES=0)", m.name);
        apply_device(&mut nodes[i], d);
        ensure!(
            match nodes[i].backend {
                Backend::Cpu => d.devices == 0,
                Backend::Cuda => d.shared_device().is_some() && d.cuda_devices.len() == 1,
                Backend::Metal => d.shared_device().is_some() && d.metal_device.is_some(),
            },
            "cannot verify the accelerator memory on {}. Check llama-server --list-devices",
            m.name
        );
        if nodes[i].backend == Backend::Cpu {
            preview
                .notes
                .push(format!("{} is contributing CPU memory.", m.name));
        }
    }
    let work = workload(preview.context as u64, preview.concurrency as u64);
    let projector = Bytes(model.params["projector_bytes"].as_u64().unwrap_or(0));
    let shares = partition(&model.spec, &nodes, host, &work, projector)
        .context("the GGUF has no usable layer partition for this group")?;
    let distribution = Placement {
        head: shares
            .iter()
            .position(|s| s.node == host)
            .context("missing coordinator")?,
        context: preview.context,
        concurrency: preview.concurrency,
        total_layers: model.spec.num_layers,
        stages: shares
            .iter()
            .map(|s| Stage {
                machine: machines[s.node].key.clone(),
                layers: s.layers,
                weight_bytes: s.memory.weights.0,
            })
            .collect(),
    };
    let p = engine.arrange(model, distribution.clone(), machines)?;
    ensure!(
        p.head == distribution.head && p.stages == distribution.stages,
        "engine changed the checked layer placement. Refusing to overcommit memory"
    );
    let mut budgets = Vec::with_capacity(size);
    let mut problems = Vec::new();
    let total = shares
        .iter()
        .map(|s| s.memory.weights.0)
        .sum::<u64>()
        .max(1);
    for (i, share) in shares.iter().enumerate() {
        let m = &machines[share.node];
        let mem = &share.memory;
        let reserve = mem.peak + mem.margin;
        if !mem.fits() {
            problems.push(format!(
                "{} needs {} but shares {} (short {})",
                m.name,
                reserve,
                mem.usable,
                mem.shortfall()
            ));
        }
        budgets.push((m.key.clone(), reserve.0));
        preview.stages.push(StageView {
            key: m.key.clone(),
            device: m.detection.shared_device().map(|d| d.id.clone()),
            machine: m.name.clone(),
            backend: nodes[share.node].backend.label().into(),
            layers: share.layers,
            weight_bytes: mem.weights.0,
            weight_pct: 100. * mem.weights.0 as f64 / total as f64,
            memory_needed: reserve.0,
            memory_free: mem.usable.0,
            serves_api: share.node == host,
            transfer: engine.transfer_note(model, &p, i),
        });
    }
    preview.security = "Each friend connects to the host over encrypted QUIC. RPC and chat ports stay on loopback.".into();
    preview.notes.push("Reservations include per-slot context, workspace, load overhead and a safety margin. The first load transfers the remote weights. Large tensors may stay in each friend's disk cache.".into());
    ensure!(
        problems.is_empty(),
        "{}. {}",
        problems.join(". "),
        fit_hint(&model.spec, &nodes, host, &work, projector)
    );
    let mut roles = engine.roles(model, &p, machines)?;
    for r in &mut roles {
        let stage = preview
            .stages
            .iter()
            .find(|s| s.key == r.machine)
            .context("unplanned process")?;
        r.launch.extra["reserve_bytes"] = stage.memory_needed.into();
        if r.serves_api {
            ensure!(
                stage.serves_api,
                "only the coordinator can serve this model"
            );
            // Prevent automatic re-placement and avoid copying large KV
            // checkpoints to the host over the Internet between requests.
            r.launch.args.extend(
                [
                    "--fit",
                    "off",
                    "--split-mode",
                    "layer",
                    "--ubatch-size",
                    &PREFILL_CHUNK.to_string(),
                    "--ctx-checkpoints",
                    "0",
                    "--cache-ram",
                    "0",
                ]
                .map(String::from),
            );
            // Initial transfers of tens of GB on home uploads can take hours.
            r.launch.ready_timeout = 24 * 3600;
            if model.vision {
                // Keep the projector on the machine charged for it. The
                // first GPU in the layer split can be on a different network.
                r.launch.args.extend([
                    "--mmproj-device".into(),
                    stage.device.clone().unwrap_or_else(|| "none".into()),
                ]);
            }
        }
        preview
            .commands
            .push((stage.machine.clone(), describe_role(r)));
    }
    preview.fits = true;
    Ok((roles, budgets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tendril_core::presets::node_from_spec;
    use tendril_engines::AcceleratorDevice;

    #[test]
    fn unified_accelerators_never_add_a_second_pool_of_memory() {
        let mut air = node_from_spec("air", "m5:16").unwrap();
        air.usable_memory = Bytes::gib(8.);
        let mut d = Detection {
            devices: 1,
            metal_device: Some(AcceleratorDevice {
                id: "MTL0".into(),
                model: "Apple M5".into(),
                total: 11 << 30,
                free: 10 << 30,
            }),
            ..Default::default()
        };
        apply_device(&mut air, &d);
        assert_eq!(air.usable_memory, Bytes::gib(8.));
        d.metal_device.as_mut().unwrap().free = 6 << 30;
        apply_device(&mut air, &d);
        assert_eq!(air.usable_memory, Bytes::gib(6.));
        d.shared_budget = Some(4 << 30);
        apply_device(&mut air, &d);
        assert_eq!(air.usable_memory, Bytes::gib(4.));
        assert!(air.accel_memory.is_none());

        let mut spark = node_from_spec("spark", "gb10").unwrap();
        spark.available_memory = Some(Bytes::gib(81.));
        let cuda = Detection {
            devices: 1,
            cuda_devices: vec![AcceleratorDevice {
                id: "CUDA0".into(),
                model: "NVIDIA GB10".into(),
                total: 128 << 30,
                free: 110 << 30,
            }],
            cuda_budget: Some(100 << 30),
            ..Default::default()
        };
        apply_device(&mut spark, &cuda);
        assert_eq!(spark.usable_memory, Bytes::gib(80.5));
        assert!(spark.accel_memory.is_none());
    }
}

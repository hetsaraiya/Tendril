//! Check the actual GGUF header with the same partitioner as a live group.

use super::PlanArgs;
use anyhow::{ensure, Context, Result};
use tendril_core::{
    planner::shared::{fit_hint, partition, workload, Share},
    units::{fmt_ms, parse_tokens},
    Bytes,
};
use tendril_engines::{
    engines::llamacpp::{LlamaCpp, WeightCache},
    Engine, ModelRequest,
};

/// Payload time at line rate. All members share the same host uplink.
/// It excludes protocol overhead, round trips, member downloads and engine startup.
#[derive(serde::Serialize)]
struct HostUpload {
    mbps: std::num::NonZeroU32,
    cold_weight_s: f64,
    prepared_weight_s: f64,
}

impl HostUpload {
    fn estimate(mbps: std::num::NonZeroU32, remote: Bytes, eligible: Bytes) -> Self {
        let per_second = f64::from(mbps.get()) * 125_000.;
        Self {
            mbps,
            cold_weight_s: remote.0 as f64 / per_second,
            prepared_weight_s: (remote - eligible).0 as f64 / per_second,
        }
    }
}

pub(super) fn preview(a: PlanArgs) -> Result<()> {
    let nodes = a.cluster.build()?.nodes;
    ensure!(
        (2..=8).contains(&nodes.len()),
        "describe 2 to 8 machines, host first"
    );
    let slots = a.work.concurrency.unwrap_or(nodes.len() as u64);
    ensure!((1..=256).contains(&slots), "choose 1 to 256 chat slots");
    let context = parse_tokens(&a.work.context)
        .context("invalid context")?
        .clamp(512, 1 << 21);
    let model = if a.work.offline {
        std::fs::canonicalize(&a.model)
            .context("offline friends planning needs a local GGUF or directory")?
            .to_string_lossy()
            .into_owned()
    } else {
        a.model
    };
    let req = ModelRequest {
        model,
        text_only: a.text_only,
        quantize: a.work.quantize,
        context: context as usize,
        concurrency: slots as usize,
    };
    let resolved = tokio::runtime::Runtime::new()?.block_on(LlamaCpp.resolve(&req))?;
    let spec = &resolved.spec;
    let context = if spec.max_position == 0 {
        context
    } else {
        context.min(spec.max_position).max(512)
    };
    let work = workload(context, slots);
    let projector = Bytes(
        resolved.params["projector_bytes"]
            .as_u64()
            .unwrap_or_default(),
    );
    let shares = partition(spec, &nodes, 0, &work, projector)
        .context("need at least one GGUF transformer block per machine")?;
    let fits = shares.iter().all(|s| s.memory.fits());
    let hint = (!fits).then(|| fit_hint(spec, &nodes, 0, &work, projector));
    let transfer: Bytes = shares
        .iter()
        .filter(|s| s.node != 0)
        .map(|s| s.memory.weights)
        .sum();
    let policy = WeightCache::for_host(a.wan);
    let wan = if a.wan { " --wan" } else { "" };
    let eligible = |s: &Share| {
        if s.node == 0 {
            Bytes::ZERO
        } else {
            Bytes(policy.bytes(&resolved, s.layers)).min(s.memory.weights)
        }
    };
    let prefetch: Bytes = shares.iter().map(eligible).sum();
    let upload = a
        .upload_mbps
        .filter(|_| fits)
        .map(|rate| HostUpload::estimate(rate, transfer, prefetch));
    if a.json {
        let stages: Vec<_> = shares
            .iter()
            .map(|s| {
                let m = &s.memory;
                serde_json::json!({
                    "machine": nodes[s.node].name, "backend": nodes[s.node].backend.label(),
                    "serves_api": s.node == 0, "layers": s.layers, "weight_bytes": m.weights,
                    "prefetch_eligible_bytes": eligible(s),
                    "memory_needed": m.peak + m.margin, "memory_free": m.usable,
                    "shortfall": m.shortfall(), "memory": m,
                })
            })
            .collect();
        let mut result = serde_json::json!({
            "model": resolved.id, "layers": spec.num_layers, "weight_bytes": spec.bytes.total(),
            "context": context, "concurrency": slots, "projector_bytes": projector,
            "remote_weight_bytes": transfer, "prefetch_eligible_bytes": prefetch, "wan": a.wan,
            "fits": fits, "stages": stages, "hint": hint,
        });
        if let Some(estimate) = upload {
            result["host_upload"] = serde_json::to_value(estimate)?;
        }
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    println!(
        "{} · {} · {slots} chats × {context} tokens",
        resolved.id,
        spec.bytes.total()
    );
    for share in &shares {
        let node = &nodes[share.node];
        let m = &share.memory;
        let (lo, hi) = share.layers;
        let label = if share.node == 0 { " (host)" } else { "" };
        println!(
            "  {}{} · {} · layers {lo}–{} · {} weights · {} of {} reserved",
            node.name,
            label,
            node.backend.label(),
            hi - 1,
            m.weights,
            m.peak + m.margin,
            m.usable
        );
        if a.explain {
            println!(
                "    KV {} · scratch {} · transport {} · runtime {} · load {} · margin {}",
                m.kv, m.scratch, m.transport, m.runtime, m.load_transient, m.margin
            );
            let bytes = eligible(share);
            if fits && bytes > Bytes::ZERO {
                println!(
                    "    To prepare {bytes} before joining, use a pinned public GGUF on this member"
                );
                println!(
                    "    tendril prefetch{wan} \"$model\" --layers {lo}-{} --max-cache {}B",
                    hi - 1,
                    bytes.0
                );
            }
        }
        if !m.fits() {
            println!("    Short by {}", m.shortfall());
        }
    }
    if let Some(hint) = hint {
        println!("No fit. {hint}");
    } else {
        println!("Estimated fit. Friends hold {transfer} of weights in total.");
        if prefetch > Bytes::ZERO {
            println!("Members can fetch up to {prefetch} directly with tendril join --invite{wan} --prefetch \"$model\".");
            println!(
                "With all eligible weights cached, about {} remains for the host to send, plus overhead.",
                transfer - prefetch
            );
        } else {
            println!("The host sends these weights to members on the first load.");
        }
        if let Some(u) = upload {
            println!(
                "At {} Mbit/s shared upload, empty member caches need about {} of weight transfer.",
                u.mbps,
                fmt_ms(1_000. * u.cold_weight_s),
            );
            if prefetch > Bytes::ZERO {
                println!(
                    "With eligible weights prepared, that falls to about {}.",
                    fmt_ms(1_000. * u.prepared_weight_s),
                );
            }
            println!("These times exclude network overhead, member downloads and engine startup.");
        }
    }
    println!("The live group checks each machine's available memory before loading.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_upload_uses_both_workers_and_decimal_megabits() {
        let rate = std::num::NonZeroU32::new(40).unwrap();
        let remote = Bytes(25_344_296_768);
        let cold = HostUpload::estimate(rate, remote, Bytes::ZERO);
        assert_eq!(cold.cold_weight_s, cold.prepared_weight_s);
        assert_eq!(cold.cold_weight_s, 5_068.859_353_6);
        let stock = HostUpload::estimate(rate, remote, Bytes(24_820_572_160));
        let wan = HostUpload::estimate(rate, remote, Bytes(25_322_577_920));
        assert_eq!(stock.prepared_weight_s, 104.744_921_6);
        assert_eq!(wan.prepared_weight_s, 4.343_769_6);
        assert_eq!(
            HostUpload::estimate(rate, remote, remote).prepared_weight_s,
            0.
        );
    }
}

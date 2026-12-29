//! Placement for a single model shared by a fixed group. Every participant
//! must own a nonempty contiguous block. The host's place is dictated by
//! llama.cpp, so never reorder a fit after computing its memory.

use super::{Backend, Bytes, MemoryBreakdown, ModelSpec, NodeProfile, PlanOptions, Prep, Workload};

#[derive(Clone, Copy)]
pub(super) struct RpcLayout {
    pub host_last: bool,
    pub projector: Bytes,
}

#[derive(Debug)]
pub struct Share {
    pub node: usize,
    pub layers: (u64, u64),
    pub memory: MemoryBreakdown,
}

pub const PREFILL_CHUNK: u64 = 128;

pub fn workload(context: u64, slots: u64) -> Workload {
    let mut w = Workload::new(context, slots);
    w.prefill_chunk = PREFILL_CHUNK;
    w
}

/// Look for a change that actually fits before giving up on this GGUF.
/// Keep the number of people and the donated memory fixed. Swapping the
/// host or dropping vision requires an explicit decision by the group.
pub fn fit_hint(
    model: &ModelSpec,
    nodes: &[NodeProfile],
    host: usize,
    work: &Workload,
    projector: Bytes,
) -> String {
    let fits = |m: &ModelSpec, h, w: &Workload, p| {
        partition(m, nodes, h, w, p).is_some_and(|s| s.iter().all(|share| share.memory.fits()))
    };
    for (i, n) in nodes.iter().enumerate() {
        if i != host && fits(model, i, work, projector) {
            return format!(
                "This split is estimated to fit if {} hosts the group and has the full GGUF.",
                n.name
            );
        }
    }
    if projector > Bytes::ZERO {
        let mut text = model.clone();
        text.bytes.embed = text.bytes.embed.saturating_sub(projector);
        if fits(&text, host, work, Bytes::ZERO) {
            return format!("Text chat is estimated to fit with --text-only. That skips the {projector} vision projector.");
        }
    }
    if work.context > 512 {
        let shorter = workload((work.context / 2).max(512), work.concurrency);
        if fits(model, host, &shorter, projector) {
            return format!(
                "The group is estimated to fit with --context {}.",
                shorter.context
            );
        }
    }
    if work.concurrency > 1 && fits(model, host, &workload(work.context, 1), projector) {
        return "The group is estimated to fit with --concurrency 1. Requests will queue.".into();
    }
    "Choose a smaller quantization or share more memory.".into()
}

#[derive(Clone, Copy)]
struct Cell {
    cost: f64,
    rank: usize,
    start: usize,
}

/// Minimize the fullest participant's fraction of their budget. If nothing
/// fits, return the closest partition for an actionable per-device error.
/// The state (set of machines already used, next layer) covers every legal
/// permutation without factorially repeating the same prefix search.
pub fn partition(
    model: &ModelSpec,
    nodes: &[NodeProfile],
    host: usize,
    work: &Workload,
    projector: Bytes,
) -> Option<Vec<Share>> {
    let n = nodes.len();
    let layers = model.num_layers as usize;
    if !(2..=8).contains(&n) || host >= n || layers < n || layers != model.bytes.layers.len() {
        return None;
    }
    let options = PlanOptions::default();
    let mut prep = Prep::new(model, work, &options);
    let host_last = nodes[host].backend != Backend::Cpu;
    prep.rpc = Some(RpcLayout {
        host_last,
        projector,
    });
    let full = (1 << n) - 1usize;
    // The session map uses ephemeral endpoint IDs. Break equal-cost ties
    // by member name instead, so reconnect order never invalidates a
    // named worker's cached blocks when the budgets stay the same.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| &nodes[i].name);
    let unset = Cell {
        cost: f64::INFINITY,
        rank: 0,
        start: 0,
    };
    let mut best = vec![vec![unset; layers + 1]; full + 1];
    best[0][0].cost = 0.;
    for mask in 0..full {
        let used = mask.count_ones() as usize;
        let first = used == 0;
        let last = used == n - 1;
        for (rank, &i) in order.iter().enumerate() {
            if mask & (1 << rank) != 0 || (i == host) != (if host_last { last } else { first }) {
                continue;
            }
            let node = &nodes[i];
            let next = mask | (1 << rank);
            for a in used..=layers - (n - used) {
                let prefix = best[mask][a].cost;
                if !prefix.is_finite() {
                    continue;
                }
                let end = layers - (n - used - 1);
                let start = if last { layers } else { a + 1 };
                for (b, cell) in best[next].iter_mut().enumerate().take(end + 1).skip(start) {
                    let mem = prep.memory(node, a, b, first, last);
                    let pressure = if mem.fits() {
                        (mem.peak + mem.margin).0 as f64 / mem.usable.0.max(1) as f64
                    } else {
                        1. + mem.shortfall().0 as f64
                    };
                    let cost = prefix.max(pressure);
                    if cost < cell.cost {
                        *cell = Cell {
                            cost,
                            rank,
                            start: a,
                        };
                    }
                }
            }
        }
    }
    let mut result = Vec::with_capacity(n);
    let (mut mask, mut b) = (full, layers);
    while mask != 0 {
        let Cell { cost, rank, start } = best[mask][b];
        if !cost.is_finite() {
            return None;
        }
        let node = order[rank];
        result.push(Share {
            node,
            layers: (start as u64, b as u64),
            memory: prep.memory(&nodes[node], start, b, start == 0, b == layers),
        });
        mask ^= 1 << rank;
        b = start;
    }
    result.reverse();
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::catalog;
    use crate::presets::node_from_spec;

    // Synthetic layer sizes, realistic full-attention KV and working space.
    fn fixture(size_gb: u64) -> ModelSpec {
        let mut m = catalog::lookup("llama-3.1-70b").unwrap().spec();
        m.bytes.embed = Bytes(500_000_000);
        m.bytes.lm_head = Bytes(500_000_000);
        m.bytes.final_norm = Bytes::ZERO;
        m.bytes.largest_tensor = Bytes(500_000_000);
        m.bytes.layers =
            vec![Bytes((size_gb - 1) * 1_000_000_000 / m.num_layers); m.num_layers as usize];
        m
    }

    fn group() -> [NodeProfile; 3] {
        let mut mac = node_from_spec("Air", "m5:16").unwrap();
        mac.usable_memory = Bytes::gib(8.);
        [
            mac,
            node_from_spec("T4 east", "t4:16").unwrap(),
            node_from_spec("T4 west", "t4:16").unwrap(),
        ]
    }

    fn work() -> Workload {
        workload(2048, 3)
    }

    #[test]
    fn named_workers_keep_cached_ranges_in_every_reconnect_order() {
        let model = fixture(30);
        for backend in [Backend::Metal, Backend::Cpu] {
            let mut original = group();
            original[0].backend = backend;
            let mut reference = None;
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let nodes = order.map(|i| original[i].clone());
                let host = order.iter().position(|&i| i == 0).unwrap();
                let plan = partition(&model, &nodes, host, &work(), Bytes::ZERO).unwrap();
                let assignments: Vec<_> = plan
                    .into_iter()
                    .map(|s| (nodes[s.node].name.clone(), s.layers, s.memory.weights))
                    .collect();
                assert_eq!(
                    assignments[if backend == Backend::Cpu { 0 } else { 2 }].0,
                    "Air"
                );
                assert_eq!(
                    &assignments,
                    reference.get_or_insert_with(|| assignments.clone())
                );
            }
        }
    }

    #[test]
    fn eight_plus_sixteen_plus_sixteen_shares_one_gguf_and_three_contexts() {
        let mut nodes = group();
        for n in &mut nodes[1..] {
            // Nominal 16 GB cards, with a smaller runtime budget.
            n.usable_memory = Bytes::gib(14.3);
        }
        for gb in [30, 32] {
            let m = fixture(gb);
            assert!(nodes.iter().all(|n| n.usable_memory < m.bytes.total()));
            let shares = partition(&m, &nodes, 0, &work(), Bytes::ZERO).unwrap();
            assert_eq!(shares.len(), 3);
            assert_eq!(shares[2].node, 0);
            assert_eq!(shares[2].memory.usable, Bytes::gib(8.));
            let mut end = 0;
            for s in &shares {
                assert_eq!(s.layers.0, end);
                assert!(s.layers.1 > end);
                end = s.layers.1;
                assert!(s.memory.fits(), "{shares:#?}");
                assert!(s.memory.kv > Bytes::ZERO);
                assert_eq!(s.memory.usable, nodes[s.node].usable_memory);
            }
            assert_eq!(end, m.num_layers);
            assert_eq!(
                shares.iter().map(|s| s.memory.weights).sum::<Bytes>(),
                m.bytes.total()
            );
        }
        let mut too_much = work();
        too_much.context = 32768;
        assert!(partition(&fixture(32), &nodes, 0, &too_much, Bytes::ZERO)
            .unwrap()
            .iter()
            .any(|s| !s.memory.fits()));
    }

    #[test]
    fn shares_even_if_one_large_unified_gpu_can_fit_all_weights() {
        let mut nodes = group();
        nodes[2] = node_from_spec("Spark", "gb10:128").unwrap();
        nodes[2].usable_memory = Bytes::gib(100.);
        let shares = partition(&fixture(90), &nodes, 0, &work(), Bytes::ZERO).unwrap();
        assert!(shares
            .iter()
            .all(|s| s.memory.fits() && s.layers.1 > s.layers.0));
        assert_eq!(
            shares.iter().max_by_key(|s| s.memory.weights).unwrap().node,
            2
        );
        assert_eq!(shares[2].node, 0);
    }

    #[test]
    fn workers_do_not_stage_the_hosts_embedding_or_head() {
        let mut m = fixture(30);
        let max_block = Bytes(180_000_000);
        m.bytes.largest_block_tensor = Some(max_block);
        let mut nodes = group();
        for backend in [Backend::Metal, Backend::Cpu] {
            nodes[0].backend = backend;
            let shares = partition(&m, &nodes, 0, &work(), Bytes::ZERO).unwrap();
            for s in shares {
                let owns_table = s.node == 0 || s.layers.1 == m.num_layers;
                let expected = if owns_table {
                    m.bytes.largest_tensor
                } else {
                    max_block
                };
                assert_eq!(s.memory.load_transient, expected.min(s.memory.weights));
            }
        }
    }

    #[test]
    fn input_and_projector_stay_on_coordinator_even_with_tied_output() {
        let mut nodes = group();
        let mut m = fixture(20);
        m.tie_embeddings = true;
        m.bytes.lm_head = Bytes::ZERO;
        let projector = Bytes::gib(1.);
        m.bytes.embed += projector;
        for backend in [Backend::Metal, Backend::Cpu] {
            nodes[0].backend = backend;
            let shares = partition(&m, &nodes, 0, &work(), projector).unwrap();
            assert_eq!(shares[if backend == Backend::Cpu { 0 } else { 2 }].node, 0);
            for s in &shares {
                let layers = m.bytes.layers[s.layers.0 as usize..s.layers.1 as usize]
                    .iter()
                    .copied()
                    .sum::<Bytes>();
                let mut expected = layers;
                if s.node == 0 {
                    expected += m.bytes.embed;
                }
                if s.layers.1 == m.num_layers {
                    expected += m.head_bytes() - projector;
                }
                assert_eq!(s.memory.weights, expected);
            }
        }
    }
}

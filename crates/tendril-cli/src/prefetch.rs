//! Let a member with a slow download prepare its own planned layer range
//! while the rest of the group is offline. Never needs an invitation.

use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering};
use tendril_cluster::machine::{available_space, default_cache, engine_cache};
use tendril_cluster::prefetch::Source;
use tendril_core::Bytes;
use tendril_engines::engines::llamacpp;

const NO_TENSORS: &str =
    "No eligible tensors in this range. Check the block numbers. Small tensors come from the host.";

#[derive(clap::Args)]
pub struct Args {
    /// Public org/repo/file.gguf@40-digit-commit, first shard for a split GGUF.
    pub model: Source,
    /// Zero-based first and last blocks, inclusive, as printed by tendril plan --friends.
    #[arg(long, value_name = "FIRST-LAST", value_parser = interval)]
    pub layers: (u64, u64),
    /// Maximum tensor bytes for this range, e.g. 13GiB. Excludes transfer overhead.
    #[arg(long, value_name = "SIZE", value_parser = limit, required_unless_present = "estimate")]
    pub max_cache: Option<Bytes>,
    /// Check headers and verify cached files without downloading weights.
    #[arg(long, conflicts_with = "max_cache")]
    pub estimate: bool,
    /// Include smaller weights for a group using serve --friends --wan.
    #[arg(long)]
    pub wan: bool,
    /// Print total, verified and missing or fetched tensor bytes as JSON.
    #[arg(long)]
    pub json: bool,
}

fn interval(s: &str) -> Result<(u64, u64)> {
    let parse = |n: &str| n.trim().parse::<u64>().ok();
    let bounds = s.split_once('-').and_then(|(a, b)| {
        let (first, last) = (parse(a)?, parse(b)?);
        (first <= last).then_some((first, last.checked_add(1)?))
    });
    bounds.ok_or_else(|| anyhow::anyhow!("use an inclusive range like 0-40"))
}

fn limit(s: &str) -> Result<Bytes> {
    Bytes::parse(s)
        .filter(|b| *b > Bytes::ZERO)
        .ok_or_else(|| anyhow::anyhow!("enter a positive tensor budget, e.g. 13GiB"))
}

pub fn run(a: Args) -> Result<()> {
    let cache = engine_cache(&default_cache(), llamacpp::ID);
    let source = a.model.for_host(a.wan);
    let runtime = tokio::runtime::Runtime::new()?;
    if a.estimate {
        let estimate = runtime.block_on(source.estimate(&cache, a.layers))?;
        if a.json {
            println!("{}", serde_json::to_string(&estimate)?);
        } else if estimate.tensor_bytes == 0 {
            println!("{NO_TENSORS}");
        } else {
            println!(
                "{} assigned · {} verified · {} to download",
                Bytes(estimate.tensor_bytes),
                Bytes(estimate.reused_bytes),
                Bytes(estimate.missing_bytes)
            );
            if let Some(free) = available_space(&cache.join("rpc")) {
                println!("{free} free on the cache drive.");
                if estimate.missing_bytes > free.0 {
                    println!("The download exceeds free space by {}. Repairs can reuse space. For a new cache, free space or set TENDRIL_CACHE to a larger drive.", Bytes(estimate.missing_bytes) - free);
                }
            }
            println!(
                "To prepare this range, replace --estimate with --max-cache {}B.",
                estimate.tensor_bytes
            );
        }
        return Ok(());
    }
    let budget = a
        .max_cache
        .ok_or_else(|| anyhow::anyhow!("set --max-cache before downloading"))?;
    let saved = AtomicU64::new(0);
    let report = |done: u64, total: u64| {
        let old = saved.fetch_max(done, Ordering::Relaxed);
        if done > old && (done == total || done >> 28 > old >> 28) {
            eprintln!("Cached or verified {} of {}", Bytes(done), Bytes(total));
        }
    };
    let stats = runtime.block_on(source.prime(&cache, a.layers, budget.0, report))?;
    if a.json {
        println!("{}", serde_json::to_string(&stats)?);
    } else if stats.tensor_bytes == 0 {
        println!("{NO_TENSORS}");
    } else {
        println!(
            "Ready · {} reused · {} fetched · use join{} --prefetch with the same pinned model",
            Bytes(stats.reused_bytes),
            Bytes(stats.fetched_bytes),
            if a.wan { " --wan" } else { "" }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn ranges_match_the_display_including_single_blocks() {
        assert_eq!(interval("0-40").unwrap(), (0, 41));
        assert_eq!(interval("41-76").unwrap(), (41, 77));
        assert_eq!(interval("3-3").unwrap(), (3, 4));
        for invalid in [
            "",
            "0",
            "0-",
            "-1-4",
            "3-2",
            "1-2-3",
            "0-18446744073709551615",
        ] {
            assert!(interval(invalid).is_err());
        }
    }

    #[test]
    fn needs_a_pinned_public_source_and_a_positive_budget() {
        let parse = |model: &str, budget: &str| {
            Cli::try_parse_from([
                "tendril",
                "prefetch",
                model,
                "--layers",
                "0-40",
                "--max-cache",
                budget,
            ])
        };
        let file = "org/repo/model.gguf@0123456789012345678901234567890123456789";
        let Cmd::Prefetch(a) = parse(file, "13GiB").unwrap().cmd else {
            unreachable!()
        };
        assert_eq!(a.layers, (0, 41));
        assert_eq!(a.max_cache.unwrap().0, 13 << 30);
        assert!(!a.estimate);
        assert!(parse(file, "0").is_err());
        assert!(parse(file, "13GB/s").is_err());
        assert!(parse("org/repo/model.gguf@main", "13GiB").is_err());
    }

    #[test]
    fn estimate_is_a_distinct_mode_and_does_not_enable_unbounded_downloads() {
        let file = "org/repo/model.gguf@0123456789012345678901234567890123456789";
        let args = ["tendril", "prefetch", file, "--layers", "81-87", "--wan"];
        assert!(Cli::try_parse_from(args).is_err());
        let estimate = args.into_iter().chain(["--estimate", "--json"]);
        let Cmd::Prefetch(a) = Cli::try_parse_from(estimate.clone()).unwrap().cmd else {
            unreachable!()
        };
        assert!(a.estimate && a.wan && a.json && a.max_cache.is_none());
        assert_eq!(a.layers, (81, 88));
        assert!(Cli::try_parse_from(estimate.chain(["--max-cache", "1GiB"])).is_err());
    }
}

//! This machine as the planner sees it.

use std::path::Path;
use tendril_core::hardware::{detect_local, NodeProfile};
use tendril_core::Bytes;

/// Detect this machine (with its saved benchmark), named and capped as asked.
pub fn this_machine(name: Option<&str>, max_memory: Option<Bytes>) -> NodeProfile {
    let mut p = detect_local(true);
    if let Some(n) = name {
        p.name = n.to_string();
    }
    apply_memory_cap(&mut p, max_memory);
    p
}

/// Respect a user's `--max-memory` cap.
pub fn apply_memory_cap(p: &mut NodeProfile, cap: Option<Bytes>) {
    if let Some(cap) = cap {
        if cap < p.usable_memory {
            p.usable_memory = cap;
            p.usable_reason = format!("limited to {cap} by --max-memory");
        }
    }
}

/// Local wall-clock time for event logs.
pub fn clock() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

/// Where this machine keeps downloaded models (`TENDRIL_CACHE` overrides).
pub fn default_cache() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("TENDRIL_CACHE") {
        return p.into();
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("tendril")
}

/// Shared by offline preparation and the engine process launched on join.
pub fn engine_cache(root: &std::path::Path, engine: &str) -> std::path::PathBuf {
    root.join("engines")
        .join(tendril_engines::util::safe_name(engine))
}

/// Look up the actual cache volume, following symlinks even if the last
/// few directories have yet to be created. Exclude blocks reserved for root.
#[cfg(unix)]
pub(crate) fn cache_volume(path: &Path) -> Option<(u64, Bytes)> {
    use std::os::unix::fs::MetadataExt;
    for ancestor in path.ancestors() {
        let dir = if ancestor.as_os_str().is_empty() {
            Path::new(".")
        } else {
            ancestor
        };
        let meta = match dir.metadata() {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        let fs = rustix::fs::statvfs(dir).ok()?;
        let block = if fs.f_frsize > 0 {
            fs.f_frsize
        } else {
            fs.f_bsize
        };
        if fs.f_blocks == 0 || block == 0 {
            return None;
        }
        return Some((meta.dev(), Bytes(fs.f_bavail.checked_mul(block)?)));
    }
    None
}

#[cfg(not(unix))]
pub(crate) fn cache_volume(_: &Path) -> Option<(u64, Bytes)> {
    None
}

/// Space available to this user on the cache drive, when known.
pub fn available_space(path: &Path) -> Option<Bytes> {
    cache_volume(path).map(|(_, free)| free)
}

/// A best-effort check, not a disk reservation. An agent can report this
/// error to the group, so keep its local paths out of the message.
pub(crate) fn require_space(needed: u64, free: Option<Bytes>) -> anyhow::Result<()> {
    if let Some(free) = free.filter(|b| b.0 < needed) {
        anyhow::bail!(
            "insufficient disk space for weights. Need {}, have {free} free. Free at least {} more or set TENDRIL_CACHE to a larger drive",
            Bytes(needed), Bytes(needed) - free
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_check_allows_exact_fits_cache_hits_and_unknown_space() {
        require_space(10, Some(Bytes(10))).unwrap();
        require_space(0, Some(Bytes::ZERO)).unwrap();
        require_space(u64::MAX, None).unwrap();
        let error = require_space(12 << 30, Some(Bytes(5 << 30)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("7.00 GiB more") && error.contains("TENDRIL_CACHE"));
    }

    #[cfg(unix)]
    #[test]
    fn missing_cache_follows_the_parent_volume() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(tmp.path(), &link)?;
        let new = link.join("models/org/repo");
        assert_eq!(
            cache_volume(&new).unwrap().0,
            cache_volume(tmp.path()).unwrap().0
        );
        assert!(!new.exists());
        Ok(())
    }
}

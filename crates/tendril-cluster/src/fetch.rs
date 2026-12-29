//! Downloading model files: several HTTP range requests at once per file,
//! each retried on its own, into a `.part` file renamed when complete.

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use tendril_core::model::source::{download_client, hf_endpoint};

/// A client for `url`. The machine's own HuggingFace token is attached only
/// when the URL is its configured HuggingFace endpoint, so a server can never
/// make it send the token elsewhere.
pub fn client_for(url: &str) -> Result<reqwest::blocking::Client> {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        bail!("refusing to download from {url}");
    }
    if url.starts_with(&format!("{}/", hf_endpoint())) {
        return download_client();
    }
    Ok(reqwest::blocking::Client::builder()
        .user_agent(concat!("tendril/", env!("CARGO_PKG_VERSION")))
        .timeout(None)
        .build()?)
}

/// Bytes per range request.
const CHUNK: u64 = 32 << 20;

/// Connections per file (`TENDRIL_DOWNLOAD_STREAMS` overrides).
fn streams() -> usize {
    std::env::var("TENDRIL_DOWNLOAD_STREAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or(8)
        .min(64)
}

/// One range request: `len` bytes at `at`.
struct Piece {
    at: u64,
    len: u64,
}

/// The download journal, replaced with the source URL on completion.
fn source_path(dest: &Path) -> std::path::PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".source");
    s.into()
}

fn part_path(dest: &Path) -> std::path::PathBuf {
    dest.with_extension(format!(
        "{}part",
        dest.extension()
            .map(|e| format!("{}.", e.to_string_lossy()))
            .unwrap_or_default()
    ))
}

fn cached(url: &str, size: u64, dest: &Path, source: &mut File) -> Result<bool> {
    if size == 0
        || !dest
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == size)
        || source.metadata()?.len() != url.len() as u64
    {
        return Ok(false);
    }
    let mut previous = vec![0; url.len()];
    source.read_exact(&mut previous)?;
    Ok(previous == url.as_bytes())
}

// The downloader sets the final length before receiving any ranges.
// Only occupied blocks can reduce the space still needed for a .part.
// This says nothing about which chunks are safe to reuse over the network.
fn additional_space(size: u64, part: &Path) -> u64 {
    #[cfg(unix)]
    if let Ok(meta) = part.symlink_metadata() {
        use std::os::unix::fs::MetadataExt;
        if meta.is_file() && meta.len() == size {
            return size.saturating_sub(meta.blocks().saturating_mul(512));
        }
    }
    #[cfg(not(unix))]
    let _ = part;
    size
}

/// Check all shards and the projector together before any friend starts
/// downloading. The writer still checks the sidecar again under its lock.
pub(crate) fn check_model_space(cache: &Path, files: &[tendril_engines::RemoteFile]) -> Result<()> {
    let mut volumes = std::collections::HashMap::new();
    for f in files
        .iter()
        .filter(|f| f.engine_dir.is_none() && f.size > 0)
    {
        let dest = cache.join("models").join(crate::agent::safe_rel(&f.name)?);
        if File::open(source_path(&dest))
            .is_ok_and(|mut src| cached(&f.url, f.size, &dest, &mut src).unwrap_or(false))
        {
            continue;
        }
        if let Some((device, free)) = crate::machine::cache_volume(dest.parent().unwrap()) {
            let (needed, available) = volumes.entry(device).or_insert((0u64, free));
            *available = (*available).min(free);
            *needed = needed.saturating_add(additional_space(f.size, &part_path(&dest)));
        }
    }
    for (needed, free) in volumes.into_values() {
        crate::machine::require_space(needed, Some(free)).context("host model cache")?;
    }
    Ok(())
}

// Never combine ranges from different versions of a moving tag. Only a
// pinned Hub URL on the configured endpoint qualifies for restart.
fn pinned(url: &str, endpoint: &str) -> bool {
    let Some(path) = url.strip_prefix(endpoint).and_then(|s| s.strip_prefix('/')) else {
        return false;
    };
    let mut parts = path.splitn(5, '/');
    let (Some(owner), Some(repo), Some("resolve"), Some(rev), Some(name)) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    !owner.is_empty()
        && !repo.is_empty()
        && rev.len() == 40
        && rev.bytes().all(|b| b.is_ascii_hexdigit())
        && !name.is_empty()
        && !path.contains(['?', '#', '%', '\\'])
        && !path.split('/').any(|s| matches!(s, "." | ".."))
}

// The existing .source sidecar contains the URL for a finished download.
// While a pinned file is incomplete, store one 32-byte digest per chunk
// here. Torn writes or a stale .part can only cause another range request.
// Bind a receipt to one exact source, file size and byte interval.
impl Piece {
    fn hash(&self, url: &str, size: u64) -> Sha256 {
        Sha256::new()
            .chain_update(b"tendril-chunk-v1\0")
            .chain_update(url.as_bytes())
            .chain_update(size.to_le_bytes())
            .chain_update(self.at.to_le_bytes())
            .chain_update(self.len.to_le_bytes())
    }

    fn slot(&self) -> SeekFrom {
        SeekFrom::Start(32 * (self.at / CHUNK))
    }

    fn complete(&self, source: &mut File, part: &mut File, url: &str, size: u64) -> Result<bool> {
        if source.seek(self.slot())? + 32 > source.metadata()?.len() {
            return Ok(false);
        }
        let mut expected = [0; 32];
        source.read_exact(&mut expected)?;
        if expected == [0; 32] {
            return Ok(false);
        }
        part.seek(SeekFrom::Start(self.at))?;
        let mut hash = self.hash(url, size);
        let n = std::io::copy(&mut part.take(self.len), &mut hash)?;
        Ok(n == self.len && hash.finalize()[..] == expected)
    }
}

fn publish(source: &mut File, part: &Path, dest: &Path, url: &str) -> Result<()> {
    source.set_len(0)?;
    source.rewind()?;
    std::fs::rename(part, dest).with_context(|| format!("save {}", dest.display()))?;
    source.write_all(url.as_bytes())?;
    Ok(())
}

/// Download `url` (`size` bytes) to `dest`. A complete file of the right size
/// downloaded from the same URL (which names the revision) is kept as is.
/// `progress(done, total)` is called as bytes arrive.
pub fn download_file(
    url: &str,
    size: u64,
    dest: &Path,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    download_with(url, size, dest, progress, streams(), &hf_endpoint())
}

fn download_with(
    url: &str,
    size: u64,
    dest: &Path,
    progress: &mut dyn FnMut(u64, u64),
    concurrency: usize,
    endpoint: &str,
) -> Result<()> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    // Serialize retries and concurrent deployments targeting the same path.
    // Hold the lock through the rename and never unlink the locked file.
    let mut source = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(source_path(dest))?;
    source.lock()?;
    if cached(url, size, dest, &mut source)? {
        progress(size, size);
        return Ok(());
    }
    let part = part_path(dest);
    if size > 0 {
        crate::machine::require_space(
            additional_space(size, &part),
            crate::machine::available_space(&part),
        )?;
    }
    let client = client_for(url)?;
    let resume = size > CHUNK && pinned(url, endpoint);
    if !resume || !std::fs::metadata(&part).is_ok_and(|m| m.len() == size) {
        source.set_len(0)?;
    }
    if size == 0 {
        // Unknown size: one plain request.
        let mut resp = client
            .get(url)
            .send()
            .with_context(|| format!("GET {url}"))?;
        check(resp.status().as_u16(), url, false)?;
        let mut out = std::fs::File::create(&part)?;
        let n = std::io::copy(&mut resp, &mut out)?;
        progress(n, n);
        drop(out);
        return publish(&mut source, &part, dest, url);
    }
    let mut saved = 0;
    let mut pieces = Vec::new();
    {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&part)?;
        f.set_len(size)?;
        for at in (0..size).step_by(CHUNK as usize) {
            let piece = Piece {
                at,
                len: CHUNK.min(size - at),
            };
            if resume && piece.complete(&mut source, &mut f, url, size)? {
                saved += piece.len;
                progress(saved, size);
            } else {
                pieces.push(piece);
            }
        }
    }
    let source = Mutex::new(source);
    let n_workers = concurrency.min(pieces.len());
    let queue = Mutex::new(pieces.into_iter());
    let done = AtomicU64::new(saved);
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..n_workers {
            let source = &source;
            let (queue, done, failed, client, part) = (&queue, &done, &failed, &client, &part);
            handles.push(s.spawn(move || {
                let r = (|| -> Result<()> {
                    let mut out = std::fs::OpenOptions::new().write(true).open(part)?;
                    let mut buf = vec![0u8; 1 << 20];
                    loop {
                        if failed.lock().unwrap().is_some() {
                            return Ok(());
                        }
                        let Some(p) = queue.lock().unwrap().next() else {
                            return Ok(());
                        };
                        let mut tries = 0;
                        loop {
                            let mut got = 0u64;
                            let mut hash = resume.then(|| p.hash(url, size));
                            let result = fetch_piece(
                                client,
                                url,
                                size,
                                &p,
                                &mut out,
                                &mut buf,
                                &mut |bytes| {
                                    if let Some(hash) = &mut hash {
                                        hash.update(bytes);
                                    }
                                    let n = bytes.len() as u64;
                                    got += n;
                                    done.fetch_add(n, Ordering::Relaxed);
                                },
                            );
                            match result {
                                Ok(()) => {
                                    if let Some(hash) = hash {
                                        let mut file = source.lock().unwrap();
                                        file.seek(p.slot())?;
                                        file.write_all(&hash.finalize())?;
                                    }
                                    break;
                                }
                                Err(err) => {
                                    done.fetch_sub(got, Ordering::Relaxed);
                                    let fatal = format!("{err}").contains("access denied");
                                    if fatal || tries >= 3 {
                                        return Err(err);
                                    }
                                    tries += 1;
                                    tracing::warn!("retrying {url} @{}: {err:#}", p.at);
                                    std::thread::sleep(std::time::Duration::from_millis(
                                        300 << tries,
                                    ));
                                }
                            }
                        }
                    }
                })();
                if let Err(e) = r {
                    failed.lock().unwrap().get_or_insert(e);
                }
            }));
        }
        while handles.iter().any(|h| !h.is_finished()) {
            progress(done.load(Ordering::Relaxed), size);
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    ensure!(
        done.load(Ordering::Relaxed) == size,
        "incomplete model download"
    );
    publish(&mut source.into_inner().unwrap(), &part, dest, url)?;
    progress(size, size);
    Ok(())
}

fn check(status: u16, url: &str, ranged: bool) -> Result<()> {
    match status {
        206 if ranged => Ok(()),
        200 if !ranged => Ok(()),
        401 | 403 => bail!("{url}: access denied — the model may be gated: accept its license on huggingface.co and set HF_TOKEN on this machine"),
        s if ranged => bail!("{url}: HTTP {s} (expected a byte range)"),
        s => bail!("{url}: HTTP {s}"),
    }
}

fn fetch_piece(
    client: &reqwest::blocking::Client,
    url: &str,
    size: u64,
    p: &Piece,
    out: &mut std::fs::File,
    buf: &mut [u8],
    got: &mut dyn FnMut(&[u8]),
) -> Result<()> {
    if p.len == 0 {
        return Ok(());
    }
    let end = p.at + p.len - 1;
    let mut resp = client
        .get(url)
        .header(reqwest::header::RANGE, format!("bytes={}-{end}", p.at))
        .send()
        .with_context(|| format!("GET {url}"))?;
    check(resp.status().as_u16(), url, true)?;
    let expected = format!("bytes {}-{end}/{size}", p.at);
    ensure!(
        resp.headers()
            .get(reqwest::header::CONTENT_RANGE)
            .is_some_and(|v| v == expected.as_str())
            && resp.content_length().is_none_or(|len| len == p.len),
        "server returned the wrong byte range"
    );
    out.seek(SeekFrom::Start(p.at))?;
    let mut at = 0u64;
    while at < p.len {
        let want = buf.len().min((p.len - at) as usize);
        let n = resp.read(&mut buf[..want])?;
        if n == 0 {
            bail!("connection closed early");
        }
        out.write_all(&buf[..n])?;
        at += n as u64;
        got(&buf[..n]);
    }
    ensure!(resp.read(&mut buf[..1])? == 0, "oversized byte range");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[cfg(unix)]
    #[test]
    fn combined_shards_and_projector_must_fit_before_any_download() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let available = crate::machine::available_space(root).unwrap().0;
        let file = |name: &str, size| tendril_engines::RemoteFile {
            url: format!("https://example.org/{name}"),
            name: format!("org/repo/{name}"),
            size,
            engine_dir: None,
        };
        let mut files = vec![
            file("1.gguf", available / 3),
            file("2.gguf", available / 3),
            file("unknown.gguf", 0),
        ];
        check_model_space(root, &files)?;
        files.push(file("mmproj.gguf", available / 2 + 1));
        let err = check_model_space(root, &files).unwrap_err();
        assert!(format!("{err:#}").contains("insufficient disk space"));
        assert!(!root.join("models").exists());
        files[0].name = "../elsewhere".into();
        assert!(check_model_space(root, &files)
            .unwrap_err()
            .to_string()
            .contains("refusing"));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn sparse_files_do_not_claim_saved_space_and_cached_files_need_the_same_source() -> Result<()> {
        use std::os::unix::fs::MetadataExt;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("m.gguf");
        let part = part_path(&path);
        let size = CHUNK * 3;
        let mut f = File::create(&part)?;
        f.set_len(size)?;
        assert!(additional_space(size, &part) > size / 2);
        f.write_all(&[42; 65536])?;
        f.sync_all()?;
        let allocated = f.metadata()?.blocks() * 512;
        assert!(allocated > 0);
        assert_eq!(
            additional_space(size, &part),
            size.saturating_sub(allocated)
        );
        assert_eq!(additional_space(size + 1, &part), size + 1);
        drop(f);
        std::fs::rename(&part, &path)?;
        std::fs::write(source_path(&path), "url-a")?;
        let hit = |url, n| cached(url, n, &path, &mut File::open(source_path(&path))?);
        assert!(hit("url-a", size)?);
        assert!(!hit("url-b", size)?);
        assert!(!hit("url-a", size - 1)?);
        assert!(!hit("url-a", 0)?);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn impossible_download_refuses_before_creating_the_part_or_contacting_source() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dest = tmp.path().join("never.gguf");
        let error = download_file("invalid", u64::MAX, &dest, &mut |_, _| panic!()).unwrap_err();
        assert!(error.to_string().contains("insufficient disk space"));
        assert!(!part_path(&dest).exists());
        Ok(())
    }

    /// Serve one failed request at a predictable point in the transfer.
    fn server(
        file: Arc<Vec<u8>>,
        fail_at: usize,
        status: u16,
    ) -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let (active, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let first = Arc::new(AtomicUsize::new(0));
        let transferred = Arc::new(AtomicUsize::new(0));
        let bytes = transferred.clone();
        let peak2 = peak.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let bytes = bytes.clone();
                let (file, active, peak, first) =
                    (file.clone(), active.clone(), peak2.clone(), first.clone());
                std::thread::spawn(move || {
                    let n = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(n, Ordering::SeqCst);
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let (mut line, mut range) = (String::new(), (0usize, 0usize));
                    r.read_line(&mut line).unwrap();
                    loop {
                        let mut h = String::new();
                        r.read_line(&mut h).unwrap();
                        if h.trim().is_empty() {
                            break;
                        }
                        if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            let (a, b) = v.trim().split_once('-').unwrap();
                            range = (a.parse().unwrap(), b.parse().unwrap());
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    if first.fetch_add(1, Ordering::SeqCst) == fail_at {
                        let _ = write!(
                            s,
                            "HTTP/1.1 {status} Stopped\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    } else {
                        let body = &file[range.0..=range.1];
                        bytes.fetch_add(body.len(), Ordering::SeqCst);
                        let _ = write!(
                            s,
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            range.0, range.1, file.len(), body.len()
                        );
                        let _ = s.write_all(body);
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        (base, peak, transferred)
    }

    #[test]
    fn downloads_in_parallel_chunks_and_retries() {
        let big = 70usize << 20;
        let file: Vec<u8> = (0..big + 777).map(|i| (i * 31 % 251) as u8).collect();
        let (base, peak, _) = server(Arc::new(file.clone()), 0, 503);
        let url = format!("{base}/org/m/resolve/main/m.gguf");
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("org/m.gguf");
        let mut last = 0;
        download_file(&url, file.len() as u64, &dest, &mut |d, t| {
            assert!(d <= t);
            last = d;
        })
        .unwrap();
        assert_eq!(last, file.len() as u64);
        assert!(peak.load(Ordering::SeqCst) > 1, "requests ran in parallel");
        assert_eq!(std::fs::read(&dest).unwrap(), file);
        assert!(!dir.path().join("org/m.gguf.part").exists());
        // Already there from the same URL: nothing is fetched again.
        download_file(&url, file.len() as u64, &dest, &mut |_, _| {}).unwrap();
        // Same name and size from another URL (another revision): fetched again.
        let other = download_file(
            "http://127.0.0.1:1/other",
            file.len() as u64,
            &dest,
            &mut |_, _| {},
        );
        assert!(other.is_err());
    }

    #[test]
    fn restart_reuses_only_intact_ranges_from_the_same_pin() -> Result<()> {
        let size = CHUNK * 3;
        let mut file = vec![0x34; size as usize];
        file[CHUNK as usize..].fill(0x56);
        file[2 * CHUNK as usize..].fill(0x78);
        let data = Arc::new(file);
        let dir = tempfile::tempdir()?;
        let pin = "a".repeat(40);
        let other = "b".repeat(40);
        for (first, next, damage, needed) in [
            ("main", "main", false, 3),
            (&pin[..], &pin[..], false, 1),
            (&pin[..], &pin[..], true, 2),
            (&pin[..], &other[..], false, 3),
        ] {
            let (base, _, transferred) = server(data.clone(), 2, 403);
            let dest = dir.path().join("m.gguf");
            let url = |rev: &str| format!("{base}/org/model/resolve/{rev}/m.gguf");
            let get = |rev: &str| download_with(&url(rev), size, &dest, &mut |_, _| {}, 1, &base);
            assert!(get(first)
                .unwrap_err()
                .to_string()
                .contains("access denied"));
            assert!(!dest.exists());
            assert_eq!(transferred.swap(0, Ordering::SeqCst) as u64, 2 * CHUNK);
            if damage {
                let mut part = File::options()
                    .write(true)
                    .open(dest.with_extension("gguf.part"))?;
                part.seek(SeekFrom::Start(41))?;
                part.write_all(b"damaged")?;
            }
            get(next)?;
            let retry_bytes = transferred.load(Ordering::SeqCst) as u64;
            eprintln!(
                "same={} pinned={} damaged={damage} retry_bytes={retry_bytes}",
                first == next,
                first == pin
            );
            assert_eq!(retry_bytes, needed * CHUNK);
            assert_eq!(std::fs::read(&dest)?, *data);
            assert_eq!(std::fs::read_to_string(source_path(&dest))?, url(next));
            std::fs::remove_file(dest)?;
        }
        Ok(())
    }

    #[test]
    fn mutable_and_ambiguous_sources_are_never_resumed() {
        let base = "https://huggingface.co";
        let root = format!("{base}/o/r/resolve");
        let rev = "3".repeat(40);
        assert!(pinned(&format!("{root}/{rev}/sub/model.gguf"), base));
        for url in [
            format!("{root}/main/m.gguf"),
            format!("{root}/{rev}/../main/m.gguf"),
            format!("{root}/{rev}/m.gguf?rev=main"),
            format!("{root}/{rev}/%2e%2e/main/m.gguf"),
            format!("{base}.other/o/r/resolve/{rev}/m.gguf"),
        ] {
            assert!(!pinned(&url, base));
        }
    }

    #[test]
    fn simultaneous_loads_of_one_model_share_one_transfer() -> Result<()> {
        let data = Arc::new(vec![0x5a; 4096]);
        let (base, _, transferred) = server(data.clone(), usize::MAX, 503);
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("tiny.gguf");
        let sync = std::sync::Barrier::new(3);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    sync.wait();
                    download_file(&base, data.len() as u64, &dest, &mut |_, _| {}).unwrap();
                });
            }
        });
        assert_eq!(transferred.load(Ordering::SeqCst), data.len());
        assert_eq!(std::fs::read(dest)?, *data);
        Ok(())
    }

    #[test]
    fn mismatched_range_is_rejected_before_writing() -> Result<()> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}/file.gguf", listener.local_addr()?);
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            while req.read_line(&mut line).unwrap() > 0 && !line.trim().is_empty() {
                line.clear();
            }
            write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1-3/6\r\nContent-Length: 3\r\nConnection: close\r\n\r\nabc").unwrap();
        });
        let mut part = tempfile::tempfile()?;
        let result = fetch_piece(
            &client_for(&url)?,
            &url,
            6,
            &Piece { at: 0, len: 3 },
            &mut part,
            &mut [0; 32],
            &mut |_| panic!("unexpected progress"),
        );
        server.join().unwrap();
        assert!(result.unwrap_err().to_string().contains("wrong byte range"));
        assert_eq!(part.metadata()?.len(), 0);
        Ok(())
    }
}

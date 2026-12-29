//! Fill b13733's ordinary disk cache from a public GGUF selected by the
//! member. Only the layer interval comes from the host. Ordinary RPC still
//! loads any tensors which the engine does not find in its cache.

use anyhow::{ensure, Context, Result};
use axum::body::Bytes;
use futures::{stream, StreamExt, TryStreamExt};
use reqwest::{header, Client, StatusCode};
use sha2::{Digest, Sha256};
use std::hash::Hasher;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tempfile::NamedTempFile;
use tendril_core::model::gguf;
use tendril_engines::{engines::llamacpp::WeightCache, hf};
use tokio::sync::mpsc;

mod directory;
use directory::Directory;

/// Tensor requests in flight. Each one uses its own connection and holds at
/// most `(QUEUE + 2) * BLOCK` of weights, about 10 MiB for all of them.
const STREAMS: usize = 6;
const QUEUE: usize = 4;
const BLOCK: usize = 256 << 10;
/// Shard headers and saved tensors to read at once.
const HEADERS: usize = 4;
const CHECKS: usize = 3;
/// Read through and discard this much between two tensors instead of sending
/// another request. Also cap padding at 10% of the next tensor's size.
const GAP: u64 = 1 << 20;

#[derive(Clone, Debug)]
pub struct Source {
    urls: Vec<String>,
    policy: WeightCache,
}

/// Payload bytes of the requested tensors, independent of HTTP overhead.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub struct CacheStats {
    pub tensor_bytes: u64,
    pub reused_bytes: u64,
    pub fetched_bytes: u64,
}

/// Eligible payload for a member, after checking its existing receipts and files.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub struct CacheEstimate {
    pub tensor_bytes: u64,
    pub reused_bytes: u64,
    pub missing_bytes: u64,
}

struct Inventory<'a> {
    total: u64,
    store: Store,
    missing: Vec<Span<'a>>,
    kept: Vec<(Span<'a>, Entry)>,
}

impl Inventory<'_> {
    async fn estimate(self) -> Result<CacheEstimate> {
        let damaged = damaged(self.kept, &|_| {}).await?;
        let missing = self.missing.iter().chain(&damaged).map(Span::size).sum();
        Ok(CacheEstimate {
            tensor_bytes: self.total,
            reused_bytes: self.total - missing,
            missing_bytes: missing,
        })
    }
}

impl FromStr for Source {
    type Err = anyhow::Error;

    fn from_str(input: &str) -> Result<Self> {
        let (path, revision) = hf::split_repo(input);
        let mut fields = path.splitn(3, '/');
        let (owner, repo, file) = (
            fields.next().unwrap_or_default(),
            fields.next().unwrap_or_default(),
            fields.next().unwrap_or_default(),
        );
        ensure!(
            path.len() < 1024
                && path.split('/').all(|s| !s.is_empty()
                    && s != "."
                    && s != ".."
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)))
                && gguf::is_model_file(file)
                && revision.len() == 40
                && revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "use a public org/repo/file.gguf@40-digit-commit for --prefetch"
        );
        let parts = gguf::part_names(file)?;
        ensure!(parts.len() <= 128, "too many GGUF shards for prefetch");
        Ok(Self::new(
            parts
                .map(|p| format!("https://huggingface.co/{owner}/{repo}/resolve/{revision}/{p}"))
                .collect(),
        ))
    }
}

#[derive(Clone, Copy)]
struct Span<'a> {
    url: &'a str,
    start: u64,
    end: u64,
}

impl Span<'_> {
    fn size(&self) -> u64 {
        self.end - self.start + 1
    }

    fn matches(&self, range: &str) -> bool {
        let Some((span, length)) = range.split_once('/') else {
            return false;
        };
        span == format!("bytes {}-{}", self.start, self.end)
            && length.parse::<u64>().is_ok_and(|n| n > self.end)
    }
}

fn assigned<'a>(
    url: &'a str,
    header: &Directory,
    (first, last): (u64, u64),
    policy: WeightCache,
) -> Result<Vec<Span<'a>>> {
    let mut spans = Vec::new();
    for t in &header.tensors {
        if !policy.block(t).is_some_and(|i| (first..last).contains(&i)) {
            continue;
        }
        let start = header
            .data_start
            .checked_add(t.offset)
            .context("invalid tensor offset")?;
        let end = start
            .checked_add(t.size - 1)
            .context("invalid tensor extent")?;
        spans.push(Span { url, start, end });
    }
    Ok(spans)
}

/// Join tensors which are close together in one shard into single requests.
/// Always keep a tensor whole, even if it is larger than `limit`.
fn group(mut spans: Vec<Span<'_>>, limit: u64) -> Vec<Vec<Span<'_>>> {
    spans.sort_by_key(|s| (s.url, s.start));
    let mut groups: Vec<Vec<Span>> = Vec::new();
    for s in spans {
        if let Some(open) = groups.last_mut() {
            let (first, last) = (open[0], open[open.len() - 1]);
            if first.url == s.url
                && s.start > last.end
                && s.start - last.end - 1 <= GAP.min(s.size() / 10)
                && s.end - first.start < limit
            {
                open.push(s);
                continue;
            }
        }
        groups.push(vec![s]);
    }
    groups
}

/// Use enough requests to keep every connection busy until the end, without
/// paying for more round trips than the transfer needs.
fn request_limit(total: u64) -> u64 {
    (total / (STREAMS as u64 * 4)).clamp(32 << 20, 256 << 20)
}

impl Source {
    fn new(urls: Vec<String>) -> Self {
        Self {
            urls,
            policy: WeightCache::Stock,
        }
    }

    /// Select the matching client locally. A coordinator cannot expand
    /// the set of tensors this member agrees to download.
    pub fn for_host(mut self, wan: bool) -> Self {
        self.policy = WeightCache::for_host(wan);
        self
    }

    fn client() -> Result<Client> {
        // No HF_TOKEN, cookies, custom repository endpoint, or URLs from the
        // invitation. Avoid a fixed total timeout on home internet links.
        // HTTP/2 would put all ranges on one connection, where a single lost
        // packet or a per-connection limit slows every download.
        Ok(Client::builder()
            .https_only(true)
            .http1_only()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(75))
            .build()?)
    }

    /// Check the assigned range without fetching or repairing any weights.
    /// A cold check still reads public headers and caches tensor locations.
    pub async fn estimate(&self, cache: &Path, layers: (u64, u64)) -> Result<CacheEstimate> {
        self.inventory(&Self::client()?, cache, layers, u64::MAX)
            .await?
            .estimate()
            .await
    }

    /// Verify and populate b13733's RPC cache. The layer interval is
    /// half-open, like the planner's. Budget counts eligible tensor bytes,
    /// excluding request overhead, padding, retries and other cached models.
    pub async fn prime(
        &self,
        cache: &Path,
        layers: (u64, u64),
        budget: u64,
        progress: impl Fn(u64, u64) + Sync,
    ) -> Result<CacheStats> {
        self.fill(&Self::client()?, cache, layers, budget, progress)
            .await
    }

    async fn inventory<'a>(
        &'a self,
        client: &Client,
        cache: &Path,
        layers: (u64, u64),
        budget: u64,
    ) -> Result<Inventory<'a>> {
        ensure!(
            layers.0 < layers.1 && budget > 0,
            "invalid block range or cache budget"
        );
        let mut spans = Vec::new();
        let mut total = 0u64;
        let headers: Vec<_> = self
            .urls
            .iter()
            .map(|url| async move { (url, Directory::load(client, cache, url).await) })
            .collect();
        let mut headers = stream::iter(headers).buffered(HEADERS);
        while let Some((url, header)) = headers.next().await {
            let header = header
                .map_err(|_| anyhow::anyhow!("cannot read the pinned public GGUF header. Check --prefetch or join without it"))?;
            for span in assigned(url, &header, layers, self.policy)? {
                total = total
                    .checked_add(span.size())
                    .context("invalid prefetch size")?;
                ensure!(
                    total <= budget,
                    "assigned tensors exceed the cache budget. Check the block range and pinned GGUF"
                );
                spans.push(span);
            }
        }
        let store = Store {
            rpc: cache.join("rpc"),
            index: cache.join("prefetch"),
        };
        let (mut missing, mut kept) = (Vec::new(), Vec::new());
        for span in spans {
            match store.entry(&span).await {
                Some(entry) => kept.push((span, entry)),
                None => missing.push(span),
            }
        }
        Ok(Inventory {
            total,
            store,
            missing,
            kept,
        })
    }

    async fn fill(
        &self,
        client: &Client,
        cache: &Path,
        layers: (u64, u64),
        budget: u64,
        progress: impl Fn(u64, u64) + Sync,
    ) -> Result<CacheStats> {
        let Inventory {
            total,
            store,
            missing,
            kept,
        } = self.inventory(client, cache, layers, budget).await?;
        tokio::fs::create_dir_all(&store.rpc).await?;
        tokio::fs::create_dir_all(&store.index).await?;
        let done = AtomicU64::new(0);
        progress(0, total);
        let saved = |size| {
            let before = done.fetch_add(size, Ordering::Relaxed);
            progress(before + size, total);
        };
        // Download what is clearly missing while hashing the saved files,
        // then replace any damaged ones.
        let absent: u64 = missing.iter().map(Span::size).sum();
        if absent > 0 {
            crate::machine::require_space(absent, crate::machine::available_space(&store.rpc))?;
        }
        let (_, damaged) = tokio::try_join!(
            download_all(client, missing, &store, &saved),
            damaged(kept, &saved)
        )?;
        let fetched = absent + damaged.iter().map(Span::size).sum::<u64>();
        // Replacing an existing file needs room for a temporary copy.
        // The old file can be released as each repair finishes.
        if let Some(largest) = damaged.iter().map(Span::size).max() {
            crate::machine::require_space(largest, crate::machine::available_space(&store.rpc))?;
        }
        download_all(client, damaged, &store, &saved).await?;
        ensure!(done.into_inner() == total, "incomplete tensor cache");
        Ok(CacheStats {
            tensor_bytes: total,
            fetched_bytes: fetched,
            reused_bytes: total - fetched,
        })
    }
}

/// Hash saved files and return the ones to fetch again.
async fn damaged<'a>(
    kept: Vec<(Span<'a>, Entry)>,
    saved: &(impl Fn(u64) + Sync),
) -> Result<Vec<Span<'a>>> {
    let checks: Vec<_> = kept
        .into_iter()
        .map(|(span, entry)| async move { (span, entry.intact().await) })
        .collect();
    let mut checks = stream::iter(checks).buffer_unordered(CHECKS);
    let mut damaged = Vec::new();
    while let Some((span, intact)) = checks.next().await {
        if intact {
            saved(span.size());
        } else {
            damaged.push(span);
        }
    }
    Ok(damaged)
}

async fn download_all(
    client: &Client,
    spans: Vec<Span<'_>>,
    store: &Store,
    saved: &(impl Fn(u64) + Sync),
) -> Result<()> {
    let limit = request_limit(spans.iter().map(Span::size).sum());
    let downloads: Vec<_> = group(spans, limit)
        .into_iter()
        .map(|g| download(client, g, store, saved))
        .collect();
    stream::iter(downloads)
        .buffer_unordered(STREAMS)
        .try_collect()
        .await
}

/// Finish a group. A dropped connection resumes at the first tensor which is
/// not saved yet, and every tensor gets as many attempts as it would alone.
async fn download(
    client: &Client,
    group: Vec<Span<'_>>,
    store: &Store,
    saved: &(impl Fn(u64) + Sync),
) -> Result<()> {
    let mut next = 0;
    let mut attempt = 0;
    loop {
        let before = next;
        let result = fetch(client, &group[next..], store, |size| {
            next += 1;
            saved(size);
        })
        .await;
        if next > before {
            attempt = 0;
        }
        match result {
            Err(error) if attempt < 3 && transient(&error) => backoff(attempt).await,
            result => return result,
        }
        attempt += 1;
    }
}

async fn backoff(attempt: u32) {
    tokio::time::sleep(Duration::from_secs(2 << attempt)).await;
}

/// Keep the already verified files if the CDN drops one request on a
/// long load. Retry only connection errors, transient statuses and early EOF.
async fn retry<T, F, Fut>(op: F) -> Result<T>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    for attempt in 0..=3 {
        match op().await {
            Err(error) if attempt < 3 && transient(&error) => {
                backoff(attempt).await;
            }
            result => return result,
        }
    }
    unreachable!()
}

fn transient(error: &anyhow::Error) -> bool {
    error.downcast_ref::<reqwest::Error>().is_some_and(|e| {
        e.is_connect()
            || e.is_timeout()
            || e.is_body()
            || e.is_decode()
            || e.status()
                .is_some_and(|s| s.is_server_error() || s == StatusCode::TOO_MANY_REQUESTS)
    }) || error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof)
}

// FNV-1a names a file in the upstream cache. It is not an integrity check.
// Store SHA-256 locally to recognize damaged or interrupted cache entries.
fn fingerprints(path: &Path) -> Result<(String, String)> {
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0; 256 << 10];
    let mut name = fnv::FnvHasher::default();
    let mut sha = Sha256::new();
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        name.write(&buf[..n]);
        sha.update(&buf[..n]);
    }
    Ok((
        format!("{:016x}", name.finish()),
        format!("{:x}", sha.finalize()),
    ))
}

/// Upstream's cache directory and our receipts for the files in it.
struct Store {
    rpc: PathBuf,
    index: PathBuf,
}

struct Entry {
    file: PathBuf,
    name: String,
    sha: String,
}

impl Store {
    fn receipt(&self, s: &Span<'_>) -> PathBuf {
        let identity = Sha256::digest(format!("{} bytes={}-{}", s.url, s.start, s.end));
        self.index.join(format!("{identity:x}"))
    }

    /// Find a saved file with a plausible receipt. Its contents are unchecked.
    async fn entry(&self, s: &Span<'_>) -> Option<Entry> {
        let text = tokio::fs::read_to_string(self.receipt(s)).await.ok()?;
        let (name, sha) = text.split_once(' ')?;
        if name.len() != 16 || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let file = self.rpc.join(name);
        let meta = tokio::fs::metadata(&file).await.ok()?;
        (meta.is_file() && meta.len() == s.size()).then(|| Entry {
            file,
            name: name.to_owned(),
            sha: sha.to_owned(),
        })
    }

    /// Hash one tensor while writing it. If the sender goes away early,
    /// because the request failed or was cancelled, remove the partial file.
    fn save(
        &self,
        s: &Span<'_>,
        mut blocks: mpsc::Receiver<Vec<u8>>,
    ) -> impl FnOnce() -> Result<()> + Send + 'static {
        let (rpc, index, receipt) = (self.rpc.clone(), self.index.clone(), self.receipt(s));
        let mut remaining = s.size();
        move || {
            let mut temp = NamedTempFile::new_in(&rpc)?;
            let mut name = fnv::FnvHasher::default();
            let mut sha = Sha256::new();
            while let Some(block) = blocks.blocking_recv() {
                remaining = remaining
                    .checked_sub(block.len() as u64)
                    .context("excess tensor data")?;
                temp.write_all(&block)?;
                name.write(&block);
                sha.update(&block);
            }
            if remaining != 0 {
                return Err(incomplete());
            }
            let name = format!("{:016x}", name.finish());
            temp.persist(rpc.join(&name))?;
            let mut record = NamedTempFile::new_in(index)?;
            write!(record, "{name} {:x}", sha.finalize())?;
            record.persist(receipt)?;
            Ok(())
        }
    }
}

impl Entry {
    async fn intact(self) -> bool {
        matches!(tokio::task::spawn_blocking(move || fingerprints(&self.file)).await,
            Ok(Ok((id, sum))) if id == self.name && sum == self.sha)
    }
}

fn incomplete() -> anyhow::Error {
    std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "incomplete tensor download",
    )
    .into()
}

struct Body {
    response: reqwest::Response,
    part: Bytes,
}

impl Body {
    /// Up to `max` bytes, or None at the end of the response.
    async fn next(&mut self, max: u64) -> Result<Option<Bytes>> {
        while self.part.is_empty() {
            match self
                .response
                .chunk()
                .await
                .map_err(reqwest::Error::without_url)?
            {
                Some(part) => self.part = part,
                None => return Ok(None),
            }
        }
        let n = max.min(self.part.len() as u64) as usize;
        Ok(Some(self.part.split_to(n)))
    }
}

/// Fetch a sorted group with one request and save its tensors in order.
async fn fetch(
    client: &Client,
    group: &[Span<'_>],
    store: &Store,
    mut saved: impl FnMut(u64),
) -> Result<()> {
    let whole = Span {
        end: group[group.len() - 1].end,
        ..group[0]
    };
    let response = client
        .get(whole.url)
        .header(
            header::RANGE,
            format!("bytes={}-{}", whole.start, whole.end),
        )
        .header(header::ACCEPT_ENCODING, "identity")
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(reqwest::Error::without_url)?;
    ensure!(
        response.status() == StatusCode::PARTIAL_CONTENT
            && response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|h| h.to_str().ok())
                .is_some_and(|r| whole.matches(r))
            && response.content_length().is_none_or(|n| n == whole.size()),
        "model source did not return the requested tensor range (HTTP {})",
        response.status()
    );
    let mut body = Body {
        response,
        part: Bytes::new(),
    };
    let mut at = whole.start;
    for s in group {
        while at < s.start {
            let skipped = body.next(s.start - at).await?.ok_or_else(incomplete)?;
            at += skipped.len() as u64;
        }
        let (blocks, queue) = mpsc::channel(QUEUE);
        let writer = tokio::task::spawn_blocking(store.save(s, queue));
        let received: Result<()> = async {
            let mut block = Vec::with_capacity(BLOCK);
            while at <= s.end {
                let room = (s.end + 1 - at).min((BLOCK - block.len()) as u64);
                let part = body.next(room).await?.ok_or_else(incomplete)?;
                at += part.len() as u64;
                block.extend_from_slice(&part);
                if block.len() < BLOCK && at <= s.end {
                    continue;
                }
                // Check the end of the response before the writer can
                // complete the last tensor.
                if at > whole.end {
                    ensure!(body.next(1).await?.is_none(), "excess tensor data");
                }
                let full = std::mem::replace(&mut block, Vec::with_capacity(BLOCK));
                if blocks.send(full).await.is_err() {
                    break; // The writer returns its own error below.
                }
            }
            Ok(())
        }
        .await;
        drop(blocks);
        let written = writer.await?;
        received?;
        written?;
        saved(s.size());
    }
    Ok(())
}

#[cfg(test)]
mod origin;

#[cfg(test)]
mod tests {
    use super::origin::{self, Link, Origin};
    use super::*;
    use tendril_core::model::gguf::GgufTensor;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const REV: &str = "1add221a5ea6c047fcf1eaaf2d247939d7cf8849";

    #[test]
    fn public_source_is_pinned_and_local_to_the_member() {
        let source: Source = format!("org/name/sub/main-00001-of-00002.gguf@{REV}")
            .parse()
            .unwrap();
        assert_eq!(source.urls.len(), 2);
        assert_eq!(
            source.urls[1],
            format!("https://huggingface.co/org/name/resolve/{REV}/sub/main-00002-of-00002.gguf")
        );
        for path in [
            "org/repo/main.gguf",
            "org/repo/file.gguf@main",
            "http://127.0.0.1/private.gguf",
            "org/repo/../file.gguf",
            "org/repo/foo%2fbar.gguf",
            "org/repo/mmproj-BF16.gguf",
            "org/repo/file-00001-of-09999.gguf",
            "org/repo/m.gguf?key=abc",
            "/tmp/a.gguf",
        ] {
            assert!(path.parse::<Source>().is_err());
            if path != "org/repo/main.gguf" {
                assert!(format!("{path}@{REV}").parse::<Source>().is_err());
            }
        }
    }

    #[test]
    fn only_large_tensors_from_assigned_blocks_are_eligible() {
        let tensor = |name: &str, size| GgufTensor {
            name: name.to_owned(),
            dims: vec![],
            ggml_type: 1,
            offset: 1200,
            size,
        };
        let limit = 10 << 20;
        let header = Directory {
            data_start: 4096,
            tensors: vec![
                tensor("blk.1.attn.weight", limit),
                tensor("blk.1.ffn_up.weight", limit + 1),
                tensor("blk.2.ffn_down.weight", limit + 1),
                tensor("output.weight", limit + 1),
                tensor("blk.1.small.weight", 1 << 20),
                tensor("blk.1.proj.weight", (1 << 20) + 1),
            ],
        };
        let spans = assigned("x", &header, (1, 2), WeightCache::Stock).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, 5296);
        assert_eq!(spans[0].end, 5296 + limit);
        let wan = assigned("x", &header, (1, 2), WeightCache::Wan).unwrap();
        assert_eq!(
            wan.iter().map(Span::size).collect::<Vec<_>>(),
            [limit, limit + 1, (1 << 20) + 1]
        );
        let mut invalid = header;
        invalid.tensors[1].offset = u64::MAX;
        assert!(assigned("x", &invalid, (1, 2), WeightCache::Stock).is_err());
    }

    async fn fixture(body: &'static str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = vec![0; 4096];
            let n = stream.read(&mut buf).await.unwrap();
            assert!(String::from_utf8_lossy(&buf[..n])
                .to_ascii_lowercase()
                .contains("range: bytes=5-9"));
            stream.write_all(body.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        });
        format!("http://{addr}/test")
    }

    #[test]
    fn close_tensors_share_bounded_requests() {
        let span = |url, start, end| Span { url, start, end };
        let ranges = |spans, limit| -> Vec<_> {
            group(spans, limit)
                .iter()
                .map(|g| (g[0].start, g[g.len() - 1].end, g.len()))
                .collect()
        };
        // Unsorted input, touching ranges, the widest allowed gap, one more.
        let spans = vec![
            span("a", 10, 19),
            span("a", 0, 9),
            span("a", 20 + GAP, 19 + 11 * GAP),
            span("a", 21 + 12 * GAP, 20 + 22 * GAP),
            span("b", 21 + 22 * GAP, 30 + 22 * GAP),
        ];
        assert_eq!(
            ranges(spans, u64::MAX),
            [
                (0, 19 + 11 * GAP, 3),
                (21 + 12 * GAP, 20 + 22 * GAP, 1),
                (21 + 22 * GAP, 30 + 22 * GAP, 1),
            ]
        );
        let small = vec![span("a", 0, 9), span("a", 11, 20), span("a", 23, 32)];
        assert_eq!(ranges(small, 100), [(0, 20, 2), (23, 32, 1)]);
        // The limit closes groups but never splits a tensor.
        let spans = vec![span("a", 0, 9), span("a", 10, 19), span("a", 20, 99)];
        assert_eq!(ranges(spans, 20), [(0, 19, 2), (20, 99, 1)]);
        // Overlapping tensors in a malformed file stay separate.
        let spans = vec![span("a", 0, 9), span("a", 9, 12), span("a", 0, 9)];
        assert_eq!(ranges(spans, 100), [(0, 9, 1), (0, 9, 1), (9, 12, 1)]);
        assert!(ranges(vec![], 100).is_empty());
        // A 4 GiB share of 256 tensors needs 26 requests, not 256.
        let spans: Vec<_> = (0..256)
            .map(|i| {
                span(
                    "a",
                    i * ((16 << 20) + 4096),
                    i * ((16 << 20) + 4096) + (16 << 20) - 1,
                )
            })
            .collect();
        let limit = request_limit(spans.iter().map(Span::size).sum());
        assert_eq!(group(spans, limit).len(), 26);
    }

    fn store(root: &Path) -> Result<Store> {
        let store = Store {
            rpc: root.join("rpc"),
            index: root.join("prefetch"),
        };
        std::fs::create_dir_all(&store.rpc)?;
        std::fs::create_dir_all(&store.index)?;
        Ok(store)
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|f| f.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    /// The names and contents b13733 looks up, computed independently.
    fn check_files(rpc: &Path, tensors: impl Iterator<Item = Vec<u8>>) {
        let mut names = Vec::new();
        for data in tensors {
            let mut hash = fnv::FnvHasher::default();
            hash.write(&data);
            let name = format!("{:016x}", hash.finish());
            assert!(std::fs::read(rpc.join(&name)).unwrap() == data);
            names.push(name);
        }
        names.sort();
        assert_eq!(files(rpc), names);
    }

    #[tokio::test]
    async fn b13733_file_format_and_cached_reuse() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store = store(tmp.path())?;
        let client = Client::builder().no_proxy().build()?;
        let url = fixture("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nContent-Length: 5\r\n\r\nhello").await;
        let s = Span {
            url: &url,
            start: 5,
            end: 9,
        };
        fetch(&client, &[s], &store, |size| assert_eq!(size, 5)).await?;
        let path = store.rpc.join("a430d84680aabd0b");
        assert_eq!(std::fs::read(&path)?, b"hello");
        // Earlier versions wrote the same receipt, so their caches still hit.
        let receipt = store
            .index
            .join(format!("{:x}", Sha256::digest(format!("{url} bytes=5-9"))));
        assert_eq!(
            std::fs::read_to_string(receipt)?,
            "a430d84680aabd0b 2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert!(store.entry(&s).await.unwrap().intact().await);
        std::fs::write(&path, "wrong")?;
        assert!(!store.entry(&s).await.unwrap().intact().await);
        std::fs::write(path, "size")?;
        assert!(store.entry(&s).await.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn ignored_truncated_or_wrong_ranges_never_enter_the_cache() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let store = store(tmp.path())?;
        let client = Client::builder().no_proxy().build()?;
        for reply in [
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nabcde",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-4/10\r\nContent-Length: 5\r\n\r\nabcde",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nContent-Length: 5\r\n\r\nab",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nabcdef\r\n0\r\n\r\n",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n0\r\n\r\n",
        ] {
            let url = fixture(reply).await;
            let span = Span { url: &url, start: 5, end: 9 };
            assert!(fetch(&client, &[span], &store, |_| ()).await.is_err());
            assert!(files(&store.rpc).is_empty() && files(&store.index).is_empty());
        }
        Ok(())
    }

    #[tokio::test]
    async fn grouped_download_matches_every_tensor_and_repairs_damage() -> Result<()> {
        // Two shards of three tensors just over the 10 MiB cutoff.
        let size = (10 << 20) + 4004; // needs padding
        let model = vec![
            origin::shard(0, 3, size, 100),
            origin::shard(3, 3, size, 100),
        ];
        let origin = Origin::start(model, Link::default()).await;
        let source = Source::new(origin.urls());
        let client = Client::builder().no_proxy().build()?;
        let tmp = tempfile::tempdir()?;
        let rpc = tmp.path().join("rpc");
        let seen = std::sync::Mutex::new(Vec::new());
        let fill = |budget| {
            seen.lock().unwrap().clear();
            source.fill(&client, tmp.path(), (0, 6), budget, |done, total| {
                assert_eq!(total, 6 * size);
                seen.lock().unwrap().push(done / size);
            })
        };
        assert!(fill(6 * size - 1).await.is_err());
        assert!(origin.take_ranges().is_empty());

        assert_eq!(fill(6 * size).await?.fetched_bytes, 6 * size);
        assert_eq!(origin.take_ranges().len(), 2);
        assert_eq!(*seen.lock().unwrap(), [0, 1, 2, 3, 4, 5, 6]);
        check_files(&rpc, origin.tensors());

        assert_eq!(fill(6 * size).await?.reused_bytes, 6 * size);
        assert!(origin.take_ranges().is_empty());
        assert_eq!(*seen.lock().unwrap(), [0, 1, 2, 3, 4, 5, 6]);

        // Same length but different contents, and a missing file.
        let names = files(&rpc);
        let mut data = std::fs::read(rpc.join(&names[1]))?;
        data[size as usize / 2] ^= 1;
        std::fs::write(rpc.join(&names[1]), data)?;
        std::fs::remove_file(rpc.join(&names[4]))?;
        let repaired = fill(6 * size).await?;
        assert_eq!(repaired.fetched_bytes, 2 * size);
        assert_eq!(repaired.reused_bytes, 4 * size);
        let ranges = origin.take_ranges();
        assert_eq!(ranges.len(), 2);
        assert!(ranges.iter().all(|(start, end)| end - start + 1 == size));
        assert_eq!(*seen.lock().unwrap(), [0, 1, 2, 3, 4, 5, 6]);
        check_files(&rpc, origin.tensors());
        Ok(())
    }

    #[tokio::test]
    async fn wan_downloads_respect_the_member_budget_and_reuse_the_stock_cache() -> Result<()> {
        let large = 11 << 20;
        let small = 2 << 20;
        let origin = Origin::start(
            vec![
                origin::shard(0, 1, large, 100),
                origin::shard(1, 2, small, 100),
            ],
            Link::default(),
        )
        .await;
        let stock = Source::new(origin.urls());
        let wan = stock.clone().for_host(true);
        let client = Client::builder().no_proxy().build()?;
        let tmp = tempfile::tempdir()?;
        let cache = tmp.path();
        let first = stock.fill(&client, cache, (0, 3), large, |_, _| ()).await?;
        assert_eq!(first.fetched_bytes, large);
        assert_eq!(origin.take_ranges().len(), 1);
        let budget = large + 2 * small;
        assert!(wan
            .fill(&client, cache, (0, 3), budget - 1, |_, _| ())
            .await
            .is_err());
        assert!(origin.take_ranges().is_empty());
        let more = wan.fill(&client, cache, (0, 3), budget, |_, _| ()).await?;
        assert_eq!(more.reused_bytes, large);
        assert_eq!(more.fetched_bytes, 2 * small);
        assert_eq!(origin.take_ranges().len(), 1);
        check_files(&cache.join("rpc"), origin.tensors());
        let again = stock.fill(&client, cache, (0, 3), large, |_, _| ()).await?;
        assert_eq!(again.reused_bytes, large);
        assert_eq!(again.fetched_bytes, 0);
        assert!(origin.take_ranges().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn estimate_only_fetches_headers_and_counts_damaged_data_as_missing() -> Result<()> {
        let size = 3 << 20;
        let origin = Origin::start(
            vec![origin::shard(0, 1, size, 16), origin::shard(1, 2, size, 16)],
            Link::default(),
        )
        .await;
        let tmp = tempfile::tempdir()?;
        let cache = tmp.path();
        let client = Client::builder().no_proxy().build()?;
        let source = Source::new(origin.urls()).for_host(true);
        let cold = source
            .inventory(&client, cache, (0, 3), u64::MAX)
            .await?
            .estimate()
            .await?;
        assert_eq!(
            cold,
            CacheEstimate {
                tensor_bytes: 3 * size,
                reused_bytes: 0,
                missing_bytes: 3 * size,
            }
        );
        assert!(origin.take_ranges().is_empty());
        assert!(!cache.join("rpc").exists() && !cache.join("prefetch").exists());
        source
            .fill(&client, cache, (0, 2), 2 * size, |_, _| ())
            .await?;
        origin.take_counts();
        // The public client refuses the fixture's HTTP URLs. All subsequent
        // checks must work from the saved shard directories and receipts.
        let warm = source.estimate(cache, (0, 3)).await?;
        assert_eq!((warm.reused_bytes, warm.missing_bytes), (2 * size, size));
        let rpc = cache.join("rpc");
        let file = rpc.join(&files(&rpc)[0]);
        let bad = vec![0_u8; size as usize];
        std::fs::write(&file, &bad)?;
        let partial = source.estimate(cache, (0, 3)).await?;
        assert_eq!(
            (partial.reused_bytes, partial.missing_bytes),
            (size, 2 * size)
        );
        assert!(std::fs::read(&file)? == bad);
        assert_eq!(origin.take_counts(), (0, 0, 0));
        let stock = source
            .clone()
            .for_host(false)
            .estimate(cache, (0, 3))
            .await?;
        assert_eq!(stock.tensor_bytes, 0);
        let actual = source
            .fill(&client, cache, (0, 3), 3 * size, |_, _| ())
            .await?;
        assert_eq!(actual.fetched_bytes, partial.missing_bytes);
        assert_eq!(actual.reused_bytes, partial.reused_bytes);
        assert_eq!(source.estimate(cache, (0, 3)).await?.missing_bytes, 0);
        Ok(())
    }

    #[tokio::test]
    async fn prepared_member_can_verify_all_shards_without_an_origin() -> Result<()> {
        let size = 4 << 20;
        let origin = Origin::start(
            vec![origin::shard(0, 1, size, 16), origin::shard(1, 1, size, 16)],
            Link::default(),
        )
        .await;
        let tmp = tempfile::tempdir()?;
        let online = Client::builder().no_proxy().build()?;
        let offline = Client::builder().no_proxy().https_only(true).build()?;
        let source = || Source::new(origin.urls()).for_host(true);
        let fill = |client: Client, budget| {
            let source = source();
            let cache = tmp.path();
            async move { source.fill(&client, cache, (0, 2), budget, |_, _| ()).await }
        };
        let bytes = 2 * size;
        assert_eq!(fill(online.clone(), bytes).await?.fetched_bytes, bytes);
        origin.take_counts();
        // A new member process has only the disk cache. This client
        // rejects both test URLs even if it tries to read a single byte.
        let hit = fill(offline.clone(), bytes).await?;
        assert_eq!((hit.reused_bytes, hit.fetched_bytes), (bytes, 0));
        assert!(fill(offline, bytes - 1)
            .await
            .unwrap_err()
            .to_string()
            .contains("budget"));
        assert_eq!(origin.take_counts(), (0, 0, 0));

        // A valid index copied under another shard's key must be rejected.
        let indexes = tmp.path().join(directory::CACHE_DIR);
        let names = files(&indexes);
        assert_eq!(names.len(), 2);
        std::fs::copy(indexes.join(&names[0]), indexes.join(&names[1]))?;
        origin.take_ranges();
        assert_eq!(fill(online.clone(), bytes).await?.reused_bytes, bytes);
        assert!(origin.take_ranges().is_empty());
        assert_eq!(origin.take_counts().2, 4 << 20);
        std::fs::write(indexes.join(&names[0]), b"truncated")?;
        assert_eq!(fill(online, bytes).await?.reused_bytes, bytes);
        assert_eq!(origin.take_counts().2, 4 << 20);
        Ok(())
    }

    #[tokio::test]
    async fn prefetch_before_join_reuses_only_the_requested_blocks() -> Result<()> {
        let size = 11 << 20;
        let origin = Origin::start(vec![origin::shard(0, 4, size, 100)], Link::default()).await;
        let source = Source::new(origin.urls());
        let client = Client::builder().no_proxy().build()?;
        let tmp = tempfile::tempdir()?;
        let cache =
            crate::machine::engine_cache(tmp.path(), tendril_engines::engines::llamacpp::ID);
        let rpc = cache.join("rpc");
        source
            .fill(&client, &cache, (1, 3), 2 * size, |_, _| ())
            .await?;
        assert_eq!(origin.take_ranges().len(), 1);
        check_files(&rpc, origin.tensors().skip(1).take(2));
        // The same live assignment fetches no tensors, a changed one
        // needs only the new block. Never discard the old cached range.
        source
            .fill(&client, &cache, (1, 3), 2 * size, |_, _| ())
            .await?;
        assert!(origin.take_ranges().is_empty());
        source
            .fill(&client, &cache, (2, 4), 2 * size, |_, _| ())
            .await?;
        let ranges = origin.take_ranges();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].1 - ranges[0].0 + 1, size);
        check_files(&rpc, origin.tensors().skip(1));
        Ok(())
    }

    #[tokio::test]
    async fn dropped_group_resumes_at_the_first_unsaved_tensor() -> Result<()> {
        let size = 300_000;
        let origin = Origin::start(vec![origin::shard(0, 3, size, 100)], Link::default()).await;
        let urls = origin.urls();
        let start = origin::shard(0, 3, size, 100).tensors[0].0;
        let step = (size + 100u64).next_multiple_of(32);
        let spans: Vec<_> = (0..3)
            .map(|i| Span {
                url: &urls[0],
                start: start + i * step,
                end: start + i * step + size - 1,
            })
            .collect();
        let tmp = tempfile::tempdir()?;
        let store = store(tmp.path())?;
        let client = Client::builder().no_proxy().build()?;
        let done = AtomicU64::new(0);
        origin.cut_next(step + size / 2);
        download_all(&client, spans, &store, &|n| {
            done.fetch_add(n, Ordering::Relaxed);
        })
        .await?;
        let end = start + 2 * step + size - 1;
        assert_eq!(origin.take_ranges(), [(start, end), (start + step, end)]);
        assert_eq!(done.into_inner(), 3 * size);
        check_files(&store.rpc, origin.tensors());
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_download_leaves_only_whole_tensors() -> Result<()> {
        let size = 11 << 20;
        let link = Link {
            per_connection: Some(40 << 20),
            ..Default::default()
        };
        let origin = Origin::start(vec![origin::shard(0, 4, size, 100)], link).await;
        let source = Source::new(origin.urls());
        let client = Client::builder().no_proxy().build()?;
        let tmp = tempfile::tempdir()?;
        let rpc = tmp.path().join("rpc");
        let (first, saved) = tokio::sync::oneshot::channel();
        let first = std::sync::Mutex::new(Some(first));
        {
            let run = source.fill(&client, tmp.path(), (0, 4), 4 * size, |done, _| {
                if done > 0 {
                    if let Some(first) = first.lock().unwrap().take() {
                        first.send(()).ok();
                    }
                }
            });
            tokio::select! {
                _ = run => panic!("finished before it was cancelled"),
                _ = async {
                    saved.await.unwrap();
                    tokio::time::sleep(Duration::from_millis(50)).await;
                } => (),
            }
        }
        // Writers notice in their own threads.
        for _ in 0..200 {
            if files(&rpc).iter().all(|f| f.len() == 16) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let kept = files(&rpc);
        assert!(!kept.is_empty() && kept.len() < 4, "{kept:?}");
        assert!(kept.iter().all(|f| f.len() == 16), "{kept:?}");
        assert_eq!(files(&tmp.path().join("prefetch")).len(), kept.len());

        source
            .fill(&client, tmp.path(), (0, 4), 4 * size, |_, _| ())
            .await?;
        check_files(&rpc, origin.tensors());
        Ok(())
    }

    /// Paced local HTTP only. Run with an optimized test profile:
    /// `CARGO_PROFILE_TEST_OPT_LEVEL=3 cargo test --locked -p tendril-cluster
    /// --lib prefetch::tests::bench -- --ignored --nocapture`
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "benchmark, about 1 minute and 400 MB of temporary disk"]
    async fn bench_cold_and_warm_setup() -> Result<()> {
        const MIB: u64 = 1 << 20;
        let rate = |mbit: u64| Some(mbit * 125_000);
        // Name, shards, blocks per shard, tensor MiB, connection and total Mbit/s.
        for (name, shards, blocks, size, per_connection, total) in [
            ("many/conn-100", 1, 32, 12, rate(100), None),
            ("many/conn-100/link-300", 1, 32, 12, rate(100), rate(300)),
            ("many/link-300", 1, 32, 12, None, rate(300)),
            ("large/conn-100", 1, 8, 48, rate(100), None),
            ("shards/conn-100", 8, 4, 12, rate(100), None),
            ("many/unpaced", 1, 32, 12, None, None),
        ] {
            let link = Link {
                rtt: Duration::from_millis(if name == "many/unpaced" { 0 } else { 100 }),
                per_connection,
                total,
            };
            let model = (0..shards)
                .map(|i| origin::shard(i * blocks, blocks, size * MIB, 4096))
                .collect();
            let origin = Origin::start(model, link).await;
            let source = Source::new(origin.urls());
            let client = Client::builder().no_proxy().build()?;
            let tmp = tempfile::tempdir()?;
            let bytes = shards * blocks * size * MIB;
            // Keep identical verified weight files throughout the warm
            // comparison. Only discard this test's saved tensor locations.
            let phases: &[_] = if shards > 1 {
                &["cold", "warm", "refetch", "refetch", "warm"]
            } else {
                &["cold", "warm"]
            };
            for &phase in phases {
                if phase == "refetch" {
                    std::fs::remove_dir_all(tmp.path().join(directory::CACHE_DIR))?;
                }
                let start = std::time::Instant::now();
                let stats = source
                    .fill(&client, tmp.path(), (0, shards * blocks), bytes, |_, _| ())
                    .await?;
                let seconds = start.elapsed().as_secs_f64();
                let (requests, connections, sent) = origin.take_counts();
                let ranges = origin.take_ranges().len();
                if phase != "cold" {
                    assert_eq!(
                        (stats.reused_bytes, stats.fetched_bytes, ranges),
                        (bytes, 0, 0)
                    );
                    if phase == "warm" {
                        assert_eq!((requests, connections, sent), (0, 0, 0));
                    } else {
                        assert_eq!((requests, sent), (2 * shards as usize, shards * (4 << 20)));
                    }
                }
                println!(
                    "{name:24} {phase} {seconds:7.2} s  tensor_requests={ranges:<3} http_requests={requests:<4} connections={connections:<3} body_bytes={sent}"
                );
            }
        }
        #[cfg(target_os = "linux")]
        for line in std::fs::read_to_string("/proc/self/status")?.lines() {
            if line.starts_with("VmHWM") {
                println!("{line}");
            }
        }
        Ok(())
    }
}

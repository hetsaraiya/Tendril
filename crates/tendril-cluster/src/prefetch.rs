//! Fill b13733's ordinary disk cache from a public GGUF selected by the
//! member. Only the layer interval comes from the host. Ordinary RPC still
//! loads any tensors which the engine does not find in its cache.

use anyhow::{ensure, Context, Result};
use futures::{stream, StreamExt, TryStreamExt};
use reqwest::{header, Client, StatusCode};
use sha2::{Digest, Sha256};
use std::hash::Hasher;
use std::io::{Read, Write};
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;
use tempfile::NamedTempFile;
use tendril_core::model::gguf::{self, GgufHeader};
use tendril_engines::{engines::llamacpp::cacheable_block, hf};
use tokio::io::AsyncWriteExt;

#[derive(Clone, Debug)]
pub struct Source(Vec<String>);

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
        Ok(Self(
            parts
                .map(|p| format!("https://huggingface.co/{owner}/{repo}/resolve/{revision}/{p}"))
                .collect(),
        ))
    }
}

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
    header: &GgufHeader,
    (first, last): (u64, u64),
) -> Result<Vec<Span<'a>>> {
    let mut spans = Vec::new();
    for t in &header.tensors {
        if !cacheable_block(t).is_some_and(|i| (first..last).contains(&i)) {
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

impl Source {
    pub(crate) async fn prime(
        &self,
        cache: &Path,
        layers: (u64, u64),
        budget: u64,
        progress: impl Fn(u64, u64),
    ) -> Result<()> {
        // No HF_TOKEN, cookies, custom repository endpoint, or URLs from the
        // invitation. Avoid a fixed total timeout on home internet links.
        let client = Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(75))
            .build()?;
        let mut spans = Vec::new();
        let mut total = 0u64;
        for url in &self.0 {
            let header = retry(|| hf::gguf_header_with(&client, url)).await
                .map_err(|_| anyhow::anyhow!("cannot read the pinned public GGUF header. Check --prefetch or join without it"))?;
            for span in assigned(url, &header, layers)? {
                total = total
                    .checked_add(span.size())
                    .context("invalid prefetch size")?;
                ensure!(
                    total <= budget,
                    "assigned tensors exceed this reservation. Check the pinned GGUF"
                );
                spans.push(span);
            }
        }
        let rpc = cache.join("rpc");
        let index = cache.join("prefetch");
        tokio::fs::create_dir_all(&rpc).await?;
        tokio::fs::create_dir_all(&index).await?;
        let mut done = 0;
        progress(done, total);
        let downloads: Vec<_> = spans
            .iter()
            .map(|s| retry(|| cache_span(&client, s, &rpc, &index)))
            .collect();
        let mut pending = stream::iter(downloads).buffer_unordered(3);
        while let Some(size) = pending.try_next().await? {
            done += size;
            progress(done, total);
        }
        Ok(())
    }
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
                tokio::time::sleep(Duration::from_secs(2 << attempt)).await;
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

async fn cached(rpc: &Path, receipt: &Path, size: u64) -> bool {
    let Ok(text) = tokio::fs::read_to_string(receipt).await else {
        return false;
    };
    let Some((name, sha)) = text.split_once(' ') else {
        return false;
    };
    if name.len() != 16 || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let file = rpc.join(name);
    if !tokio::fs::metadata(&file)
        .await
        .is_ok_and(|meta| meta.is_file() && meta.len() == size)
    {
        return false;
    }
    matches!(tokio::task::spawn_blocking(move || fingerprints(&file)).await,
        Ok(Ok((id, sum))) if id == name && sum == sha)
}

async fn cache_span(client: &Client, s: &Span<'_>, rpc: &Path, index: &Path) -> Result<u64> {
    let range = format!("bytes={}-{}", s.start, s.end);
    let identity = Sha256::digest(format!("{} {range}", s.url));
    let receipt = index.join(format!("{identity:x}"));
    if cached(rpc, &receipt, s.size()).await {
        return Ok(s.size());
    }
    let mut response = client
        .get(s.url)
        .header(header::RANGE, range)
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
                .is_some_and(|r| s.matches(r))
            && response.content_length().is_none_or(|n| n == s.size()),
        "model source did not return the requested tensor range (HTTP {})",
        response.status()
    );
    let temp = NamedTempFile::new_in(rpc)?;
    let writer = tokio::fs::File::from_std(temp.reopen()?);
    let mut writer = tokio::io::BufWriter::with_capacity(256 << 10, writer);
    let mut remaining = s.size();
    while let Some(part) = response
        .chunk()
        .await
        .map_err(reqwest::Error::without_url)?
    {
        remaining = remaining
            .checked_sub(part.len() as u64)
            .context("excess tensor data")?;
        writer.write_all(&part).await?;
    }
    if remaining != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "incomplete tensor download",
        )
        .into());
    }
    writer.flush().await?;
    drop(writer);
    let path = temp.path().to_owned();
    let (name, sha) = tokio::task::spawn_blocking(move || fingerprints(&path)).await??;
    temp.persist(rpc.join(&name))?;
    let mut record = NamedTempFile::new_in(index)?;
    write!(record, "{name} {sha}")?;
    record.persist(receipt)?;
    Ok(s.size())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tendril_core::model::gguf::GgufTensor;
    use tokio::io::AsyncReadExt;

    const REV: &str = "1add221a5ea6c047fcf1eaaf2d247939d7cf8849";

    #[test]
    fn public_source_is_pinned_and_local_to_the_member() {
        let source: Source = format!("org/name/sub/main-00001-of-00002.gguf@{REV}")
            .parse()
            .unwrap();
        assert_eq!(source.0.len(), 2);
        assert_eq!(
            source.0[1],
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
        let header = GgufHeader {
            version: 3,
            meta: Default::default(),
            data_start: 4096,
            tensors: vec![
                tensor("blk.1.attn.weight", limit),
                tensor("blk.1.ffn_up.weight", limit + 1),
                tensor("blk.2.ffn_down.weight", limit + 1),
                tensor("output.weight", limit + 1),
            ],
        };
        let spans = assigned("x", &header, (1, 2)).unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, 5296);
        assert_eq!(spans[0].end, 5296 + limit);
        let mut invalid = header;
        invalid.tensors[1].offset = u64::MAX;
        assert!(assigned("x", &invalid, (1, 2)).is_err());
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

    #[tokio::test]
    async fn b13733_file_format_and_cached_reuse() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let rpc = tmp.path().join("rpc");
        let index = tmp.path().join("index");
        std::fs::create_dir(&rpc)?;
        std::fs::create_dir(&index)?;
        let client = Client::builder().no_proxy().build()?;
        let url = fixture("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nContent-Length: 5\r\n\r\nhello").await;
        let s = Span {
            url: &url,
            start: 5,
            end: 9,
        };
        assert_eq!(cache_span(&client, &s, &rpc, &index).await?, 5);
        let path = rpc.join("a430d84680aabd0b");
        assert_eq!(std::fs::read(&path)?, b"hello");
        // The fixture has closed. Reuse must succeed without fetching.
        assert_eq!(cache_span(&client, &s, &rpc, &index).await?, 5);
        std::fs::write(path, "wrong")?;
        assert!(cache_span(&client, &s, &rpc, &index).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn ignored_truncated_or_wrong_ranges_never_enter_the_cache() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let client = Client::builder().no_proxy().build()?;
        for reply in [
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nabcde",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-4/10\r\nContent-Length: 5\r\n\r\nabcde",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nContent-Length: 5\r\n\r\nab",
        ] {
            let url = fixture(reply).await;
            let span = Span { url: &url, start: 5, end: 9 };
            assert!(cache_span(&client, &span, tmp.path(), tmp.path()).await.is_err());
            assert_eq!(std::fs::read_dir(tmp.path())?.count(), 0);
        }
        Ok(())
    }
}

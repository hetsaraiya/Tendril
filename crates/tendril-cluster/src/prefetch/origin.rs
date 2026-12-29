//! A local HTTP origin for the prefetch tests. It redirects like the public
//! repository, serves synthetic GGUFs without holding them in memory, and can
//! pace replies so that a benchmark sees the same link on every run.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, sleep_until, Instant};

const PIECE: u64 = 64 << 10;

/// Every new connection waits two round trips (TCP and TLS 1.3) and every
/// request, including the redirect, waits one. Rates are bytes per second.
#[derive(Clone, Copy, Default)]
pub struct Link {
    pub rtt: Duration,
    pub per_connection: Option<u64>,
    pub total: Option<u64>,
}

pub struct Shard {
    pub header: Vec<u8>,
    pub tensors: Vec<(u64, u64)>, // absolute start and size
}

/// Blocks `first..first + blocks`, each one large tensor followed by a small
/// one, so large tensors are `small` plus alignment apart. Sizes are in bytes
/// and must be multiples of four.
pub fn shard(first: u64, blocks: u64, large: u64, small: u64) -> Shard {
    fn tensor(out: &mut Vec<u8>, name: &str, size: u64, offset: u64) {
        out.extend((name.len() as u64).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend((size / 4).to_le_bytes());
        out.extend(0u32.to_le_bytes()); // F32
        out.extend(offset.to_le_bytes());
    }
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((blocks * 2).to_le_bytes());
    header.extend(0u64.to_le_bytes());
    let mut offsets = Vec::new();
    let mut at = 0u64;
    for i in first..first + blocks {
        tensor(&mut header, &format!("blk.{i}.ffn_up.weight"), large, at);
        offsets.push(at);
        at = (at + large).next_multiple_of(32);
        tensor(&mut header, &format!("blk.{i}.norm.weight"), small, at);
        at = (at + small).next_multiple_of(32);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    let start = header.len() as u64;
    Shard {
        header,
        tensors: offsets.into_iter().map(|o| (start + o, large)).collect(),
    }
}

#[derive(Default)]
struct State {
    shards: Vec<Shard>,
    pattern: Vec<u8>,
    link: Link,
    next_free: Mutex<Option<Instant>>,
    ranges: Mutex<Vec<(u64, u64)>>,
    /// Close the connection after this many body bytes of the next replies.
    cuts: Mutex<Vec<u64>>,
    requests: AtomicUsize,
    connections: AtomicUsize,
    bytes: AtomicU64,
}

#[derive(Clone)]
pub struct Origin {
    state: Arc<State>,
    addr: std::net::SocketAddr,
}

impl State {
    /// File contents are a header, then a repeating pseudorandom pattern
    /// with a prime period, so every tensor has different contents.
    fn read(&self, shard: usize, start: u64, end: u64) -> Vec<u8> {
        let header = &self.shards[shard].header;
        let size = (end - start) as usize;
        let mut out = Vec::with_capacity(size);
        if let Some(rest) = header.get(start as usize..) {
            out.extend(&rest[..rest.len().min(size)]);
        }
        while out.len() < size {
            let at = start + out.len() as u64 + shard as u64 * 977;
            let rest = &self.pattern[(at % self.pattern.len() as u64) as usize..];
            out.extend(&rest[..rest.len().min(size - out.len())]);
        }
        out
    }

    async fn pace(&self, connection: &mut Instant, bytes: u64) {
        let took = |rate| Duration::from_secs_f64(bytes as f64 / rate as f64);
        let now = Instant::now();
        let mut until = now;
        if let Some(rate) = self.link.per_connection {
            *connection = (*connection).max(now) + took(rate);
            until = *connection;
        }
        if let Some(rate) = self.link.total {
            let mut next = self.next_free.lock().unwrap();
            let free = next.unwrap_or(now).max(now) + took(rate);
            *next = Some(free);
            until = until.max(free);
        }
        if until > now {
            sleep_until(until).await;
        }
    }

    async fn serve(&self, mut stream: TcpStream) -> std::io::Result<()> {
        self.connections.fetch_add(1, SeqCst);
        stream.set_nodelay(true)?;
        sleep(self.link.rtt * 2).await;
        let mut clock = Instant::now();
        let mut buf = Vec::new();
        loop {
            while !buf.ends_with(b"\r\n\r\n") {
                if stream.read_buf(&mut buf).await? == 0 {
                    return Ok(());
                }
            }
            let request = String::from_utf8_lossy(&buf).to_ascii_lowercase();
            buf.clear();
            self.requests.fetch_add(1, SeqCst);
            sleep(self.link.rtt).await;
            let path = request.split(' ').nth(1).unwrap().to_owned();
            let (kind, shard) = path[1..].split_once('/').unwrap();
            if kind == "resolve" {
                let reply = format!(
                    "HTTP/1.1 302 Found\r\nLocation: /cdn/{shard}\r\nContent-Length: 0\r\n\r\n"
                );
                stream.write_all(reply.as_bytes()).await?;
                continue;
            }
            let shard: usize = shard.parse().unwrap();
            let range = request.split("range: bytes=").nth(1).unwrap();
            let (start, end) = range.lines().next().unwrap().split_once('-').unwrap();
            let (start, end): (u64, u64) = (start.parse().unwrap(), end.parse().unwrap());
            let total = self.shards[shard]
                .tensors
                .last()
                .map_or(0, |(start, size)| start + size + (1 << 20));
            let end = end.min(total - 1);
            // The header request is the only one which starts at zero.
            let cut = if start > 0 {
                self.ranges.lock().unwrap().push((start, end));
                self.cuts.lock().unwrap().pop()
            } else {
                None
            };
            let reply = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\n\r\n",
                end - start + 1
            );
            stream.write_all(reply.as_bytes()).await?;
            let stop = cut.map_or(end + 1, |n| start + n);
            let mut at = start;
            while at < stop {
                let next = stop.min(at + PIECE);
                self.pace(&mut clock, next - at).await;
                stream.write_all(&self.read(shard, at, next)).await?;
                self.bytes.fetch_add(next - at, SeqCst);
                at = next;
            }
            if cut.is_some() {
                return stream.shutdown().await;
            }
        }
    }
}

impl Origin {
    pub async fn start(shards: Vec<Shard>, link: Link) -> Self {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let pattern = (0..1_048_583)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect();
        let state = Arc::new(State {
            shards,
            pattern,
            link,
            ..Default::default()
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = state.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let server = server.clone();
                // Clients may cancel at any point.
                tokio::spawn(async move { server.serve(stream).await.ok() });
            }
        });
        Self { state, addr }
    }

    pub fn urls(&self) -> Vec<String> {
        (0..self.state.shards.len())
            .map(|i| format!("http://{}/resolve/{i}", self.addr))
            .collect()
    }

    /// The expected contents of every large tensor.
    pub fn tensors(&self) -> impl Iterator<Item = Vec<u8>> + '_ {
        let shards = self.state.shards.iter().enumerate();
        shards.flat_map(move |(i, s)| {
            let tensors = s.tensors.iter();
            tensors.map(move |(start, size)| self.state.read(i, *start, start + size))
        })
    }

    pub fn cut_next(&self, bytes: u64) {
        self.state.cuts.lock().unwrap().push(bytes);
    }

    /// Tensor ranges requested since the last call. Headers are excluded.
    pub fn take_ranges(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.state.ranges.lock().unwrap())
    }

    /// Requests with redirects and headers, connections, and body bytes.
    pub fn take_counts(&self) -> (usize, usize, u64) {
        (
            self.state.requests.swap(0, SeqCst),
            self.state.connections.swap(0, SeqCst),
            self.state.bytes.swap(0, SeqCst),
        )
    }
}

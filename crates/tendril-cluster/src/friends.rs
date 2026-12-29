//! An invitation names one ephemeral, pinned QUIC endpoint. Each member
//! dials the host once. The first stream is the authenticated control link,
//! member-initiated streams after that are chat, and host-initiated streams
//! can only reach a running RPC role. No peer needs to dial another peer.

use crate::{http, pool::Pool, tunnel::Targets, wire};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use iroh::endpoint::{presets, Connection, RecvStream, SendStream};
use iroh::{Endpoint, EndpointAddr, RelayMode, RelayUrl};
use serde::{Deserialize, Serialize};
use std::{net::SocketAddr, sync::Arc, time::Duration};
use tokio::io::{self, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::timeout;

const ALPN: &[u8] = b"tendril/friends/1";
const PREFIX: &str = "tendril1-";
const CONNECT: Duration = Duration::from_secs(30);
const MAX_TARGET: usize = 128;

#[derive(Serialize, Deserialize)]
pub struct Invite {
    addr: EndpointAddr,
    secret: [u8; 32],
}

impl Invite {
    pub fn encode(&self) -> Result<String> {
        Ok(format!(
            "{PREFIX}{}",
            URL_SAFE_NO_PAD.encode(postcard::to_allocvec(self)?)
        ))
    }

    pub fn parse(value: &str) -> Result<Self> {
        let input = value.trim();
        ensure!(input.len() <= 2048, "invalid Tendril invite");
        let body = input
            .strip_prefix(PREFIX)
            .context("expected a tendril1- invite from the host")?;
        let raw = URL_SAFE_NO_PAD
            .decode(body)
            .context("invalid Tendril invite")?;
        let (invite, rest): (Self, _) =
            postcard::take_from_bytes(&raw).context("invalid Tendril invite")?;
        ensure!(
            rest.is_empty() && invite.addr.addrs.len() == 1,
            "invalid Tendril invite"
        );
        if let Some(ip) = invite.addr.ip_addrs().next() {
            check_ip(*ip)?;
            ensure!(ip.port() != 0, "invalid direct port");
        } else {
            ensure!(
                invite.addr.relay_urls().next().is_some(),
                "invalid invite address"
            );
        }
        Ok(invite)
    }

    pub fn destination(&self) -> String {
        self.addr.id.fmt_short().to_string()
    }
}

fn check_ip(addr: SocketAddr) -> Result<()> {
    let ip = addr.ip().to_canonical();
    ensure!(
        !ip.is_unspecified()
            && !ip.is_multicast()
            && !matches!(ip, std::net::IpAddr::V4(v) if v.is_broadcast()),
        "use the host's reachable interface address for --direct"
    );
    Ok(())
}

/// Without a private relay, the public relays only help establish a direct
/// path. An invite cannot silently opt a joiner into a third-party relay.
fn mode(direct: bool, custom: Option<&str>) -> Result<RelayMode> {
    if let Some(url) = custom {
        ensure!(!direct, "a direct invite cannot also use a relay");
        let relay: RelayUrl = url.parse().context("invalid relay URL")?;
        ensure!(
            (relay.scheme() == "https"
                || (relay.scheme() == "http"
                    && matches!(relay.host_str(), Some("127.0.0.1" | "[::1]"))))
                && relay.username().is_empty()
                && relay.password().is_none()
                && relay.query().is_none()
                && relay.fragment().is_none(),
            "use an HTTPS relay URL without credentials"
        );
        ensure!(
            !RelayMode::Default.relay_map().contains(&relay),
            "use a private relay for model transfers"
        );
        let map = RelayMode::custom([relay]).relay_map();
        return Ok(RelayMode::Custom(match relay_token()? {
            Some(token) => map.with_auth_token(token),
            None => map,
        }));
    }
    Ok(if direct {
        RelayMode::Disabled
    } else {
        RelayMode::Default
    })
}

/// Private relay credentials are separate from the Tendril invitation.
/// Never send one to a relay named only in an untrusted invitation.
pub fn relay_token() -> Result<Option<String>> {
    let Some(path) = std::env::var_os("TENDRIL_RELAY_TOKEN_FILE") else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).context("reading TENDRIL_RELAY_TOKEN_FILE")?;
    let token = raw.trim();
    ensure!(
        (32..=256).contains(&token.len()) && token.bytes().all(|c| c.is_ascii_graphic()),
        "expected a relay token with 32 to 256 printable characters"
    );
    Ok(Some(token.to_string()))
}

async fn require_direct(conn: &Connection) -> Result<()> {
    let mut paths = conn.paths_stream();
    timeout(CONNECT, paths.wait_any(|p| p.is_selected() && p.is_ip()))
        .await.context("no direct path through these routers. Try --direct on a private VPN or configure --relay on both ends")?
        .context("connection closed before a direct path was established")?;
    Ok(())
}

/// Stop a session if its direct path disappears. Never intentionally fall
/// back to carrying multi-gigabyte model loads over a public relay.
async fn direct_only(conn: Connection) {
    let mut paths = conn.paths_stream();
    if paths
        .wait_any(|p| p.is_selected() && p.is_relay())
        .await
        .is_some()
    {
        tracing::warn!("lost direct connection to a friend");
        conn.close(1u32.into(), b"direct path lost");
    }
}

pub fn path_kind(conn: &Connection) -> &'static str {
    match conn.paths().iter().find(|p| p.is_selected()) {
        Some(p) if p.is_ip() => "direct",
        Some(_) => "relay",
        None => "connecting",
    }
}

/// Host side. Keep the endpoint alive until the server shuts down.
pub struct Host {
    endpoint: Endpoint,
    invite: Invite,
    require_direct: bool,
}

impl Host {
    pub async fn bind(direct: Option<SocketAddr>, relay: Option<&str>) -> Result<Self> {
        let mut builder = Endpoint::builder(presets::Minimal)
            .relay_mode(mode(direct.is_some(), relay)?)
            .alpns(vec![ALPN.to_vec()]);
        if let Some(ip) = direct {
            check_ip(ip)?;
            builder = builder.clear_ip_transports().bind_addr(ip)?;
        } else if relay.is_some() {
            // Private relay mode also works on networks that block all UDP.
            // Avoid leaking peer IP candidates or switching routes mid-load.
            builder = builder.clear_ip_transports();
        }
        let endpoint = builder.bind().await.context("binding friend transport")?;
        let addr = if let Some(ip) = direct {
            let bound = endpoint
                .bound_sockets()
                .into_iter()
                .find(|a| a.ip() == ip.ip())
                .context("requested interface unavailable")?;
            EndpointAddr::new(endpoint.id()).with_ip_addr(bound)
        } else {
            timeout(CONNECT, endpoint.online()).await.context(
                "could not contact a rendezvous relay. Try --direct with a reachable VPN address",
            )?;
            let url = endpoint
                .addr()
                .relay_urls()
                .next()
                .cloned()
                .context("missing relay address")?;
            EndpointAddr::new(endpoint.id()).with_relay_url(url)
        };
        Ok(Self {
            endpoint,
            invite: Invite {
                addr,
                secret: rand::random(),
            },
            require_direct: relay.is_none(),
        })
    }

    pub fn invite(&self) -> &Invite {
        &self.invite
    }

    pub async fn serve(&self, pool: Arc<Pool>) {
        let mut sessions = JoinSet::new();
        let limit = Arc::new(Semaphore::new(32));
        loop {
            tokio::select! {
                incoming = self.endpoint.accept() => {
                    let Some(incoming) = incoming else { break };
                    let Ok(permit) = limit.clone().try_acquire_owned() else {
                        incoming.refuse();
                        continue;
                    };
                    let pool = pool.clone();
                    let secret = self.invite.secret;
                    let direct = self.require_direct;
                    sessions.spawn(async move {
                        let _permit = permit;
                        let run = async {
                            let conn = timeout(CONNECT, incoming).await??;
                            if direct { require_direct(&conn).await?; }
                            let (tx, rx) = timeout(CONNECT, conn.accept_bi()).await??;
                            let delivered = tx.stopped();
                            let control = wire::respond(rx, tx, &secret, None).await.inspect_err(|_| {
                                conn.close(2u32.into(), b"invite authentication failed");
                            })?;
                            let mut watch = JoinSet::new();
                            if direct { watch.spawn(direct_only(conn.clone())); }
                            let result = pool.connected(control, Some(conn.clone())).await;
                            // Closing QUIC immediately after writing Reject can
                            // discard the reason and make a full group look
                            // like a transient network failure to the joiner.
                            if result.is_ok() {
                                let _ = timeout(Duration::from_secs(3), delivered).await;
                            }
                            conn.close(0u32.into(), b"session ended");
                            result
                        };
                        if let Err(e) = run.await {
                            tracing::debug!("friend disconnected: {e:#}");
                        }
                    });
                }
                _ = sessions.join_next(), if !sessions.is_empty() => {}
            }
        }
    }

    pub async fn close(&self) {
        self.endpoint.close().await;
    }
}

/// Each member uses a different endpoint. Its local listener
/// goes to the inference-only router, never the host's admin HTTP port.
pub struct Member {
    endpoint: Endpoint,
    invite: Invite,
    direct: bool,
    chat: TcpListener,
}

impl Member {
    pub async fn bind(invite: Invite, relay: Option<&str>, port: u16) -> Result<Self> {
        Self::bind_inner(invite, relay, port, None).await
    }

    /// Reuse this member's identity for this host and name only. This is
    /// opt-in. The invitation secret is still required on every join.
    pub async fn bind_resumable(
        invite: Invite,
        relay: Option<&str>,
        port: u16,
        name: &str,
    ) -> Result<Self> {
        ensure!(!name.trim().is_empty(), "a resumable member needs a name");
        Self::bind_inner(invite, relay, port, Some(name)).await
    }

    async fn bind_inner(
        invite: Invite,
        relay: Option<&str>,
        port: u16,
        name: Option<&str>,
    ) -> Result<Self> {
        let mode = mode(invite.addr.ip_addrs().next().is_some(), relay)?;
        if let Some(url) = invite.addr.relay_urls().next() {
            ensure!(
                mode.relay_map().contains(url),
                "the host uses a different relay. Confirm its --relay URL privately"
            );
        }
        let chat = TcpListener::bind(("127.0.0.1", port))
            .await
            .with_context(|| {
                format!("cannot open chat on 127.0.0.1:{port}. Choose another --port")
            })?;
        let mut builder = Endpoint::builder(presets::Minimal).relay_mode(mode);
        if let Some(name) = name {
            let dir = dirs::config_dir()
                .context("a private config directory is required for --resume")?
                .join("tendril")
                .join("friends");
            builder = builder.secret_key(member_key(&dir, &invite, name)?);
        }
        let endpoint = if relay.is_some() {
            builder.clear_ip_transports()
        } else {
            builder
        }
        .bind()
        .await?;
        Ok(Self {
            endpoint,
            invite,
            direct: relay.is_none(),
            chat,
        })
    }

    pub fn port(&self) -> Result<u16> {
        Ok(self.chat.local_addr()?.port())
    }

    /// Keep this future before moving the member into an agent. Await it
    /// on exit so the peer sees a QUIC close instead of a heartbeat timeout.
    pub fn shutdown(&self) -> impl std::future::Future<Output = ()> + 'static {
        let endpoint = self.endpoint.clone();
        async move { endpoint.close().await }
    }

    pub(crate) async fn connect(&self) -> Result<(wire::Conn, Connection)> {
        let conn = timeout(
            CONNECT,
            self.endpoint.connect(self.invite.addr.clone(), ALPN),
        )
        .await
        .context("could not reach the host. Check the invite and network")??;
        if self.direct {
            require_direct(&conn).await?;
        }
        let (tx, rx) = conn.open_bi().await?;
        let control = wire::initiate(rx, tx, &self.invite.secret, None).await?;
        Ok((control, conn))
    }

    pub(crate) async fn serve(&self, conn: Connection, targets: Targets) -> Result<()> {
        let mut streams = JoinSet::new();
        if self.direct {
            streams.spawn(direct_only(conn.clone()));
        }
        loop {
            tokio::select! {
                inbound = conn.accept_bi() => {
                    let (tx, rx) = inbound?;
                    let targets = targets.clone();
                    streams.spawn(async move {
                        if let Err(e) = serve_rpc(rx, tx, targets).await {
                            tracing::debug!("friend RPC: {e:#}");
                        }
                    });
                }
                local = self.chat.accept(), if streams.len() < 64 => {
                    let (socket, _) = local?;
                    let conn = conn.clone();
                    streams.spawn(async move {
                        if let Err(e) = bridge(socket, conn, None).await {
                            tracing::debug!("friend chat: {e:#}");
                        }
                    });
                }
                _ = streams.join_next(), if !streams.is_empty() => {}
            }
        }
    }
}

/// Write a new endpoint key atomically in the user's config directory.
/// Never put invitation material in the file, a path or an error.
fn member_key(dir: &std::path::Path, invite: &Invite, name: &str) -> Result<iroh::SecretKey> {
    use sha2::{Digest, Sha256};
    use std::io::{ErrorKind, Read, Write};
    let id = Sha256::new()
        .chain_update(invite.addr.id.as_bytes())
        .chain_update(name.as_bytes())
        .finalize();
    let path = dir.join(format!("{id:x}.key"));
    let open = || -> Result<iroh::SecretKey> {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let mut file = options.open(&path)?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() == 32,
            "invalid private member key"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            ensure!(
                meta.mode() & 0o077 == 0 && meta.uid() == unsafe { libc::geteuid() },
                "expected a private member key owned by the current user"
            );
        }
        let mut bytes = [0; 32];
        file.read_exact(&mut bytes)?;
        Ok(iroh::SecretKey::from_bytes(&bytes))
    };
    if path.try_exists()? {
        return open();
    }
    std::fs::create_dir_all(dir)?;
    let mut pending = tempfile::NamedTempFile::new_in(dir)?;
    let key = iroh::SecretKey::generate();
    pending.write_all(&key.to_bytes())?;
    match pending.persist_noclobber(path.as_path()) {
        Ok(_) => Ok(key),
        Err(e) if e.error.kind() == ErrorKind::AlreadyExists => open(),
        Err(e) => Err(e.error.into()),
    }
}

// A reverse stream starts with the deployment/role, never an IP or a port.
async fn serve_rpc(rx: RecvStream, tx: SendStream, targets: Targets) -> Result<()> {
    let mut stream = io::join(rx, tx);
    let mut name = [0u8; MAX_TARGET];
    let port = timeout(Duration::from_secs(10), async {
        let len = stream.read_u16().await? as usize;
        ensure!((1..=MAX_TARGET).contains(&len), "invalid RPC role length");
        stream.read_exact(&mut name[..len]).await?;
        targets
            .get(std::str::from_utf8(&name[..len])?)
            .context("unknown RPC role")
    })
    .await??;
    let mut rpc = TcpStream::connect(("127.0.0.1", port)).await?;
    rpc.set_nodelay(true)?;
    io::copy_bidirectional_with_sizes(&mut stream, &mut rpc, 256 << 10, 64 << 10).await?;
    Ok(())
}

pub(crate) async fn bridge(
    mut local: TcpStream,
    conn: Connection,
    target: Option<&str>,
) -> Result<()> {
    local.set_nodelay(true)?;
    let (tx, rx) = conn.open_bi().await?;
    let mut stream = io::join(rx, tx);
    if let Some(role) = target {
        ensure!((1..=MAX_TARGET).contains(&role.len()), "invalid RPC role");
        stream.write_u16(role.len() as u16).await?;
        stream.write_all(role.as_bytes()).await?;
    }
    io::copy_bidirectional_with_sizes(&mut local, &mut stream, 256 << 10, 64 << 10).await?;
    Ok(())
}

struct WebStreams(Connection);

impl axum::serve::Listener for WebStreams {
    type Io = io::Join<RecvStream, SendStream>;
    type Addr = ();

    async fn accept(&mut self) -> (Self::Io, ()) {
        match self.0.accept_bi().await {
            Ok((tx, rx)) => (io::join(rx, tx), ()),
            // The session owner drops this listener on control disconnect.
            Err(_) => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) async fn serve_chat(conn: Connection, pool: Arc<Pool>) {
    let router = http::member_router(pool);
    let _ = axum::serve(WebStreams(conn), router).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        pool::PoolOptions,
        proto::{Msg, PROTOCOL},
    };
    use tendril_core::presets::node_from_spec;

    #[test]
    fn private_member_keys_are_scoped_to_the_host_and_name() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("members");
        let invitation = || Invite {
            addr: EndpointAddr::new(iroh::SecretKey::generate().public()),
            secret: rand::random(),
        };
        let a = invitation();
        let key = member_key(&dir, &a, "one")?.public();
        assert_eq!(member_key(&dir, &a, "one")?.public(), key);
        assert_ne!(member_key(&dir, &a, "two")?.public(), key);
        assert_ne!(member_key(&dir, &invitation(), "one")?.public(), key);
        for file in std::fs::read_dir(&dir)? {
            let file = file?.path();
            let bytes = std::fs::read(&file)?;
            assert_eq!(bytes.len(), 32);
            assert_ne!(bytes, a.secret);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(file.metadata()?.permissions().mode() & 0o077, 0);
                std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644))?;
            }
            #[cfg(not(unix))]
            std::fs::write(file, [])?;
        }
        assert!(member_key(&dir, &a, "one").is_err());
        Ok(())
    }

    #[test]
    fn reject_malformed_invites_and_unsafe_relay_urls() {
        for input in [
            "",
            "another-group",
            "tendril1-",
            "tendril1-****",
            &"a".repeat(2050),
        ] {
            assert!(Invite::parse(input).is_err());
        }
        for relay in [
            "http://example.org",
            "https://a:b@example.org",
            "https://example.org?key=x",
            "https://example.org#fragment",
        ] {
            assert!(mode(false, Some(relay)).is_err());
        }
        assert!(mode(true, Some("https://example.org")).is_err());
        for addr in [
            "0.0.0.0:4000",
            "[::]:4000",
            "239.0.1.2:4000",
            "255.255.255.255:4000",
        ] {
            assert!(check_ip(addr.parse().unwrap()).is_err());
        }
    }

    #[tokio::test]
    async fn only_invited_peers_get_a_worker_seat_and_the_host_keeps_its_own() -> Result<()> {
        let pool = Pool::start_friends(
            PoolOptions {
                control_port: 0,
                token: "host-only".into(),
                name: "group".into(),
                default_context: 512,
                default_concurrency: 2,
            },
            2,
        )
        .await?;
        let host = Arc::new(Host::bind(Some("127.0.0.1:0".parse()?), None).await?);
        let encoded = host.invite().encode()?;
        let mut invalid = Invite::parse(&encoded)?;
        invalid.secret = [0; 32];
        let wrong = Member::bind(invalid, None, 0).await?;
        let service = tokio::spawn({
            let (host, pool) = (host.clone(), pool.clone());
            async move { host.serve(pool).await }
        });
        assert!(timeout(Duration::from_secs(12), wrong.connect())
            .await?
            .is_err());
        assert_eq!(pool.machine_count(), 0);
        let hello = |local| Msg::Hello {
            protocol: PROTOCOL,
            version: "test".into(),
            profile: node_from_spec("guest", "t4").unwrap(),
            machine: 1,
            tunnel_port: 0,
            local,
            engines: "[]".into(),
        };
        let member = Member::bind(Invite::parse(&encoded)?, None, 0).await?;
        let (mut control, _link) = member.connect().await?;
        control.writer.send(&hello(false)).await?;
        assert!(matches!(control.reader.recv().await?, Msg::Welcome { .. }));
        for claim_host in [false, true] {
            let extra = Member::bind(Invite::parse(&encoded)?, None, 0).await?;
            let (mut denied, _link) = extra.connect().await?;
            denied.writer.send(&hello(claim_host)).await?;
            let reply = timeout(Duration::from_secs(5), denied.reader.recv()).await??;
            assert!(matches!(reply, Msg::Reject { .. }));
            assert_eq!(pool.machine_count(), 1);
        }
        pool.shutdown().await;
        host.close().await;
        service.abort();
        Ok(())
    }
}

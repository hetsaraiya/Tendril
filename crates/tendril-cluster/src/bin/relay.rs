//! Optional private relay for groups behind restrictive NATs. Run behind
//! an HTTPS reverse proxy with WebSocket support on the same machine.

use anyhow::{Context, Result};
use iroh_relay::server::{Access, AccessControl, ClientRequest, RelayConfig, Server, ServerConfig};
use std::net::Ipv4Addr;
use std::sync::Arc;

struct Gate(String);

impl std::fmt::Debug for Gate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Private relay")
    }
}

impl AccessControl for Gate {
    async fn on_connect(&self, request: &ClientRequest) -> Access {
        if request.auth_token().as_deref() == Some(&self.0) {
            Access::Allow
        } else {
            Access::Deny {
                reason: Some("private relay".into()),
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let token = tendril_cluster::friends::relay_token()?
        .context("set TENDRIL_RELAY_TOKEN_FILE to a private file containing a random token")?;
    let mut args = std::env::args().skip(1);
    let port: u16 = args.next().unwrap_or_else(|| "7443".into()).parse()?;
    // A managed TLS ingress may live outside a container's loopback
    // namespace. Only the authenticated relay can opt into this binding.
    let bind = match args.next().as_deref() {
        None => Ipv4Addr::LOCALHOST,
        Some("--behind-ingress") if args.next().is_none() => Ipv4Addr::UNSPECIFIED,
        _ => anyhow::bail!("usage: tendril-relay [PORT [--behind-ingress]]"),
    };
    let mut relay = RelayConfig::new((bind, port));
    relay.access = Arc::new(Gate(token));
    let mut config = ServerConfig::default();
    config.relay = Some(relay);
    let mut server = Server::spawn(config).await?;
    println!(
        "Private Tendril relay on {}. Terminate TLS at the reverse proxy.",
        server.http_addr().context("missing listener")?
    );
    tokio::select! {
        res = server.join() => res??,
        _ = tokio::signal::ctrl_c() => server.shutdown().await?,
    }
    Ok(())
}

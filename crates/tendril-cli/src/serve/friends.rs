//! The coordinator and each member offer an independent localhost chat URL.
//! The only thing shared out of band is the short-lived group invitation.

use super::{
    agent_printer, level_mark, AgentOptions, JoinArgs, LoadRequest, Pool, PoolOptions, ServeArgs,
};
use anyhow::{ensure, Context, Result};
use std::io::{BufRead, IsTerminal, Write};
use std::net::Ipv4Addr;
use std::path::Path;
use std::time::Duration;
use tendril_cluster::agent;
use tendril_cluster::friends::{Host, Invite, Member};
use tendril_cluster::http::{router, AppState};
use tendril_cluster::machine::default_cache;
use tendril_core::Bytes;

fn write_invite(path: &Path, invite: &Invite) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .with_context(|| format!("choose a new private invitation file at {}", path.display()))?;
    writeln!(file, "{}", invite.encode()?)?;
    Ok(())
}

fn read_invite(path: Option<&Path>) -> Result<Invite> {
    let mut input = String::new();
    if let Some(path) = path {
        let file = std::fs::File::open(path).context("opening the invitation file")?;
        std::io::Read::take(std::io::BufReader::new(file), 2049).read_line(&mut input)?;
    } else if std::io::stdin().is_terminal() {
        input = rpassword::prompt_password(
            "Paste the private invitation, then press Enter (hidden)  ",
        )?;
    } else {
        std::io::Read::take(std::io::stdin().lock(), 2049).read_line(&mut input)?;
    }
    Invite::parse(&input)
}

fn runtime(wan: bool) -> Result<tokio::runtime::Runtime> {
    // Set the executable overrides in this CLI process only, before creating
    // any runtime threads. They apply to detection and launching alike.
    if wan {
        let key = tendril_engines::detect::env_name("llama-server");
        ensure!(
            std::env::var_os(&key).is_none(),
            "unset {key} before selecting --wan"
        );
        let server = crate::setup::wan::server()?;
        println!("Using the experimental WAN client at {}", server.display());
        std::env::set_var(key, server);
    }
    if let Some(dir) = tendril_engines::engines::llamacpp::friends_directory() {
        if dir.is_dir() {
            for name in ["llama-server", "ggml-rpc-server"] {
                let key = tendril_engines::detect::env_name(name);
                if std::env::var_os(&key).is_none() {
                    std::env::set_var(key, dir.join(name));
                }
            }
        }
    }
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

pub(super) fn serve(
    a: ServeArgs,
    size: usize,
    token: String,
    context: usize,
    max_memory: Option<Bytes>,
) -> Result<()> {
    ensure!(
        a.models.len() <= 1 && a.engine == "llama.cpp",
        "friends share one GGUF using llama.cpp"
    );
    ensure!(
        matches!(a.host.as_str(), "127.0.0.1" | "localhost"),
        "friends mode keeps the dashboard on 127.0.0.1"
    );
    ensure!(
        !tendril_cluster::token::normalize(&token).is_empty(),
        "provide a nonempty host token"
    );
    ensure!(
        max_memory != Some(Bytes::ZERO),
        "share more than zero memory"
    );
    let concurrency = a.concurrency.unwrap_or(size);
    ensure!(
        (1..=256).contains(&concurrency),
        "choose 1 to 256 chat slots"
    );
    let name = a
        .name
        .clone()
        .unwrap_or_else(|| tendril_cluster::machine::this_machine(None, None).name);
    runtime(a.wan)?.block_on(async move {
        let pool = Pool::start_friends(PoolOptions {
            name: name.clone(), token: token.clone(), control_port: 0,
            default_context: context.max(512), default_concurrency: concurrency,
        }, size).await?;
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, a.port)).await
            .with_context(|| format!("cannot open the dashboard on port {}. Pick another --port", a.port))?;
        let url = format!("http://{}", listener.local_addr()?);
        let host = Host::bind(a.direct, a.relay.as_deref()).await?;
        let local = AgentOptions {
            server: format!("127.0.0.1:{}", pool.control_port),
            token: token.clone(), name: Some(name.clone()), tunnel_port: 0,
            cache: default_cache(), once: true, max_memory, local: true,
        };
        println!("Tendril · {name} · {size} participants · {concurrency} simultaneous chats");
        println!("Your dashboard and API  {url}  {url}/v1");
        println!("Only invite people you trust. The host receives prompts and workers may cache weights on disk.");
        if let Some(path) = a.invite_file.as_deref() {
            write_invite(path, host.invite())?;
            println!("Invitation saved to {}. Share it privately.", path.display());
        } else {
            ensure!(std::io::stdout().is_terminal(), "use --invite-file NEW_PATH to keep invitations out of logs");
            println!("Share just this private invitation with {} friend(s)", size - 1);
            println!("{}", host.invite().encode()?);
        }
        println!("Friends run  tendril join --invite{}", a.relay.as_ref().map(|url| format!(" --relay {url}")).unwrap_or_default());
        if std::io::stdout().is_terminal() {
            println!("Host controls only · keep this token private  {token}");
        }
        if a.models.is_empty() {
            println!("After everyone joins, load a GGUF here or run  tendril load MODEL");
        } else {
            println!("Waiting for all {size} participants to load the model…");
        }
        let mut updates = pool.subscribe();
        let dash = router(AppState::new(pool.clone(), String::new()));
        let mut services = tokio::task::JoinSet::new();
        services.spawn(async move { axum::serve(listener, dash).await.context("serving dashboard") });
        services.spawn(agent::run_host(local, agent_printer("host · "), pool.clone()));
        if a.auto_recover {
            println!("The model reloads when all {size} original participants reconnect. Restarted members need --resume on both joins.");
            services.spawn(pool.clone().auto_recover());
        }
        if let Some(model) = a.models.into_iter().next() {
            let p = pool.clone();
            let req = LoadRequest { model, engine: a.engine, quantize: a.quantize, text_only: a.text_only, ..Default::default() };
            services.spawn(async move {
                while p.machine_count() != size {
                    let _ = tokio::time::timeout(Duration::from_secs(1), p.changed()).await;
                }
                if let Err(e) = p.load(&req).await {
                    eprintln!("Couldn't load the model. {e:#}. Retry with tendril load after resolving this.");
                }
                Ok(())
            });
        }
        let host_service = host.serve(pool.clone());
        tokio::pin!(host_service);
        let shutdown = async {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = pool.stopped() => (),
            }
        };
        tokio::pin!(shutdown);
        let result = loop {
            tokio::select! {
                _ = &mut shutdown => break Ok(()),
                _ = &mut host_service => break Err(anyhow::anyhow!("friend transport stopped")),
                r = services.join_next(), if !services.is_empty() => {
                    if let Some(done) = r {
                        if let Err(e) = done.context("server task stopped").and_then(|x| x) {
                            break Err(e);
                        }
                    }
                }
                event = updates.recv() => if let Ok(e) = event {
                    println!("{} {} [{}/{}] {}", e.at, level_mark(e.level), pool.machine_count(), size, e.text);
                },
            }
        };
        pool.shutdown().await;
        host.close().await;
        result
    })
}

pub(super) fn join(a: JoinArgs, max_memory: Option<Bytes>) -> Result<()> {
    ensure!(
        max_memory != Some(Bytes::ZERO),
        "share more than zero memory"
    );
    let invite = read_invite(a.invite_file.as_deref())?;
    let opts = AgentOptions {
        server: invite.destination(),
        token: String::new(),
        name: a.name,
        tunnel_port: 0,
        cache: default_cache(),
        once: false,
        max_memory,
        local: false,
    };
    runtime(false)?.block_on(async move {
        let member = if a.resume {
            let name = opts.name.as_deref().context("--resume requires --name")?;
            Member::bind_resumable(invite, a.relay.as_deref(), a.port, name).await?
        } else {
            Member::bind(invite, a.relay.as_deref(), a.port).await?
        };
        let url = format!("http://127.0.0.1:{}", member.port()?);
        println!("After joining, chat at {url} or use {url}/v1");
        println!("Only join a trusted host. It receives your prompts. Large weight tensors may stay cached here.");
        println!("Ctrl+C stops sharing this machine and interrupts the group model.");
        let source = a.prefetch.map(|s| s.for_host(a.wan));
        let shutdown = member.shutdown();
        let session = agent::run_member_with_source(opts, agent_printer(""), member, source);
        tokio::pin!(session);
        let result = tokio::select! {
            r = &mut session => r,
            _ = tokio::signal::ctrl_c() => Ok(()),
        };
        shutdown.await;
        result
    })
}

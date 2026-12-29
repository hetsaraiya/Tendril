//! A real engine through Tendril: llama.cpp split across two machines (two
//! agents here), its RPC traffic carried by Tendril's encrypted tunnels.
//!
//! Needs llama.cpp built with RPC; skipped unless `TENDRIL_E2E_GGUF` points
//! at a small GGUF and `llama-server` / `ggml-rpc-server` are on PATH (or set
//! with TENDRIL_LLAMA_SERVER / TENDRIL_GGML_RPC_SERVER).

use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tendril_cluster::agent::{self, AgentOptions};
use tendril_cluster::http::{router, AppState};
use tendril_cluster::pool::{LoadRequest, Pool, PoolOptions, Status};

fn gguf() -> Option<String> {
    let p = std::env::var("TENDRIL_E2E_GGUF").ok()?;
    if tendril_engines::detect::find_program(&["llama-server"]).is_none()
        || tendril_engines::detect::find_program(&["ggml-rpc-server", "rpc-server"]).is_none()
    {
        eprintln!("skipping: llama-server / ggml-rpc-server not found");
        return None;
    }
    Some(p)
}

async fn wait_ready(pool: &Pool, name: &str, secs: u64) {
    let t0 = Instant::now();
    loop {
        let d = pool
            .deployments()
            .into_iter()
            .find(|d| d.name == name)
            .expect("deployment");
        match d.status() {
            Status::Ready => return,
            Status::Failed => panic!("deployment failed: {:#?}", d.view()),
            _ => {}
        }
        assert!(
            t0.elapsed() < Duration::from_secs(secs),
            "not ready: {:#?}",
            d.view()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn chat(http: &reqwest::Client, base: &str, model: &str) -> String {
    let r: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 16, "temperature": 0, "seed": 1
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    r["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("no answer: {r}"))
        .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llama_cpp_split_over_tunnels_matches_one_machine() {
    compare_split("127.0.0.1".parse().unwrap()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn llama_cpp_split_over_ipv6_private_interface() {
    if tokio::net::TcpListener::bind("[::1]:0").await.is_ok() {
        compare_split("::1".parse().unwrap()).await;
    }
}

async fn compare_split(bind: std::net::IpAddr) {
    let Some(model) = gguf() else {
        eprintln!("skipping: set TENDRIL_E2E_GGUF to run");
        return;
    };
    let token = "E2E-TEST-TOKEN".to_string();
    let pool = Pool::start_on(
        PoolOptions {
            control_port: 0,
            token: token.clone(),
            name: "e2e".into(),
            default_context: 512,
            default_concurrency: 1,
        },
        bind,
    )
    .await
    .unwrap();
    let cache = tempfile::tempdir().unwrap();
    for (name, local) in [("head", true), ("worker", false)] {
        let opts = AgentOptions {
            server: std::net::SocketAddr::new(bind, pool.control_port).to_string(),
            token: token.clone(),
            name: Some(name.into()),
            tunnel_port: 0,
            cache: cache.path().join(name),
            once: true,
            max_memory: None,
            local,
        };
        tokio::spawn(agent::run_on(opts, Arc::new(|_| {}), bind));
    }
    let t0 = Instant::now();
    while pool.machine_count() < 2 {
        assert!(t0.elapsed() < Duration::from_secs(60), "agents didn't join");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    let app = router(AppState::new(pool.clone(), String::new()));
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let http = reqwest::Client::new();

    // One machine first: the reference answer.
    let req = LoadRequest {
        engine: "llama.cpp".into(),
        model: model.clone(),
        machines: Some(vec!["head".into()]),
        ..Default::default()
    };
    let name = pool.load(&req).await.unwrap();
    wait_ready(&pool, &name, 120).await;
    let alone = chat(&http, &base, &name).await;
    pool.unload(&name).unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Now split across both: the plan says so before anything starts.
    let req = LoadRequest {
        engine: "llama.cpp".into(),
        model,
        min_machines: Some(2),
        ..Default::default()
    };
    let plan = pool.plan(&req).await.unwrap();
    assert!(plan.fits, "{:?}", plan.reason);
    assert_eq!(plan.stages.len(), 2, "{:#?}", plan.stages);
    let boundary = plan.layers / 2;
    let fixed = LoadRequest {
        split_at: Some(boundary),
        min_machines: None,
        ..req.clone()
    };
    let explicit = pool.plan(&fixed).await.unwrap();
    assert!(explicit.fits, "{:?}", explicit.reason);
    assert_eq!(explicit.stages[0].layers, (0, boundary));
    assert_eq!(explicit.stages[1].layers, (boundary, plan.layers));
    assert!(explicit.tokens_per_sec.is_none() && explicit.ttft_ms.is_none());
    for bad in [
        LoadRequest {
            split_at: Some(0),
            ..fixed.clone()
        },
        LoadRequest {
            split_at: Some(plan.layers),
            ..fixed.clone()
        },
        LoadRequest {
            machines: Some(vec!["head".into()]),
            ..fixed.clone()
        },
        LoadRequest {
            replicas: Some(1),
            ..fixed.clone()
        },
        LoadRequest {
            min_machines: Some(3),
            ..fixed.clone()
        },
    ] {
        let invalid = pool.plan(&bad).await.unwrap();
        assert!(!invalid.fits && invalid.commands.is_empty());
    }
    assert!(
        !plan.needs_trusted_network,
        "llama.cpp traffic is Tendril-encrypted"
    );
    // Exercise both the automatic and exact paths with a real split.
    let req = if bind.is_ipv6() { fixed } else { req };
    let name = pool.load(&req).await.unwrap();
    wait_ready(&pool, &name, 180).await;
    let view = pool.deployments()[0].view();
    if req.split_at.is_some() {
        assert_eq!(view.plan.stages[0].layers, (0, boundary));
        assert_eq!(view.plan.stages[1].layers, (boundary, plan.layers));
    }
    assert_eq!(view.roles.len(), 2);
    let rpc = view.roles.iter().find(|r| r.id == "rpc-1").unwrap();
    assert_eq!(rpc.machine_name, "worker");
    let split = chat(&http, &base, &name).await;
    // llama-server really put layers on the RPC device (via the tunnel's local end).
    let cmd = &view
        .plan
        .commands
        .iter()
        .find(|(m, _)| m == "head")
        .unwrap()
        .1;
    assert!(cmd.contains("--rpc {peer:rpc-1}"), "{cmd}");
    assert_eq!(
        split, alone,
        "the split model answers exactly like one machine"
    );

    // The API lists it; unloading stops the engines on both machines.
    let models: Value = http
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], json!(name));
    pool.unload(&name).unwrap();
    pool.shutdown().await;
}

/// Three endpoints, one GGUF. The two guests use only their outbound QUIC
/// connection. Unlike the LAN test, neither has a tunnel listener or the
/// host token. The generated tiny GGUF is sufficient for this integration test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn friends_share_one_model_and_each_can_chat() {
    use tendril_cluster::friends::{Host, Invite, Member};
    let Some(model) = gguf() else { return };
    let token = "LOCAL-ADMIN-ONLY";
    let pool = Pool::start_friends(
        PoolOptions {
            control_port: 0,
            token: token.into(),
            name: "shared".into(),
            default_context: 512,
            default_concurrency: 3,
        },
        3,
    )
    .await
    .unwrap();
    let host = Arc::new(
        Host::bind(Some("127.0.0.1:0".parse().unwrap()), None)
            .await
            .unwrap(),
    );
    let invite = host.invite().encode().unwrap();
    assert!(!invite.contains(token));
    let cache = tempfile::tempdir().unwrap();
    let opts = |name: &str, local| AgentOptions {
        server: if local {
            format!("127.0.0.1:{}", pool.control_port)
        } else {
            "unused".into()
        },
        token: if local { token.into() } else { String::new() },
        name: Some(name.into()),
        tunnel_port: 0,
        cache: cache.path().join(name),
        once: true,
        max_memory: Some(tendril_core::Bytes::gib(2.0)),
        local,
    };
    let mut services = tokio::task::JoinSet::new();
    let (h, p) = (host.clone(), pool.clone());
    services.spawn(async move {
        h.serve(p).await;
        anyhow::Ok(())
    });
    services.spawn(agent::run_host(
        opts("host", true),
        Arc::new(|_| {}),
        pool.clone(),
    ));
    let req = LoadRequest {
        engine: "llama.cpp".into(),
        model: model.clone(),
        ..Default::default()
    };
    assert!(pool
        .plan(&req)
        .await
        .unwrap_err()
        .to_string()
        .contains("/3 participants"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut urls = vec![format!("http://{}", listener.local_addr().unwrap())];
    let app = router(AppState::new(pool.clone(), String::new()));
    services.spawn(async move {
        axum::serve(listener, app).await?;
        anyhow::Ok(())
    });
    for name in ["first", "second"] {
        let member = Member::bind(Invite::parse(&invite).unwrap(), None, 0)
            .await
            .unwrap();
        urls.push(format!("http://127.0.0.1:{}", member.port().unwrap()));
        services.spawn(agent::run_member(
            opts(name, false),
            Arc::new(|_| {}),
            member,
        ));
    }
    let deadline = tokio::time::sleep(Duration::from_secs(60));
    tokio::pin!(deadline);
    while pool.machine_count() < 3 {
        tokio::select! {
            _ = &mut deadline => panic!("incomplete group: {:?}",pool.history()),
            done = services.join_next() => panic!("lost agent: {done:?}"),
            _ = tokio::time::sleep(Duration::from_millis(50)) => (),
        }
    }
    let machines = pool.machine_views();
    assert_eq!(
        machines
            .iter()
            .filter(|m| m.connection == Some("direct"))
            .count(),
        2
    );
    for bad in [
        LoadRequest {
            replicas: Some(2),
            ..req.clone()
        },
        LoadRequest {
            engine: "ollama".into(),
            ..req.clone()
        },
        LoadRequest {
            machines: Some(vec!["host".into()]),
            ..req.clone()
        },
    ] {
        assert!(pool.plan(&bad).await.is_err());
    }
    let plan = pool.plan(&req).await.unwrap();
    assert!(plan.fits, "{:?} {:?}", plan.reason, plan.unavailable);
    assert_eq!(plan.stages.len(), 3);
    assert_eq!(plan.concurrency, 3);
    assert!(plan
        .stages
        .iter()
        .all(|s| s.layers.1 > s.layers.0 && s.memory_needed <= s.memory_free));
    assert_eq!(plan.stages.iter().filter(|s| s.serves_api).count(), 1);
    let head = plan.stages.iter().find(|s| s.serves_api).unwrap();
    assert_eq!(head.machine, "host");
    assert!(plan
        .commands
        .iter()
        .any(|(m, c)| m == "host" && c.contains("--rpc {peer:rpc-1},{peer:rpc-2}")));
    let http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(90))
        .build()
        .unwrap();
    for url in urls.iter().skip(1) {
        // Even a guessed admin token must not reach a management route.
        for path in [
            "/api/stop",
            "/api/plan",
            "/api/machines/remove",
            "/api/models",
        ] {
            let r = http
                .post(format!("{url}{path}"))
                .bearer_auth(token)
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), reqwest::StatusCode::NOT_FOUND);
        }
        let page = http.get(url).send().await.unwrap().text().await.unwrap();
        assert!(page.contains("<body data-member>"));
    }
    let name = pool.load(&req).await.unwrap();
    assert!(pool.load(&req).await.is_err());
    wait_ready(&pool, &name, 120).await;
    let view = pool.deployments()[0].view();
    assert_eq!(view.roles.iter().filter(|r| r.state == "ready").count(), 3);
    for url in urls.iter().skip(1) {
        let s = http
            .get(format!("{url}/api/status"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        for private in [
            &model,
            &invite,
            token,
            "commands",
            "address",
            "127.0.0.1",
            "join_command",
            "ggml-rpc-server",
        ] {
            assert!(!s.contains(private), "private field in guest status");
        }
        let guest: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(guest["member"], true);
        assert_eq!(
            guest["deployments"][0]["plan"]["stages"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }
    let (a, b, c) = tokio::join!(
        chat(&http, &urls[0], &name),
        chat(&http, &urls[1], &name),
        chat(&http, &urls[2], &name)
    );
    assert_eq!(a, b);
    assert_eq!(b, c);
    assert_eq!(pool.deployments()[0].view().requests, 3);
    let remote = http.post(format!("{}/v1/chat/completions", urls[1])).json(&json!({
        "model": name, "messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://example.invalid/img"}}]}]
    })).send().await.unwrap();
    assert_eq!(remote.status(), reqwest::StatusCode::BAD_REQUEST);
    pool.remove_machine("second").unwrap();
    assert_eq!(pool.deployments()[0].status(), Status::Failed);
    assert!(pool.deployments()[0].api_port().is_none());
    let r = http
        .post(format!("{}/v1/chat/completions", urls[1]))
        .json(&json!({"model":name}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    pool.unload(&name).unwrap();
    assert!(pool
        .machine_views()
        .iter()
        .all(|m| m.usable_memory == m.free_memory));
    pool.shutdown().await;
    host.close().await;
}

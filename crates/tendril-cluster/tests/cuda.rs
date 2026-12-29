//! Plan with synthetic headers only. No model is downloaded or launched.
#![cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::Duration;
use tendril_cluster::agent::{self, AgentOptions};
use tendril_cluster::pool::{LoadRequest, Pool, PoolOptions};
use tendril_core::model::gguf::write::{kv_str, kv_u32, string};
use tendril_core::Bytes;

fn header(arch: &str, layers: u32, cols: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&u64::from(layers).to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    kv_str(&mut b, "general.architecture", arch);
    kv_u32(&mut b, &format!("{arch}.block_count"), layers);
    kv_u32(&mut b, &format!("{arch}.embedding_length"), 2048);
    kv_u32(&mut b, &format!("{arch}.attention.head_count"), 32);
    for i in 0..layers {
        string(&mut b, &format!("blk.{i}.attn_q.weight"));
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&2048u64.to_le_bytes());
        b.extend_from_slice(&cols.to_le_bytes());
        b.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
        b.extend_from_slice(&(u64::from(i) * 1152 * cols).to_le_bytes());
    }
    b
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn per_card_fit_is_distinct_from_host_limits_and_replication() {
    let dir = tempfile::tempdir().unwrap();
    let server = dir.path().join("llama-server");
    std::fs::write(
        &server,
        r#"#!/bin/sh
case "$1" in
  --version) echo 'version: fixture' ;;
  --list-devices) echo 'Available devices:
  CUDA0: Tesla T4 (14926 MiB, 14821 MiB free)
  CUDA1: Tesla T4 (14926 MiB, 13621 MiB free)' ;;
  *) exit 42 ;;
esac
"#,
    )
    .unwrap();
    std::fs::set_permissions(&server, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::env::set_var("TENDRIL_LLAMA_SERVER", &server);
    std::env::set_var("TENDRIL_GGML_RPC_SERVER", &server);
    let token = "TEST-CUDA-PLANNING".to_string();
    let pool = Pool::start_on(
        PoolOptions {
            control_port: 0,
            token: token.clone(),
            name: "fixture".into(),
            default_context: 2048,
            default_concurrency: 4,
        },
        "127.0.0.1".parse().unwrap(),
    )
    .await
    .unwrap();

    for (name, cap) in [("head", None), ("limited", Some(Bytes(4 << 30)))] {
        let opts = AgentOptions {
            server: format!("127.0.0.1:{}", pool.control_port),
            token: token.clone(),
            name: Some(name.to_string()),
            tunnel_port: 0,
            cache: dir.path().join(name),
            once: true,
            max_memory: cap,
            local: name == "head",
        };
        tokio::spawn(agent::run_on(
            opts,
            Arc::new(|_| {}),
            "127.0.0.1".parse().unwrap(),
        ));
    }
    tokio::time::timeout(Duration::from_secs(60), async {
        while pool.machine_count() < 2 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();

    for host in pool.machine_views() {
        assert_eq!(host.total_memory, (2 * 14926) << 20);
        let usable = if host.local {
            ((14821 - 600) + (13621 - 600)) << 20
        } else {
            4 << 30
        };
        assert_eq!(host.usable_memory, usable);
        assert_eq!(host.free_memory, usable);
    }

    let model = |key: &str, arch, n, cols| {
        let path = dir.path().join(format!("{key}.gguf"));
        std::fs::write(&path, header(arch, n, cols)).unwrap();
        LoadRequest {
            engine: "llama.cpp".into(),
            model: path.to_string_lossy().into_owned(),
            machines: Some(vec!["head".into()]),
            ..Default::default()
        }
    };
    let compact = model("small", "lfm3", 24, 32768);
    let concurrent = pool.plan(&compact).await.unwrap();
    assert!(concurrent.fits, "{:?}", concurrent.reason);
    assert!(!concurrent.commands[0].1.contains("--device"));
    assert_eq!(concurrent.stages[0].backend, "CUDA");
    assert!(concurrent.stages[0].device.is_none());
    assert_eq!(concurrent.stages[0].memory_free, (13621 - 600) << 20);
    assert!(concurrent.tokens_per_sec.is_none());
    let single = LoadRequest {
        concurrency: Some(1),
        ..compact.clone()
    };
    let p = pool.plan(&single).await.unwrap();
    assert!(p.fits, "{:?}", p.reason);
    assert_eq!(p.stages.len(), 1);
    assert_eq!(p.stages[0].device.as_deref(), Some("CUDA0"));
    // The same language backbone with a projector has different timing.
    // Leave its placement native unless the caller explicitly opts in.
    let vision_dir = dir.path().join("vision");
    std::fs::create_dir(&vision_dir).unwrap();
    let vision_file = vision_dir.join("vision.gguf");
    std::fs::write(&vision_file, header("lfm3", 24, 32768)).unwrap();
    std::fs::write(vision_dir.join("mmproj-F16.gguf"), b"fixture").unwrap();
    let mut vision = LoadRequest {
        model: vision_file.to_string_lossy().into_owned(),
        ..single
    };
    let p = pool.plan(&vision).await.unwrap();
    assert!(p.fits && p.vision, "{:?}", p.reason);
    assert!(!p.commands[0].1.contains("--device"));
    vision.replicas = Some(1);
    let p = pool.plan(&vision).await.unwrap();
    assert!(p.fits && p.commands[0].1.contains("--device CUDA"));
    let mut two = LoadRequest {
        replicas: Some(2),
        ..compact.clone()
    };
    let p = pool.plan(&two).await.unwrap();
    assert!(p.fits, "{:?}", p.reason);
    assert_eq!(p.stages.len(), 2);
    assert_ne!(p.stages[0].device, p.stages[1].device);
    assert!(p
        .commands
        .iter()
        .all(|(_, c)| c.contains("-c 4096 -np 2") && c.contains("--device CUDA")));
    two.concurrency = Some(3);
    assert!(!pool.plan(&two).await.unwrap().fits);
    two.concurrency = Some(4);
    two.min_machines = Some(2);
    assert!(!pool.plan(&two).await.unwrap().fits);
    two.min_machines = None;
    two.replicas = Some(0);
    assert!(!pool.plan(&two).await.unwrap().fits);
    two.replicas = Some(2);
    two.machines = None;
    assert!(pool
        .plan(&two)
        .await
        .unwrap()
        .stages
        .iter()
        .all(|s| s.key == "local"));
    two.machines = Some(vec!["limited".into()]);
    assert!(
        !pool.plan(&two).await.unwrap().fits,
        "a local path cannot be replicated on a different machine"
    );
    // A repository is available to either host. One copy fits within the
    // second host's 4 GiB cap but two together must be refused.
    let hf = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    std::env::set_var(
        "TENDRIL_HF_ENDPOINT",
        format!("http://{}", hf.local_addr().unwrap()),
    );
    let app = axum::Router::new()
        .route("/api/models/test/model/tree/main", axum::routing::get(|| async {
            axum::Json(serde_json::json!([{"type":"file","path":"test-Q4_K_M.gguf","size":905_969_664}]))
        }))
        .route("/test/model/resolve/main/test-Q4_K_M.gguf", axum::routing::get(|| async {
            header("lfm3", 24, 32768)
        }));
    tokio::spawn(async move { axum::serve(hf, app).await.unwrap() });
    two.model = "test/model:Q4_K_M".into();
    two.replicas = Some(1);
    let one = pool.plan(&two).await.unwrap();
    assert!(one.fits, "{:?}", one.reason);
    let pinned = pool
        .plan(&LoadRequest {
            model: "test/model/test-Q4_K_M.gguf@main".into(),
            ..two.clone()
        })
        .await
        .unwrap();
    assert!(pinned.fits, "{:?}", pinned.reason);
    assert_eq!(pinned.weight_bytes, one.weight_bytes);
    two.replicas = Some(2);
    let capped = pool.plan(&two).await.unwrap();
    assert!(!capped.fits);
    assert!(capped.stages.is_empty() && capped.commands.is_empty());
    two.machines = None;
    two.replicas = Some(3);
    two.concurrency = Some(3);
    let across = pool.plan(&two).await.unwrap();
    assert!(across.fits, "{:?}", across.reason);
    assert_eq!(across.stages.iter().filter(|s| s.key == "local").count(), 2);
    assert!(!across.needs_trusted_network);

    // With a GPU serving the API, the peer gets the first blocks. Moving
    // nearly the whole model there would exceed its 4 GiB host limit.
    let mut explicit = LoadRequest {
        machines: None,
        concurrency: Some(1),
        context: Some(512),
        split_at: Some(12),
        ..model("rpc", "llama", 24, 172_000)
    };
    let half = pool.plan(&explicit).await.unwrap();
    assert!(half.fits, "{:?}", half.reason);
    assert_eq!(half.stages[0].machine, "limited");
    assert_eq!(half.stages[0].layers, (0, 12));
    assert_eq!(half.stages[1].machine, "head");
    assert!(half.stages[1].serves_api);
    assert!(half.commands.iter().any(|(_, c)| c.contains("--rpc ")));
    explicit.split_at = Some(23);
    let rejected = pool.plan(&explicit).await.unwrap();
    assert!(!rejected.fits && rejected.commands.is_empty());
    assert!(rejected.reason.unwrap().contains("limited"));

    let large = model("big", "qwen4exp", 40, 420_000);
    let p = pool.plan(&large).await.unwrap();
    assert!(p.fits, "{:?}", p.reason);
    assert_eq!(p.stages.len(), 2);
    assert_eq!(p.stages[0].layers.0, 0);
    assert_eq!(p.stages[0].layers.1, p.stages[1].layers.0);
    assert_eq!(p.stages[1].layers.1, 40);
    assert!(p.stages.iter().all(|s| s.memory_needed <= s.memory_free));
    assert!(p.commands[0]
        .1
        .contains("--split-mode layer --tensor-split"));
    let connected = pool
        .plan(&LoadRequest {
            machines: None,
            ..large.clone()
        })
        .await
        .unwrap();
    assert!(connected.fits, "{:?}", connected.reason);
    assert_eq!(connected.stages.len(), 2);
    assert!(connected
        .stages
        .iter()
        .all(|s| s.key == "local" && s.device.is_some()));
    let forced = pool
        .plan(&LoadRequest {
            machines: None,
            min_machines: Some(2),
            ..large.clone()
        })
        .await
        .unwrap();
    assert!(!forced.fits || forced.stages.iter().any(|s| s.key != "local"));
    assert!(
        !pool
            .plan(&LoadRequest {
                replicas: Some(2),
                ..large
            })
            .await
            .unwrap()
            .fits
    );
    assert!(
        !pool
            .plan(&model("huge", "llama", 40, 960_000))
            .await
            .unwrap()
            .fits
    );
    pool.shutdown().await;
}

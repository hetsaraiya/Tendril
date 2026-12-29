//! End-to-end checks of the `tendril` binary.

use std::process::Command;

fn tendril(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_tendril"))
        .args(args)
        .env("NO_COLOR", "1")
        .output()
        .expect("run tendril");
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), s)
}

#[test]
fn plans_two_macs() {
    let (ok, out) = tendril(&[
        "plan",
        "gemma-2-9b",
        "--node",
        "a=m4:16",
        "--node",
        "b=m5:16",
        "--quantize",
        "q8_0",
        "--link",
        "tb",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("Runs across 2 machines"), "{out}");
    assert!(out.contains("final norm + LM head"), "{out}");
}

#[test]
fn explains_infeasible() {
    let (ok, out) = tendril(&["plan", "llama-3.1-70b", "--node", "a=m4:16"]);
    assert!(ok, "{out}");
    assert!(out.contains("does not fit"), "{out}");
    assert!(out.contains("How to make it fit"), "{out}");
}

#[test]
fn json_is_parseable() {
    let (ok, out) = tendril(&["plan", "qwen2.5-0.5b", "--node", "a=m4:16", "--json"]);
    assert!(ok, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(v["result"]["selected"]["stages"].as_array().unwrap().len() == 1);
}

#[test]
fn friendly_errors() {
    let (ok, out) = tendril(&["plan", "lama-3.1-8b"]);
    assert!(!ok);
    assert!(out.contains("Did you mean"), "{out}");
    let (ok, out) = tendril(&["plan", "llama-3.1-8b", "--node", "x=nonsense"]);
    assert!(!ok);
    assert!(out.contains("unknown hardware"), "{out}");
}

#[test]
fn other_commands_run() {
    for args in [
        vec!["models"],
        vec!["hardware"],
        vec!["inspect", "gemma-3-4b"],
        vec!["fit", "qwen3-8b", "--node", "a=m4-pro:24"],
        vec!["node"],
    ] {
        let (ok, out) = tendril(&args);
        assert!(ok, "{args:?}: {out}");
    }
}

#[test]
fn shared_preview_uses_every_machine_and_the_hosts_budget() {
    let Ok(file) = std::env::var("TENDRIL_E2E_GGUF") else {
        return;
    };
    let cluster = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/friends.toml");
    let (ok, out) = tendril(&[
        "plan",
        &file,
        "--offline",
        "--friends",
        "--cluster",
        cluster,
        "--json",
    ]);
    assert!(ok, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(v.get("host_upload").is_none());
    assert_eq!(v["fits"], true);
    assert_eq!(v["concurrency"], 3);
    let stages = v["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 3);
    assert_eq!(stages[2]["machine"], "air");
    assert_eq!(stages[2]["memory_free"], 8_u64 << 30);
    assert_eq!(stages[2]["serves_api"], true);
    assert_eq!(stages[2]["layers"][1], v["layers"]);

    let (ok, out) = tendril(&[
        "plan",
        &file,
        "--offline",
        "--friends",
        "--cluster",
        cluster,
        "--upload-mbps",
        "40",
        "--json",
    ]);
    assert!(ok, "{out}");
    let mut measured: serde_json::Value = serde_json::from_str(&out).unwrap();
    let estimate = measured
        .as_object_mut()
        .unwrap()
        .remove("host_upload")
        .unwrap();
    assert_eq!(
        measured, v,
        "upload estimates must preserve the chosen partition"
    );
    let remote = v["remote_weight_bytes"].as_u64().unwrap();
    let eligible = v["prefetch_eligible_bytes"].as_u64().unwrap();
    assert_eq!(estimate["mbps"], 40);
    for (field, bytes) in [
        ("cold_weight_s", remote),
        ("prepared_weight_s", remote - eligible),
    ] {
        let seconds = estimate[field].as_f64().unwrap();
        assert!((seconds * 5_000_000. - bytes as f64).abs() < 0.01);
    }
}

#[test]
fn upload_estimates_need_a_positive_rate_and_a_shared_plan() {
    for options in [
        vec!["--upload-mbps", "40"],
        vec!["--friends", "--upload-mbps", "0"],
        vec!["--friends", "--upload-mbps=-1"],
    ] {
        let mut args = vec!["plan", "test.gguf", "--offline"];
        args.extend(options);
        let (ok, out) = tendril(&args);
        assert!(!ok && out.contains("--upload-mbps"), "{out}");
    }
}

//! `tendril chat` and `tendril status`: talk to a running `tendril serve`.

use crate::ui::*;
use anyhow::{bail, Context, Result};
use clap::Args;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::time::Duration;

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// Server URL.
    #[arg(long, default_value = "http://127.0.0.1:8080", env = "TENDRIL_URL")]
    pub url: String,
    /// Model to talk to when the server runs several (default: the first chat model).
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// System prompt.
    #[arg(long)]
    pub system: Option<String>,
    /// Send one message and exit.
    #[arg(long, short = 'p')]
    pub prompt: Option<String>,
    #[arg(long, default_value_t = 0.7)]
    pub temperature: f32,
    #[arg(long, default_value_t = 1024)]
    pub max_tokens: usize,
}

#[derive(Args, Debug)]
pub struct StatusArgs {
    #[arg(long, default_value = "http://127.0.0.1:8080", env = "TENDRIL_URL")]
    pub url: String,
    /// Show only this model.
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct LoadArgs {
    /// The model, in the engine's terms (`tendril engines` shows examples).
    pub model: String,
    /// Engine to run it with: llama.cpp, vllm, sglang, ollama, mlx, exo,
    /// comfyui, sd.cpp, whisper.cpp.
    #[arg(long, short = 'e', default_value = "llama.cpp")]
    pub engine: String,
    #[arg(long, default_value = "http://127.0.0.1:8080", env = "TENDRIL_URL")]
    pub url: String,
    /// Cluster token (default: the one `tendril serve` saved on this machine).
    #[arg(long, env = "TENDRIL_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
    /// Quantization (engine-specific, e.g. Q4_K_M for llama.cpp).
    #[arg(long, short = 'q')]
    pub quantize: Option<String>,
    /// Skip the GGUF's optional vision projector to save memory.
    #[arg(long)]
    pub text_only: bool,
    /// Tokens per conversation, e.g. 8k (default: the server's).
    #[arg(long, short = 'c')]
    pub context: Option<String>,
    /// Conversations at once (default: the server's).
    #[arg(long)]
    pub concurrency: Option<usize>,
    /// Independent llama.cpp CUDA servers. Split the requested concurrency evenly.
    #[arg(long)]
    pub replicas: Option<usize>,
    /// Split a llama.cpp model across two machines after this many transformer blocks.
    #[arg(long, conflicts_with = "replicas")]
    pub split_at: Option<u64>,
    /// Only use these machines (names, comma-separated).
    #[arg(long, value_delimiter = ',')]
    pub machines: Option<Vec<String>>,
    /// Split across at least this many machines.
    #[arg(long)]
    pub min_machines: Option<usize>,
    /// The machines share a private network you trust (needed to split a
    /// model with engines whose own traffic isn't encrypted).
    #[arg(long)]
    pub trusted_network: bool,
    /// Load without asking.
    #[arg(long, short = 'y')]
    pub yes: bool,
}

/// POST `path` with the cluster token; the server's error message on failure.
fn control(url: &str, token: &str, path: &str, body: &Value) -> Result<Value> {
    let r = client()?
        .post(format!("{}{path}", url.trim_end_matches('/')))
        .bearer_auth(token)
        .json(body)
        .send()
        .with_context(|| format!("no Tendril server at {url} — start one with `tendril serve`"))?;
    let ok = r.status().is_success();
    let v: Value = r.json()?;
    if !ok {
        bail!(
            "{}",
            v["error"]["message"].as_str().unwrap_or("request failed")
        );
    }
    Ok(v)
}

fn ask(q: &str) -> Result<bool> {
    print!("{q} [Y/n] ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line)?;
    let l = line.trim().to_ascii_lowercase();
    Ok(!(l == "n" || l == "no"))
}

// An older server can ignore unknown request fields. Check the actual preview
// even in non-interactive mode before asking the server to allocate anything.
fn check_layout(p: &Value, split_at: Option<u64>, replicas: Option<usize>) -> Result<()> {
    let stages = p["stages"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if let Some(n) = split_at {
        if stages.len() != 2
            || stages[0]["key"] == stages[1]["key"]
            || stages[0]["layers"] != json!([0, n])
            || stages[1]["layers"] != json!([n, p["layers"]])
        {
            bail!("The server did not plan the requested split. Check its version before loading.");
        }
    }
    if let Some(n) = replicas {
        if n == 0
            || stages.iter().any(|s| s["device"].as_str().is_none())
            || stages.iter().filter(|s| s["serves_api"] == true).count() != n
            || (n > 1
                && stages
                    .iter()
                    .any(|s| s["layers"] != json!([0, p["layers"]])))
        {
            bail!("The server did not plan the requested CUDA replicas. Check its version before loading.");
        }
    }
    Ok(())
}

#[derive(Args, Debug)]
pub struct UnloadArgs {
    /// Name from tendril status. Omit when there is just one shared model.
    pub model: Option<String>,
    #[arg(long, default_value = "http://127.0.0.1:8080", env = "TENDRIL_URL")]
    pub url: String,
    #[arg(long, env = "TENDRIL_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
}

pub fn unload(a: UnloadArgs) -> Result<()> {
    let name = match a.model {
        Some(model) => model,
        None => {
            let status = fetch_status(&a.url)?;
            let Some([dep]) = status["deployments"].as_array().map(Vec::as_slice) else {
                bail!("specify one model from tendril status");
            };
            dep["id"].as_str().context("missing model id")?.to_string()
        }
    };
    let token = match a.token {
        Some(t) => t,
        None => tendril_cluster::token::load_or_create()?,
    };
    let response = control(&a.url, &token, "/api/models/unload", &json!({"model":name}))?;
    println!(
        "Unloaded {}",
        response["unloaded"].as_str().unwrap_or(&name)
    );
    Ok(())
}

/// `tendril load`: plan a model with an engine, show what each machine
/// gets and what it needs, and load it once confirmed.
pub fn load(a: LoadArgs) -> Result<()> {
    let token = match &a.token {
        Some(t) => t.clone(),
        None => tendril_cluster::token::load_or_create()?,
    };
    let mut req =
        json!({"model": a.model, "engine": a.engine, "trusted_network": a.trusted_network});
    if let Some(q) = &a.quantize {
        req["quantize"] = json!(q);
    }
    if a.text_only {
        req["text_only"] = json!(true);
    }
    if let Some(c) = &a.context {
        let n = tendril_core::units::parse_tokens(c)
            .with_context(|| format!("cannot parse --context '{c}'"))?;
        req["context"] = json!(n);
    }
    if let Some(n) = a.concurrency {
        req["concurrency"] = json!(n);
    }
    if let Some(n) = a.replicas {
        req["replicas"] = json!(n);
    }
    if let Some(n) = a.split_at {
        req["split_at"] = json!(n);
    }
    if let Some(m) = &a.machines {
        req["machines"] = json!(m);
    }
    if let Some(n) = a.min_machines {
        req["min_machines"] = json!(n);
    }
    eprintln!(
        "{} Planning {} with {}…",
        dim("·"),
        bold(&a.model),
        bold(&a.engine)
    );
    let v = loop {
        let p = control(&a.url, &token, "/api/plan", &req)?;
        print_plan(&p);
        if p["fits"] != json!(true) {
            bail!(
                "not loading: {}",
                p["reason"]
                    .as_str()
                    .unwrap_or("it can't run on these machines")
            );
        }
        check_layout(&p, a.split_at, a.replicas)?;
        if p["needs_trusted_network"] == json!(true) && req["trusted_network"] != json!(true) {
            println!();
            println!(
                "  {} {}",
                warn_mark(),
                bold("This split sends the engine's traffic between machines unencrypted.")
            );
            println!("    {}", p["risk"].as_str().unwrap_or(""));
            if a.yes || !ask("  Are these machines on a private network you trust?")? {
                bail!("not loading: confirm a trusted network with --trusted-network, or limit it to one machine with --machines");
            }
            req["trusted_network"] = json!(true);
        }
        if !a.yes && !ask("\n  Load it?")? {
            println!("{}", dim("  Not loaded."));
            return Ok(());
        }
        let mut confirmed = req.clone();
        confirmed["expect_version"] = p["pool_version"].clone();
        match control(&a.url, &token, "/api/models", &confirmed) {
            Ok(v) => break v,
            Err(e) if e.to_string().contains("plan again") && !a.yes => {
                println!(
                    "\n{} The machines changed while you were deciding — here is the new plan:",
                    warn_mark()
                );
            }
            Err(e) => return Err(e),
        }
    };
    println!(
        "{} Loading {} — watch with `tendril status` or the dashboard",
        ok_mark(),
        bold(v["loading"].as_str().unwrap_or(&a.model))
    );
    Ok(())
}

fn print_plan(p: &Value) {
    let b = |v: &Value| tendril_core::Bytes(v.as_u64().unwrap_or(0));
    println!();
    println!(
        "{} {} {}",
        bold("Plan ·"),
        bold(cyan(p["model"].as_str().unwrap_or(""))),
        dim(format!(
            "with {} · {} · {} layers · {} · {} ctx × {}",
            p["engine"]["name"].as_str().unwrap_or(""),
            p["task"].as_str().unwrap_or(""),
            p["layers"],
            b(&p["weight_bytes"]),
            p["context"],
            p["concurrency"]
        ))
    );
    for n in p["notes"].as_array().cloned().unwrap_or_default() {
        println!("  {} {}", dim("·"), dim(n.as_str().unwrap_or("")));
    }
    let stages = p["stages"].as_array().cloned().unwrap_or_default();
    if !stages.is_empty() {
        let mut t = Table::new(&["MACHINE", "LAYERS", "WEIGHTS", "SHARE", "MEMORY", "MOVES"]);
        for s in &stages {
            let l = &s["layers"];
            let layers = if l[1].as_u64().unwrap_or(0) > 0 {
                format!("{}–{}", l[0], l[1].as_u64().unwrap_or(1) - 1)
            } else {
                "–".into()
            };
            t.row(vec![
                bold(format!(
                    "{}{} {}",
                    s["machine"].as_str().unwrap_or(""),
                    if s["serves_api"] == json!(true) {
                        " ★"
                    } else {
                        ""
                    },
                    dim(format!("({})", s["backend"].as_str().unwrap_or("")))
                )),
                layers,
                b(&s["weight_bytes"]).to_string(),
                format!("{:.0}%", s["weight_pct"].as_f64().unwrap_or(0.0)),
                format!(
                    "{} of {} free",
                    b(&s["memory_needed"]),
                    b(&s["memory_free"])
                ),
                dim(s["transfer"].as_str().unwrap_or("")),
            ]);
        }
        t.print();
        if let Some(tps) = p["tokens_per_sec"].as_f64() {
            println!(
                "  {} ~{:.1} tok/s predicted · ★ serves the API",
                ok_mark(),
                tps
            );
        }
        println!(
            "  {} {}",
            dim("Network:"),
            dim(p["security"].as_str().unwrap_or(""))
        );
    } else {
        println!(
            "  {} {}",
            bad_mark(),
            p["reason"].as_str().unwrap_or("not enough memory")
        );
    }
    for u in p["unavailable"].as_array().cloned().unwrap_or_default() {
        let missing: Vec<String> = u["missing"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|m| {
                format!(
                    "{}{}",
                    m["name"].as_str().unwrap_or(""),
                    m["install"]
                        .as_str()
                        .map(|i| format!(" ({i})"))
                        .unwrap_or_default()
                )
            })
            .collect();
        println!(
            "  {} {} can't run {}: missing {}",
            warn_mark(),
            bold(u["machine"].as_str().unwrap_or("")),
            p["engine"]["name"].as_str().unwrap_or(""),
            missing.join("; ")
        );
    }
}

fn client() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .timeout(None)
        .connect_timeout(Duration::from_secs(5))
        .build()?)
}

fn fetch_status(url: &str) -> Result<Value> {
    let r = client()?
        .get(format!("{}/api/status", url.trim_end_matches('/')))
        .send()
        .with_context(|| format!("no Tendril server at {url} — start one with `tendril serve`"))?;
    let ok = r.status().is_success();
    let v: Value = r.json()?;
    if !ok {
        bail!(
            "{}",
            v["error"]["message"].as_str().unwrap_or("request failed")
        );
    }
    Ok(v)
}

/// Chat models the server runs: (name, status).
fn chat_models(st: &Value) -> Vec<(String, String)> {
    st["deployments"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|d| d["task"] == json!("chat"))
        .map(|d| {
            (
                d["name"].as_str().unwrap_or("").to_string(),
                d["status"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

fn fresh_chat_key() -> String {
    format!("chat-{}", tendril_cluster::token::generate())
}

/// Only enable the hint for independent llama.cpp servers. A split
/// model can have many worker processes but just one API endpoint.
pub(super) fn chat_cache_key(st: &Value, model: &str) -> Option<String> {
    let dep = st["deployments"]
        .as_array()?
        .iter()
        .find(|d| d["name"] == model && d["engine"] == "llama.cpp")?;
    let replicas = dep["roles"]
        .as_array()?
        .iter()
        .filter(|role| role["serves_api"] == true && role["state"] == "ready")
        .count();
    (replicas > 1).then(fresh_chat_key)
}

pub fn chat(mut a: ChatArgs) -> Result<()> {
    let mut st = fetch_status(&a.url)?;
    let models = chat_models(&st);
    let model = match &a.model {
        Some(m) => m.clone(),
        None => match models.first() {
            Some((m, _)) => m.clone(),
            None => bail!("no chat model is loaded — `tendril load <model> --engine <engine>`"),
        },
    };
    a.model = Some(model.clone());
    let state = |st: &Value| {
        chat_models(st)
            .into_iter()
            .find(|(n, _)| *n == model)
            .map(|(_, s)| s)
            .unwrap_or_default()
    };
    if state(&st) != "ready" {
        println!(
            "{} {} is not ready yet ({}). Waiting…",
            warn_mark(),
            model,
            state(&st)
        );
        loop {
            std::thread::sleep(Duration::from_secs(2));
            st = fetch_status(&a.url)?;
            let s = state(&st);
            if s == "ready" {
                break;
            }
            if s == "failed" || s.is_empty() {
                bail!("{model} failed to load — see `tendril status`");
            }
        }
    }
    println!(
        "{} {} {}",
        bold("Chatting with"),
        bold(cyan(&model)),
        dim(format!("via {}", a.url))
    );
    let mut history: Vec<Value> = Vec::new();
    if let Some(s) = &a.system {
        history.push(json!({"role": "system", "content": s}));
    }
    if let Some(p) = &a.prompt {
        history.push(json!({"role": "user", "content": p}));
        send(&a, &history, true, None)?;
        return Ok(());
    }
    let mut cache_key = chat_cache_key(&st, &model);
    let others: Vec<String> = models
        .iter()
        .map(|(n, _)| n.clone())
        .filter(|n| *n != model)
        .collect();
    if !others.is_empty() {
        println!(
            "{}",
            dim(format!(
                "Also serving {} — switch with /model <name>.",
                others.join(", ")
            ))
        );
    }
    println!(
        "{}",
        dim("Commands: /reset, /model <name>, /exit. Ctrl-D quits.")
    );
    let stdin = std::io::stdin();
    loop {
        print!("\n{} ", bold(cyan("you ›")));
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                history.retain(|m| m["role"] == "system");
                if cache_key.is_some() {
                    cache_key = Some(fresh_chat_key());
                }
                println!("{}", dim("(conversation cleared)"));
                continue;
            }
            "/model" | "/models" => {
                for (id, state) in chat_models(&fetch_status(&a.url)?) {
                    let mark = if Some(id.as_str()) == a.model.as_deref() {
                        "›"
                    } else {
                        " "
                    };
                    println!("{} {} {}", cyan(mark), bold(&id), dim(state));
                }
                continue;
            }
            l if l.starts_with("/model ") => {
                let want = l["/model ".len()..].trim().to_string();
                let current = fetch_status(&a.url)?;
                if chat_models(&current).iter().any(|(n, _)| *n == want) {
                    println!(
                        "{}",
                        dim(format!(
                            "(now talking to {want}; the conversation carries over)"
                        ))
                    );
                    cache_key = chat_cache_key(&current, &want);
                    a.model = Some(want);
                } else {
                    println!("{} no chat model named {want}", bad_mark());
                }
                continue;
            }
            _ => {}
        }
        history.push(json!({"role": "user", "content": line}));
        print!("{} ", bold(magenta("ai  ›")));
        match send(&a, &history, false, cache_key.as_deref()) {
            Ok(reply) => history.push(json!({"role": "assistant", "content": reply})),
            Err(e) => {
                println!("\n{} {e:#}", bad_mark());
                history.pop();
            }
        }
    }
    Ok(())
}

fn send(a: &ChatArgs, history: &[Value], plain: bool, cache_key: Option<&str>) -> Result<String> {
    let mut body = json!({
        "model": a.model.as_deref().unwrap_or(""), "messages": history, "stream": true, "temperature": a.temperature,
        "max_tokens": a.max_tokens, "stream_options": {"include_usage": true},
    });
    if let Some(key) = cache_key {
        body["prompt_cache_key"] = json!(key);
        body["cache_prompt"] = json!(true);
    }
    let resp = client()?
        .post(format!(
            "{}/v1/chat/completions",
            a.url.trim_end_matches('/')
        ))
        .json(&body)
        .send()?;
    if !resp.status().is_success() {
        let v: Value = resp.json().unwrap_or(Value::Null);
        bail!(
            "{}",
            v["error"]["message"].as_str().unwrap_or("request failed")
        );
    }
    let t0 = std::time::Instant::now();
    let mut out = String::new();
    let mut stats = None;
    for line in BufReader::new(resp).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data)?;
        if let Some(e) = v.get("error") {
            bail!("{}", e["message"].as_str().unwrap_or("error"));
        }
        if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
            print!("{t}");
            std::io::stdout().flush()?;
            out.push_str(t);
        }
        if v.get("usage").is_some() {
            stats = Some(v);
        }
    }
    println!();
    if let (Some(s), false) = (stats, plain) {
        let secs = t0.elapsed().as_secs_f64();
        let n = s["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        println!(
            "{}",
            dim(format!(
                "      {n} tokens · {:.1} tok/s",
                n as f64 / secs.max(1e-3)
            ))
        );
    }
    Ok(out)
}

pub fn status(a: StatusArgs) -> Result<()> {
    let st = fetch_status(&a.url)?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&st)?);
        return Ok(());
    }
    println!();
    println!(
        "{} {}",
        bold("Tendril · cluster"),
        bold(cyan(st["cluster"].as_str().unwrap_or("")))
    );
    let is_guest = st["member"].as_bool().unwrap_or(false);
    if let Some(size) = st["participants"].as_u64() {
        let machines = st["machines"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let offered = machines
            .iter()
            .map(|m| m["usable_memory"].as_u64().unwrap_or(0))
            .sum();
        println!(
            "  {}/{size} participants · {} shared · {}",
            machines.len(),
            tendril_core::Bytes(offered),
            if is_guest { "member" } else { "host" }
        );
    }
    heading("Models");
    let deps = st["deployments"].as_array().cloned().unwrap_or_default();
    if deps.is_empty() {
        println!(
            "  {}",
            dim(if is_guest {
                "Waiting for the host to load the shared model."
            } else {
                "none loaded — `tendril load <model> --engine <engine>` or the dashboard"
            })
        );
    }
    for d in &deps {
        if a.model.as_deref().is_some_and(|m| d["name"] != json!(m)) {
            continue;
        }
        let status = d["status"].as_str().unwrap_or("");
        let mark = match status {
            "ready" => ok_mark(),
            "failed" => bad_mark(),
            _ => warn_mark(),
        };
        println!(
            "  {mark} {} {} {}",
            bold(d["name"].as_str().unwrap_or("")),
            dim(format!(
                "({}, {})",
                d["engine_name"].as_str().unwrap_or(""),
                d["task"].as_str().unwrap_or("")
            )),
            match status {
                "failed" => red(d["reason"].as_str().unwrap_or("failed")),
                s => s.to_string(),
            }
        );
        if st["participants"].is_number() {
            println!(
                "      {} chat slots · {} tokens each",
                d["plan"]["concurrency"], d["plan"]["context"]
            );
            if let Some(stages) = d["plan"]["stages"].as_array() {
                for stage in stages {
                    println!(
                        "      {} · layers {}–{} · {} weights · {} reserved",
                        stage["machine"].as_str().unwrap_or("?"),
                        stage["layers"][0],
                        stage["layers"][1].as_u64().unwrap_or(0).saturating_sub(1),
                        tendril_core::Bytes(stage["weight_bytes"].as_u64().unwrap_or(0)),
                        tendril_core::Bytes(stage["memory_needed"].as_u64().unwrap_or(0))
                    );
                }
            }
        }
        for r in d["roles"].as_array().cloned().unwrap_or_default() {
            let (done, total) = (
                r["done"].as_u64().unwrap_or(0),
                r["total"].as_u64().unwrap_or(0),
            );
            let prog = if total > 0 {
                format!(
                    " {}/{}",
                    tendril_core::Bytes(done),
                    tendril_core::Bytes(total)
                )
            } else {
                String::new()
            };
            println!(
                "      {} on {}: {}{}{}",
                r["id"].as_str().unwrap_or(""),
                r["machine_name"].as_str().unwrap_or(""),
                r["state"].as_str().unwrap_or(""),
                r["detail"]
                    .as_str()
                    .filter(|x| !x.is_empty())
                    .map(|x| format!(" · {x}"))
                    .unwrap_or_default(),
                prog
            );
        }
    }
    heading("Machines");
    let mut t = Table::new(&["NAME", "HARDWARE", "MEMORY FREE", "ENGINES", "LINK"]);
    for m in st["machines"].as_array().cloned().unwrap_or_default() {
        let engines: Vec<String> = m["engines"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter(|e| e["ready"] == json!(true))
            .map(|e| e["engine"].as_str().unwrap_or("").to_string())
            .collect();
        t.row(vec![
            bold(format!(
                "{}{}",
                m["name"].as_str().unwrap_or(""),
                if m["local"] == json!(true) {
                    " (server)"
                } else {
                    ""
                }
            )),
            format!(
                "{} · {}",
                m["chip"].as_str().unwrap_or(""),
                m["backend"].as_str().unwrap_or("")
            ),
            format!(
                "{} of {}",
                tendril_core::Bytes(m["free_memory"].as_u64().unwrap_or(0)),
                tendril_core::Bytes(m["usable_memory"].as_u64().unwrap_or(0))
            ),
            if is_guest {
                "llama.cpp".into()
            } else if engines.is_empty() {
                yellow("none")
            } else {
                engines.join(", ")
            },
            format!(
                "{}{}",
                m["connection"]
                    .as_str()
                    .map(|kind| format!("{kind} "))
                    .unwrap_or_default(),
                m["rtt_ms"]
                    .as_f64()
                    .map(tendril_core::units::fmt_ms)
                    .unwrap_or_else(|| dim("–"))
            ),
        ]);
    }
    t.print();
    println!();
    if let Some(command) = st["join"].as_str().filter(|s| !s.is_empty()) {
        println!("  {} {}", dim("Add a machine"), cyan(command));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn do_not_confirm_a_server_preview_that_ignored_the_layout() {
        let mut plan = json!({"layers":24, "stages":[
            {"key":"a", "layers":[0,19], "serves_api": true},
            {"key":"b", "layers":[19,24], "serves_api": false}
        ]});
        assert!(check_layout(&plan, Some(19), None).is_ok());
        assert!(check_layout(&plan, Some(20), None).is_err());
        assert!(check_layout(&plan, None, Some(1)).is_err());
        plan["stages"][1]["key"] = json!("a");
        assert!(check_layout(&plan, Some(19), None).is_err());
        plan["stages"][0]["device"] = json!("CUDA0");
        plan["stages"][1]["device"] = json!("CUDA1");
        assert!(check_layout(&plan, None, Some(1)).is_ok());
        assert!(check_layout(&plan, None, Some(2)).is_err());
        plan["stages"][1]["serves_api"] = json!(true);
        assert!(check_layout(&plan, None, Some(2)).is_err());
        plan["stages"][0]["layers"] = json!([0, 24]);
        plan["stages"][1]["layers"] = json!([0, 24]);
        assert!(check_layout(&plan, None, Some(2)).is_ok());
    }

    #[test]
    fn only_llama_replicas_get_a_fresh_chat_key() {
        let api = json!({"serves_api": true, "state": "ready"});
        let worker = json!({"serves_api": false, "state": "ready"});
        let st = json!({"deployments": [
            {"name": "split", "engine": "llama.cpp", "roles": [api, worker]},
            {"name": "lost", "engine": "llama.cpp", "roles": [api, {"serves_api": true, "state": "failed"}]},
            {"name": "exited", "engine": "llama.cpp", "roles": [api, {"serves_api": true, "state": "exited"}]},
            {"name": "starting", "engine": "llama.cpp", "roles": [api, {"serves_api": true, "state": "loading"}]},
            {"name": "other", "engine": "vllm", "roles": [api, api]},
            {"name": "replicated", "engine": "llama.cpp", "roles": [api, api]}
        ]});
        for model in ["missing", "split", "lost", "exited", "starting", "other"] {
            assert!(chat_cache_key(&st, model).is_none());
        }
        let key = chat_cache_key(&st, "replicated").unwrap();
        assert!((1..=256).contains(&key.len()));
        assert_ne!(key, chat_cache_key(&st, "replicated").unwrap());
    }
}

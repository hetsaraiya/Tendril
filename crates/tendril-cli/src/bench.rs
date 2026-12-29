//! `tendril bench`: a repeatable measurement protocol against a server.
//!
//! Sweeps prompt lengths and concurrency, measures time-to-first-token,
//! inter-token latency (with tail percentiles), per-request and aggregate
//! throughput, compares them with the planner's predictions, and shows where
//! each token's time goes stage by stage.

use crate::ui::{self, *};
use anyhow::{bail, Context, Result};
use clap::Args;
use futures::StreamExt;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tendril_core::units::fmt_ms;

#[derive(Args, Debug, Clone)]
pub struct BenchArgs {
    /// Model to benchmark (default: the server's first chat model).
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// Server to benchmark.
    #[arg(long, default_value = "http://127.0.0.1:8080", env = "TENDRIL_URL")]
    pub url: String,
    /// Concurrency levels, e.g. 1,2,4,8.
    #[arg(long, default_value = "1,2,4", value_delimiter = ',')]
    pub concurrency: Vec<usize>,
    /// Prompt lengths in tokens (approximate), e.g. 128,1024.
    #[arg(long, default_value = "128,1024", value_delimiter = ',')]
    pub prompt_tokens: Vec<usize>,
    /// Tokens generated per request.
    #[arg(long, default_value_t = 128)]
    pub output_tokens: usize,
    /// Repetitions of each configuration.
    #[arg(long, default_value_t = 3)]
    pub runs: usize,
    /// Write an HTML report here (default: tendril-bench-<time>.html).
    #[arg(long)]
    pub report: Option<std::path::PathBuf>,
    /// Skip the HTML report.
    #[arg(long)]
    pub no_report: bool,
    /// Print results as JSON.
    #[arg(long)]
    pub json: bool,
    /// Also run a multi-turn conversation of this many turns (shows prefix caching).
    #[arg(long, default_value_t = 0)]
    pub turns: usize,
    /// With --turns, rotate equally busy llama.cpp replicas while keeping prompt caching on.
    #[arg(long)]
    pub rotate_replicas: bool,
}

#[derive(Clone, Copy)]
enum Routing<'a> {
    Default,
    Rotating,
    Keyed(&'a str),
}

impl<'a> Routing<'a> {
    fn conversation(key: Option<&'a str>, rotate: bool) -> Result<Self> {
        match (key, rotate) {
            (Some(_), true) => Ok(Self::Rotating),
            (Some(key), false) => Ok(Self::Keyed(key)),
            (None, false) => Ok(Self::Default),
            (None, true) => bail!("--rotate-replicas needs multiple llama.cpp replicas"),
        }
    }

    fn apply(self, body: &mut Value) {
        if !matches!(self, Self::Default) {
            body["cache_prompt"] = json!(true);
        }
        if let Self::Keyed(key) = self {
            body["prompt_cache_key"] = json!(key);
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Rotating => "rotating",
            Self::Keyed(_) => "keyed",
        }
    }
}

#[derive(Serialize)]
pub(super) struct Turn {
    pub turn: usize,
    pub routing: &'static str,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

// Some servers send timings and OpenAI usage in separate SSE events.
// Retain the most recent counts and prefer an explicit cached_tokens, even zero.
#[derive(Default)]
struct Usage {
    prompt: usize,
    completion: usize,
    cached: Option<usize>,
    cache_n: usize,
}

impl Usage {
    fn record(&mut self, event: &Value) {
        let usage = &event["usage"];
        if let Some(n) = usage["prompt_tokens"].as_u64() {
            self.prompt = n as usize;
        }
        if let Some(n) = usage["completion_tokens"].as_u64() {
            self.completion = n as usize;
        }
        if let Some(n) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
            self.cached = Some(n as usize);
        }
        if let Some(n) = event["timings"]["cache_n"].as_u64() {
            self.cache_n = n as usize;
        }
    }

    fn cached_tokens(&self) -> usize {
        self.cached.unwrap_or(self.cache_n)
    }
}

#[derive(Clone, Debug, Serialize)]
struct Sample {
    prompt_tokens: usize,
    cached_tokens: usize,
    text: String,
    completion_tokens: usize,
    ttft_ms: f64,
    itl_ms: Vec<f64>,
    total_ms: f64,
    decode_tps: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Row {
    prompt_target: usize,
    prompt_tokens: usize,
    concurrency: usize,
    requests: usize,
    errors: usize,
    ttft_p50: f64,
    ttft_p95: f64,
    itl_p50: f64,
    itl_p95: f64,
    itl_p99: f64,
    itl_samples: usize,
    request_tps: f64,
    aggregate_tps: f64,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let i = ((v.len() as f64 - 1.0) * p).round() as usize;
    v[i.min(v.len() - 1)]
}

fn make_prompt(tokens: usize, salt: usize, words_per_token: f64) -> String {
    // Vary the start so prefix caches can't cheat.
    const WORDS: &[&str] = &[
        "the",
        "river",
        "carried",
        "light",
        "across",
        "quiet",
        "fields",
        "while",
        "engineers",
        "measured",
        "latency",
        "between",
        "machines",
        "and",
        "wrote",
        "notes",
        "about",
        "memory",
        "bandwidth",
        "pipelines",
        "gardens",
        "grow",
        "slowly",
        "under",
        "patient",
        "hands",
        "every",
        "morning",
        "brings",
        "numbers",
    ];
    let n = (tokens as f64 * words_per_token).max(4.0) as usize;
    let mut s = format!("Document {salt}: ");
    for i in 0..n {
        s.push_str(WORDS[(i * 7 + salt * 13) % WORDS.len()]);
        s.push(if i % 17 == 16 { '.' } else { ' ' });
    }
    s.push_str("\nSummarize the document above in detail.");
    s
}

async fn one(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    prompt: String,
    max: usize,
    seed: u64,
    routing: Routing<'_>,
) -> Result<Sample> {
    let mut body = json!({
        "model": model, "prompt": prompt, "max_tokens": max, "stream": true, "temperature": 0.7,
        "seed": seed, "ignore_eos": true, "stream_options": {"include_usage": true},
    });
    routing.apply(&mut body);
    let t0 = Instant::now();
    let resp = client
        .post(format!("{url}/v1/completions"))
        .json(&body)
        .send()
        .await?;
    if !resp.status().is_success() {
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        bail!(
            "{}",
            v["error"]["message"].as_str().unwrap_or("request failed")
        );
    }
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    let mut first: Option<f64> = None;
    let mut last = 0.0;
    let mut itl = Vec::new();
    let mut usage = Usage::default();
    let mut text = String::new();
    while let Some(chunk) = stream.next().await {
        // A network chunk can end in the middle of a UTF-8 character.
        buf.extend_from_slice(&chunk?);
        while let Some(i) = buf.iter().position(|b| *b == b'\n') {
            let bytes: Vec<_> = buf.drain(..=i).collect();
            let line = std::str::from_utf8(&bytes)?;
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(data)?;
            if let Some(e) = v.get("error") {
                bail!("{}", e["message"].as_str().unwrap_or("error"));
            }
            let now = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(t) = v["choices"][0]["text"].as_str() {
                text.push_str(t);
            }
            if v["choices"][0]["text"]
                .as_str()
                .is_some_and(|t| !t.is_empty())
            {
                match first {
                    None => first = Some(now),
                    Some(_) => itl.push(now - last),
                }
                last = now;
            }
            usage.record(&v);
        }
    }
    let total = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft = first.unwrap_or(total);
    let decode_ms = last - ttft;
    let decode_tps = if usage.completion > 1 && decode_ms > 0.0 {
        (usage.completion - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    // Chunks can merge several tokens; spread their gap evenly.
    let chunks = itl.len().max(1);
    let per = usage.completion.saturating_sub(1).max(chunks) as f64 / chunks as f64;
    let itl: Vec<f64> = itl.iter().map(|g| g / per).collect();
    Ok(Sample {
        prompt_tokens: usage.prompt,
        cached_tokens: usage.cached_tokens(),
        text,
        completion_tokens: usage.completion,
        ttft_ms: ttft,
        itl_ms: itl,
        total_ms: total,
        decode_tps,
    })
}

pub fn run(a: BenchArgs) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let url = a.url.trim_end_matches('/').to_string();
        bench(&a, &url).await
    })
}

async fn bench(a: &BenchArgs, url: &str) -> Result<()> {
    if a.rotate_replicas && a.turns == 0 {
        bail!("--rotate-replicas needs --turns greater than zero");
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()?;
    let status: Value = client
        .get(format!("{url}/api/status"))
        .send()
        .await
        .with_context(|| format!("no Tendril server at {url} — start one with `tendril serve`"))?
        .json()
        .await?;
    let deps = status["deployments"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let dep = deps
        .iter()
        .find(|d| match &a.model {
            Some(m) => d["name"] == json!(m),
            None => d["task"] == json!("chat"),
        })
        .cloned()
        .with_context(|| match &a.model {
            Some(m) => format!("the server has no model named {m}"),
            None => "the server has no chat model loaded".into(),
        })?;
    if dep["status"] != "ready" {
        bail!("{} is not ready ({})", dep["name"], dep["status"]);
    }
    let model = dep["name"].as_str().unwrap_or("?").to_string();
    let key = crate::client::chat_cache_key(&status, &model);
    let routing = Routing::conversation(key.as_deref(), a.rotate_replicas)?;
    let p = &dep["plan"];
    let label = format!(
        "{} on {}",
        dep["engine_name"].as_str().unwrap_or(""),
        p["stages"]
            .as_array()
            .map(|st| st
                .iter()
                .filter_map(|s| s["machine"].as_str())
                .collect::<Vec<_>>()
                .join(if key.is_some() { " + " } else { " → " }))
            .unwrap_or_default()
    );
    let plan =
        json!({"label": label, "tokens_per_sec": p["tokens_per_sec"], "ttft_ms": p["ttft_ms"]});
    if !a.json {
        println!();
        println!("{} {}", bold("Tendril bench ·"), bold(cyan(&model)));
        let predicted = match (plan["tokens_per_sec"].as_f64(), plan["ttft_ms"].as_f64()) {
            (Some(speed), Some(first)) => format!(
                "{speed:.1} tok/s per conversation · first token ~{}",
                fmt_ms(first)
            ),
            (Some(speed), None) => format!("{speed:.1} tok/s per conversation"),
            _ => "Unavailable for this layout".to_string(),
        };
        ui::kv(&[
            ("Plan", plan["label"].as_str().unwrap_or("?").to_string()),
            ("Predicted", predicted),
            ("Protocol", format!("prompts {:?} tokens × concurrency {:?} × {} runs · {} output tokens each (EOS ignored)", a.prompt_tokens, a.concurrency, a.runs, a.output_tokens)),
        ]);
        println!();
        print!("  {} warming up… ", dim("·"));
    }
    // Roughly 0.75 words per token for English text.
    let wpt = 0.75;
    one(
        &client,
        url,
        &model,
        make_prompt(32, 999, wpt),
        8,
        1,
        Routing::Default,
    )
    .await
    .context("warm-up request failed")?;
    if !a.json {
        println!("{}", ok_mark());
    }
    let mut rows = Vec::new();
    let mut all_samples = Vec::new();
    let mut salt = 0usize;
    for &p in &a.prompt_tokens {
        for &c in &a.concurrency {
            let mut samples = Vec::new();
            let mut errors = 0;
            let mut agg = Vec::new();
            for _ in 0..a.runs {
                let t0 = Instant::now();
                let futs: Vec<_> = (0..c)
                    .map(|_| {
                        salt += 1;
                        one(
                            &client,
                            url,
                            &model,
                            make_prompt(p, salt, wpt),
                            a.output_tokens,
                            salt as u64,
                            Routing::Default,
                        )
                    })
                    .collect();
                let res = futures::future::join_all(futs).await;
                let wall = t0.elapsed().as_secs_f64();
                let mut toks = 0;
                for r in res {
                    match r {
                        Ok(s) => {
                            toks += s.completion_tokens;
                            samples.push(s);
                        }
                        Err(e) => {
                            errors += 1;
                            if !a.json {
                                println!("  {} {e:#}", bad_mark());
                            }
                        }
                    }
                }
                agg.push(toks as f64 / wall);
            }
            let mut ttft: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
            let mut itl: Vec<f64> = samples
                .iter()
                .flat_map(|s| s.itl_ms.iter().copied())
                .collect();
            let req_tps =
                samples.iter().map(|s| s.decode_tps).sum::<f64>() / samples.len().max(1) as f64;
            let row = Row {
                prompt_target: p,
                prompt_tokens: samples.iter().map(|s| s.prompt_tokens).sum::<usize>()
                    / samples.len().max(1),
                concurrency: c,
                requests: samples.len(),
                errors,
                ttft_p50: pct(&mut ttft, 0.5),
                ttft_p95: pct(&mut ttft, 0.95),
                itl_p50: pct(&mut itl, 0.5),
                itl_p95: pct(&mut itl, 0.95),
                itl_p99: pct(&mut itl, 0.99),
                itl_samples: itl.len(),
                request_tps: req_tps,
                aggregate_tps: agg.iter().sum::<f64>() / agg.len().max(1) as f64,
            };
            if !a.json {
                println!(
                    "  {} prompt ~{:>5} tok · concurrency {:>2} · {:>6.1} tok/s total · {:>6.1} tok/s each · first token {}",
                    ok_mark(),
                    row.prompt_tokens,
                    c,
                    row.aggregate_tps,
                    row.request_tps,
                    fmt_ms(row.ttft_p50)
                );
            }
            all_samples.extend(samples);
            rows.push(row);
        }
    }
    let mut conversation = Vec::new();
    if a.turns > 0 {
        if !a.json {
            heading(&format!(
                "Multi-turn conversation · {} routing",
                routing.label()
            ));
        }
        let mut history = make_prompt(a.prompt_tokens.first().copied().unwrap_or(256), 4242, wpt);
        for turn in 1..=a.turns {
            let s = one(
                &client,
                url,
                &model,
                history.clone(),
                a.output_tokens,
                7 + turn as u64,
                routing,
            )
            .await?;
            if !a.json {
                println!(
                    "  {} turn {turn} · prompt {:>5} tok · {:>5} reused from cache · first token {} · total {}",
                    ok_mark(),
                    s.prompt_tokens,
                    s.cached_tokens,
                    fmt_ms(s.ttft_ms),
                    fmt_ms(s.total_ms)
                );
            }
            history.push_str(&s.text);
            history.push_str(&format!(
                "\nUser: tell me more about part {turn}.\nAssistant:"
            ));
            conversation.push(Turn {
                turn,
                routing: routing.label(),
                prompt_tokens: s.prompt_tokens,
                cached_tokens: s.cached_tokens,
                completion_tokens: s.completion_tokens,
                ttft_ms: s.ttft_ms,
                total_ms: s.total_ms,
            });
        }
    }
    let tel = Value::Null;

    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"model": model, "plan": plan, "rows": rows, "telemetry": tel, "conversation": conversation})
            )?
        );
        return Ok(());
    }

    heading("Results");
    let mut t = Table::new(&[
        "PROMPT",
        "CONC",
        "REQS",
        "FIRST TOKEN p50/p95",
        "INTER-TOKEN p50/p95/p99",
        "TOK/S EACH",
        "TOK/S TOTAL",
        "ERR",
    ])
    .right(&[0, 1, 2, 3, 4, 5, 6, 7]);
    for r in &rows {
        t.row(vec![
            r.prompt_tokens.to_string(),
            r.concurrency.to_string(),
            r.requests.to_string(),
            format!("{} / {}", fmt_ms(r.ttft_p50), fmt_ms(r.ttft_p95)),
            format!(
                "{} / {} / {}",
                fmt_ms(r.itl_p50),
                fmt_ms(r.itl_p95),
                fmt_ms(r.itl_p99)
            ),
            format!("{:.1}", r.request_tps),
            bold(format!("{:.1}", r.aggregate_tps)),
            if r.errors > 0 {
                red(r.errors)
            } else {
                dim("0")
            },
        ]);
    }
    t.print();
    println!("  {}", dim("p99 needs many samples to be meaningful; raise --runs or --output-tokens for tighter tails."));

    // Prediction vs measurement.
    let pred_tps = plan["tokens_per_sec"].as_f64().unwrap_or(0.0);
    if let (Some(r1), true) = (rows.iter().find(|r| r.concurrency == 1), pred_tps > 0.0) {
        heading("Planner prediction vs measured");
        let err = (pred_tps - r1.request_tps) / r1.request_tps.max(1e-9) * 100.0;
        ui::kv(&[(
            "Decode speed",
            format!(
                "predicted {:.1} tok/s · measured {:.1} tok/s ({:+.0}%)",
                pred_tps, r1.request_tps, err
            ),
        )]);
    }
    if tel.is_object() {
        heading("Where each token's time goes (server telemetry)");
        let mut t =
            Table::new(&["STAGE", "PREDICTED", "MEASURED COMPUTE", "QUEUED"]).right(&[1, 2, 3]);
        for s in tel["stages"].as_array().cloned().unwrap_or_default() {
            t.row(vec![
                s["node"].as_str().unwrap_or("").to_string(),
                fmt_ms(s["predicted_ms"].as_f64().unwrap_or(0.0)),
                fmt_ms(s["compute_ms"].as_f64().unwrap_or(0.0)),
                fmt_ms(s["queue_ms"].as_f64().unwrap_or(0.0)),
                format!("{:.1}", s["batch"].as_f64().unwrap_or(1.0)),
            ]);
        }
        t.row(vec![
            "network + scheduling".into(),
            fmt_ms(tel["predicted_network_ms"].as_f64().unwrap_or(0.0)),
            fmt_ms(tel["transfer_ms"].as_f64().unwrap_or(0.0)),
            String::new(),
        ]);
        t.row(vec![
            bold("per token"),
            bold(fmt_ms(tel["predicted_step_ms"].as_f64().unwrap_or(0.0))),
            bold(fmt_ms(tel["step_ms"].as_f64().unwrap_or(0.0))),
            String::new(),
        ]);
        t.print();
        println!("  {}", dim("The server feeds these measurements back into future plans (see `Calibrated:` events)."));
    }
    if !a.no_report {
        let path = a.report.clone().unwrap_or_else(|| {
            std::path::PathBuf::from(format!("tendril-bench-{}.html", chrono_stamp()))
        });
        std::fs::write(
            &path,
            crate::bench_report::html(
                &model,
                &plan,
                &rows,
                &tel,
                &all_samples_itl(&all_samples),
                &conversation,
            ),
        )?;
        println!();
        println!("{} Report: {}", ok_mark(), bold(path.display()));
    }
    Ok(())
}

fn all_samples_itl(s: &[Sample]) -> Vec<f64> {
    s.iter().flat_map(|x| x.itl_ms.iter().copied()).collect()
}

fn chrono_stamp() -> String {
    tendril_cluster::machine::clock().replace(':', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_control_changes_only_the_replica_hint() {
        let mut independent = json!({"model": "m"});
        Routing::conversation(None, false)
            .unwrap()
            .apply(&mut independent);
        assert_eq!(independent, json!({"model": "m"}));
        assert!(Routing::conversation(None, true).is_err());

        let mut rotating = independent.clone();
        Routing::conversation(Some("hint"), true)
            .unwrap()
            .apply(&mut rotating);
        assert_eq!(rotating, json!({"model": "m", "cache_prompt": true}));
        let keyed = Routing::conversation(Some("hint"), false).unwrap();
        for _ in 0..2 {
            let mut body = independent.clone();
            keyed.apply(&mut body);
            assert_eq!(
                body.as_object_mut().unwrap().remove("prompt_cache_key"),
                Some(json!("hint"))
            );
            assert_eq!(body, rotating);
        }
    }

    #[test]
    fn streamed_cache_counters_can_arrive_separately() {
        let mut usage = Usage::default();
        usage.record(&json!({"timings":{"cache_n":42}}));
        usage.record(&json!({"usage":{"prompt_tokens":64, "completion_tokens":8}}));
        usage.record(&json!({"usage":null}));
        assert_eq!(
            (usage.prompt, usage.completion, usage.cached_tokens()),
            (64, 8, 42)
        );
        usage.record(&json!({"usage":{"prompt_tokens_details":{"cached_tokens":0}}}));
        usage.record(&json!({"timings":{"cache_n":5}}));
        assert_eq!(
            (usage.prompt, usage.completion, usage.cached_tokens()),
            (64, 8, 0)
        );
    }

    #[test]
    fn reports_show_turns_without_keys_or_missing_predictions() {
        let route = Routing::Keyed("private-hint");
        let turns = [Turn {
            turn: 1,
            routing: route.label(),
            prompt_tokens: 150,
            cached_tokens: 93,
            completion_tokens: 6,
            ttft_ms: 7.0,
            total_ms: 23.0,
        }];
        let plan = json!({"label":"GPU <1> + GPU <2>", "tokens_per_sec":null});
        let html = crate::bench_report::html("chat", &plan, &[], &Value::Null, &[], &turns);
        assert!(html.contains("keyed routing"));
        assert!(html.contains("<td>93</td>"));
        assert!(html.contains("GPU &lt;1&gt;"));
        assert!(!html.contains("predicted 0.0"));
        assert!(!html.contains("private-hint"));
        assert!(!json!(turns).to_string().contains("private-hint"));
        let plan = json!({"tokens_per_sec": 15.5});
        let html = crate::bench_report::html("chat", &plan, &[], &Value::Null, &[], &[]);
        assert!(!html.contains("Multi-turn"));
        assert!(html.contains("predicted 15.5"));
    }
}

//! tendril — plan and run LLMs across the machines you already have.

mod bench;
mod bench_report;
mod catalog;
mod client;
mod common;
mod doctor;
mod engines;
mod fit;
mod inspect;
mod node;
mod plan;
mod prefetch;
mod serve;
mod setup;
mod ui;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "tendril",
    version,
    about = "Run any model across the machines you already have, with the inference engine you choose",
    long_about = "Tendril finds your machines, plans where a model goes, starts the inference engine you \
                  pick (llama.cpp, vLLM, SGLang, Ollama, MLX, exo, ComfyUI, stable-diffusion.cpp, \
                  whisper.cpp) on them, encrypts the traffic between them and serves one \
                  OpenAI-compatible API.",
    after_help = "Examples:\n  \
        tendril serve --friends 3 --max-memory 8GiB model.gguf   share one model over the internet\n  \
        tendril join --invite --max-memory 16GiB                 join and chat from your machine\n  \
        tendril engines                                which engines this machine has, and how to add one\n  \
        tendril serve                                  open a cluster; other machines can join\n  \
        tendril join --token XXXX-XXXX-XXXX-XXXX      (on another machine) contribute it\n  \
        tendril load Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --engine llama.cpp\n  \
        tendril load llama3.2:3b --engine ollama\n  \
        tendril load stabilityai/sdxl-turbo/sd_xl_turbo_1.0_fp16.safetensors --engine sd.cpp\n  \
        tendril chat\n  \
        tendril plan gemma-2-9b --node air=m4:16 --node mini=m5:16 --link thunderbolt\n  \
        tendril doctor"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Install and verify the per-user llama.cpp build for friends mode.
    Setup(setup::Args),
    /// Cache large tensors for a friend's planned blocks before joining.
    Prefetch(prefetch::Args),
    /// Inference engines: which this machine has, and how to install the others.
    Engines(engines::EnginesArgs),
    /// Open a cluster on this machine; others join; dashboard + OpenAI API.
    Serve(serve::ServeArgs),
    /// Contribute this machine to a `tendril serve` cluster.
    Join(serve::JoinArgs),
    /// List Tendril clusters on the local network.
    Discover(serve::DiscoverArgs),
    /// Load a model on a running cluster with an engine (shows the plan first).
    Load(client::LoadArgs),
    /// Stop a model and free the participants' reservations.
    Unload(client::UnloadArgs),
    /// Chat with a running server from the terminal.
    Chat(client::ChatArgs),
    /// Show a running server's machines, plan and traffic.
    Status(client::StatusArgs),
    /// Measure a running server: latency and throughput under load.
    Bench(bench::BenchArgs),
    /// Decide how to run a model on your machines, and explain why.
    Plan(plan::PlanArgs),
    /// "Can I run it?" matrix across quantizations and context lengths.
    Fit(fit::FitArgs),
    /// Show what a model contains without downloading its weights.
    Inspect(inspect::InspectArgs),
    /// Show this machine's hardware as the planner sees it.
    Node(node::NodeArgs),
    /// Check this machine's setup and suggest fixes.
    Doctor,
    /// List models Tendril knows offline.
    Models(catalog::ModelsArgs),
    /// List hardware presets usable with --node.
    Hardware,
}

fn main() {
    // Behave like a normal Unix tool when piped into `head`.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    if std::env::var("RUST_LOG").is_ok() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .try_init();
    }
    let r = match cli.cmd {
        Cmd::Setup(a) => setup::run(a),
        Cmd::Prefetch(a) => prefetch::run(a),
        Cmd::Engines(a) => engines::run(a),
        Cmd::Serve(a) => serve::serve(a),
        Cmd::Join(a) => serve::join(a),
        Cmd::Discover(a) => serve::discover_cmd(a),
        Cmd::Load(a) => client::load(a),
        Cmd::Unload(a) => client::unload(a),
        Cmd::Chat(a) => client::chat(a),
        Cmd::Status(a) => client::status(a),
        Cmd::Bench(a) => bench::run(a),
        Cmd::Plan(a) => plan::run(a),
        Cmd::Fit(a) => fit::run(a),
        Cmd::Inspect(a) => inspect::run(a),
        Cmd::Node(a) => node::run(a),
        Cmd::Doctor => doctor::run(),
        Cmd::Models(a) => catalog::models(a),
        Cmd::Hardware => catalog::hardware(),
    };
    if let Err(e) = r {
        eprintln!("{} {}", ui::red("error:"), e);
        for cause in e.chain().skip(1) {
            eprintln!("  {} {}", ui::dim("caused by:"), cause);
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn wan_compilation_and_host_selection_are_independent_opt_ins() {
        let Cmd::Setup(s) = Cli::try_parse_from(["tendril", "setup"]).unwrap().cmd else {
            unreachable!()
        };
        assert!(!s.wan);
        assert!(Cli::try_parse_from(["tendril", "setup", "--llama-source", "src"]).is_err());
        assert!(
            Cli::try_parse_from(["tendril", "setup", "--wan", "--llama-source", "src"]).is_ok()
        );
        assert!(Cli::try_parse_from(["tendril", "serve", "--wan"]).is_err());
        assert!(Cli::try_parse_from(["tendril", "join", "--invite", "--wan"]).is_err());
        let Cmd::Serve(s) = Cli::try_parse_from(["tendril", "serve", "--friends", "3", "--wan"])
            .unwrap()
            .cmd
        else {
            unreachable!()
        };
        assert!(s.wan);
    }

    #[test]
    fn members_can_opt_into_the_wan_cache_only_with_a_pinned_source() {
        let source = "org/name/model.gguf@1234567890123456789012345678901234567890";
        for args in [
            vec!["plan", "model.gguf", "--friends", "--wan"],
            vec!["join", "--invite", "--wan", "--prefetch", source],
            vec![
                "prefetch",
                "--wan",
                source,
                "--layers",
                "0-40",
                "--max-cache",
                "13GiB",
            ],
        ] {
            Cli::try_parse_from(std::iter::once("tendril").chain(args)).unwrap();
        }
        assert!(Cli::try_parse_from(["tendril", "plan", "model.gguf", "--wan"]).is_err());
        assert!(Cli::try_parse_from(["tendril", "join", "--wan", "--prefetch", source]).is_err());
    }

    #[test]
    fn shared_defaults_do_not_change_ordinary_plans_or_lan_bindings() {
        for shared in [false, true] {
            let mut args = vec!["tendril", "plan", "model.gguf"];
            if shared {
                args.push("--friends");
            }
            let Cmd::Plan(p) = Cli::try_parse_from(args).unwrap().cmd else {
                unreachable!()
            };
            assert_eq!(p.work.context, if shared { "2048" } else { "8k" });
            let mut args = vec!["tendril", "serve"];
            if shared {
                args.extend(["--friends", "3"]);
            }
            let Cmd::Serve(s) = Cli::try_parse_from(args).unwrap().cmd else {
                unreachable!()
            };
            assert_eq!(s.host, if shared { "127.0.0.1" } else { "0.0.0.0" });
            assert_eq!(s.context, if shared { "2048" } else { "8k" });
        }
    }

    #[test]
    fn recovery_needs_a_group_and_resumable_joins_need_a_name() {
        assert!(Cli::try_parse_from(["tendril", "serve", "--auto-recover"]).is_err());
        let Cmd::Serve(s) = Cli::try_parse_from([
            "tendril",
            "serve",
            "--friends",
            "3",
            "--auto-recover",
            "model.gguf",
        ])
        .unwrap()
        .cmd
        else {
            unreachable!()
        };
        assert!(s.auto_recover);
        assert!(Cli::try_parse_from(["tendril", "join", "--resume", "--invite"]).is_err());
        assert!(Cli::try_parse_from([
            "tendril", "join", "--resume", "--name", "east", "--token", "lan",
        ])
        .is_err());
        let Cmd::Join(j) =
            Cli::try_parse_from(["tendril", "join", "--resume", "--name", "east", "--invite"])
                .unwrap()
                .cmd
        else {
            unreachable!()
        };
        assert!(j.resume);
    }

    #[test]
    fn shared_flags_cannot_select_multiple_replicas_or_overlap_lan_controls() {
        assert!(
            Cli::try_parse_from(["tendril", "serve", "--friends", "3", "--replicas", "2"]).is_err()
        );
        assert!(Cli::try_parse_from(["tendril", "join", "--invite", "--token", "LAN"]).is_err());
        assert!(
            Cli::try_parse_from(["tendril", "serve", "--text-only", "--friends", "3"]).is_err()
        );
        assert!(Cli::try_parse_from([
            "tendril",
            "serve",
            "--text-only",
            "--friends",
            "3",
            "m.gguf"
        ])
        .is_ok());
    }
}

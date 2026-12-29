//! Install the same RPC protocol on every participant, with a native
//! llama.cpp backend for each machine. No root, system PATH or daemon.
use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use tendril_engines::engines::llamacpp;
use tendril_engines::HostFacts;

pub(crate) mod wan;

#[derive(clap::Args)]
pub struct Args {
    /// Also build an isolated, experimental RPC client for the friends host.
    #[arg(long)]
    pub wan: bool,
    /// Use an existing llama.cpp Git repository containing b13733 instead of cloning it.
    #[arg(long, value_name = "PATH", requires = "wan")]
    pub llama_source: Option<std::path::PathBuf>,
}

struct Package {
    name: &'static str,
    sha256: &'static str,
}

// Digests from https://github.com/ggml-org/llama.cpp/releases/tag/b13733
// CUDA runtimes are taken from the same release and unpacked next to the
// executables. The GPU driver is always supplied by the owner of the machine.
fn packages(host: &HostFacts) -> Result<Vec<Package>> {
    let files = match (host.os.as_str(), host.arch.as_str(), host.nvidia_gpus > 0) {
        ("macos", "aarch64", _) => vec![Package {
            name: "llama-b13733-bin-macos-arm64.tar.gz",
            sha256: "e7a93db6f52dbf89dfb17ea6eafcf74727b31a7fde5b7f3aece06a0ed54e5aa5",
        }],
        ("linux", "x86_64", true) => vec![
            Package {
                name: "llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz",
                sha256: "ccebdd36df9ed0b3c951e952474daa7aadeeba719cc0a0adddbddec388febb65",
            },
            Package {
                name: "cudart-llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz",
                sha256: "8149bea5c8a85604f4eb77ff71c3afdca4bf19a788752720bf1722782467c255",
            },
        ],
        ("linux", "aarch64", true) => vec![
            Package {
                name: "llama-b13733-bin-ubuntu-cuda-13.5-arm64.tar.gz",
                sha256: "d99090dd2a30668852dc7af71575c31c776f2264bf84df4b5246d897e630b074",
            },
            Package {
                name: "cudart-llama-b13733-bin-ubuntu-cuda-13.5-arm64.tar.gz",
                sha256: "12ad18c389ea5fc1e7a7354a4a959841b9334ecac9f572dfd04375020a931365",
            },
        ],
        ("linux", "x86_64", false) => vec![Package {
            name: "llama-b13733-bin-ubuntu-x64.tar.gz",
            sha256: "c802158d8e14a35c5ea9283627ffef40bcbcb52e5bb67a0584050f3eaa81877e",
        }],
        ("linux", "aarch64", false) => vec![Package {
            name: "llama-b13733-bin-ubuntu-arm64.tar.gz",
            sha256: "ea5b33178bb3c26135c95811ef0563c59d80ec966d7ec4cbed59c20e4711b197",
        }],
        _ => bail!("install llama.cpp b13733 with GGML_RPC=ON and add llama-server and ggml-rpc-server to PATH"),
    };
    Ok(files)
}

fn download(dir: &Path, staging: &Path, p: &Package) -> Result<()> {
    let url = format!(
        "https://github.com/ggml-org/llama.cpp/releases/download/b13733/{}",
        p.name
    );
    println!("Downloading and verifying {}", p.name);
    let mut response = reqwest::blocking::Client::builder()
        .https_only(true)
        .timeout(std::time::Duration::from_secs(1800))
        .build()?
        .get(url)
        .send()?
        .error_for_status()?
        .take((700 << 20) + 1);
    let archive = dir.join(p.name);
    let mut file = std::fs::File::create_new(&archive)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 256 << 10];
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
    }
    drop(file);
    ensure!(
        format!("{:x}", hash.finalize()) == p.sha256,
        "checksum mismatch for {}. Refusing to extract",
        p.name
    );
    let status = Command::new("tar")
        .env_remove("TAR_OPTIONS")
        .arg("-xzf")
        .arg(archive)
        .arg("--strip-components=1")
        .arg("-C")
        .arg(staging)
        .status()
        .context("extracting the verified archive requires tar")?;
    ensure!(status.success(), "could not extract {}", p.name);
    Ok(())
}

fn verify(dir: &Path, host: &HostFacts) -> Result<()> {
    verify_programs(
        &dir.join("llama-server"),
        &dir.join("ggml-rpc-server"),
        host,
    )
}

fn verify_programs(server: &Path, rpc: &Path, host: &HostFacts) -> Result<()> {
    let probe = |path: &Path, arg: &str| -> Result<String> {
        let name = path.display();
        let output = Command::new(path)
            .arg(arg)
            .output()
            .with_context(|| format!("checking {name}"))?;
        let mut info = String::from_utf8_lossy(&output.stdout).into_owned();
        info.push_str(&String::from_utf8_lossy(&output.stderr));
        ensure!(output.status.success(), "{name} {arg} failed. {info}");
        Ok(info)
    };
    ensure!(
        probe(server, "--help")?.contains("--rpc ") && probe(rpc, "--help")?.contains("--cache"),
        "engine lacks RPC support"
    );
    let devices = probe(server, "--list-devices")?;
    if host.nvidia_gpus > 0 {
        ensure!(
            devices.contains("CUDA0:"),
            "CUDA unavailable. Check your NVIDIA driver. {devices}"
        );
    }
    if host.apple_silicon {
        ensure!(
            devices.contains("MTL0:") || devices.contains("Metal"),
            "Metal unavailable. {devices}"
        );
    }
    println!("{}", devices.trim());
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let host = HostFacts::this_machine();
    let files = packages(&host)?;
    let dest = llamacpp::friends_directory().context("no per-user data directory")?;
    if dest.exists() {
        verify(&dest, &host)?;
    } else {
        let parent = dest
            .parent()
            .context("no parent for the install directory")?;
        std::fs::create_dir_all(parent)?;
        let temp = tempfile::tempdir_in(parent)?;
        let staging = temp.path().join("engine");
        std::fs::create_dir(&staging)?;
        for file in &files {
            download(temp.path(), &staging, file)?;
        }
        verify(&staging, &host)?;
        std::fs::rename(&staging, &dest)?;
    }
    println!(
        "Friends mode is ready · llama.cpp b13733 · {}",
        dest.display()
    );
    if args.wan {
        wan::install(&dest, &host, args.llama_source.as_deref())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_engine_packages_for_apple_silicon_and_nvidia() {
        for (os, arch, devices, tag) in [
            ("macos", "aarch64", 0, "macos-arm64"),
            ("linux", "x86_64", 1, "cuda-12.8-x64"),
            ("linux", "aarch64", 1, "cuda-13.5-arm64"),
        ] {
            let host = HostFacts {
                os: os.into(),
                arch: arch.into(),
                nvidia_gpus: devices,
                apple_silicon: os == "macos",
            };
            let pkgs = packages(&host).unwrap();
            assert_eq!(pkgs.len(), if devices == 0 { 1 } else { 2 });
            for file in pkgs {
                assert!(file.name.contains(tag));
                assert_eq!(file.sha256.len(), 64);
            }
        }
    }
}

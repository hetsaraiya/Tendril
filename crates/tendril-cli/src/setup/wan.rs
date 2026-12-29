//! Keep the optional RPC client separate from the pinned release. Workers
//! always use their own stock RPC server, even after installing this client.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tendril_engines::engines::llamacpp;
use tendril_engines::HostFacts;

const LICENSE: &[u8] = include_bytes!("../../../../tools/llama_rpc/LICENSE-ggml");
const INPUTS: &[(&str, &[u8])] = &[
    (
        "build.sh",
        include_bytes!("../../../../tools/llama_rpc/build.sh"),
    ),
    (
        "ggml-rpc-b13733.patch",
        include_bytes!("../../../../tools/llama_rpc/ggml-rpc-b13733.patch"),
    ),
    (
        "ggml-rpc-b13733-wan.patch",
        include_bytes!("../../../../tools/llama_rpc/ggml-rpc-b13733-wan.patch"),
    ),
    ("LICENSE-ggml", LICENSE),
];

// Use a private search path only for the engine process. For example,
// a release already on LD_LIBRARY_PATH must not shadow the patched library.
const LAUNCH: &str = r#"#!/bin/sh
set -eu
dir=${0%/*}
case "$(uname -s)" in
  Darwin) export DYLD_LIBRARY_PATH="$dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" ;;
  *) export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
exec "$dir/llama-server" "$@"
"#;

fn libraries() -> [&'static str; 2] {
    if cfg!(target_os = "macos") {
        ["libggml-rpc.1.dylib", "libllama.1.dylib"]
    } else {
        ["libggml-rpc.so", "libllama.so.1"]
    }
}

fn directory(release: &Path) -> PathBuf {
    // A checkout with changed patches must never silently reuse an old build.
    let mut hash = Sha256::new();
    hash.update(LAUNCH);
    for (name, bytes) in INPUTS {
        hash.update(name);
        hash.update(bytes);
    }
    let tag = format!("{:x}", hash.finalize());
    release.with_file_name(format!("llama-b13733-wan-{}", &tag[..16]))
}

fn launcher(dir: &Path) -> Result<PathBuf> {
    let entry = dir.join("run-server");
    ensure!(
        entry.is_file()
            && dir.join("llama-server").is_file()
            && libraries().iter().all(|lib| dir.join(lib).is_file()),
        "the matching WAN client is missing. Run tendril setup --wan or omit --wan"
    );
    Ok(entry)
}

pub(crate) fn server() -> Result<PathBuf> {
    launcher(&directory(
        &llamacpp::friends_directory().context("no per-user data directory")?,
    ))
}

fn assemble(release: &Path, built: &Path, dest: &Path) -> Result<()> {
    let release = release.canonicalize()?;
    ensure!(
        std::env::join_paths([dest]).is_ok(),
        "unsupported library path"
    );
    fs::create_dir(dest)?;
    // llama.cpp discovers backends relative to the real executable, so
    // a symlink to llama-server would select the release RPC plugin.
    fs::copy(release.join("llama-server"), dest.join("llama-server"))?;
    for lib in libraries() {
        ensure!(release.join(lib).is_file(), "missing b13733 library {lib}");
        fs::copy(built.join(lib), dest.join(lib))?;
    }
    for item in fs::read_dir(release)? {
        let item = item?;
        let name = item.file_name();
        let file = name.to_string_lossy();
        if libraries().contains(&file.as_ref())
            || !item.path().is_file()
            || !(file.contains(".so") || file.ends_with(".dylib"))
        {
            continue;
        }
        // Share large CUDA libraries without writing through any release link.
        #[cfg(unix)]
        std::os::unix::fs::symlink(item.path(), dest.join(&name))?;
        #[cfg(not(unix))]
        fs::copy(item.path(), dest.join(&name))?;
    }
    fs::write(dest.join("LICENSE-ggml"), LICENSE)?;
    let entry = dest.join("run-server");
    fs::write(&entry, LAUNCH)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(entry, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

pub(super) fn install(release: &Path, host: &HostFacts, source: Option<&Path>) -> Result<()> {
    let dest = directory(release);
    let verify = |dir: &Path| {
        super::verify_programs(&launcher(dir)?, &release.join("ggml-rpc-server"), host)
    };
    if dest.exists() {
        verify(&dest)?;
    } else {
        let temp = tempfile::tempdir_in(dest.parent().context("missing install parent")?)?;
        let work = temp.path();
        for (name, bytes) in INPUTS {
            fs::write(work.join(name), bytes)?;
        }
        let repo = work.join("llama.cpp");
        if source.is_none() {
            println!("Fetching llama.cpp b13733 for the host client");
            let status = Command::new("git")
                .args([
                    "clone",
                    "--no-checkout",
                    "--depth",
                    "1",
                    "--branch",
                    "b13733",
                    "https://github.com/ggml-org/llama.cpp.git",
                ])
                .arg(&repo)
                .env("GIT_TERMINAL_PROMPT", "0")
                .status()
                .context("running git")?;
            ensure!(
                status.success(),
                "could not fetch b13733. Try --llama-source PATH"
            );
        }
        println!("Building the experimental WAN client");
        let build = work.join("compare");
        let status = Command::new("bash")
            .arg(work.join("build.sh"))
            .arg("--wan-only")
            .arg(source.unwrap_or(&repo))
            .arg(&build)
            .env_remove("TAR_OPTIONS")
            .env_remove("BASH_ENV")
            .status()
            .context("running the WAN build script")?;
        ensure!(
            status.success(),
            "WAN build failed. Check the b13733 commit, Git, CMake, Ninja, patch and C++ compiler"
        );
        let staging = work.join("engine");
        assemble(release, &build.join("wan"), &staging)?;
        verify(&staging)?;
        fs::rename(staging, &dest)?;
    }
    println!(
        "WAN client ready at {} · add --wan to tendril serve --friends",
        dest.display()
    );
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};

    #[test]
    fn isolated_client_preserves_stock_links_and_forwards_arguments() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let release = temp.path().join("release with spaces");
        let built = temp.path().join("built");
        let dest = directory(&release);
        fs::create_dir(&release)?;
        fs::create_dir(&built)?;
        let exe = release.join("llama-server");
        fs::write(&exe, "#!/bin/sh\nprintf '%s\\n' \"$0\" \"$@\"\n")?;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
        fs::write(release.join("ggml-rpc-server"), "worker")?;
        fs::write(release.join("base.so"), "shared")?;
        fs::write(release.join("versioned"), "stock")?;
        for name in libraries() {
            symlink("versioned", release.join(name))?;
            fs::write(built.join(name), "patched")?;
        }
        assert!(launcher(&dest).is_err());
        assemble(&release, &built, &dest)?;
        assert!(assemble(&release, &built, &dest).is_err());
        assert!(!dest.join("ggml-rpc-server").exists());
        assert_eq!(fs::read_to_string(dest.join("base.so"))?, "shared");
        for name in libraries() {
            assert_eq!(fs::read_to_string(release.join(name))?, "stock");
            assert_eq!(fs::read_to_string(dest.join(name))?, "patched");
        }
        let output = Command::new(launcher(&dest)?)
            .args(["-m", "a $model.gguf"])
            .output()?;
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout)?,
            format!("{}/llama-server\n-m\na $model.gguf\n", dest.display())
        );
        fs::remove_file(dest.join(libraries()[0]))?;
        assert!(launcher(&dest).is_err());
        Ok(())
    }
}

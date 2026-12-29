//! Keep the tensor locations for each pinned shard across joins. Members
//! still apply their current layer range, policy and budget, and verify
//! each file in the RPC cache before reporting a hit.

use super::retry;
use anyhow::Result;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;
use tempfile::NamedTempFile;
use tendril_core::model::gguf::GgufTensor;
use tendril_engines::hf;

// A large or unwritable directory can always be fetched again. Never
// cache the tokenizer, general metadata or any model weights here.
const MAX_BYTES: usize = 16 << 20;
pub(super) const CACHE_DIR: &str = "prefetch-headers-v1";

#[derive(Serialize, Deserialize)]
pub(super) struct Directory {
    pub data_start: u64,
    pub tensors: Vec<GgufTensor>,
}

fn checksum(key: &[u8], body: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(key)
        .chain_update(body)
        .finalize()
        .into()
}

impl Directory {
    pub(super) async fn load(client: &Client, cache: &Path, url: &str) -> Result<Self> {
        // Source constructs the URL locally, including the repository,
        // full commit and shard path. Bind the checksum to all three.
        let key = Sha256::digest(url.as_bytes());
        let path = cache.join(CACHE_DIR).join(format!("{key:x}"));
        let file = path.clone();
        if let Some(index) = tokio::task::spawn_blocking(move || Self::read(&file, &key)).await? {
            return Ok(index);
        }
        let header = retry(|| hf::gguf_header_with(client, url)).await?;
        let index = Self {
            data_start: header.data_start,
            tensors: header.tensors,
        };
        Ok(tokio::task::spawn_blocking(move || {
            let _ = index.save(&path, &key);
            index
        })
        .await?)
    }

    fn read(path: &Path, key: &[u8]) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let mut bytes = Vec::new();
        file.take((MAX_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .ok()?;
        if bytes.len() > MAX_BYTES {
            return None;
        }
        let (receipt, body) = bytes.split_at_checked(32)?;
        if receipt != checksum(key, body) {
            return None;
        }
        serde_json::from_slice(body).ok()
    }

    fn save(&self, path: &Path, key: &[u8]) -> Result<()> {
        let body = serde_json::to_vec(self)?;
        if body.len() + 32 > MAX_BYTES {
            return Ok(());
        }
        let parent = path.parent().expect("cache directory");
        std::fs::create_dir_all(parent)?;
        let mut file = NamedTempFile::new_in(parent)?;
        file.write_all(&checksum(key, &body))?;
        file.write_all(&body)?;
        file.persist(path)?;
        Ok(())
    }
}

//! Minimal GGUF reader: metadata and tensor table, no tensor data.

use super::safetensors::{classify, Component};
use super::{Arch, Attention, ComponentBytes, ModelSpec, MoeInfo, ParamCounts, Quant};
use crate::units::Bytes;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::Read;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MetaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// Arrays are summarized: length and (for small arrays) values.
    Array(u64, Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::Int(i) if *i >= 0 => Some(*i as u64),
            MetaValue::Float(f) if *f >= 0.0 => Some(*f as u64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub meta: BTreeMap<String, MetaValue>,
    pub tensors: Vec<GgufTensor>,
    /// Absolute file offset where tensor data begins.
    pub data_start: u64,
}

const MAX_STR: u64 = 16 * 1024 * 1024;
const MAX_ITEMS: u64 = 1 << 24;

struct CountingReader<R> {
    inner: R,
    pos: u64,
}
impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

fn rd<const N: usize, R: Read>(r: &mut R) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)
        .context("unexpected end of GGUF header")?;
    Ok(b)
}
fn rd_u32<R: Read>(r: &mut R) -> Result<u32> {
    Ok(u32::from_le_bytes(rd::<4, _>(r)?))
}
fn rd_u64<R: Read>(r: &mut R) -> Result<u64> {
    Ok(u64::from_le_bytes(rd::<8, _>(r)?))
}
fn rd_str<R: Read>(r: &mut R) -> Result<String> {
    let n = rd_u64(r)?;
    if n > MAX_STR {
        bail!("GGUF string of {n} bytes is implausibly long");
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn rd_value<R: Read>(r: &mut R, ty: u32, depth: u32) -> Result<MetaValue> {
    Ok(match ty {
        0 => MetaValue::Int(rd::<1, _>(r)?[0] as i64),
        1 => MetaValue::Int(rd::<1, _>(r)?[0] as i8 as i64),
        2 => MetaValue::Int(u16::from_le_bytes(rd::<2, _>(r)?) as i64),
        3 => MetaValue::Int(i16::from_le_bytes(rd::<2, _>(r)?) as i64),
        4 => MetaValue::Int(rd_u32(r)? as i64),
        5 => MetaValue::Int(rd_u32(r)? as i32 as i64),
        6 => MetaValue::Float(f32::from_le_bytes(rd::<4, _>(r)?) as f64),
        7 => MetaValue::Bool(rd::<1, _>(r)?[0] != 0),
        8 => MetaValue::Str(rd_str(r)?),
        9 => {
            if depth > 2 {
                bail!("GGUF arrays nested too deeply");
            }
            let ety = rd_u32(r)?;
            let n = rd_u64(r)?;
            if n > MAX_ITEMS {
                bail!("GGUF array of {n} items is implausibly long");
            }
            // Layer metadata can exceed 64 entries (e.g. Nemotron-H). Keep
            // bounded numeric vectors intact without retaining tokenizer data.
            let limit = if depth == 0 && !matches!(ety, 8 | 9) {
                512
            } else {
                64
            };
            let mut keep = Vec::new();
            for i in 0..n {
                let v = rd_value(r, ety, depth + 1)?;
                if i < limit {
                    keep.push(v);
                }
            }
            MetaValue::Array(n, keep)
        }
        10 => MetaValue::Int(rd_u64(r)? as i64),
        11 => MetaValue::Int(rd_u64(r)? as i64),
        12 => MetaValue::Float(f64::from_le_bytes(rd::<8, _>(r)?)),
        _ => bail!("unknown GGUF metadata type {ty}"),
    })
}

/// (block elements, block bytes) for ggml tensor types.
pub fn ggml_block(ty: u32) -> Option<(u64, u64)> {
    Some(match ty {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66), // IQ2_XXS
        18 => (256, 98), // IQ3_XXS
        30 => (1, 2),
        39 => (32, 17), // MXFP4
        40 => (64, 36), // NVFP4
        _ => return None,
    })
}

pub fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        18 => "IQ3_XXS",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        _ => "other",
    }
}

pub fn read_header<R: Read>(r: R, file_len: Option<u64>) -> Result<GgufHeader> {
    let mut r = CountingReader { inner: r, pos: 0 };
    let magic = rd::<4, _>(&mut r)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file (bad magic)");
    }
    let version = rd_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let n_tensors = rd_u64(&mut r)?;
    let n_kv = rd_u64(&mut r)?;
    if n_tensors > MAX_ITEMS || n_kv > MAX_ITEMS {
        bail!("GGUF header counts are implausible");
    }
    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let k = rd_str(&mut r)?;
        let ty = rd_u32(&mut r)?;
        let v = rd_value(&mut r, ty, 0)?;
        meta.insert(k, v);
    }
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = rd_str(&mut r)?;
        let nd = rd_u32(&mut r)?;
        if nd > 8 {
            bail!("tensor {name} has {nd} dimensions");
        }
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(rd_u64(&mut r)?);
        }
        let ggml_type = rd_u32(&mut r)?;
        let offset = rd_u64(&mut r)?;
        tensors.push(GgufTensor {
            name,
            dims,
            ggml_type,
            offset,
            size: 0,
        });
    }
    let align = meta
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32)
        .max(1);
    let data_start = r.pos.div_ceil(align) * align;

    // Sizes: from the type table, falling back to offset differences.
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for (k, &i) in order.iter().enumerate() {
        let t = &tensors[i];
        let n: u64 = t.dims.iter().product();
        let by_type = ggml_block(t.ggml_type).map(|(be, bb)| n.div_ceil(be) * bb);
        let by_offset = match order.get(k + 1) {
            Some(&j) => Some(tensors[j].offset - t.offset),
            None => file_len.map(|l| l.saturating_sub(data_start + t.offset)),
        };
        tensors[i].size = by_type.or(by_offset).unwrap_or(0);
    }
    Ok(GgufHeader {
        version,
        meta,
        tensors,
        data_start,
    })
}

/// Part number and count of a split GGUF (`x-00002-of-00003.gguf`).
pub fn gguf_part(name: &str) -> Option<(u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let i = stem.rfind("-of-")?;
    let total: u32 = stem[i + 4..].parse().ok()?;
    let j = stem[..i].rfind('-')?;
    let n: u32 = stem[j + 1..i].parse().ok()?;
    Some((n, total))
}

/// Draft heads and importance matrices can carry the same quant tag as the
/// main model. Ignore them when automatically selecting a model from a repo.
pub fn is_model_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    name.ends_with(".gguf")
        && !lower.contains("mmproj")
        && !lower.split('/').any(|part| {
            // Some repos put the draft type after the model name, e.g.
            // LFM3-1.7B-DSpark-Q4_K_M.gguf. A main model can itself
            // include MTP weights, so only skip a leading MTP tag.
            let mut tags = part.split(['-', '_', '.']);
            matches!(tags.clone().next(), Some("mtp" | "imatrix"))
                || tags.any(|s| matches!(s, "dflash" | "dflash2" | "dspark"))
        })
}

/// Resolve any part number to the ordered set of standard split filenames.
/// Generate names lazily so a missing part stops local and remote inspection.
pub fn part_names(name: &str) -> Result<impl ExactSizeIterator<Item = String> + '_> {
    let (prefix, count) = match gguf_part(name) {
        Some((index, total)) => {
            if index == 0 || index > total || total > u16::MAX as u32 {
                bail!("invalid GGUF part number in {name}");
            }
            let prefix = name
                .strip_suffix(&format!("-{index:05}-of-{total:05}.gguf"))
                .with_context(|| format!("invalid split GGUF name {name}"))?;
            (Some(prefix), total)
        }
        None => (None, 1),
    };
    Ok((0..count).map(move |i| match prefix {
        Some(prefix) => format!("{prefix}-{:05}-of-{count:05}.gguf", i + 1),
        None => name.to_string(),
    }))
}

impl GgufHeader {
    /// The first file may contain metadata only. Combine the tensor tables
    /// of all shards before classifying layers or computing memory.
    pub fn join(headers: Vec<Self>) -> Result<Self> {
        let count = headers.len() as u64;
        let total: u64 = headers.iter().map(|h| h.tensors.len() as u64).sum();
        let mut names = HashSet::new();
        for (index, h) in headers.iter().enumerate() {
            for (key, expected) in [
                ("split.count", count),
                ("split.no", index as u64),
                ("split.tensors.count", total),
            ] {
                if let Some(field) = h.meta.get(key) {
                    let value = field
                        .as_u64()
                        .with_context(|| format!("invalid GGUF {key}"))?;
                    if count == 1 && value == 0 {
                        continue;
                    }
                    if value != expected {
                        bail!(
                            "GGUF part {} has {key}={value}, expected {expected}",
                            index + 1
                        );
                    }
                }
            }
            if count > 1 {
                for tensor in &h.tensors {
                    if !names.insert(&tensor.name) {
                        bail!("duplicate tensor {} in split GGUF", tensor.name);
                    }
                }
            }
        }
        let mut parts = headers.into_iter();
        let mut first = parts.next().context("no GGUF headers")?;
        for h in parts {
            first.tensors.extend(h.tensors);
        }
        Ok(first)
    }

    /// These llama.cpp architectures read individual rows from a disk-backed
    /// table. The file still has to be downloaded in full.
    pub fn lazy_embeddings(&self) -> Option<u64> {
        if !matches!(
            self.meta.get("general.architecture")?.as_str()?,
            "qwen4exp" | "gemma4"
        ) {
            return None;
        }
        self.tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .map(|t| t.size)
            .filter(|size| *size > 0)
    }

    fn arch_key(&self, suffix: &str) -> Option<u64> {
        let arch = self.meta.get("general.architecture")?.as_str()?;
        self.meta.get(&format!("{arch}.{suffix}"))?.as_u64()
    }

    /// Use a complete layer vector only. Large tokenizer arrays, for instance,
    /// are deliberately truncated by the metadata reader.
    fn layer_values(&self, suffix: &str, layers: u64) -> Option<&[MetaValue]> {
        let arch = self.meta.get("general.architecture")?.as_str()?;
        match self.meta.get(&format!("{arch}.{suffix}"))? {
            MetaValue::Array(n, values) if *n == layers && values.len() as u64 == layers => {
                Some(values)
            }
            _ => None,
        }
    }

    fn layer_max(&self, suffix: &str, layers: u64) -> Option<u64> {
        self.arch_key(suffix).or_else(|| {
            self.layer_values(suffix, layers)?
                .iter()
                .filter_map(MetaValue::as_u64)
                .max()
        })
    }

    /// The recurrent state in llama.cpp uses f32. Match the short convolution
    /// history or the SSM convolution plus matrix state for one sequence.
    fn state_bytes(&self, hidden: u64) -> Option<u64> {
        if let Some(n) = self.arch_key("shortconv.l_cache") {
            return hidden.checked_mul(n.checked_sub(1)?)?.checked_mul(4);
        }
        let inner = self.arch_key("ssm.inner_size")?;
        let state = self.arch_key("ssm.state_size")?;
        let groups = self.arch_key("ssm.group_count")?;
        let history = self.arch_key("ssm.conv_kernel")?.checked_sub(1)?;
        // NemoChonk uses three Householder updates. Its recurrent matrix
        // has a full state_size × state_size per group (llama-hparams.cpp).
        if self.meta.get("general.architecture")?.as_str()? == "nemochonk" {
            let q = groups.checked_mul(state)?;
            let width = q.checked_add(q.checked_add(inner)?.checked_mul(3)?)?;
            return history
                .checked_mul(width)?
                .checked_add(q.checked_mul(state)?)?
                .checked_mul(4);
        }
        let width = inner.checked_add(groups.checked_mul(state)?.checked_mul(2)?)?;
        history
            .checked_mul(width)?
            .checked_add(inner.checked_mul(state)?)?
            .checked_mul(4)
    }

    pub fn to_spec(&self, id: &str) -> Result<ModelSpec> {
        let arch_name = self
            .meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let arch = Arch::from_hf(match arch_name.as_str() {
            "gemma3" => "gemma3",
            other => other,
        });
        let layers = self
            .arch_key("block_count")
            .context("GGUF missing block_count")?;
        let hidden = self
            .arch_key("embedding_length")
            .context("GGUF missing embedding_length")?;
        let heads = self.arch_key("attention.head_count").unwrap_or(1).max(1);
        let kv_by_layer = self.layer_values("attention.head_count_kv", layers);
        let kv = self
            .layer_max("attention.head_count_kv", layers)
            .filter(|&n| n > 0)
            .unwrap_or(heads);
        let head_dim = self
            .arch_key("attention.key_length")
            .unwrap_or(hidden / heads);
        let inter = self
            .layer_max("feed_forward_length", layers)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| hidden.saturating_mul(4));
        let ctx = self.arch_key("context_length").unwrap_or(4096);
        let vocab = match self.meta.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(n, _)) => *n,
            _ => self
                .tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .unwrap_or(32000),
        };
        let window = self.arch_key("attention.sliding_window");
        let pattern = self.layer_values("attention.sliding_window_pattern", layers);
        let recurrent = self.layer_values("attention.recurrent_layers", layers);
        let ff = self.layer_values("feed_forward_length", layers);
        let index = self.arch_key("attention.indexer.key_length").unwrap_or(0);
        let pooled = self
            .layer_values("attention.compress_ratios", layers)
            .is_some_and(|v| v.iter().any(|x| x.as_u64().is_some_and(|n| n > 0)));
        let state = self.state_bytes(hidden);
        let mut attention = vec![Attention::Global; layers as usize];
        for (i, a) in attention.iter_mut().enumerate() {
            let no_kv = kv_by_layer.is_some_and(|v| v[i].as_u64() == Some(0));
            if no_kv
                && matches!(arch_name.as_str(), "nemotron_h_moe" | "nemotron_h")
                && ff.is_some_and(|values| values[i].as_u64().is_some_and(|n| n > 0))
            {
                *a = Attention::Stateless;
                continue;
            }
            if let Some(size) = state {
                if recurrent.is_some_and(|v| matches!(v[i], MetaValue::Bool(true))) || no_kv {
                    *a = Attention::Recurrent(size);
                    continue;
                }
            }
            // llama-memory-hybrid-idx stores one key head and no value
            // head. Qwen4 keeps both raw and pooled keys for each row.
            if index != 0 && matches!(arch_name.as_str(), "qwen4exp" | "nemochonk") {
                let rows = if arch_name == "qwen4exp" && pooled {
                    2
                } else {
                    1
                };
                *a = Attention::Indexed(index.saturating_mul(rows));
                continue;
            }
            if let Some(w) = window {
                let sliding = match pattern.map(|p| &p[i]) {
                    Some(MetaValue::Bool(s)) => *s,
                    _ if arch == Arch::Gemma2 => i % 2 == 0,
                    _ if arch == Arch::Gemma3 => (i + 1) % 6 != 0,
                    _ => !self
                        .meta
                        .contains_key(&format!("{arch_name}.attention.sliding_window_pattern")),
                };
                if sliding {
                    *a = Attention::Sliding(w);
                }
            }
        }

        let mut bytes = ComponentBytes {
            layers: vec![Bytes::ZERO; layers as usize],
            ..Default::default()
        };
        let mut params = ParamCounts {
            layers: vec![0; layers as usize],
            layer_small: vec![0; layers as usize],
            ..Default::default()
        };
        let mut type_bytes: BTreeMap<u32, u64> = BTreeMap::new();
        let lazy = self.lazy_embeddings();
        for t in &self.tensors {
            let n: u64 = t.dims.iter().product();
            let b = Bytes(t.size);
            if lazy.is_some() && t.name == "per_layer_token_embd.weight" {
                // The llama.cpp reader maps the table on demand. Charging its
                // full size as a load transient on *each* GPU rejects valid cuts.
                continue;
            }
            bytes.largest_tensor = bytes.largest_tensor.max(b);
            *type_bytes.entry(t.ggml_type).or_default() += t.size;
            match classify(&t.name) {
                Component::Embed => {
                    bytes.embed += b;
                    params.embed += n;
                }
                Component::Layer(i) if i < layers as usize => {
                    bytes.layers[i] += b;
                    bytes.largest_block_tensor =
                        Some(bytes.largest_block_tensor.unwrap_or_default().max(b));
                    params.layers[i] += n;
                    if t.dims.len() == 1 {
                        params.layer_small[i] += n;
                    }
                }
                Component::FinalNorm => {
                    bytes.final_norm += b;
                    params.final_norm += n;
                }
                Component::LmHead => {
                    bytes.lm_head += b;
                    params.lm_head += n;
                }
                Component::Ignored
                    if t.name.starts_with("output_hc_") || t.name.starts_with("hc_head_") =>
                {
                    bytes.final_norm += b;
                    params.final_norm += n;
                }
                _ => {}
            }
        }
        let tie = bytes.lm_head.0 == 0;
        // Dominant storage type decides the label.
        let dominant = type_bytes
            .iter()
            .max_by_key(|(_, b)| **b)
            .map(|(t, _)| *t)
            .unwrap_or(1);
        let stored = match dominant {
            0 => Quant::F32,
            1 => Quant::F16,
            30 => Quant::Bf16,
            8 => Quant::Q8_0,
            14 => Quant::Q6K,
            13 => Quant::Q5K,
            12 => Quant::Q4K,
            2 => Quant::Q4_0,
            _ => Quant::Mixed,
        };
        let mut notes = vec![format!(
            "GGUF v{}: {}",
            self.version,
            type_bytes
                .iter()
                .map(|(t, b)| format!("{} {}", ggml_type_name(*t), Bytes(*b)))
                .collect::<Vec<_>>()
                .join(", ")
        )];
        if let Some(size) = lazy {
            notes.push(format!("An additional {} of per-layer embeddings is read from disk on demand. Keep the GGUF on local storage with lazy loading enabled.", Bytes(size)));
        }
        let moe = self
            .arch_key("expert_count")
            .zip(self.layer_max("expert_used_count", layers))
            .filter(|(experts, active)| *active > 0 && active <= experts)
            .map(|(experts, active)| MoeInfo { experts, active });
        if !arch.known() {
            notes.push(format!(
                "Architecture '{arch_name}': planning uses generic transformer formulas."
            ));
        }
        Ok(ModelSpec {
            id: id.to_string(),
            origin: "gguf".into(),
            arch,
            model_type: arch_name,
            num_layers: layers,
            hidden_size: hidden,
            intermediate_size: inter,
            num_heads: heads,
            num_kv_heads: kv,
            head_dim,
            vocab_size: vocab,
            max_position: ctx,
            tie_embeddings: tie,
            attention,
            params,
            stored,
            repr: stored,
            bytes,
            bytes_measured: true,
            moe,
            notes,
        })
    }
}

/// Serialize a GGUF header (used by tests and by the engine's test fixtures).
pub mod write {
    pub fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    pub fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        string(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    pub fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
        string(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        string(out, v);
    }
}

#[cfg(test)]
mod tests {
    use super::write::*;
    use super::*;

    fn synthetic(arch: &str) -> GgufHeader {
        GgufHeader {
            version: 3,
            meta: BTreeMap::from([
                ("general.architecture".into(), MetaValue::Str(arch.into())),
                (format!("{arch}.block_count"), MetaValue::Int(3)),
                (format!("{arch}.embedding_length"), MetaValue::Int(256)),
                (format!("{arch}.attention.head_count"), MetaValue::Int(4)),
            ]),
            tensors: Vec::new(),
            data_start: 0,
        }
    }

    #[test]
    fn split_tensor_counts_and_names_agree_across_all_parts() {
        let mut first = synthetic("llama");
        first.tensors.push(GgufTensor {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![256, 256],
            ggml_type: 12,
            offset: 0,
            size: 36_864,
        });
        let mut last = first.clone();
        assert!(GgufHeader::join(vec![first.clone(), last.clone()])
            .unwrap_err()
            .to_string()
            .contains("duplicate tensor"));
        last.tensors[0].name = "blk.1.attn_q.weight".into();
        last.meta
            .insert("split.tensors.count".into(), MetaValue::Int(3));
        assert!(GgufHeader::join(vec![first.clone(), last.clone()])
            .unwrap_err()
            .to_string()
            .contains("split.tensors.count"));
        last.meta
            .insert("split.tensors.count".into(), MetaValue::Int(2));
        assert_eq!(
            GgufHeader::join(vec![first, last]).unwrap().tensors.len(),
            2
        );
    }

    #[test]
    fn hybrid_layers_charge_only_their_own_history() {
        use MetaValue::*;
        let mut h = synthetic("lfm3");
        h.meta.extend([
            ("lfm3.shortconv.l_cache".into(), Int(4)),
            ("lfm3.attention.sliding_window".into(), Int(128)),
            (
                "lfm3.attention.head_count_kv".into(),
                Array(3, vec![Int(0), Int(2), Int(2)]),
            ),
            (
                "lfm3.attention.sliding_window_pattern".into(),
                Array(3, vec![Bool(false), Bool(true), Bool(false)]),
            ),
        ]);
        let s = h.to_spec("hybrid").unwrap();
        assert_eq!(
            s.attention,
            [
                Attention::Recurrent(3072),
                Attention::Sliding(128),
                Attention::Global
            ]
        );
        assert_eq!(
            s.kv_bytes(0..3, 1024, 4, 2).0,
            4 * (3072 + (128 + 1024) * 512)
        );
        assert_eq!(s.kv_bytes(0..1, 50_000, 2, 1).0, 2 * 3072);
        h.meta.insert(
            "lfm3.attention.sliding_window_pattern".into(),
            Array(3, vec![Bool(true)]),
        );
        assert_eq!(
            h.to_spec("partial").unwrap().attention[1],
            Attention::Global
        );
    }

    #[test]
    fn ssm_state_includes_convolution_and_matrix() {
        use MetaValue::*;
        let mut h = synthetic("granite");
        h.meta.extend([
            ("granite.ssm.inner_size".into(), Int(256)),
            ("granite.ssm.state_size".into(), Int(16)),
            ("granite.ssm.group_count".into(), Int(8)),
            ("granite.ssm.conv_kernel".into(), Int(4)),
            (
                "granite.attention.recurrent_layers".into(),
                Array(3, vec![Bool(false), Bool(true), Bool(false)]),
            ),
        ]);
        let s = h.to_spec("hybrid").unwrap();
        assert_eq!(
            s.attention[1],
            Attention::Recurrent(4 * (3 * 512 + 256 * 16))
        );
        h.meta.remove("granite.ssm.state_size");
        assert_eq!(
            h.to_spec("partial").unwrap().attention[1],
            Attention::Global
        );
    }

    #[test]
    fn long_hybrid_metadata_survives_the_wire_format() {
        // The attention layers are all beyond entry 64 to catch accidental
        // truncation. Zero KV heads can denote either SSM or FFN blocks.
        let mut b = Vec::from(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(12u64.to_le_bytes());
        kv_str(&mut b, "general.architecture", "nemotron_h_moe");
        for (suffix, n) in [
            ("block_count", 88),
            ("embedding_length", 4096),
            ("attention.head_count", 32),
            ("ssm.state_size", 128),
            ("ssm.inner_size", 8192),
            ("ssm.group_count", 8),
            ("ssm.conv_kernel", 4),
            ("expert_count", 128),
        ] {
            kv_u32(&mut b, &format!("nemotron_h_moe.{suffix}"), n);
        }
        for (name, range, n) in [
            ("attention.head_count_kv", 80..88, 2u32),
            ("feed_forward_length", 40..80, 2048),
            ("expert_used_count", 40..80, 9),
        ] {
            string(&mut b, &format!("nemotron_h_moe.{name}"));
            b.extend(9u32.to_le_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend(88u64.to_le_bytes());
            for i in 0..88 {
                b.extend(if range.contains(&i) { n } else { 0 }.to_le_bytes());
            }
        }
        let s = read_header(&b[..], None).unwrap().to_spec("long").unwrap();
        assert_eq!(s.num_kv_heads, 2);
        let history = 4 * (3 * (8192 + 2 * 8 * 128) + 8192 * 128);
        assert_eq!(s.attention[..40], [Attention::Recurrent(history); 40]);
        assert_eq!(s.attention[40..80], [Attention::Stateless; 40]);
        assert_eq!(s.attention[80..], [Attention::Global; 8]);
        assert_eq!(
            s.kv_bytes(0..88, 2048, 4, 2).0,
            4 * (40 * history + 8 * 2048 * 1024)
        );
        assert_eq!(s.moe.unwrap().active, 9);
    }

    #[test]
    fn indexed_layers_charge_keys_only_in_addition_to_normal_kv() {
        use MetaValue::*;
        for (arch, rows) in [("qwen4exp", 2), ("nemochonk", 1)] {
            let mut h = synthetic(arch);
            for (suffix, v) in [
                ("attention.indexer.key_length", Int(128)),
                (
                    "attention.compress_ratios",
                    Array(3, vec![Int(0), Int(4), Int(4)]),
                ),
                (
                    "attention.recurrent_layers",
                    Array(3, vec![Bool(true), Bool(false), Bool(false)]),
                ),
                ("ssm.state_size", Int(16)),
                ("ssm.group_count", Int(8)),
                ("ssm.conv_kernel", Int(4)),
                ("ssm.inner_size", Int(256)),
            ] {
                h.meta.insert(format!("{arch}.{suffix}"), v);
            }
            let s = h.to_spec("indexed").unwrap();
            let history = match arch {
                "nemochonk" => 4 * (3 * (128 + 3 * (128 + 256)) + 128 * 16),
                _ => 4 * (3 * (256 + 2 * 128) + 256 * 16),
            };
            assert_eq!(s.attention[0], Attention::Recurrent(history));
            assert_eq!(s.attention[1..], [Attention::Indexed(128 * rows); 2]);
            assert_eq!(
                s.kv_bytes(0..3, 1024, 4, 2).0,
                4 * (history + 2 * 1024 * (1024 + 256 * rows))
            );
        }
    }

    #[test]
    fn lazy_embedding_table_is_not_a_per_card_transient() {
        let mut h = synthetic("qwen4exp");
        h.meta.extend([
            ("qwen4exp.expert_count".into(), MetaValue::Int(256)),
            ("qwen4exp.expert_used_count".into(), MetaValue::Int(8)),
        ]);
        let tensor = |name: &str, size| GgufTensor {
            name: name.into(),
            dims: vec![16, 16],
            ggml_type: 12,
            offset: 0,
            size,
        };
        h.tensors = vec![
            tensor("per_layer_token_embd.weight", 11 << 30),
            tensor("blk.0.attn_q.weight", 1 << 20),
            tensor("output_hc_norm.weight", 1024),
        ];
        let s = h.to_spec("lazy").unwrap();
        assert_eq!(s.bytes.largest_tensor, Bytes(1 << 20));
        assert_eq!(s.bytes.final_norm, Bytes(1024));
        assert_eq!(s.moe.unwrap().active, 8);
        assert_eq!(h.lazy_embeddings(), Some(11 << 30));
        h.tensors[0].name = "token_embd.weight".into();
        assert_eq!(h.lazy_embeddings(), None);
        let ordinary = h.to_spec("ordinary").unwrap();
        assert_eq!(ordinary.bytes.largest_tensor, Bytes(11 << 30));
        assert_eq!(ordinary.bytes.largest_block_tensor, Some(Bytes(1 << 20)));
        let mut other = synthetic("llama");
        other
            .tensors
            .push(tensor("per_layer_token_embd.weight", 11 << 30));
        assert_eq!(other.lazy_embeddings(), None);
        assert_eq!(
            other.to_spec("other").unwrap().bytes.largest_tensor,
            Bytes(11 << 30)
        );
    }

    #[test]
    fn parse_synthetic() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes()); // tensors
        b.extend_from_slice(&5u64.to_le_bytes()); // kv
        kv_str(&mut b, "general.architecture", "llama");
        kv_u32(&mut b, "llama.block_count", 1);
        kv_u32(&mut b, "llama.embedding_length", 256);
        kv_u32(&mut b, "llama.attention.head_count", 4);
        kv_u32(&mut b, "llama.feed_forward_length", 512);
        let tensor = |b: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, off: u64| {
            string(b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        };
        tensor(&mut b, "token_embd.weight", &[256, 1000], 8, 0);
        tensor(&mut b, "blk.0.attn_q.weight", &[256, 256], 12, 272000);
        tensor(&mut b, "output_norm.weight", &[256], 0, 272000 + 36864);
        let h = read_header(&b[..], None).unwrap();
        assert_eq!(h.tensors.len(), 3);
        assert_eq!(h.tensors[0].size, 256 * 1000 / 32 * 34);
        assert_eq!(h.tensors[1].size, 256 * 256 / 256 * 144);
        let s = h.to_spec("t").unwrap();
        assert_eq!(s.num_layers, 1);
        assert!(s.tie_embeddings);
        assert_eq!(s.vocab_size, 1000);
        assert!(s.bytes_measured);
    }
}

//! Bin paritas satu layer MoE.
//!
//! Memuat model MoE, menjalankan `forward_hidden` sampai layer ke-`N`, lalu
//! menulis hidden state `[n_token][n_embd]` f32 ke berkas. Bila `--layer` tidak
//! diberikan, yang ditulis adalah logits seperti `ref_logits` llama.cpp
//! sehingga bisa dibandingkan memakai `scripts/paritas_logits.py`.
//!
//! Contoh:
//!   paritas_layer --model m.gguf --tokens ids.u32 --layer 1 --out hid.f32
//!   paritas_layer --model m.gguf --tokens ids.u32 --out logits.f32

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::exit;

use anyhow::{bail, Context, Result};
use pascal_moe::Qwen2Moe;
use pascal_models::dense::KvCache;

fn arg(nama: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if let Some(sisa) = a.strip_prefix(&format!("--{nama}=")) {
            return Some(sisa.to_string());
        }
        if a == &format!("--{nama}") {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

fn baca_tokens(path: &PathBuf) -> Result<Vec<u32>> {
    let raw = fs::read(path).with_context(|| format!("gagal membaca {}", path.display()))?;
    if raw.len() % 4 != 0 {
        bail!("berkas token {} bukan kelipatan 4 byte", path.display());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn main() -> Result<()> {
    let path_model = match arg("model") {
        Some(v) => PathBuf::from(v),
        None => {
            eprintln!("wajib: --model <berkas.gguf>");
            exit(2);
        }
    };
    let out = arg("out").map(PathBuf::from);
    let layer: Option<usize> = arg("layer").map(|v| v.parse().expect("--layer harus angka"));
    let ctx: usize = arg("ctx")
        .map(|v| v.parse().expect("--ctx harus angka"))
        .unwrap_or(512);

    let model = Qwen2Moe::open(&path_model)?;
    let cfg = model.konfigurasi();
    eprintln!(
        "model {} arch={} layer={} embd={} expert={}/{} ffn_expert={} shexp={:?}",
        path_model.display(),
        cfg.arch,
        cfg.n_layers,
        cfg.n_embd,
        cfg.n_expert_used,
        cfg.n_expert,
        cfg.n_ff_expert,
        cfg.n_ff_shexp
    );

    let tp = match arg("tokens") {
        Some(v) => PathBuf::from(v),
        None => bail!("wajib: --tokens <ids.u32>"),
    };
    let tokens = baca_tokens(&tp)?;
    if tokens.is_empty() {
        bail!("daftar token kosong");
    }
    eprintln!("token: {} (pertama {:?})", tokens.len(), &tokens[..tokens.len().min(8)]);

    let mut kv = KvCache::new(&cfg.dense_view(), ctx);
    let data = match layer {
        Some(n) => model.forward_hidden(&tokens, &mut kv, 0, n)?,
        None => model.forward(&tokens, &mut kv, 0, false)?,
    };
    let dim = if layer.is_some() {
        cfg.n_embd
    } else {
        model.n_vocab()
    };
    eprintln!(
        "keluaran: {} nilai ({} x {})",
        data.len(),
        data.len() / dim,
        dim
    );

    if let Some(p) = out {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for v in &data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&p, &raw).with_context(|| format!("gagal menulis {}", p.display()))?;
        eprintln!("ditulis {}", p.display());
    } else {
        let n = data.len().min(8);
        println!("{:?}", &data[..n]);
    }
    Ok(())
}

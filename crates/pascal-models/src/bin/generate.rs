//! Driver decode T3.3: prefill + N token decode, cetak token + t/s terpisah.
//!
//! Contoh:
//! ```text
//! generate --model /root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf \
//!          --prompt "Tulis fungsi Fibonacci di Rust:" --tokens 128 --temp 0
//! ```
//!
//! Baris `OUTPUT <id,id,...>` berisi tepat `--tokens` id token hasil decode,
//! dipakai pembanding determinisme (dua run harus identik).

use std::time::Instant;

use anyhow::{bail, Context, Result};

use pascal_models::decode::Decoder;
use pascal_models::kv_page::PAGE_TOKENS;

const PROMPT_DEFAULT: &str = "Tulis fungsi Python yang mengembalikan bilangan \
Fibonacci ke-n, lalu jelaskan singkat cara kerjanya.";

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().cloned();
        }
        if let Some(rest) = a.strip_prefix(&format!("{name}=")) {
            return Some(rest.to_string());
        }
    }
    None
}

fn main() -> Result<()> {
    let model = arg("--model").context("wajib: --model <path.gguf>")?;
    let prompt = arg("--prompt").unwrap_or_else(|| PROMPT_DEFAULT.to_string());
    let n_decode: usize = arg("--tokens")
        .map(|v| v.parse().expect("--tokens harus angka"))
        .unwrap_or(128);
    let suhu: f32 = arg("--temp")
        .map(|v| v.parse().expect("--temp harus angka"))
        .unwrap_or(0.0);
    let seed: u64 = arg("--seed")
        .map(|v| v.parse().expect("--seed harus angka"))
        .unwrap_or(42);
    let max_pages: usize = arg("--pages")
        .map(|v| v.parse().expect("--pages harus angka"))
        .unwrap_or(8);
    let quiet = arg("--quiet").is_some();

    if n_decode == 0 {
        bail!("--tokens harus > 0");
    }

    let t_load = Instant::now();
    let mut dec = Decoder::open(&model, max_pages)?;
    let cfg = dec.cfg().clone();
    let load_s = t_load.elapsed().as_secs_f64();

    // Vocabulary dibaca dari berkas yang sama; GGUF di-mmap, jadi tidak ada
    // salinan kedua data model yang berarti.
    let set = pascal_gguf::GgufSet::open(&model).context("gagal membuka GGUF")?;
    let vocab = pascal_tok::Vocabulary::from_gguf(&set).context("gagal memuat vocabulary")?;

    let prompt_ids = vocab.encode(&prompt, true, true);
    if prompt_ids.is_empty() {
        bail!("prompt menghasilkan 0 token");
    }
    if prompt_ids.len() + n_decode > dec.kv_cap() {
        bail!(
            "kapasitas KV {} token < prompt {} + decode {}; perbesar --pages",
            dec.kv_cap(),
            prompt_ids.len(),
            n_decode
        );
    }

    if !quiet {
        println!(
            "model   : {model} (arch={}, layers={}, embd={}, heads={}/{} kv, ff={}, head_dim={})",
            cfg.arch, cfg.n_layers, cfg.n_embd, cfg.n_heads, cfg.n_kv_heads, cfg.n_ff, cfg.head_dim
        );
        println!(
            "load    : {load_s:.2} s, vocab {} token, arena KV {} halaman x {PAGE_TOKENS} token = {} token",
            dec.n_vocab(),
            max_pages,
            dec.kv_cap()
        );
        println!("prompt  : {} token", prompt_ids.len());
    }

    let mut sesi = dec.open_session(1)?;
    let t0 = Instant::now();
    let out = dec.generate(&mut sesi, &prompt_ids, n_decode, suhu, seed)?;
    let total_s = t0.elapsed().as_secs_f64();
    let timing = dec.timing();
    let stats = dec.paged().stats();

    if !quiet {
        println!(
            "prefill : {} token dalam {:.3} s = {:.2} t/s",
            timing.prefill_tokens,
            timing.prefill_ms / 1000.0,
            timing.prefill_tps()
        );
        println!(
            "decode  : {} token dalam {:.3} s = {:.3} t/s ({:.1} ms/token, temp={suhu})",
            timing.decode_tokens,
            timing.decode_ms / 1000.0,
            timing.decode_tps(),
            if timing.decode_tokens > 0 {
                timing.decode_ms / timing.decode_tokens as f64
            } else {
                0.0
            }
        );
        println!("total   : {total_s:.3} s");
        println!(
            "kv      : {} halaman terpakai / {} ({:.1} MiB), past_len {}",
            stats.halaman_terpakai,
            stats.halaman_total,
            stats.bytes as f64 / (1024.0 * 1024.0),
            sesi.past_len
        );
        println!("teks    : {:?}", vocab.decode(&out));
    }
    let ids: Vec<String> = out.iter().map(|t| t.to_string()).collect();
    println!("OUTPUT {}", ids.join(","));
    Ok(())
}

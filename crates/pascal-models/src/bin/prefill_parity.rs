//! Prefill 128 token lalu tulis logits token terakhir ke berkas `.f32` mentah.
//!
//! Dipakai oleh `scripts/paritas_logits.py` untuk membandingkan logits
//! pascal-infer dengan llama.cpp pada prompt yang sama.
//!
//! Contoh:
//! ```text
//! prefill_parity --model /root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf \
//!                 --tokens 128 --out bench/out/logits_pascal.f32
//! ```

use std::io::Write;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use pascal_models::dense::{KvCache, Qwen2Dense};

const PROMPT_DEFAULT: &str = "The quick brown fox jumps over the lazy dog. \
Sphinx of black quartz, judge my vow. Pack my box with five dozen liquor jugs. \
How vexingly quick daft zebras jump! The five boxing wizards jump quickly. \
Bright vixens jump; dozy fowl quack. Jackdaws love my big sphinx of quartz. \
We promptly judged antique ivory buckles for the next prize. A wizard's job is \
to vex chumps, dwarves and giants alike. Sixty zippers were quickly picked from \
the woven jute bag. Then a voice said: work queue backlog drained, all shards \
rebalanced, and every replica caught up before the nightly compaction window.";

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
    let n_tokens: usize = arg("--tokens")
        .map(|v| v.parse().expect("--tokens harus angka"))
        .unwrap_or(128);
    let out_path = arg("--out").unwrap_or_else(|| "bench/out/logits_pascal.f32".to_string());
    let prompt = arg("--prompt").unwrap_or_else(|| PROMPT_DEFAULT.to_string());
    let ctx: usize = arg("--ctx")
        .map(|v| v.parse().expect("--ctx harus angka"))
        .unwrap_or(512);

    if n_tokens > ctx {
        bail!("--tokens {n_tokens} > --ctx {ctx}");
    }

    let t_load = Instant::now();
    let m = Qwen2Dense::open(&model)?;
    let cfg = m.cfg.clone();
    println!(
        "model   : {} (arch={}, layers={}, embd={}, heads={}/{} kv, ff={}, head_dim={}, rope_base={}, eps={:.2e})",
        model,
        cfg.arch,
        cfg.n_layers,
        cfg.n_embd,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.n_ff,
        cfg.head_dim,
        cfg.rope_base,
        cfg.rms_eps
    );

    let vocab = pascal_tok::Vocabulary::from_gguf(m.gguf())?;
    let ids = vocab.encode(&prompt, false, false);
    if ids.len() < n_tokens {
        bail!(
            "prompt hanya menghasilkan {} token, butuh {n_tokens}; perpanjang --prompt",
            ids.len()
        );
    }
    let ids = &ids[..n_tokens];

    // Simpan id token agar driver pembanding (llama.cpp) memakai input identik
    // dan perbedaan tokenisasi tidak ikut terukur.
    if let Some(dir) = std::path::Path::new(&out_path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    let ids_path = out_path.replace(".f32", ".ids.u32");
    let mut ib = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        ib.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(&ids_path, &ib)?;
    println!("load    : {:.2} s", t_load.elapsed().as_secs_f64());
    println!(
        "tokens  : {} (pertama={:?}, terakhir={:?})",
        ids.len(),
        ids[0],
        ids[n_tokens - 1]
    );

    let mut kv = KvCache::new(&cfg, ctx);
    let t0 = Instant::now();
    let logits = m.forward(ids, &mut kv, 0, false)?;
    let dt = t0.elapsed().as_secs_f64();
    let n_vocab = logits.len();

    std::fs::create_dir_all(
        std::path::Path::new(&out_path)
            .parent()
            .unwrap_or(std::path::Path::new(".")),
    )?;
    let mut f = std::fs::File::create(&out_path)?;
    let mut bytes = Vec::with_capacity(n_vocab * 4);
    for v in &logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;

    let top = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
            if v > acc.1 {
                (i, v)
            } else {
                acc
            }
        });
    println!(
        "prefill : {n_tokens} token dalam {dt:.3} s ({:.2} t/s)",
        n_tokens as f64 / dt
    );
    println!("logits  : {n_vocab} nilai -> {out_path}");
    println!(
        "argmax  : id={} nilai={:.6} teks={:?}",
        top.0,
        top.1,
        vocab.token_text(top.0 as u32)
    );

    // --- decode 1 token sesudah prefill (validasi KV cache) ---
    let t1 = Instant::now();
    let next = m.forward(&[top.0 as u32], &mut kv, n_tokens, false)?;
    let dt1 = t1.elapsed().as_secs_f64();
    let top2 = next
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
            if v > acc.1 {
                (i, v)
            } else {
                acc
            }
        });
    println!(
        "decode  : 1 token dalam {:.2} ms, argmax id={} teks={:?}",
        dt1 * 1000.0,
        top2.0,
        vocab.token_text(top2.0 as u32)
    );
    Ok(())
}

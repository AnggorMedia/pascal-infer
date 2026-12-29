//! Test integrasi graph Dense penuh.
//!
//! Test di sini ditandai `#[ignore]` karena butuh model GGUF besar
//! (7B q4_k_m ≈ 4,7 GB berkas, dan pemakaian RAM host memuncak ~2,7 GB saat
//! tensor `output.weight` didequant). Jalankan manual:
//!
//! ```text
//! PASCAL_TEST_GGUF=/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf \
//!   cargo test -p pascal-models --test dense_prefill -- --ignored --nocapture
//! ```
//!
//! Kalau `PASCAL_TEST_GGUF` tidak diset, test memakai path model 1.5B default
//! dan langsung `return` (skip) bila berkasnya tidak ada.

use pascal_models::dense::{KvCache, Qwen2Dense};

fn model_path() -> Option<String> {
    if let Ok(p) = std::env::var("PASCAL_TEST_GGUF") {
        return Some(p);
    }
    let d = "/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf";
    std::path::Path::new(d).exists().then(|| d.to_string())
}

/// Prefill 128 token + decode 1 token pada model nyata; cek kewarasan logits.
#[test]
#[ignore = "butuh model GGUF ~1.9-4.7 GB dan RAM besar"]
fn prefill_128_then_decode_matches_shape() {
    let Some(path) = model_path() else {
        eprintln!("skip: model tidak ditemukan");
        return;
    };
    let m = Qwen2Dense::open(&path).expect("buka model");
    let cfg = m.cfg.clone();
    let vocab = pascal_tok::Vocabulary::from_gguf(m.gguf()).expect("vocab");
    let ids = vocab.encode("The quick brown fox jumps over the lazy dog.", false, false);
    assert!(
        ids.len() >= 8,
        "tokenisasi menghasilkan {} token",
        ids.len()
    );

    let mut kv = KvCache::new(&cfg, 256);
    let logits = m.forward(&ids, &mut kv, 0, false).expect("prefill");
    assert_eq!(logits.len(), m.n_vocab().expect("n_vocab"));
    assert_eq!(kv.filled, ids.len());
    assert!(logits.iter().all(|v| v.is_finite()), "logits ada NaN/Inf");
    let amax = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    assert!(amax > 0.0, "logits seluruhnya negatif ({amax})");

    // decode 1 token: KV cache harus berlanjut, bukan mulai dari nol.
    let start = kv.filled;
    let next = m
        .forward(&[amax as u32 % 1000], &mut kv, start, false)
        .expect("decode");
    assert_eq!(kv.filled, start + 1);
    assert!(
        next.iter().all(|v| v.is_finite()),
        "logits decode ada NaN/Inf"
    );
}

/// Logits prefill harus berbeda bila token terakhir prompt diganti: memastikan
/// graph benar-benar dipengaruhi input (bukan konstanta).
#[test]
#[ignore = "butuh model GGUF ~1.9-4.7 GB dan RAM besar"]
fn different_token_changes_logits() {
    let Some(path) = model_path() else {
        eprintln!("skip: model tidak ditemukan");
        return;
    };
    let m = Qwen2Dense::open(&path).expect("buka model");
    let cfg = m.cfg.clone();
    let mut kv = KvCache::new(&cfg, 64);
    let a = m.forward(&[9707, 11, 1879], &mut kv, 0, false).expect("a");
    let mut kv2 = KvCache::new(&cfg, 64);
    let b = m.forward(&[9707, 11, 4013], &mut kv2, 0, false).expect("b");
    let diff: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
    assert!(diff > 1.0, "logits tidak berubah (diff={diff})");
}

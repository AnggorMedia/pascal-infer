//! Paritas dasar dense GPU vs referensi CPU Qwen2Dense (model 1.5B Q8_0).
//! Catatan: CPU memakai bobot f32 + aktivasi f32; GPU memakai dp4a Q8_1 +
//! KV Q8_0 sehingga cosine ~0.9988 (argmax tetap harus identik).
use pascal_moe::dense_gpu::DenseGpuModel;
use pascal_models::{Qwen2Dense, dense::KvCache};
use std::path::Path;
const MODEL: &str = "/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf";
#[test]
#[ignore = "butuh model Qwen2.5-1.5B di disk + GPU"]
fn dense_gpu_cpu_parity() {
    if !Path::new(MODEL).exists() { eprintln!("lewati: model tidak ada"); return; }
    let toks: [u32; 3] = [198, 40, 1044];
    let cpu = Qwen2Dense::open(MODEL).unwrap();
    let mut kv = KvCache::new(&cpu.cfg, 64);
    let ref_logits = cpu.forward(&toks, &mut kv, 0, true).unwrap();
    let mut gpu = DenseGpuModel::open(MODEL, 64).unwrap();
    let v = gpu.vocab();
    for (pos, &t) in toks.iter().enumerate() {
        let (arg, lg) = gpu.decode_step(t, pos, true).unwrap();
        let rl = &ref_logits[pos * v..(pos + 1) * v];
        let mut dot = 0f64; let mut na = 0f64; let mut nb = 0f64; let mut maxd = 0f32;
        let mut rarg = 0usize; let mut rbv = f32::NEG_INFINITY;
        for i in 0..v {
            let a = lg[i] as f64; let b = rl[i] as f64;
            dot += a * b; na += a * a; nb += b * b;
            let d = (lg[i] - rl[i]).abs(); if d > maxd { maxd = d; }
            if rl[i] > rbv { rbv = rl[i]; rarg = i; }
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
        eprintln!("pos {pos}: arg_gpu={arg} arg_cpu={rarg} cos={cos:.6} max_abs={maxd:.4}");
        assert_eq!(arg as usize, rarg, "argmax beda pos {pos}");
        assert!(cos > 0.998, "cosinus rendah pos {pos}: {cos}");
    }
}

#[test]
#[ignore = "butuh model Qwen2.5-1.5B di disk + GPU"]
fn dense_prefill_parity() {
    if !Path::new(MODEL).exists() { eprintln!("lewati: model tidak ada"); return; }
    let toks: Vec<u32> = vec![198, 40, 1044, 264, 523, 100, 101, 102, 103, 104, 105, 106];
    let mut g1 = DenseGpuModel::open(MODEL, 64).unwrap();
    let mut last1 = Vec::new();
    for (pos, &t) in toks.iter().enumerate() {
        let (arg, lg) = g1.decode_step(t, pos, pos + 1 == toks.len()).unwrap();
        if pos + 1 == toks.len() { last1 = lg; let _ = arg; }
    }
    let mut g2 = DenseGpuModel::open(MODEL, 64).unwrap();
    g2.prefill(&toks[..toks.len() - 1], 0).unwrap();
    let (arg2, last2) = g2.decode_step(*toks.last().unwrap(), toks.len() - 1, true).unwrap();
    let mut maxd = 0f32;
    let mut arg1 = 0usize; let mut bv = f32::NEG_INFINITY;
    for (i, (&a, &b)) in last1.iter().zip(&last2).enumerate() {
        let d = (a - b).abs(); if d > maxd { maxd = d; }
        if a > bv { bv = a; arg1 = i; }
    }
    eprintln!("prefill parity: arg1={arg1} arg2={arg2} max_abs={maxd:.6}");
    assert_eq!(arg1, arg2 as usize);
    assert!(maxd < 1e-3, "prefill logits berbeda: {maxd}");
}

#[test]
#[ignore = "butuh model Qwen2.5-1.5B di disk + GPU"]
fn dense_multislot_batch_parity() {
    if !Path::new(MODEL).exists() { eprintln!("lewati: model tidak ada"); return; }
    let toks_a: Vec<u32> = vec![198, 40, 1044, 264, 523];
    let toks_b: Vec<u32> = vec![100, 101, 102, 103, 104];
    let mut m = DenseGpuModel::open_with_slots(MODEL, 64, 2).unwrap();
    assert_eq!(m.n_slots(), 2);
    let mut na = Vec::new(); let mut nb = Vec::new();
    let mut la = Vec::new(); let mut lb = Vec::new();
    for pos in 0..5 {
        let last = pos == 4;
        let (x, lg) = m.decode_step_slot(toks_a[pos], pos, last, 0).unwrap();
        na.push(x); if last { la = lg; }
        let (y, lg) = m.decode_step_slot(toks_b[pos], pos, last, 1).unwrap();
        nb.push(y); if last { lb = lg; }
    }
    let mut bna = Vec::new(); let mut bnb = Vec::new();
    let mut bla = Vec::new(); let mut blb = Vec::new();
    for pos in 0..5 {
        let last = pos == 4;
        let (nx, lgs) = m.decode_batch_slots(&[toks_a[pos], toks_b[pos]], &[pos, pos], &[0, 1], last).unwrap();
        bna.push(nx[0]); bnb.push(nx[1]);
        if last {
            let v = lgs.len() / 2;
            bla = lgs[..v].to_vec(); blb = lgs[v..].to_vec();
        }
    }
    assert_eq!(na, bna, "next token slot0 batch beda");
    assert_eq!(nb, bnb, "next token slot1 batch beda");
    let maxd = la.iter().chain(&lb).zip(bla.iter().chain(&blb)).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    eprintln!("multislot batch parity: na={na:?} nb={nb:?} max_abs_logits={maxd:.6}");
    assert!(maxd < 1e-3, "logits multislot batch beda: {maxd}");
}

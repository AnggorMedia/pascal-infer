//! Uji QSA Qwen4: kompatibilitas dense <=2051 dan jalur sparse >2051.
use pascal_moe::gpu_engine::GpuModel;
use std::path::Path;
use std::time::Instant;
const MODEL: &str = "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";

#[test]
#[ignore = "butuh model Qwen4-35B + GPU"]
fn qsa_dense_compat() {
    if !Path::new(MODEL).exists() { return; }
    std::env::set_var("PASCAL_NO_CPU_TAIL", "1");
    let toks = [198u32, 40, 1044, 264];
    let mut ref_lg = Vec::new(); let mut ref_arg = 0u32;
    // pool kecil (64 MB) supaya dua model bisa hidup bersamaan dalam pagar.
    let mut m = GpuModel::open_with_slots(Path::new(MODEL), 2048, 64, 1).unwrap();
    m.reset_session(0).unwrap();
    for (pos, &t) in toks.iter().enumerate() {
        let (a, lg) = m.decode_step(t, pos, pos + 1 == toks.len(), 0).unwrap();
        if pos + 1 == toks.len() { ref_arg = a; ref_lg = lg; }
    }
    let mut m2 = GpuModel::open_with_slots(Path::new(MODEL), 2056, 64, 1).unwrap();
    for _ in 0..3 {
        let _ = m2.reset_session(0);
        if m2.decode_step(198, 0, false, 0).is_ok() { break; }
    }
    m2.reset_session(0).unwrap();
    let mut lg2 = Vec::new(); let mut arg2 = 0u32;
    for (pos, &t) in toks.iter().enumerate() {
        let (a, lg) = m2.decode_step(t, pos, pos + 1 == toks.len(), 0).unwrap();
        if pos + 1 == toks.len() { arg2 = a; lg2 = lg; }
    }
    let maxd = ref_lg.iter().zip(&lg2).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    eprintln!("qsa dense compat: arg_ref={ref_arg} arg_qsa={arg2} max_abs={maxd:.6}");
    assert_eq!(ref_arg, arg2);
    assert!(maxd < 1e-3, "dense compat max_abs {maxd}");
}

#[test]
#[ignore = "butuh model Qwen4-35B + GPU (prefill 2051 token ~1-2 menit)"]
fn qsa_sparse_run() {
    if !Path::new(MODEL).exists() { return; }
    std::env::set_var("PASCAL_NO_CPU_TAIL", "1");
    let mut m = GpuModel::open_with_slots(Path::new(MODEL), 2060, 0, 1).unwrap();
    for _ in 0..3 {
        let _ = m.reset_session(0);
        if m.decode_step(198, 0, false, 0).is_ok() { break; }
    }
    m.reset_session(0).unwrap();
    let toks: Vec<u32> = (0..2052u32).map(|i| 100 + (i * 37) % 5000).collect();
    let t0 = Instant::now();
    m.prefill(0, &toks[..2051], 0).unwrap();
    eprintln!("qsa prefill 2051 token: {:.2}s", t0.elapsed().as_secs_f64());
    // pos 2051: n_kv=2052 > dense_limit 2051 -> sparse (block 512 selesai)
    let t1 = Instant::now();
    let (arg, lg) = m.decode_step(toks[2051], 2051, true, 0).unwrap();
    let finite = lg.iter().all(|x| x.is_finite());
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    eprintln!("qsa sparse pos2051: arg={arg} finite={finite} maxlogit={mx:.3} dt={:.3}s", t1.elapsed().as_secs_f64());
    assert!(finite);
    // pos 2052: tail 1 token (n_blocks=513, tail=1) -> ids 512*4+1
    let t2 = Instant::now();
    let (arg2, lg2) = m.decode_step(toks[2051], 2052, true, 0).unwrap();
    let finite2 = lg2.iter().all(|x| x.is_finite());
    eprintln!("qsa sparse pos2052: arg={arg2} finite={finite2} dt={:.3}s", t2.elapsed().as_secs_f64());
    assert!(finite2);
}

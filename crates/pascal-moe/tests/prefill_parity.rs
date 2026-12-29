//! Paritas chunked prefill MoE vs decode token-demi-token (Qwen4/Qwen3.6/Coder).
use pascal_moe::gpu_engine::GpuModel;
use std::path::Path;
const QWEN4: &str = "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
const QWEN36: &str = "/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf";
const CODER: &str = "/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf";
fn parity(model: &str, toks: &[u32]) {
    if !Path::new(model).exists() { eprintln!("lewati: {model} tidak ada"); return; }
    std::env::set_var("PASCAL_NO_CPU_TAIL", "1");
    let mut m = GpuModel::open_with_slots(Path::new(model), 512, 0, 2).unwrap();
    m.reset_session(0).unwrap();
    let mut ref_lg = Vec::new(); let mut ref_arg = 0u32;
    for (pos, &t) in toks.iter().enumerate() {
        let (a, lg) = m.decode_step(t, pos, pos + 1 == toks.len(), 0).unwrap();
        if pos + 1 == toks.len() { ref_arg = a; ref_lg = lg; }
    }
    m.reset_session(0).unwrap();
    m.prefill(0, &toks[..toks.len() - 1], 0).unwrap();
    let (arg2, lg2) = m.decode_step(*toks.last().unwrap(), toks.len() - 1, true, 0).unwrap();
    let mut maxd = 0f32;
    for (a, b) in ref_lg.iter().zip(&lg2) { maxd = maxd.max((a - b).abs()); }
    eprintln!("prefill parity {}: arg_ref={ref_arg} arg_chunk={arg2} max_abs={maxd:.6}", Path::new(model).file_name().unwrap().to_str().unwrap());
    assert_eq!(ref_arg, arg2, "argmax beda");
    assert!(maxd < 1e-3, "max_abs logits beda: {maxd}");
}
#[test] #[ignore] fn moe_prefill_qwen4() { parity(QWEN4, &[198, 40, 1044, 264, 523, 100, 101, 102, 103]); }
#[test] #[ignore] fn moe_prefill_qwen36() { parity(QWEN36, &[198, 40, 1044, 264, 523, 100, 101, 102]); }
#[test] #[ignore] fn moe_prefill_coder() { parity(CODER, &[198, 40, 1044, 264, 523, 100, 101, 102]); }

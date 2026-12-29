use pascal_gguf::Gguf;
use pascal_kernels_ffi::Context;
use std::time::Instant;

fn fb(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

fn bench_one(ctx: &Context, label: &str, w_va: u64, w_bytes: usize, qtype: i32, ns: i32, m: i32, n_out: i32, k: i32, iters: usize) {
    let mut x = vec![0f32; m as usize * k as usize];
    for (i, v) in x.iter_mut().enumerate() { *v = (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0; }
    let d_x = ctx.malloc((x.len() * 4) as u64).unwrap();
    let kb32 = k / 32;
    let d_xq = ctx.malloc((m as usize * kb32 as usize * 40) as u64).unwrap();
    let d_y = ctx.malloc((ns as usize * m as usize * n_out as usize * 4) as u64).unwrap();
    ctx.copy_h2d(d_x, fb(&x)).unwrap();
    ctx.quantize_act_q8_1(d_x, d_xq, m, k).unwrap();
    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.3 {
        ctx.linear_quant_q8_1(w_va, d_xq, d_y, qtype, ns, m, n_out, k, false, false, 0).unwrap();
    }
    ctx.device_sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        ctx.linear_quant_q8_1(w_va, d_xq, d_y, qtype, ns, m, n_out, k, false, false, 0).unwrap();
    }
    ctx.device_sync().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = w_bytes as f64 * ns as f64;
    println!("{label}: {:.3} ms/iter  {:.1} GB/s (M={}, ns={}, bytes={:.2} MB)", dt * 1e3, bytes / dt / 1e9, m, ns, bytes / 1e6);
    ctx.free(d_x).unwrap(); ctx.free(d_xq).unwrap(); ctx.free(d_y).unwrap();
}

#[test]
fn bench_dp4a_q8() {
    let ctx = Context::new().unwrap();
    let g = Gguf::open("/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf").unwrap();
    let t = g.tensor("output.weight").unwrap();
    let w = g.read_tensor(t).unwrap();
    let d_w = ctx.malloc(w.len() as u64).unwrap();
    ctx.copy_h2d(d_w, &w).unwrap();
    for m in [1, 4] {
        bench_one(&ctx, &format!("Q6_K output 248320x2048"), d_w, w.len(), 14, 1, m, t.dims[1] as i32, t.dims[0] as i32, 30);
    }
    ctx.free(d_w).unwrap();

    let t = g.tensor("blk.39.attn_k.weight").unwrap();
    let code = match format!("{:?}", t.dtype).as_str() { "Q8_0" => 8, other => panic!("dtype tak terduga: {other}") };
    eprintln!("attn_k dims={:?} dtype={:?} nbytes={}", t.dims, t.dtype, t.nbytes());
    let w = g.read_tensor(t).unwrap();
    let d_w = ctx.malloc(w.len() as u64).unwrap();
    ctx.copy_h2d(d_w, &w).unwrap();
    for m in [1, 4] {
        bench_one(&ctx, "Q8_0 attn_k 2048x2048", d_w, w.len(), code, 1, m, t.dims[1] as i32, t.dims[0] as i32, 100);
    }
    ctx.free(d_w).unwrap();

    let t = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let dims = &t.dims;
    let k = dims[0] as usize; let n_ff = dims[1] as usize; let n_exp = dims[2] as usize;
    let row_bytes = t.nbytes() as usize / (n_ff * n_exp);
    let expert_bytes = row_bytes * n_ff;
    let all = g.read_tensor(t).unwrap();
    let mut table = Vec::new();
    let mut vas = Vec::new();
    for e in 0..8 {
        let raw = &all[e * expert_bytes..(e + 1) * expert_bytes];
        let va = ctx.malloc(raw.len() as u64).unwrap();
        ctx.copy_h2d(va, raw).unwrap();
        vas.push(va);
        table.extend_from_slice(&va.to_le_bytes());
    }
    let d_tab = ctx.malloc(table.len() as u64).unwrap();
    ctx.copy_h2d(d_tab, &table).unwrap();
    let mut x = vec![0f32; 4 * k];
    for (i, v) in x.iter_mut().enumerate() { *v = (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0; }
    let d_x = ctx.malloc((x.len() * 4) as u64).unwrap(); ctx.copy_h2d(d_x, fb(&x)).unwrap();
    let d_xq = ctx.malloc((4 * (k / 32) * 40) as u64).unwrap();
    ctx.quantize_act_q8_1(d_x, d_xq, 4, k as i32).unwrap();
    let d_y = ctx.malloc((8 * 4 * n_ff * 4) as u64).unwrap();
    for m in [1, 4] {
        let tw = Instant::now();
        while tw.elapsed().as_secs_f64() < 0.3 {
            ctx.linear_quant_q8_1(d_tab, d_xq, d_y, 22, 8, m, n_ff as i32, k as i32, true, false, 0).unwrap();
        }
        ctx.device_sync().unwrap();
        let it = 100;
        let t0 = Instant::now();
        for _ in 0..it {
            ctx.linear_quant_q8_1(d_tab, d_xq, d_y, 22, 8, m, n_ff as i32, k as i32, true, false, 0).unwrap();
        }
        ctx.device_sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / it as f64;
        println!("8x expert gate IQ2_S 512x2048 (M={m}, ns=8): {:.3} ms/iter {:.1} GB/s", dt * 1e3, (expert_bytes * 8) as f64 / dt / 1e9);
    }
    ctx.free(d_x).unwrap(); ctx.free(d_xq).unwrap(); ctx.free(d_y).unwrap(); ctx.free(d_tab).unwrap();
    for va in vas { ctx.free(va).unwrap(); }
    let _ = n_exp;
}

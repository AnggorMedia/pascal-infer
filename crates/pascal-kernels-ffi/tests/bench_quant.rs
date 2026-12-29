use pascal_gguf::{GgmlType, Gguf};
use pascal_kernels_ffi::Context;
use std::time::Instant;

fn fb(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()*4) } }
fn fb_mut(v: &mut [f32]) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len()*4) } }

fn bench(ctx: &Context, label: &str, w: &[u8], qtype: i32, ns: i32, m: i32, n_out: i32, k: i32, w_is_table: bool, w_va_in: u64) {
    let mut x = vec![0.01f32; (ns as usize * if w_is_table { m as usize } else { m as usize } * k as usize).max(1) * if w_is_table { ns as usize } else { 1 }];
    if x.len() > 100_000 { x.truncate(m as usize * k as usize); }
    for (i,v) in x.iter_mut().enumerate() { *v = ((i % 97) as f32 - 48.0)/1000.0; }
    let d_x = ctx.malloc((x.len()*4) as u64).unwrap();
    ctx.copy_h2d(d_x, fb(&x)).unwrap();
    let d_y = ctx.malloc((ns as usize * m as usize * n_out as usize * 4) as u64).unwrap();
    let w_va = if w_is_table { w_va_in } else {
        let va = ctx.malloc(w.len() as u64).unwrap();
        ctx.copy_h2d(va, w).unwrap();
        va
    };
    let iters = if w.len() > 10_000_000 { 30 } else { 100 };
    // warmup ~200ms agar GPU naik dari P8 ke boost clock
    let tw = Instant::now();
    while tw.elapsed().as_secs_f64() < 0.2 {
        ctx.linear_quant_f32(w_va, d_x, d_y, qtype, ns, m, n_out, k, w_is_table, false, 0).unwrap();
    }
    ctx.device_sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        ctx.linear_quant_f32(w_va, d_x, d_y, qtype, ns, m, n_out, k, w_is_table, false, 0).unwrap();
    }
    ctx.device_sync().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = w.len() as f64 * ns as f64;
    println!("{label}: {:.3} ms/iter  {:.2} GB/s (bytes={:.2} MB, n_out={} k={} m={} ns={})", dt*1e3, bytes/dt/1e9, bytes/1e6, n_out, k, m, ns);
    ctx.free(d_x).unwrap(); ctx.free(d_y).unwrap();
    if !w_is_table { ctx.free(w_va).unwrap(); }
}

#[test]
fn bench_kernels() {
    let ctx = Context::new().unwrap();
    let g = Gguf::open("/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf").unwrap();
    // output head Q6_K 248320 x 2048
    let t = g.tensor("output.weight").unwrap();
    let w = g.read_tensor(t).unwrap();
    bench(&ctx, "output Q6_K (248320x2048, M1)", &w, 14, 1, 1, t.dims[1] as i32, t.dims[0] as i32, false, 0);
    // attn_q layer full-attention pertama (blk.3): qtype mengikuti dtype asli
    // tensor di berkas (Q6_K pada Qwen3.6 saat ini; kode lama memasang Q8_0
    // secara membabi-buta sehingga kernel membaca melewati alokasi).
    let t = g.tensor("blk.3.attn_q.weight").unwrap();
    let typ = match t.dtype {
        GgmlType::Q8_0 => 8,
        GgmlType::Q6K => 14,
        GgmlType::Q4K => 12,
        GgmlType::Q5K => 13,
        other => panic!("dtype attn_q tak terduga untuk bench: {other:?}"),
    };
    let w = g.read_tensor(t).unwrap();
    bench(&ctx, "attn_q (M1)", &w, typ, 1, 1, t.dims[1] as i32, t.dims[0] as i32, false, 0);
    // expert IQ2_S 8 slices of 512x2048 -> read first 8 expert slices
    let t = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let dims = &t.dims;
    let k = dims[0] as usize; let n_ff = dims[1] as usize; let n_exp = dims[2] as usize;
    let row_bytes = t.nbytes() as usize / (n_ff*n_exp);
    let expert_bytes = row_bytes * n_ff;
    let all = g.read_tensor(t).unwrap();
    let mut table = Vec::new();
    let mut vas = Vec::new();
    for e in 0..8 {
        let raw = &all[e*expert_bytes..(e+1)*expert_bytes];
        let va = ctx.malloc(raw.len() as u64).unwrap();
        ctx.copy_h2d(va, raw).unwrap();
        vas.push(va);
        table.extend_from_slice(&va.to_le_bytes());
    }
    let d_tab = ctx.malloc(table.len() as u64).unwrap();
    ctx.copy_h2d(d_tab, &table).unwrap();
    let one = &all[..expert_bytes];
    // allocate dummy x/y + time via bench with table? bench expects w bytes length for traffic; pass one expert bytes*nslice manually
    let x = vec![0.01f32; k];
    let d_x = ctx.malloc((x.len()*4) as u64).unwrap(); ctx.copy_h2d(d_x, fb(&x)).unwrap();
    let d_y = ctx.malloc((8*n_ff*4) as u64).unwrap();
    ctx.linear_quant_f32(d_tab, d_x, d_y, 22, 8, 1, n_ff as i32, k as i32, true, false, 0).unwrap();
    ctx.device_sync().unwrap();
    let it = 100;
    let t0 = Instant::now();
    for _ in 0..it {
        ctx.linear_quant_f32(d_tab, d_x, d_y, 22, 8, 1, n_ff as i32, k as i32, true, false, 0).unwrap();
    }
    ctx.device_sync().unwrap();
    let dt = t0.elapsed().as_secs_f64()/it as f64;
    println!("8x expert gate IQ2_S (512x2048, M1): {:.3} ms/iter {:.2} GB/s (bytes={:.2} MB)", dt*1e3, (expert_bytes*8) as f64/dt/1e9, (expert_bytes*8) as f64/1e6);
    let _ = one;
    ctx.free(d_x).unwrap(); ctx.free(d_y).unwrap(); ctx.free(d_tab).unwrap();
    for va in vas { ctx.free(va).unwrap(); }
}

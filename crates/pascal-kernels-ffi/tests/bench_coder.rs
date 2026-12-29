use pascal_gguf::Gguf;
use pascal_kernels_ffi::Context;
use std::time::Instant;

fn fb(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

#[test]
fn bench_coder_q3k() {
    let ctx = Context::new().unwrap();
    let g = Gguf::open("/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf").unwrap();
    for (name, qcode) in [("blk.0.ffn_gate_exps.weight", 11), ("blk.0.ffn_up_exps.weight", 11), ("blk.0.ffn_down_exps.weight", 11)] {
        let t = g.tensor(name).unwrap();
        let dims = &t.dims;
        let k = dims[0] as usize; let n_out = dims[1] as usize; let n_exp = dims[2] as usize;
        let raw = g.read_tensor(t).unwrap();
        let per = raw.len() / n_exp;
        let d_w = ctx.malloc(raw.len() as u64).unwrap();
        ctx.copy_h2d(d_w, &raw).unwrap();
        let mut table = Vec::new();
        for e in 0..8usize { table.extend_from_slice(&(d_w + (e*per) as u64).to_le_bytes()); }
        let d_tab = ctx.malloc(table.len() as u64).unwrap(); ctx.copy_h2d(d_tab, &table).unwrap();
        let m = 1usize;
        let mut x = vec![0f32; m * k];
        for (i, v) in x.iter_mut().enumerate() { *v = (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0; }
        let d_x = ctx.malloc((x.len()*4) as u64).unwrap(); ctx.copy_h2d(d_x, fb(&x)).unwrap();
        let d_xq = ctx.malloc((m * (k/32) * 40) as u64).unwrap();
        ctx.quantize_act_q8_1(d_x, d_xq, m as i32, k as i32).unwrap();
        let d_y = ctx.malloc((8 * m * n_out * 4) as u64).unwrap();
        for _ in 0..5 { ctx.linear_quant_q8_1(d_tab, d_xq, d_y, qcode, 8, m as i32, n_out as i32, k as i32, true, false, 0).unwrap(); }
        ctx.device_sync().unwrap();
        let it = 50;
        let t0 = Instant::now();
        for _ in 0..it { ctx.linear_quant_q8_1(d_tab, d_xq, d_y, qcode, 8, m as i32, n_out as i32, k as i32, true, false, 0).unwrap(); }
        ctx.device_sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / it as f64;
        println!("{name} dims={dims:?} per={per} : {:.3} ms  {:.1} GB/s  (8 slices={:.2} MB)", dt*1e3, (per*8) as f64/dt/1e9, (per*8) as f64/1e6);
        ctx.free(d_x).unwrap(); ctx.free(d_xq).unwrap(); ctx.free(d_y).unwrap(); ctx.free(d_tab).unwrap(); ctx.free(d_w).unwrap();
    }
}

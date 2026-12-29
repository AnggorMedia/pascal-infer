// Micro-bench matvec_quant_q8_1 pada P4000: throughput GB/s per tipe kuant.
use anyhow::Result;
use pascal_kernels_ffi::Context;

fn now() -> std::time::Instant { std::time::Instant::now() }

fn bench(ctx: &Context, name: &str, qtype: i32, row_bytes: usize, n_out: usize, k_dim: usize,
         m_rows: i32, iters: usize) -> Result<()> {
    let x_bytes = ((k_dim / 32) * 40 * m_rows.max(1) as usize) as usize;
    let w_bytes = (row_bytes * n_out) as u64;
    let y_bytes = ((n_out * m_rows.max(1) as usize) * 4) as u64;
    let w_va = ctx.malloc(w_bytes)?;
    let x_va = ctx.malloc(x_bytes as u64)?;
    let y_va = ctx.malloc(y_bytes)?;
    let wbuf = vec![0x55u8; w_bytes as usize];
    let xbuf = vec![0u8; x_bytes];
    ctx.copy_h2d(w_va, &wbuf)?;
    ctx.copy_h2d(x_va, &xbuf)?;
    // warmup
    for _ in 0..20 {
        ctx.linear_quant_q8_1(w_va, x_va, y_va, qtype, 1, m_rows, n_out as i32, k_dim as i32, false, false, 0)?;
    }
    ctx.device_sync()?;
    let t = now();
    for _ in 0..iters {
        ctx.linear_quant_q8_1(w_va, x_va, y_va, qtype, 1, m_rows, n_out as i32, k_dim as i32, false, false, 0)?;
    }
    let t_cpu = t.elapsed();
    ctx.device_sync()?;
    let dt = t.elapsed().as_secs_f64();
    println!("  [cpu-enqueue {:.3}s / {iters}]", t_cpu.as_secs_f64());
    let gb = (row_bytes * n_out * iters) as f64 / 1e9;
    println!("{name} Q{qtype} m_rows={m_rows}: {gb:.0} MB dalam {dt:.3}s = {:.1} GB/s", gb / dt);
    Ok(())
}

fn bench_slices(ctx: &Context, name: &str, qtype: i32, row_bytes: usize, n_out: usize,
                k_dim: usize, slices: usize, iters: usize) -> Result<()> {
    // Bentuk panggilan engine: w_is_table=true, n_slices=slices, m_rows=1,
    // x tunggal dibagi semua slice.
    let x_bytes = ((k_dim / 32) * 40) as usize;
    let w_bytes = (row_bytes * n_out * slices) as u64;
    let y_bytes = ((n_out * slices) * 4) as u64;
    let w_va = ctx.malloc(w_bytes)?;
    let x_va = ctx.malloc(x_bytes as u64)?;
    let y_va = ctx.malloc(y_bytes)?;
    let tab_va = ctx.malloc((slices * 8) as u64)?;
    let wbuf = vec![0x55u8; w_bytes as usize];
    let xbuf = vec![0u8; x_bytes];
    ctx.copy_h2d(w_va, &wbuf)?;
    ctx.copy_h2d(x_va, &xbuf)?;
    let tab: Vec<u64> = (0..slices).map(|i| w_va + (i * row_bytes * n_out) as u64).collect();
    ctx.copy_h2d(tab_va, unsafe { std::slice::from_raw_parts(tab.as_ptr() as *const u8, slices * 8) })?;
    for _ in 0..20 {
        ctx.linear_quant_q8_1(tab_va, x_va, y_va, qtype, slices as i32, 1, n_out as i32, k_dim as i32, true, false, 0)?;
    }
    ctx.device_sync()?;
    let t = now();
    for _ in 0..iters {
        ctx.linear_quant_q8_1(tab_va, x_va, y_va, qtype, slices as i32, 1, n_out as i32, k_dim as i32, true, false, 0)?;
    }
    let t_cpu = t.elapsed();
    ctx.device_sync()?;
    let dt = t.elapsed().as_secs_f64();
    println!("  [cpu-enqueue {:.3}s / {iters}]", t_cpu.as_secs_f64());
    let gb = (row_bytes * n_out * slices * iters) as f64 / 1e9;
    println!("{name} Q{qtype} slices={slices}: {gb:.0} MB dalam {dt:.3}s = {:.1} GB/s", gb / dt);
    Ok(())
}

fn main() -> Result<()> {
    let ctx = Context::new()?;
    // warm GPU clocks/allocator
    bench(&ctx, "warm", 14, 1680, 8192, 2048, 1, 20000)?;
    for &(name, n, k) in &[
        ("rec-qkv", 8192, 2048), ("rec-gate", 4096, 2048), ("rec-out", 2048, 4096),
        ("attn-wq", 4096, 2048), ("attn-wk", 512, 2048), ("attn-wo", 2048, 4096),
        ("head-sim", 8192, 2048),
    ] {
        bench(&ctx, name, 14, k / 256 * 210, n, k, 1, 1000)?;
        ctx.device_sync()?;
    }
    bench(&ctx, "L39-wq", 8, 2048 / 32 * 34, 4096, 2048, 1, 1000)?;
    bench(&ctx, "L39-wo", 8, 4096 / 32 * 34, 2048, 4096, 1, 1000)?;
    for sl in [1usize, 2, 4, 6, 8] {
        bench_slices(&ctx, "iq2s-gate", 22, 2048/256*82, 512, 2048, sl, 500)?;
        bench_slices(&ctx, "iq3s-down", 21, 512/256*110, 2048, 512, sl, 500)?;
    }
    Ok(())
}

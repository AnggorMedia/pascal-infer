//! Paritas kernel `pascal_linear_quant_q8_1` (jalur dp4a) vs referensi CPU
//! memakai aktivasi Q8_1 yang sama persis (dequantized), pada tensor GGUF nyata.
use pascal_gguf::{Gguf, GgmlType};
use pascal_kernels_ffi::Context;
use pascal_quant::dequant_to_f32_scalar;
use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;

fn qcode(t: GgmlType) -> i32 {
    match t {
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 8,
        GgmlType::Q2K => 10,
        GgmlType::Q3K => 11,
        GgmlType::Q4K => 12,
        GgmlType::Q5K => 13,
        GgmlType::Q6K => 14,
        GgmlType::IQ3S => 21,
        GgmlType::IQ2S => 22,
        GgmlType::IQ4XS => 23,
        _ => -1,
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

/// Kuantisasi Q8_1 CPU (identik dengan quantize_q8_1_kernel). Mengembalikan
/// buffer 40B/blok dan vektor x hasil dekuantisasi.
fn quant_q8_1_cpu(xs: &[f32], m_rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let kb = k / 32;
    let mut buf = vec![0u8; m_rows * kb * 40];
    let mut xhat = vec![0f32; xs.len()];
    for m in 0..m_rows {
        for b in 0..kb {
            let src = &xs[m * k + b * 32..m * k + b * 32 + 32];
            let amax = src.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            let o = &mut buf[(m * kb + b) * 40..(m * kb + b + 1) * 40];
            o[0..4].copy_from_slice(&d.to_le_bytes());
            let mut sum = 0i32;
            for i in 0..32 {
                let q = (src[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                o[8 + i] = q as u8;
                sum += q as i32;
                xhat[m * k + b * 32 + i] = q as f32 * d;
            }
            let s = d * sum as f32;
            o[4..8].copy_from_slice(&s.to_le_bytes());
        }
    }
    (buf, xhat)
}

#[test]
fn paritas_q8_1_dp4a_semua_tipe() {
    let models = [
        "/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf",
        "/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf",
    ];
    let ctx = Context::new().expect("koneksi CUDA gagal");
    let mut done: HashSet<String> = HashSet::new();
    for path in models {
        if !std::path::Path::new(path).exists() {
            continue;
        }
        let g = Gguf::open(path).expect("buka GGUF");
        for t in &g.tensors {
            let code = qcode(t.dtype);
            let key = format!("{:?}", t.dtype);
            if code < 0 || done.contains(&key) {
                continue;
            }
            if t.dims.len() < 2 || t.dims[0] % 256 != 0 {
                continue;
            }
            let k = t.dims[0] as usize;
            let rows_total: u64 = t.dims[1..].iter().product();
            if rows_total < 4 {
                continue;
            }
            let nbytes = t.nbytes() as usize;
            let row_bytes = nbytes / rows_total as usize;
            if row_bytes < 32 {
                continue;
            }
            let n_out = 4usize;
            let mut w_raw = vec![0u8; row_bytes * n_out];
            let f: File = g.try_clone_file().expect("clone file");
            f.read_exact_at(&mut w_raw, g.tensor_file_offset(t)).expect("baca slice");
            let mut w_f32 = vec![0f32; k * n_out];
            dequant_to_f32_scalar(t.dtype, &w_raw, k * n_out, &mut w_f32).expect("dequant CPU");

            let m_rows = 5usize;
            let mut xs = vec![0f32; m_rows * k];
            for (i, v) in xs.iter_mut().enumerate() {
                *v = (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0;
            }
            let (xq_cpu, _xhat_cpu) = quant_q8_1_cpu(&xs, m_rows, k);

            let d_w = ctx.malloc(w_raw.len() as u64).unwrap();
            let d_x = ctx.malloc((m_rows * k * 4) as u64).unwrap();
            let d_xq = ctx.malloc(xq_cpu.len() as u64).unwrap();
            let d_y = ctx.malloc((n_out * m_rows * 4) as u64).unwrap();
            ctx.copy_h2d(d_w, &w_raw).unwrap();
            ctx.copy_h2d(d_x, f32_bytes(&xs)).unwrap();
            ctx.quantize_act_q8_1(d_x, d_xq, m_rows as i32, k as i32).unwrap();
            ctx.linear_quant_q8_1(
                d_w, d_xq, d_y, code, 1, m_rows as i32, n_out as i32, k as i32, false, false, 0,
            )
            .unwrap_or_else(|e| panic!("kernel q8_1 {:?} {}: {e}", t.dtype, t.name));
            ctx.device_sync().unwrap();
            let mut y = vec![0f32; n_out * m_rows];
            ctx.copy_d2h(f32_bytes_mut(&mut y), d_y).unwrap();
            let mut xq_gpu = vec![0u8; xq_cpu.len()];
            ctx.copy_d2h(&mut xq_gpu, d_xq).unwrap();
            if xq_gpu != xq_cpu {
                let cnt = (0..xq_cpu.len()).filter(|&i| xq_cpu[i] != xq_gpu[i]).count();
                println!("INFO {:?}: kuantisasi GPU beda {} byte dari CPU (pembulatan)", t.dtype, cnt);
            }
            // oracle dihitung dari buffer Q8_1 yang benar-benar dipakai GPU
            let kb = k / 32;
            let mut xhat = vec![0f32; m_rows * k];
            for m in 0..m_rows {
                for b in 0..kb {
                    let o = &xq_gpu[(m * kb + b) * 40..(m * kb + b + 1) * 40];
                    let d = f32::from_le_bytes([o[0], o[1], o[2], o[3]]);
                    for i in 0..32 {
                        xhat[m * k + b * 32 + i] = o[8 + i] as i8 as f32 * d;
                    }
                }
            }

            let mut max_rel = 0f64;
            let mut max_rel_raw = 0f64;
            let mut max_abs_ratio = 0f64;
            for r in 0..n_out {
                for m in 0..m_rows {
                    let mut want = 0f64;
                    let mut want_raw = 0f64;
                    let mut sum_abs = 0f64;
                    for i in 0..k {
                        want += w_f32[r * k + i] as f64 * xhat[m * k + i] as f64;
                        want_raw += w_f32[r * k + i] as f64 * xs[m * k + i] as f64;
                        sum_abs += (w_f32[r * k + i] as f64 * xhat[m * k + i] as f64).abs();
                    }
                    let got = y[m * n_out + r] as f64;
                    let rel = (got - want).abs() / want.abs().max(1e-4);
                    max_rel = max_rel.max(rel);
                    let rel_raw = (got - want_raw).abs() / want_raw.abs().max(1e-4);
                    max_rel_raw = max_rel_raw.max(rel_raw);
                    let ar = (got - want).abs() / sum_abs.max(1e-6);
                    max_abs_ratio = max_abs_ratio.max(ar);
                    assert!(
                        (got - want).abs() <= 1e-4 * sum_abs + 1e-5,
                        "q8_1 {:?} {} row {r} m {m}: got {got} want {want} (want_raw {want_raw}, sum_abs {sum_abs}, diff {})",
                        t.dtype, t.name, (got - want).abs()
                    );
                }
            }
            println!(
                "OK q8_1 {:?} {} k={} max_rel(q8_ref)={:.3e} max_rel(f32_x)={:.3e} max_abs/sum_abs={:.3e}",
                t.dtype, t.name, k, max_rel, max_rel_raw, max_abs_ratio
            );
            done.insert(key);
            ctx.free(d_w).unwrap();
            ctx.free(d_x).unwrap();
            ctx.free(d_xq).unwrap();
            ctx.free(d_y).unwrap();
        }
    }
    assert!(done.len() >= 8, "terlalu sedikit tipe teruji: {:?}", done);
}

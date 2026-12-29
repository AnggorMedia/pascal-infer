//! Paritas kernel GPU `pascal_linear_quant_f32` vs dequant+dot CPU pada tensor
//! GGUF nyata untuk semua tipe yang dipakai model MoE di CT 102.
//! Jalankan di CT 102 (butuh GPU + berkas model): cargo test -p pascal-kernels-ffi --test quant_matvec -- --nocapture

use pascal_gguf::{Gguf, GgmlType};
use pascal_kernels_ffi::Context;
use pascal_quant::dequant_to_f32_scalar;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

fn qcode(t: GgmlType) -> i32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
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
        GgmlType::BF16 => 30,
        _ => -1,
    }
}

#[test]
fn paritas_semua_tipe_quant_pada_model_nyata() {
    let models = [
        "/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf",
        "/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf",
    ];
    let ctx = Context::new().expect("koneksi CUDA gagal");
    let mut tested: HashMap<String, f64> = HashMap::new();

    for path in models {
        if !std::path::Path::new(path).exists() {
            continue;
        }
        let g = Gguf::open(path).expect("buka GGUF");
        for t in &g.tensors {
            let code = qcode(t.dtype);
            if code < 0 || tested.contains_key(&format!("{:?}", t.dtype)) {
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
            if nbytes / (rows_total as usize) < 32 {
                continue;
            }
            let row_bytes = nbytes / rows_total as usize;
            let n_out = 4usize;
            let mut w_raw = vec![0u8; row_bytes * n_out];
            let f: File = g.try_clone_file().expect("clone file");
            f.read_exact_at(&mut w_raw, g.tensor_file_offset(t)).expect("baca slice");

            let mut w_f32 = vec![0f32; k * n_out];
            dequant_to_f32_scalar(t.dtype, &w_raw, k * n_out, &mut w_f32).expect("dequant CPU");

            // aktivasi deterministik
            let mut xs = vec![0f32; 3 * k];
            for (i, v) in xs.iter_mut().enumerate() {
                *v = (((i * 37 + 13) % 97) as f32 - 48.0) / 48.0;
            }
            let m_rows = 3usize;

            let d_w = ctx.malloc(w_raw.len() as u64).unwrap();
            let d_x = ctx.malloc((xs.len() * 4) as u64).unwrap();
            let d_y = ctx.malloc((n_out * m_rows * 4) as u64).unwrap();
            ctx.copy_h2d(d_w, &w_raw).unwrap();
            ctx.copy_h2d(d_x, bytemuck_f32(&xs)).unwrap();
            ctx.linear_quant_f32(
                d_w, d_x, d_y, code, 1, m_rows as i32, n_out as i32, k as i32, false, false, 0,
            )
            .unwrap_or_else(|e| panic!("kernel {:?} {:?}: {e}", t.dtype, t.name));
            ctx.device_sync().unwrap();
            let mut y = vec![0f32; n_out * m_rows];
            ctx.copy_d2h(bytemuck_f32_mut(&mut y), d_y).unwrap();

            let mut max_rel: f64 = 0.0;
            let mut max_abs_y: f64 = 0.0;
            for r in 0..n_out {
                for m in 0..m_rows {
                    let mut want = 0f64;
                    for i in 0..k {
                        want += w_f32[r * k + i] as f64 * xs[m * k + i] as f64;
                    }
                    let got = y[m * n_out + r] as f64;
                    max_abs_y = max_abs_y.max(want.abs());
                    let rel = (got - want).abs() / want.abs().max(1e-6);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                    assert!(
                        (got - want).abs() <= 2e-4 * want.abs().max(1.0) + 1e-4,
                        "tipe {:?} tensor {} row {r} m {m}: got {got} want {want} (buf 0..16: {:?})",
                        t.dtype, t.name, &y[..8.min(y.len())]
                    );
                }
            }
            println!(
                "OK {:?} tensor {} k={} row_bytes={} max_rel={:.3e} max_abs_y={:.3}",
                t.dtype, t.name, k, row_bytes, max_rel, max_abs_y
            );
            tested.insert(format!("{:?}", t.dtype), max_rel);
            ctx.free(d_w).unwrap();
            ctx.free(d_x).unwrap();
            ctx.free(d_y).unwrap();
        }
    }
    println!("tipe diuji: {:?}", tested.keys().collect::<Vec<_>>());
    assert!(
        tested.len() >= 10,
        "terlalu sedikit tipe diuji: {:?}",
        tested.keys().collect::<Vec<_>>()
    );
}

#[inline]
fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
#[inline]
fn bytemuck_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[test]
fn paritas_mode_slice_expert_dan_x_terpisah() {
    let path = "/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf";
    if !std::path::Path::new(path).exists() {
        return;
    }
    let g = Gguf::open(path).unwrap();
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
        .expect("tensor gate_exps");
    assert_eq!(t.dtype, GgmlType::IQ2S);
    assert_eq!(t.dims.len(), 3);
    let k = t.dims[0] as usize;
    let n_ff = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let row_bytes = (t.nbytes() as usize) / (n_ff * n_exp);
    let n_out = 4usize;
    let m_rows = 2usize;
    let experts = [0usize, 7usize, 231usize];
    let ns = experts.len();

    let ctx = Context::new().unwrap();
    let f = g.try_clone_file().unwrap();
    let base_off = g.tensor_file_offset(t);
    let expert_bytes = row_bytes * n_ff;
    let mut w_raws = Vec::new();
    let mut w_vas = Vec::new();
    for &e in &experts {
        let mut raw = vec![0u8; row_bytes * n_out];
        f.read_exact_at(&mut raw, base_off + (e * expert_bytes) as u64)
            .unwrap();
        let va = ctx.malloc(raw.len() as u64).unwrap();
        ctx.copy_h2d(va, &raw).unwrap();
        w_raws.push(raw);
        w_vas.push(va);
    }
    let mut wtab_bytes = Vec::new();
    for va in &w_vas {
        wtab_bytes.extend_from_slice(&va.to_le_bytes());
    }
    let d_wtab = ctx.malloc(wtab_bytes.len() as u64).unwrap();
    ctx.copy_h2d(d_wtab, &wtab_bytes).unwrap();

    let mut xs = vec![0f32; ns * m_rows * k];
    for (i, v) in xs.iter_mut().enumerate() {
        *v = (((i * 53 + 7) % 101) as f32 - 50.0) / 50.0;
    }
    let mut x_vas = Vec::new();
    let mut slice_bytes = Vec::new();
    for s in 0..ns {
        let sl = &xs[s * m_rows * k..(s + 1) * m_rows * k];
        let va = ctx.malloc((sl.len() * 4) as u64).unwrap();
        ctx.copy_h2d(va, bytemuck_f32(sl)).unwrap();
        x_vas.push(va);
        slice_bytes.extend_from_slice(&va.to_le_bytes());
    }
    let d_xtab = ctx.malloc(slice_bytes.len() as u64).unwrap();
    ctx.copy_h2d(d_xtab, &slice_bytes).unwrap();
    let d_y = ctx.malloc((ns * m_rows * n_out * 4) as u64).unwrap();

    ctx.linear_quant_f32(
        d_wtab, d_xtab, d_y, qcode(t.dtype), ns as i32, m_rows as i32, n_out as i32,
        k as i32, true, true, 0,
    )
    .unwrap();
    ctx.device_sync().unwrap();
    let mut y = vec![0f32; ns * m_rows * n_out];
    ctx.copy_d2h(bytemuck_f32_mut(&mut y), d_y).unwrap();

    for s in 0..ns {
        let mut wf = vec![0f32; k * n_out];
        dequant_to_f32_scalar(t.dtype, &w_raws[s], k * n_out, &mut wf).unwrap();
        for r in 0..n_out {
            for m in 0..m_rows {
                let mut want = 0f64;
                for i in 0..k {
                    want += wf[r * k + i] as f64 * xs[(s * m_rows + m) * k + i] as f64;
                }
                let got = y[(s * m_rows + m) * n_out + r] as f64;
                assert!(
                    (got - want).abs() <= 2e-4 * want.abs().max(1.0) + 1e-4,
                    "slice {s} row {r} m {m}: got {got} want {want}"
                );
            }
        }
    }
    for va in w_vas { ctx.free(va).unwrap(); }
    for va in x_vas { ctx.free(va).unwrap(); }
    ctx.free(d_wtab).unwrap();
    ctx.free(d_xtab).unwrap();
    ctx.free(d_y).unwrap();
}

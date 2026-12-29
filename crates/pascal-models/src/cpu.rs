//! Primitif numerik f32 di CPU host.
//!
//! Semua fungsi di sini murni f32 dan tidak memakai GPU. Tujuannya: jalur
//! referensi yang mudah diverifikasi (T3.1 = kebenaran numerik dulu).
//! Layout aktivasi kanonik: `[n_tokens][dim]` (token-major, baris kontigu).

/// RMSNorm satu baris: `y = x / sqrt(mean(x^2) + eps) * w`.
pub fn rmsnorm_row(x: &[f32], w: &[f32], eps: f32, y: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), y.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        y[i] = x[i] * scale * w[i];
    }
}

/// RMSNorm untuk banyak baris sekaligus (`n_rows` baris, masing-masing `dim`).
pub fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32, n_rows: usize, dim: usize, y: &mut [f32]) {
    for r in 0..n_rows {
        let o = r * dim;
        rmsnorm_row(&x[o..o + dim], w, eps, &mut y[o..o + dim]);
    }
}

/// `y = x[m, k] · W[n, k]ᵀ + b` (W baris-per-vektor-keluaran, layout GGUF).
///
/// Transposisi internal dipakai supaya inner loop jalan di memori kontigu
/// (m-arah), sehingga bobot dibaca **sekali** untuk seluruh M token.
pub fn linear(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_out: usize,
    y: &mut [f32],
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n_out * k);
    debug_assert_eq!(y.len(), m * n_out);

    // xt: [k][m] supaya inner loop jalan di sepanjang m (mudah divektorisasi
    // dan bobot dibaca sekali untuk seluruh M token).
    let mut xt = vec![0.0f32; k * m];
    for t in 0..m {
        let src = &x[t * k..t * k + k];
        for i in 0..k {
            xt[i * m + t] = src[i];
        }
    }

    // yt: [n_out][m]; baris-baris n_out dibagi ke beberapa thread.
    let mut yt = vec![0.0f32; n_out * m];
    let n_threads = n_threads(n_out);
    let per = n_out.div_ceil(n_threads);
    std::thread::scope(|sc| {
        for (ti, chunk) in yt.chunks_mut(per * m).enumerate() {
            let xt = &xt;
            let base = ti * per;
            sc.spawn(move || {
                let rows = chunk.len() / m;
                for r in 0..rows {
                    let n = base + r;
                    let wrow = &w[n * k..n * k + k];
                    let drow = &mut chunk[r * m..r * m + m];
                    let bias = b.map_or(0.0, |bb| bb[n]);
                    for t in 0..m {
                        drow[t] = bias;
                    }
                    for (i, &wv) in wrow.iter().enumerate() {
                        let xrow = &xt[i * m..i * m + m];
                        for t in 0..m {
                            drow[t] += wv * xrow[t];
                        }
                    }
                }
            });
        }
    });

    for n in 0..n_out {
        let src = &yt[n * m..n * m + m];
        for t in 0..m {
            y[t * n_out + n] = src[t];
        }
    }
}

/// Jumlah thread kerja untuk satu matvec/GEMM (`0` bila hasil terlalu kecil).
fn n_threads(n_out: usize) -> usize {
    let hw = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    if n_out < 64 {
        1
    } else {
        hw.max(1)
    }
}

/// SwiGLU: `y = silu(gate) * up`.
pub fn silu_mul(gate: &[f32], up: &[f32], y: &mut [f32]) {
    for i in 0..y.len() {
        let g = gate[i];
        y[i] = (g / (1.0 + (-g).exp())) * up[i];
    }
}

/// RoPE gaya NeoX: pasangan `(i, i + rope_dim/2)`, `angle = pos * base^(-2i/rope_dim)`.
///
/// `x` berlayout `[n_tokens][n_heads][head_dim]`, dirotasi in-place.
#[allow(clippy::too_many_arguments)]
pub fn rope_neox(
    x: &mut [f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    base: f32,
    pos_offset: usize,
) {
    let half = rope_dim / 2;
    for t in 0..n_tokens {
        let pos = (pos_offset + t) as f32;
        for h in 0..n_heads {
            let o = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / base.powf((2 * i) as f32 / rope_dim as f32);
                let ang = pos * freq;
                let (s, c) = ang.sin_cos();
                let a = x[o + i];
                let b = x[o + i + half];
                x[o + i] = a * c - b * s;
                x[o + i + half] = a * s + b * c;
            }
        }
    }
}

/// Softmax in-place pada satu baris skor.
pub fn softmax_inplace(x: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Atensi causal untuk `q_len` token query pada posisi `start..start+q_len`.
///
/// * `q`: `[q_len][n_heads][head_dim]`
/// * `k`, `v`: cache kontigu `[n_kv_heads][kv_cap][head_dim]` (GQA: head
///   query `h` memakai head KV `h / (n_heads / n_kv_heads)`)
/// * `out`: `[q_len][n_heads][head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn attention_causal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    q_len: usize,
    start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_cap: usize,
    scale: f32,
) {
    let group = n_heads / n_kv_heads;
    let mut scores = vec![0.0f32; start + q_len];
    for t in 0..q_len {
        let kv_len = start + t + 1;
        for h in 0..n_heads {
            let hk = h / group;
            let qo = (t * n_heads + h) * head_dim;
            let kv_base = hk * kv_cap * head_dim;
            for j in 0..kv_len {
                let ko = kv_base + j * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[qo + d] * k[ko + d];
                }
                scores[j] = dot * scale;
            }
            softmax_inplace(&mut scores[..kv_len]);
            let oo = (t * n_heads + h) * head_dim;
            for d in 0..head_dim {
                out[oo + d] = 0.0;
            }
            for j in 0..kv_len {
                let p = scores[j];
                let vo = kv_base + j * head_dim;
                for d in 0..head_dim {
                    out[oo + d] += p * v[vo + d];
                }
            }
        }
    }
}

/// `a += b` untuk seluruh elemen.
pub fn add_assign(a: &mut [f32], b: &[f32]) {
    for i in 0..a.len() {
        a[i] += b[i];
    }
}

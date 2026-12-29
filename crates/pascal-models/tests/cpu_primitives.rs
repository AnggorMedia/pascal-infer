//! Unit test primitif numerik CPU vs implementasi referensi naif (toleransi 1e-5).

use pascal_models::cpu;

/// PRNG sederhana deterministik supaya test tidak bergantung crate tambahan.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((self.0 >> 33) as u32) & 0x00FF_FFFF;
        (bits as f32 / 0x0080_0000 as f32) - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

#[test]
fn rmsnorm_matches_reference() {
    let mut rng = Lcg::new(1);
    let n = 257;
    let x = rng.vec(n);
    let w = rng.vec(n);
    let eps = 1e-6f32;

    let mut got = vec![0.0f32; n];
    cpu::rmsnorm_row(&x, &w, eps, &mut got);

    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        let want = x[i] * scale * w[i];
        assert!(
            (got[i] - want).abs() <= 1e-5,
            "idx {i}: got {} want {}",
            got[i],
            want
        );
    }
}

#[test]
fn rmsnorm_rows_is_row_wise() {
    let mut rng = Lcg::new(7);
    let (rows, dim) = (3usize, 64usize);
    let x = rng.vec(rows * dim);
    let w = rng.vec(dim);
    let mut got = vec![0.0f32; rows * dim];
    cpu::rmsnorm_rows(&x, &w, 1e-5, rows, dim, &mut got);

    for r in 0..rows {
        let mut one = vec![0.0f32; dim];
        cpu::rmsnorm_row(&x[r * dim..(r + 1) * dim], &w, 1e-5, &mut one);
        for d in 0..dim {
            assert!((got[r * dim + d] - one[d]).abs() <= 1e-6);
        }
    }
}

#[test]
fn rope_neox_matches_reference() {
    let mut rng = Lcg::new(11);
    let (n_tokens, n_heads, head_dim) = (2usize, 3usize, 8usize);
    let rope_dim = head_dim;
    let base = 10_000.0f32;
    let pos_offset = 5usize;

    let orig = rng.vec(n_tokens * n_heads * head_dim);
    let mut got = orig.clone();
    cpu::rope_neox(
        &mut got, n_tokens, n_heads, head_dim, rope_dim, base, pos_offset,
    );

    let half = rope_dim / 2;
    for t in 0..n_tokens {
        let pos = (pos_offset + t) as f32;
        for h in 0..n_heads {
            let o = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / base.powf((2 * i) as f32 / rope_dim as f32);
                let ang = pos * freq;
                let (s, c) = ang.sin_cos();
                let a = orig[o + i];
                let b = orig[o + i + half];
                assert!(
                    (got[o + i] - (a * c - b * s)).abs() <= 1e-5,
                    "t{t} h{h} i{i}"
                );
                assert!(
                    (got[o + i + half] - (a * s + b * c)).abs() <= 1e-5,
                    "t{t} h{h} i{i}"
                );
            }
        }
    }
}

#[test]
fn rope_preserves_norm() {
    let mut rng = Lcg::new(13);
    let (n_tokens, n_heads, head_dim) = (4usize, 2usize, 16usize);
    let orig = rng.vec(n_tokens * n_heads * head_dim);
    let mut got = orig.clone();
    cpu::rope_neox(&mut got, n_tokens, n_heads, head_dim, head_dim, 1e6, 3);

    for h in 0..n_tokens * n_heads {
        let a: f32 = orig[h * head_dim..(h + 1) * head_dim]
            .iter()
            .map(|v| v * v)
            .sum();
        let b: f32 = got[h * head_dim..(h + 1) * head_dim]
            .iter()
            .map(|v| v * v)
            .sum();
        assert!((a - b).abs() <= 1e-4, "norm berubah: {a} vs {b}");
    }
}

#[test]
fn softmax_matches_reference() {
    let mut rng = Lcg::new(17);
    let mut got = rng.vec(37);
    let orig = got.clone();
    cpu::softmax_inplace(&mut got);

    let mx = orig.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = orig.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for i in 0..got.len() {
        assert!((got[i] - exps[i] / sum).abs() <= 1e-5);
    }
    let total: f32 = got.iter().sum();
    assert!((total - 1.0).abs() <= 1e-5);
}

#[test]
fn linear_matches_reference() {
    let mut rng = Lcg::new(19);
    let (m, k, n_out) = (5usize, 33usize, 7usize);
    let x = rng.vec(m * k);
    let w = rng.vec(n_out * k);
    let b = rng.vec(n_out);
    let mut got = vec![0.0f32; m * n_out];
    cpu::linear(&x, m, k, &w, Some(&b), n_out, &mut got);

    for t in 0..m {
        for n in 0..n_out {
            let mut acc = b[n];
            for i in 0..k {
                acc += x[t * k + i] * w[n * k + i];
            }
            assert!(
                (got[t * n_out + n] - acc).abs() <= 1e-5,
                "t{t} n{n}: {} vs {}",
                got[t * n_out + n],
                acc
            );
        }
    }
}

#[test]
fn linear_without_bias_is_pure_matvec() {
    let mut rng = Lcg::new(23);
    let (m, k, n_out) = (2usize, 16usize, 3usize);
    let x = rng.vec(m * k);
    let w = rng.vec(n_out * k);
    let mut got = vec![0.0f32; m * n_out];
    cpu::linear(&x, m, k, &w, None, n_out, &mut got);
    let mut one = vec![0.0f32; n_out];
    cpu::linear(&x[..k], 1, k, &w, None, n_out, &mut one);
    for n in 0..n_out {
        assert!((got[n] - one[n]).abs() <= 1e-6);
    }
}

#[test]
fn silu_mul_matches_reference() {
    let mut rng = Lcg::new(29);
    let n = 41;
    let gate = rng.vec(n);
    let up = rng.vec(n);
    let mut got = vec![0.0f32; n];
    cpu::silu_mul(&gate, &up, &mut got);
    for i in 0..n {
        let g = gate[i];
        let want = g / (1.0 + (-g).exp()) * up[i];
        assert!((got[i] - want).abs() <= 1e-5, "idx {i}");
    }
}

#[test]
fn attention_causal_is_causal_and_weighted() {
    // 2 head query, 1 head KV (GQA rasio 2), head_dim 4, 2 token baru pada posisi 0.
    let (q_len, start, n_heads, n_kv_heads, head_dim, kv_cap) =
        (2usize, 0usize, 2usize, 1usize, 4usize, 8usize);
    let mut rng = Lcg::new(31);
    let q = rng.vec(q_len * n_heads * head_dim);
    let mut k = vec![0.0f32; n_kv_heads * kv_cap * head_dim];
    let mut v = vec![0.0f32; n_kv_heads * kv_cap * head_dim];

    // isi cache: token 0 dan 1 dengan nilai unik.
    for head in 0..n_kv_heads {
        for j in 0..q_len {
            for d in 0..head_dim {
                let o = (head * kv_cap + j) * head_dim + d;
                k[o] = 0.1 * (j as f32) + 0.01 * d as f32;
                v[o] = 1.0 + 10.0 * j as f32 + d as f32;
            }
        }
    }

    let mut out = vec![0.0f32; q_len * n_heads * head_dim];
    cpu::attention_causal(
        &q,
        &k,
        &v,
        &mut out,
        q_len,
        start,
        n_heads,
        n_kv_heads,
        head_dim,
        kv_cap,
        1.0 / (head_dim as f32).sqrt(),
    );

    // token 0 hanya boleh melihat posisi 0 -> out == v[0] (softmax bobot 1).
    for h in 0..n_heads {
        for d in 0..head_dim {
            let got = out[h * head_dim + d];
            assert!((got - v[d]).abs() <= 1e-4, "h{h} d{d}: {got} vs {}", v[d]);
        }
    }

    // token 1: bobot softmax atas 2 posisi harus berjumlah 1 -> out di antara v0 dan v1.
    for h in 0..n_heads {
        let o = (n_heads + h) * head_dim;
        for d in 0..head_dim {
            let got = out[o + d];
            let lo = v[d];
            let hi = v[head_dim + d];
            assert!(
                got >= lo - 1e-3 && got <= hi + 1e-3,
                "h{h} d{d}: {got} di luar [{lo},{hi}]"
            );
        }
    }
}

#[test]
fn attention_decode_uses_whole_cache() {
    // q_len 1 pada posisi 2: harus memperhatikan 3 posisi (0,1,2).
    let (n_heads, n_kv_heads, head_dim, kv_cap) = (1usize, 1usize, 4usize, 8usize);
    let q = vec![1.0f32; head_dim];
    let mut k = vec![0.0f32; n_kv_heads * kv_cap * head_dim];
    let mut v = vec![0.0f32; n_kv_heads * kv_cap * head_dim];
    for j in 0..3 {
        for d in 0..head_dim {
            // k identik di semua posisi -> bobot seragam 1/3.
            k[j * head_dim + d] = 1.0;
            v[j * head_dim + d] = j as f32;
        }
    }
    let mut out = vec![0.0f32; head_dim];
    cpu::attention_causal(
        &q, &k, &v, &mut out, 1, 2, n_heads, n_kv_heads, head_dim, kv_cap, 1.0,
    );
    // rata-rata 0,1,2 = 1.0
    for d in 0..head_dim {
        assert!((out[d] - 1.0).abs() <= 1e-5, "d{d}: {}", out[d]);
    }
}

#[test]
fn add_assign_works() {
    let mut a = vec![1.0f32, 2.0, 3.0];
    let b = vec![0.5f32, -1.0, 2.0];
    cpu::add_assign(&mut a, &b);
    assert_eq!(a, vec![1.5f32, 1.0, 5.0]);
}

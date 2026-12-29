//! Penulis GGUF mini (F32 saja) untuk keperluan test.
//!
//! Test graph MoE tidak boleh bergantung pada model 13 GiB di disk, jadi berkas
//! GGUF kecil dibangkitkan di sini lalu dibaca oleh `GgufSet`.

use std::fs;
use std::path::{Path, PathBuf};

pub enum Nilai {
    U32(u32),
    F32(f32),
    Str(String),
}

pub struct PenulisGguf {
    meta: Vec<(String, Nilai)>,
    tensor: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl PenulisGguf {
    pub fn baru() -> Self {
        Self {
            meta: Vec::new(),
            tensor: Vec::new(),
        }
    }

    pub fn u32(&mut self, kunci: &str, nilai: u32) -> &mut Self {
        self.meta.push((kunci.to_string(), Nilai::U32(nilai)));
        self
    }

    pub fn f32(&mut self, kunci: &str, nilai: f32) -> &mut Self {
        self.meta.push((kunci.to_string(), Nilai::F32(nilai)));
        self
    }

    pub fn teks(&mut self, kunci: &str, nilai: &str) -> &mut Self {
        self.meta
            .push((kunci.to_string(), Nilai::Str(nilai.to_string())));
        self
    }

    /// Tambah tensor; `dims` memakai urutan GGUF (dimensi 0 = paling cepat berubah).
    pub fn tensor(&mut self, nama: &str, dims: &[u64], data: Vec<f32>) -> &mut Self {
        let n: u64 = dims.iter().product();
        assert_eq!(n as usize, data.len(), "jumlah elemen {nama} tidak cocok");
        self.tensor.push((nama.to_string(), dims.to_vec(), data));
        self
    }

    pub fn tulis(&self, path: &Path) -> PathBuf {
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(self.tensor.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
        for (kunci, nilai) in &self.meta {
            tulis_string(&mut header, kunci);
            match nilai {
                Nilai::U32(v) => {
                    header.extend_from_slice(&4u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                Nilai::F32(v) => {
                    header.extend_from_slice(&6u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                Nilai::Str(s) => {
                    header.extend_from_slice(&8u32.to_le_bytes());
                    tulis_string(&mut header, s);
                }
            }
        }
        let mut offset = 0u64;
        for (nama, dims, data) in &self.tensor {
            tulis_string(&mut header, nama);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&0u32.to_le_bytes()); // F32
            header.extend_from_slice(&offset.to_le_bytes());
            offset += ((data.len() * 4) as u64).div_ceil(32) * 32;
        }
        let pad = (32 - header.len() % 32) % 32;
        header.extend(std::iter::repeat(0u8).take(pad));

        for (_, _, data) in &self.tensor {
            for v in data {
                header.extend_from_slice(&v.to_le_bytes());
            }
            let pad = (32 - (data.len() * 4) % 32) % 32;
            header.extend(std::iter::repeat(0u8).take(pad));
        }
        fs::write(path, &header).expect("gagal menulis berkas GGUF");
        path.to_path_buf()
    }
}

fn tulis_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Bangun model MoE qwen3moe sintetis kecil.
///
/// Bentuk tensor mengikuti model nyata: expert menempati dimensi terakhir
/// (`n_expert x n_ff x n_embd`), router `n_expert x n_embd`.
pub struct Geometri {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_ff_shexp: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_layer: usize,
    pub vocab: usize,
}

impl Default for Geometri {
    fn default() -> Self {
        Self {
            n_embd: 8,
            n_head: 2,
            n_kv: 1,
            head_dim: 4,
            n_ff: 6,
            n_ff_shexp: 10,
            n_expert: 4,
            n_used: 2,
            n_layer: 2,
            vocab: 12,
        }
    }
}

fn isi(rng: &mut u64, n: usize, skala: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((*rng >> 33) as u32 as f32) / (u32::MAX >> 1) as f32 - 1.0;
            u * skala
        })
        .collect()
}

/// Tulis model sintetis; `shexp` menambahkan shared expert.
pub fn tulis_model(path: &Path, g: &Geometri, shexp: bool, gating: u32) -> PathBuf {
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut w = PenulisGguf::baru();
    let arch = "qwen3moe";
    let q_dim = (g.n_head * g.head_dim) as u64;
    let kv_dim = (g.n_kv * g.head_dim) as u64;
    w.teks("general.architecture", arch);
    w.u32(&format!("{arch}.context_length"), 64);
    w.u32(&format!("{arch}.embedding_length"), g.n_embd as u32);
    w.u32(&format!("{arch}.block_count"), g.n_layer as u32);
    w.u32(&format!("{arch}.feed_forward_length"), g.n_ff as u32);
    w.u32(&format!("{arch}.attention.head_count"), g.n_head as u32);
    w.u32(&format!("{arch}.attention.head_count_kv"), g.n_kv as u32);
    w.u32(&format!("{arch}.attention.key_length"), g.head_dim as u32);
    w.u32(&format!("{arch}.attention.value_length"), g.head_dim as u32);
    w.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.f32(&format!("{arch}.rope.freq_base"), 10000.0);
    w.u32(&format!("{arch}.expert_count"), g.n_expert as u32);
    w.u32(&format!("{arch}.expert_used_count"), g.n_used as u32);
    w.u32(
        &format!("{arch}.expert_feed_forward_length"),
        g.n_ff as u32,
    );
    w.u32(&format!("{arch}.expert_gating_func"), gating);
    if shexp {
        w.u32(&format!("{arch}.expert_shared_count"), 1);
        w.u32(
            &format!("{arch}.expert_shared_feed_forward_length"),
            g.n_ff_shexp as u32,
        );
    }

    let ne = g.n_embd;
    w.tensor(
        "token_embd.weight",
        &[ne as u64, g.vocab as u64],
        isi(&mut rng, ne * g.vocab, 0.2),
    );
    w.tensor(
        "output_norm.weight",
        &[ne as u64],
        vec![1.0f32; ne],
    );
    w.tensor(
        "output.weight",
        &[ne as u64, g.vocab as u64],
        isi(&mut rng, ne * g.vocab, 0.2),
    );

    for i in 0..g.n_layer {
        let p = format!("blk.{i}.");
        w.tensor(
            &format!("{p}attn_norm.weight"),
            &[ne as u64],
            vec![1.0f32; ne],
        );
        w.tensor(
            &format!("{p}ffn_norm.weight"),
            &[ne as u64],
            vec![1.0f32; ne],
        );
        w.tensor(
            &format!("{p}attn_q.weight"),
            &[ne as u64, q_dim],
            isi(&mut rng, ne * q_dim as usize, 0.2),
        );
        w.tensor(
            &format!("{p}attn_k.weight"),
            &[ne as u64, kv_dim],
            isi(&mut rng, ne * kv_dim as usize, 0.2),
        );
        w.tensor(
            &format!("{p}attn_v.weight"),
            &[ne as u64, kv_dim],
            isi(&mut rng, ne * kv_dim as usize, 0.2),
        );
        w.tensor(
            &format!("{p}attn_output.weight"),
            &[q_dim, ne as u64],
            isi(&mut rng, ne * q_dim as usize, 0.2),
        );
        w.tensor(
            &format!("{p}attn_q_norm.weight"),
            &[g.head_dim as u64],
            vec![1.0f32; g.head_dim],
        );
        w.tensor(
            &format!("{p}attn_k_norm.weight"),
            &[g.head_dim as u64],
            vec![1.0f32; g.head_dim],
        );
        w.tensor(
            &format!("{p}ffn_gate_inp.weight"),
            &[ne as u64, g.n_expert as u64],
            isi(&mut rng, ne * g.n_expert, 0.5),
        );
        w.tensor(
            &format!("{p}ffn_gate_exps.weight"),
            &[ne as u64, g.n_ff as u64, g.n_expert as u64],
            isi(&mut rng, ne * g.n_ff * g.n_expert, 0.2),
        );
        w.tensor(
            &format!("{p}ffn_up_exps.weight"),
            &[ne as u64, g.n_ff as u64, g.n_expert as u64],
            isi(&mut rng, ne * g.n_ff * g.n_expert, 0.2),
        );
        w.tensor(
            &format!("{p}ffn_down_exps.weight"),
            &[g.n_ff as u64, ne as u64, g.n_expert as u64],
            isi(&mut rng, ne * g.n_ff * g.n_expert, 0.2),
        );
        if shexp {
            let ns = g.n_ff_shexp;
            w.tensor(
                &format!("{p}ffn_gate_inp_shexp.weight"),
                &[ne as u64],
                isi(&mut rng, ne, 0.5),
            );
            w.tensor(
                &format!("{p}ffn_gate_shexp.weight"),
                &[ne as u64, ns as u64],
                isi(&mut rng, ne * ns, 0.2),
            );
            w.tensor(
                &format!("{p}ffn_up_shexp.weight"),
                &[ne as u64, ns as u64],
                isi(&mut rng, ne * ns, 0.2),
            );
            w.tensor(
                &format!("{p}ffn_down_shexp.weight"),
                &[ns as u64, ne as u64],
                isi(&mut rng, ne * ns, 0.2),
            );
        }
    }
    w.tulis(path)
}

//! Paritas dequantisasi terhadap `gguf-py` (referensi independen).
//!
//! Test membandingkan hasil crate dengan dump yang dihasilkan
//! `bench/gen_dequant_ref.py` (memakai `gguf.GGUFReader` + `gguf.quants.dequantize`).
//! Dump dibaca dari `PASCAL_QUANT_REF_DIR`; bila variabel itu tidak ada, test
//! akan mencari `target/quant-ref` lalu melewati diri sendiri (skip) supaya
//! build di mesin tanpa model tetap hijau.
//!
//! Yang diperiksa:
//! * dequant tiap tipe tensor: cosine similarity > 0.9999 dan galat relatif
//!   maksimum kecil (K-quant: 0 karena operasi sama persis, hanya urutan bit);
//! * `vec_dot_q4k_q8k` / `vec_dot_q6k_q8k`: relatif < 2e-3 terhadap dot f32
//!   hasil dequant penuh (dua sisi memakai dequant crate sendiri).

use std::fs;
use std::path::{Path, PathBuf};

use pascal_gguf::GgmlType;
use pascal_quant::{dequant_to_f32, vec_dot_q4k_q8k, vec_dot_q6k_q8k, Q8K_BLOCK_BYTES};

/// Direktori dump acuan (diisi `bench/gen_dequant_ref.py`).
fn dir_ref() -> PathBuf {
    std::env::var_os("PASCAL_QUANT_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/quant-ref"))
}

/// Satu baris manifest dari skrip Python.
struct Entri {
    tipe: GgmlType,
    nama: String,
    blok_elemen: usize,
    blok_byte: usize,
    blok: usize,
    elemen: usize,
    dasar: String,
}

impl Entri {
    /// Jumlah elemen yang harus dihasilkan crate.
    fn n(&self) -> usize {
        self.blok * self.blok_elemen
    }
}

/// Petakan nama tipe gguf-py ke `GgmlType`.
fn tipe_dari_nama(nama: &str) -> Option<GgmlType> {
    Some(match nama {
        "F32" => GgmlType::F32,
        "F16" => GgmlType::F16,
        "BF16" => GgmlType::BF16,
        "Q4_0" => GgmlType::Q4_0,
        "Q5_0" => GgmlType::Q5_0,
        "Q8_0" => GgmlType::Q8_0,
        "Q2_K" => GgmlType::Q2K,
        "Q3_K" => GgmlType::Q3K,
        "IQ2_S" => GgmlType::IQ2S,
        "IQ3_S" => GgmlType::IQ3S,
        "IQ4_XS" => GgmlType::IQ4XS,
        "Q4_K" => GgmlType::Q4K,
        "Q5_K" => GgmlType::Q5K,
        "Q6_K" => GgmlType::Q6K,
        "Q8_K" => GgmlType::Q8K,
        _ => return None,
    })
}

fn baca_manifest(dir: &Path) -> Vec<Entri> {
    let teks = match fs::read_to_string(dir.join("manifest.tsv")) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("manifest.tsv tidak terbaca di {}: {e}", dir.display());
            return Vec::new();
        }
    };
    let mut hasil = Vec::new();
    for (no, baris) in teks.lines().enumerate() {
        let kolom: Vec<&str> = baris.split('\t').collect();
        if no == 0 || kolom.len() < 7 {
            continue;
        }
        let Some(tipe) = tipe_dari_nama(kolom[0]) else {
            continue;
        };
        hasil.push(Entri {
            tipe,
            nama: kolom[1].to_string(),
            blok_elemen: kolom[2].parse().expect("blok_elemen"),
            blok_byte: kolom[3].parse().expect("blok_byte"),
            blok: kolom[4].parse().expect("blok"),
            elemen: kolom[5].parse().expect("elemen"),
            dasar: kolom[6].to_string(),
        });
    }
    hasil
}

fn baca_f32(path: &Path) -> Option<Vec<f32>> {
    let raw = fs::read(path).ok()?;
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Some(out)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for (x, y) in a.iter().zip(b) {
        dot += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Galat relatif maksimum terhadap skala maksimum acuan (aman untuk nilai ≈0).
fn rel_maks(a: &[f32], b: &[f32]) -> f64 {
    let skala = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64)).max(1e-9);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max((*x as f64 - *y as f64).abs() / skala)
    })
}

#[test]
fn dequant_setara_gguf_py() {
    let dir = dir_ref();
    let entri = baca_manifest(&dir);
    if entri.is_empty() {
        eprintln!("dilewati: dump acuan belum ada di {}", dir.display());
        return;
    }
    assert!(
        entri.len() >= 3,
        "butuh >= 3 tipe tensor untuk diuji, ditemukan {}",
        entri.len()
    );

    for e in &entri {
        let src = fs::read(dir.join(format!("{}.raw", e.dasar))).expect("berkas .raw");
        let acuan = baca_f32(&dir.join(format!("{}.f32", e.dasar))).expect("berkas .f32");
        assert_eq!(src.len(), e.blok * e.blok_byte, "ukuran .raw {}", e.nama);
        assert_eq!(acuan.len(), e.elemen, "ukuran .f32 {}", e.nama);

        let mut out = vec![0f32; e.n()];
        dequant_to_f32(e.tipe, &src, e.n(), &mut out).expect("dequant gagal");

        let cos = cosine(&out, &acuan);
        let rel = rel_maks(&out, &acuan);
        println!(
            "{:<6} {:<44} cos={cos:.7} rel_maks={rel:.3e}",
            e.tipe_tag(),
            e.nama
        );
        assert!(cos > 0.9999, "{}: cosine {cos} terlalu rendah", e.nama);
        assert!(
            rel < 1e-4,
            "{}: galat relatif {rel:.3e} terlalu besar",
            e.nama
        );
    }
}

impl Entri {
    fn tipe_tag(&self) -> &'static str {
        match self.tipe {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::BF16 => "BF16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q2K => "Q2_K",
            GgmlType::Q3K => "Q3_K",
            GgmlType::IQ2S => "IQ2_S",
            GgmlType::IQ3S => "IQ3_S",
            GgmlType::IQ4XS => "IQ4_XS",
            GgmlType::Q4K => "Q4_K",
            GgmlType::Q5K => "Q5_K",
            GgmlType::Q6K => "Q6_K",
            GgmlType::Q8K => "Q8_K",
            other => panic!("tipe {other:?} tidak punya tag"),
        }
    }
}

/// Bangun blok Q8_K sintetis dari baris f32 (dipakai untuk uji `vec_dot`).
fn q8k_dari_f32(nilai: &[f32]) -> Vec<u8> {
    let nb = nilai.len() / 256;
    let mut out = vec![0u8; nb * Q8K_BLOCK_BYTES];
    for b in 0..nb {
        let blok = &nilai[b * 256..(b + 1) * 256];
        let maks = blok.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if maks == 0.0 { 1.0 } else { maks / 127.0 };
        out[b * Q8K_BLOCK_BYTES..b * Q8K_BLOCK_BYTES + 4].copy_from_slice(&d.to_le_bytes());
        for (i, v) in blok.iter().enumerate() {
            let q = (v / d).round().clamp(-127.0, 127.0) as i8;
            out[b * Q8K_BLOCK_BYTES + 4 + i] = q as u8;
        }
    }
    out
}

#[test]
fn vec_dot_setara_dequant_penuh() {
    let dir = dir_ref();
    let entri = baca_manifest(&dir);
    if entri.is_empty() {
        eprintln!("dilewati: dump acuan belum ada di {}", dir.display());
        return;
    }

    for e in &entri {
        let (fungsi, nama): (fn(&[u8], &[u8], &mut [f32]) -> _, &str) = match e.tipe {
            GgmlType::Q4K => (vec_dot_q4k_q8k, "q4k"),
            GgmlType::Q6K => (vec_dot_q6k_q8k, "q6k"),
            _ => continue,
        };
        let src = fs::read(dir.join(format!("{}.raw", e.dasar))).expect("berkas .raw");
        let mut w = vec![0f32; e.n()];
        dequant_to_f32(e.tipe, &src, e.n(), &mut w).expect("dequant gagal");

        let q8 = q8k_dari_f32(&w);
        let mut wy = vec![0f32; e.n()];
        dequant_to_f32(GgmlType::Q8K, &q8, e.n(), &mut wy).expect("dequant q8k gagal");

        let mut hasil = vec![0f32; e.blok];
        fungsi(&src, &q8, &mut hasil).expect("vec_dot gagal");

        let mut skala = 0f64;
        let mut galat = 0f64;
        for b in 0..e.blok {
            let mut s = 0f32;
            for i in 0..256 {
                s += w[b * 256 + i] * wy[b * 256 + i];
            }
            skala = skala.max(s.abs() as f64);
            galat = galat.max((s - hasil[b]).abs() as f64);
        }
        let rel = galat / skala.max(1e-9);
        println!("vec_dot {nama} {:<40} rel={rel:.3e}", e.nama);
        assert!(rel < 2e-3, "{nama} {}: rel {rel:.3e}", e.nama);
    }
}

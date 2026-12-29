//! Uji bolak-balik kompresor Tier 2: data acak (tidak terkompresi), data
//! seragam (rasio sangat tinggi), dan potongan `.gguf` nyata (rasio harus
//! melebihi 1,2× untuk membenarkan anggaran zram).
//!
//! Tanpa `libzstd.so.1` store memakai mode mentah 1:1, sehingga uji rasio
//! dilewati alih-alih gagal.

use pascal_expert::{kompres, urai, zstd_tersedia};

/// Path model nyata; dapat ditimpa lewat `PASCAL_EXPERT_GGUF`.
const GGUF_BAWAAN: &str = "/opt/ai-stack/refs/llama.cpp/models/ggml-vocab-qwen2.gguf";

fn path_gguf() -> Option<std::path::PathBuf> {
    let p = std::env::var("PASCAL_EXPERT_GGUF").unwrap_or_else(|_| GGUF_BAWAAN.to_string());
    let path = std::path::PathBuf::from(p);
    if path.is_file() {
        Some(path)
    } else {
        None
    }
}

/// Data acak tidak boleh rusak (dan wajar bila tidak menguntungkan).
#[test]
fn bolak_balik_data_acak() {
    let mut x: u64 = 0x5EED_2026;
    let data: Vec<u8> = (0..64 * 1024)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect();

    let blob = kompres(&data).expect("kompres data acak");
    let balik = urai(&blob, data.len()).expect("urai data acak");
    assert_eq!(balik, data, "data acak harus kembali utuh");
}

/// Data seragam harus kembali utuh, dan terkompresi bila zstd tersedia.
#[test]
fn bolak_balik_data_seragam() {
    let data = vec![0xA5u8; 32 * 1024];
    let blob = kompres(&data).expect("kompres data seragam");
    let balik = urai(&blob, data.len()).expect("urai data seragam");
    assert_eq!(balik, data, "data seragam harus kembali utuh");

    if zstd_tersedia() {
        assert!(
            blob.len() < data.len() / 10,
            "data seragam harus terkompresi >10x, dapat {} dari {}",
            blob.len(),
            data.len()
        );
    }
}

/// Potongan `.gguf` nyata: bobot Q4_K tidak seragam, tetapi header + tabel
/// tokenizer tetap sangat kompresibel. Rasio > 1,2× adalah syarat agar
/// anggaran Tier 2 (7,7 GiB logis) masuk akal.
#[test]
fn bolak_balik_potongan_gguf_nyata() {
    let Some(path) = path_gguf() else {
        eprintln!("dilewati: berkas .gguf tidak ditemukan di {GGUF_BAWAAN}");
        return;
    };

    let penuh = std::fs::read(&path).expect("baca gguf");
    assert!(penuh.len() > 4096, "berkas gguf terlalu kecil");
    // 256 KiB pertama memuat header, metadata, dan tabel kosakata awal.
    let potong = &penuh[..penuh.len().min(256 * 1024)];

    let blob = kompres(potong).expect("kompres potongan gguf");
    let balik = urai(&blob, potong.len()).expect("urai potongan gguf");
    assert_eq!(balik, potong, "potongan gguf harus kembali utuh");

    if zstd_tersedia() {
        let rasio = potong.len() as f64 / blob.len() as f64;
        eprintln!(
            "rasio potongan gguf: {rasio:.2}x ({} → {} byte)",
            potong.len(),
            blob.len()
        );
        assert!(
            rasio > 1.2,
            "rasio kompresi potongan gguf harus > 1,2x, dapat {rasio:.2}x \
             ({} → {} byte)",
            potong.len(),
            blob.len()
        );
    } else {
        assert_eq!(blob.len(), potong.len() + 1, "mode mentah = 1:1 + penanda");
    }
}

/// Ukuran yang dideklarasikan lebih besar dari isi asli harus ditolak,
/// bukan menghasilkan buffer setengah terisi.
#[test]
fn urai_dengan_ukuran_salah_gagal() {
    let data = vec![7u8; 1024];
    let blob = kompres(&data).expect("kompres");
    assert!(
        urai(&blob, data.len() * 2).is_err(),
        "ukuran salah harus error"
    );
}

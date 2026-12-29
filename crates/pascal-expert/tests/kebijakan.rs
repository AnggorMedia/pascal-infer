//! Uji kebijakan eviction: LRU murni tidak cukup, LFU murni mengunci, LFU-aging
//! membebaskan entri yang frekuensinya tinggi tetapi sudah lama tidak dipakai.
//! Semua uji deterministik (tanpa jam dinding, tanpa GPU).

use pascal_expert::kebijakan::{jitter, peluruh};
use pascal_expert::{EntriKebijakan, DETIK_HALF_BAWAAN};

/// Entri yang belum pernah disentuh berfrekuensi 0; sentuhan pertama
/// menaikkannya ke 1,0 (bukan dua kali).
#[test]
fn sentuhan_pertama_menaikkan_frekuensi_ke_satu() {
    let half = DETIK_HALF_BAWAAN;
    let kosong = EntriKebijakan::default();
    assert_eq!(
        kosong.skor(0, half),
        0.0,
        "entri baru belum pernah disentuh"
    );

    let mut sekali = EntriKebijakan::default();
    sekali.sentuh(0, half);
    let skor = sekali.skor(0, half);
    assert!(
        (skor - 1.0).abs() < 1e-9,
        "satu sentuhan harus menghasilkan skor 1,0, dapat {skor}"
    );
}

/// Komponen resensi (LRU): frekuensi sama, yang lebih baru diakses menang.
#[test]
fn frekuensi_sama_yang_lebih_baru_menang() {
    let half = DETIK_HALF_BAWAAN;
    let mut lama = EntriKebijakan::default();
    let mut baru = EntriKebijakan::default();
    lama.sentuh(0, half);
    baru.sentuh(60_000, half);

    let s_lama = lama.skor(60_000, half);
    let s_baru = baru.skor(60_000, half);
    assert!(
        s_baru > s_lama,
        "yang lebih baru harus menang: baru {s_baru} vs lama {s_lama}"
    );
    // yang lama sudah menganggur satu half-life → tepat setengah
    assert!((s_lama - 0.5).abs() < 1e-9, "harus 0,5, dapat {s_lama}");
}

/// Komponen frekuensi (LFU): frekuensi lebih tinggi menang pada umur sama.
#[test]
fn frekuensi_lebih_tinggi_menang_pada_umur_sama() {
    let half = DETIK_HALF_BAWAAN;
    let mut jarang = EntriKebijakan::default();
    let mut sering = EntriKebijakan::default();
    jarang.sentuh(10_000, half);
    for _ in 0..10 {
        sering.sentuh(10_000, half);
    }
    let now = 10_000;
    assert!(
        sering.skor(now, half) > jarang.skor(now, half),
        "frekuensi tinggi harus menang pada umur sama"
    );
}

/// Skor luruh menjadi setengah setiap satu half-life.
#[test]
fn skor_meluruh_setengah_per_half_life() {
    let half = 60.0;
    let full = peluruh(0.0, half);
    let satu = peluruh(60.0, half);
    let dua = peluruh(120.0, half);
    assert!((full - 1.0).abs() < 1e-9);
    assert!((satu - 0.5).abs() < 1e-9, "harus 0,5, dapat {satu}");
    assert!((dua - 0.25).abs() < 1e-9, "harus 0,25, dapat {dua}");
}

/// LFU murni akan mengunci entri panas selamanya; aging membebaskannya.
#[test]
fn lfu_murni_terkunci_aging_membebaskan() {
    let half = 60.0;
    let mut panas_dulu = EntriKebijakan::default();
    let mut sejuk_baru = EntriKebijakan::default();

    // 100 akses dalam ~20 detik pertama, lalu tidak pernah disentuh lagi.
    for i in 0..100u64 {
        panas_dulu.sentuh(i * 200, half);
    }
    // Hanya 2 akses, tetapi baru (10 menit kemudian).
    sejuk_baru.sentuh(600_000, half);
    sejuk_baru.sentuh(600_010, half);

    // Dengan aging, entri panas menganggur 10 half-life → skornya remuk.
    let s_panas = panas_dulu.skor(600_010, half);
    let s_sejuk = sejuk_baru.skor(600_010, half);
    assert!(
        s_sejuk > s_panas,
        "aging harus membebaskan entri panas: sejuk {s_sejuk} vs panas {s_panas}"
    );
}

/// Determinisme tie-break: jitter sama untuk seed sama, beda untuk seed lain.
#[test]
fn jitter_deterministik_per_seed() {
    for id in 0..16u64 {
        let a = jitter(0x5EED_2026, id);
        let b = jitter(0x5EED_2026, id);
        assert_eq!(a, b, "jitter harus deterministik untuk id {id}");
    }

    let a: Vec<f64> = (0..8u64).map(|i| jitter(1, i)).collect();
    let b: Vec<f64> = (0..8u64).map(|i| jitter(2, i)).collect();
    assert_ne!(a, b, "seed berbeda harus menghasilkan jitter berbeda");
}

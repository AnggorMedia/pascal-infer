//! Uji promosi dan eviction pada anggaran tier kecil, tanpa GPU.
//!
//! Tier 0 (`vram_bytes = 0` + `gpu = false`) dinonaktifkan, sehingga uji ini
//! menguji jalur nyata: Nvme → zram → RAM (atau sebaliknya saat anggaran
//! habis). Semua jalur memakai berkas `.pskv` sungguhan di direktori sementara.

use std::path::PathBuf;

use pascal_expert::{ExpertId, ExpertStore, KonfigurasiStore, Lokasi};

/// Ukuran expert uji: satu granula 2 MiB agar cocok dengan alignment `.pskv`.
const UKURAN: u64 = 2 * 1024 * 1024;

fn direktori(nama: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pascal-expert-{nama}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("buat direktori uji");
    d
}

/// Store kecil tanpa GPU: RAM 4 MiB (2 expert), zram 4 MiB (2 expert).
fn store_kecil(nama: &str, ram_mib: u64, zram_mib: u64) -> ExpertStore {
    let konf = KonfigurasiStore {
        vram_bytes: 0,
        ram_bytes: ram_mib * 1024 * 1024,
        zram_bytes: zram_mib * 1024 * 1024,
        nvme_dir: direktori(nama),
        nvme_bytes: 64 * 1024 * 1024,
        kapasitas: 32,
        seed: 0x5EED_2026,
        gpu: false,
        detik_half: pascal_expert::DETIK_HALF_BAWAAN,
    };
    let store = ExpertStore::new(konf).expect("store tanpa GPU harus jalan");
    assert_eq!(store.mode_vram(), "tidak_ada", "uji ini tidak memakai GPU");
    store
}

fn daftar_dan_isi(store: &mut ExpertStore, jumlah: u16) {
    for e in 0..jumlah {
        let id = ExpertId::baru(0, e);
        store.daftarkan(id, UKURAN, Lokasi::Nvme).expect("daftar");
        let isi = vec![(e as u8).wrapping_mul(11); UKURAN as usize];
        store.salin_masuk(id, &isi).expect("salin isi");
    }
}

/// Expert yang belum terdaftar harus ditolak dengan `TidakTerdaftar`.
#[test]
fn ambil_expert_belum_terdaftar_gagal() {
    let mut store = store_kecil("tidak-terdaftar", 4, 4);
    daftar_dan_isi(&mut store, 2);
    let err = store.ambil(ExpertId::baru(9, 9)).unwrap_err();
    assert!(
        matches!(err, pascal_expert::StoreError::TidakTerdaftar),
        "harus TidakTerdaftar, dapat {err:?}"
    );
}

/// Pendaftaran ganda harus ditolak; ukuran nol juga.
#[test]
fn pendaftaran_ganda_dan_ukuran_nol_ditolak() {
    let mut store = store_kecil("daftar", 4, 4);
    store
        .daftarkan(ExpertId::baru(0, 1), UKURAN, Lokasi::Nvme)
        .expect("daftar pertama");

    let err = store
        .daftarkan(ExpertId::baru(0, 1), UKURAN, Lokasi::Nvme)
        .unwrap_err();
    assert!(matches!(err, pascal_expert::StoreError::SudahTerdaftar));

    let err = store
        .daftarkan(ExpertId::baru(0, 2), 0, Lokasi::Nvme)
        .unwrap_err();
    assert!(matches!(err, pascal_expert::StoreError::UkuranNol));
}

/// Akses kedua atas expert yang sama harus menjadi hit RAM (promosi Nvme→RAM
/// setelah akses pertama) dan tidak menambah eviction.
#[test]
fn akses_kedua_adalah_hit_ram() {
    let mut store = store_kecil("promosi", 8, 8);
    daftar_dan_isi(&mut store, 3);

    let r1 = store.ambil(ExpertId::baru(0, 0)).expect("ambil pertama");
    assert_eq!(r1.lokasi, Lokasi::PinnedRam, "akses pertama promosi ke RAM");
    assert_eq!(r1.bytes, UKURAN);

    let r2 = store.ambil(ExpertId::baru(0, 0)).expect("ambil kedua");
    assert_eq!(r2.lokasi, Lokasi::PinnedRam);
    assert_eq!(r1.ptr, r2.ptr, "pointer stabil selama tidak dievict");

    let s = store.statistik();
    assert_eq!(s.hit_ram, 1, "akses kedua harus hit_ram");
    assert_eq!(s.evict, 0, "anggaran cukup, tidak boleh ada eviction");
}

/// Dengan RAM hanya untuk satu expert, akses bergiliran harus mengevict
/// expert lain dan menaikkan penghitung evict.
#[test]
fn anggaran_ram_kecil_memaksa_eviction() {
    let mut store = store_kecil("eviction", 2, 2);
    daftar_dan_isi(&mut store, 2);

    for _ in 0..4 {
        store.ambil(ExpertId::baru(0, 0)).expect("ambil 0");
        store.ambil(ExpertId::baru(0, 1)).expect("ambil 1");
    }

    let s = store.statistik();
    assert!(s.evict > 0, "harus ada eviction, dapat {}", s.evict);
    assert_eq!(s.total, 8);
    assert_eq!(
        s.hit_vram + s.hit_ram + s.hit_zram + s.hit_nvme + s.miss,
        8,
        "semua akses harus terklasifikasi"
    );
}

/// `lepas` mengembalikan anggaran: setelah melepas, alokasi expert lain berhasil
/// tanpa mengevict yang lama.
#[test]
fn lepas_mengembalikan_anggaran() {
    let mut store = store_kecil("lepas", 2, 2);
    daftar_dan_isi(&mut store, 3);

    store.ambil(ExpertId::baru(0, 0)).expect("ambil 0");
    let sebelum = store.statistik().evict;
    store.lepas(ExpertId::baru(0, 0));
    store.ambil(ExpertId::baru(0, 1)).expect("ambil 1");

    assert_eq!(
        store.statistik().evict,
        sebelum,
        "setelah lepas, expert lain harus masuk tanpa eviction"
    );
}

/// Expert yang dievict tetap dapat diambil kembali dari `.pskv` di NVMe —
/// Tier 3 adalah backing permanen, bukan cache.
#[test]
fn expert_tetap_terbaca_setelah_dievict() {
    let mut store = store_kecil("backing", 2, 2);
    daftar_dan_isi(&mut store, 4);

    for e in 0..4u16 {
        store.ambil(ExpertId::baru(0, e)).expect("ambil");
    }
    // Semua sudah melewati eviction berkali-kali; tetap harus bisa dibaca.
    let r = store.ambil(ExpertId::baru(0, 0)).expect("ambil ulang");
    assert_eq!(r.bytes, UKURAN);
    assert!(
        matches!(r.lokasi, Lokasi::PinnedRam | Lokasi::Zram | Lokasi::Nvme),
        "lokasi harus salah satu tier valid, dapat {:?}",
        r.lokasi
    );
}

/// `statistik()` dan `to_json()` konsisten dengan penghitung mentah.
#[test]
fn statistik_konsisten_dengan_json() {
    let mut store = store_kecil("statistik", 8, 8);
    daftar_dan_isi(&mut store, 2);
    for _ in 0..5 {
        store.ambil(ExpertId::baru(0, 0)).expect("ambil");
    }
    let s = store.statistik();
    let json = store.to_json();
    assert_eq!(s.total, 5);
    assert!(json.contains("\"hit_rate\""), "json harus memuat hit_rate");
    assert!(
        (s.hit_rate() - s.hit_ram as f64 / 5.0).abs() < 1e-9,
        "hit_rate harus hit_ram/total untuk pola ini"
    );
}

/// Jalur GPU nyata bersifat opt-in: `cargo test` biasa tidak menyentuhnya.
/// Jalankan dengan GPU + driver: `PASCAL_EXPERT_GPU=1 cargo test -p pascal-expert -- --ignored`
#[test]
#[ignore = "butuh GPU nyata + /dev/nvidia*; jalankan manual dengan PASCAL_EXPERT_GPU=1"]
fn tier_vram_nyata_jika_gpu_tersedia() {
    if std::env::var("PASCAL_EXPERT_GPU").as_deref() != Ok("1") {
        eprintln!("dilewati: set PASCAL_EXPERT_GPU=1 untuk mengaktifkan");
        return;
    }
    let mut konf = KonfigurasiStore::bawaan();
    konf.vram_bytes = 64 * 1024 * 1024;
    konf.gpu = true;
    konf.nvme_dir = direktori("gpu");
    let mut store = ExpertStore::new(konf).expect("store GPU");
    assert_eq!(store.mode_vram(), "nyata", "VmmArena harus aktif");

    store
        .daftarkan(ExpertId::baru(0, 0), UKURAN, Lokasi::Vram)
        .expect("daftar di VRAM");
    let isi = vec![0xA5u8; UKURAN as usize];
    store
        .salin_masuk(ExpertId::baru(0, 0), &isi)
        .expect("salin");
    let r = store.ambil(ExpertId::baru(0, 0)).expect("ambil dari VRAM");
    assert_eq!(r.lokasi, Lokasi::Vram);
    assert_eq!(store.statistik().hit_vram, 1);
}

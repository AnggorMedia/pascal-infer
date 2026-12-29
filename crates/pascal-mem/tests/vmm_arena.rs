//! Uji integrasi `VmmArena` di GPU sungguhan (CT 102, Quadro P4000 sm_61).
//!
//! Menjalankan: `cargo test -p pascal-mem --test vmm_arena -- --nocapture`
//! (aman diparalelkan: kelima uji diserialisasi lewat `SERIAL` di bawah
//! karena CUDA context bersifat per-thread dan pengukuran VRAM bebas
//! adalah global per-GPU; `--test-threads=1` tetap boleh dipakai).
//!
//! Uji ini melewati (skip) dirinya sendiri bila tidak ada GPU/CUDA yang bisa
//! dipakai, supaya `cargo test` tetap hijau di mesin tanpa GPU; di CT 102 semua
//! uji harus benar-benar berjalan dan angka waktunya tercetak.

use std::sync::Arc;
use std::time::Instant;

use pascal_kernels_ffi as ffi;
use pascal_mem::{ArenaRole, MemError, VmmArena, VRAM_BUDGET_BYTES, VRAM_VA_WINDOW_BYTES};

const MIB: u64 = 1024 * 1024;

/// Serialisasi antar-uji dalam satu binary: konteks CUDA per-thread dan
/// `mem_get_info` global membuat uji yang jalan paralel saling
/// mengotori pengukuran VRAM bebas (drop-test gagal 184 MiB saat paralel).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn kunci_serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buat konteks CUDA; `None` bila driver/GPU tidak tersedia.
fn ctx_atau_lewati(nama: &str) -> Option<Arc<ffi::Context>> {
    match ffi::Context::new() {
        Ok(c) => {
            let caps = c.caps();
            println!(
                "[{nama}] GPU sm_{}.{} | vmm_supported={} | granule={} B | VRAM bebas={} MiB",
                caps.sm_major,
                caps.sm_minor,
                caps.vmm_supported,
                caps.granularity_bytes,
                caps.vram_free_bytes / MIB
            );
            if caps.vmm_supported == 0 || !caps.is_sm61() {
                println!("[{nama}] LEWATI: VMM tidak didukung atau bukan sm_61");
                return None;
            }
            Some(c)
        }
        Err(e) => {
            println!("[{nama}] LEWATI: konteks CUDA tidak tersedia ({e})");
            None
        }
    }
}

/// Isi buffer host dengan pola deterministik
fn pola(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8) ^ seed).collect()
}

#[test]
fn reserve_va_8gib_tanpa_commit_fisik() {
    let _serial = kunci_serial();
    let Some(ctx) = ctx_atau_lewati("reserve_va_8gib") else {
        return;
    };
    let (free_sebelum, _total) = ctx.mem_get_info().unwrap();

    let t0 = Instant::now();
    let arena = VmmArena::new(ctx.clone(), ArenaRole::Kv).expect("reserve window VA gagal");
    let dt = t0.elapsed();

    assert_eq!(arena.capacity_bytes(), VRAM_VA_WINDOW_BYTES);
    assert_eq!(arena.granule(), ctx.caps().granularity_bytes);
    assert_eq!(
        arena.capacity_chunks(),
        4096,
        "8 GiB / 2 MiB harus 4096 chunk"
    );
    assert_eq!(arena.mapped_chunks(), 0);
    assert_eq!(arena.used_bytes(), 0);
    assert_ne!(arena.base(), 0);

    // Reservasi VA tidak boleh memakan VRAM fisik.
    let (free_sesudah, _) = ctx.mem_get_info().unwrap();
    assert!(
        free_sebelum <= free_sesudah + 2 * MIB,
        "reserve VA memakan VRAM: {free_sebelum} -> {free_sesudah}"
    );

    println!(
        "[reserve_va_8gib] reserve 8 GiB VA = {:?} | VRAM bebas {} -> {} MiB",
        dt,
        free_sebelum / MIB,
        free_sesudah / MIB
    );
}

#[test]
fn commit_256mib_tulis_baca_lalu_unmap_mengembalikan_vram() {
    let _serial = kunci_serial();
    let Some(ctx) = ctx_atau_lewati("commit_256mib") else {
        return;
    };
    let arena = VmmArena::new(ctx.clone(), ArenaRole::Core).expect("reserve window VA gagal");
    let granule = arena.granule();
    let n_chunk = (256 * MIB / granule) as usize;
    assert_eq!(n_chunk, 128, "256 MiB / 2 MiB harus 128 chunk");

    let (free_awal, total) = ctx.mem_get_info().unwrap();

    let t0 = Instant::now();
    for idx in 0..n_chunk {
        arena.map_chunk(idx).expect("map_chunk gagal");
    }
    let dt_map = t0.elapsed();
    assert_eq!(arena.mapped_chunks(), n_chunk);
    assert_eq!(arena.used_bytes(), n_chunk as u64 * granule);

    // VRAM fisik harus turun kira-kira sebesar yang di-commit.
    let (free_peta, _) = ctx.mem_get_info().unwrap();
    let terpakai = free_awal.saturating_sub(free_peta);
    assert!(
        terpakai >= 240 * MIB && terpakai <= 300 * MIB,
        "commit 256 MiB tapi VRAM turun {terpakai} byte"
    );

    // Tulis 1 chunk penuh dengan cuMemsetD8 lalu baca balik byte pertamanya.
    let va0 = arena.chunk_va(0).unwrap();
    ctx.memset_d8(va0, 0xA5, granule).expect("memset_d8 gagal");
    let mut satu = [0u8; 1];
    ctx.copy_d2h(&mut satu, va0).unwrap();
    assert_eq!(satu[0], 0xA5, "isi device tidak sesuai pola memset");

    // Tulis-baca seluruh 256 MiB lewat pola host -> device -> host.
    let isi = pola((n_chunk as u64 * granule) as usize, 0x5A);
    let t1 = Instant::now();
    for idx in 0..n_chunk {
        let va = arena.chunk_va(idx).unwrap();
        let lo = idx * granule as usize;
        ctx.copy_h2d(va, &isi[lo..lo + granule as usize])
            .expect("copy_h2d gagal");
    }
    let dt_tulis = t1.elapsed();

    let t2 = Instant::now();
    let mut balik = vec![0u8; isi.len()];
    for idx in 0..n_chunk {
        let va = arena.chunk_va(idx).unwrap();
        let lo = idx * granule as usize;
        ctx.copy_d2h(&mut balik[lo..lo + granule as usize], va)
            .expect("copy_d2h gagal");
    }
    let dt_baca = t2.elapsed();
    assert_eq!(balik, isi, "pola tulis-baca device tidak identik");

    let bytes = isi.len() as f64;
    let gib_tulis = bytes / dt_tulis.as_secs_f64() / (1024.0 * 1024.0 * 1024.0);
    let gib_baca = bytes / dt_baca.as_secs_f64() / (1024.0 * 1024.0 * 1024.0);

    // Statistik: 3 chunk di-pin lalu dilepas lagi.
    for idx in 0..3 {
        arena.pin(idx).unwrap();
    }
    assert_eq!(arena.pinned_chunks(), 3);
    let st = arena.stats();
    assert_eq!(st.role, ArenaRole::Core);
    assert_eq!(st.mapped_chunks, n_chunk);
    assert_eq!(st.pinned_chunks, 3);
    assert!(st.high_water_chunks >= n_chunk);
    assert!(st.to_json().contains("\"role\":\"core\""));
    // Chunk yang di-pin menolak di-unmap.
    match arena.unmap_chunk(0) {
        Err(MemError::ChunkPinned(0)) => {}
        lain => panic!("harusnya ChunkPinned, dapat {lain:?}"),
    }

    let t3 = Instant::now();
    for idx in 0..n_chunk {
        if idx < 3 {
            arena.unpin(idx).unwrap();
        }
        arena.unmap_chunk(idx).expect("unmap_chunk gagal");
    }
    let dt_unmap = t3.elapsed();
    assert_eq!(arena.mapped_chunks(), 0);
    assert_eq!(arena.used_bytes(), 0);

    // Bukti VRAM kembali ke driver (toleransi 8 MiB untuk fragmentasi/pool).
    let (free_akhir, _) = ctx.mem_get_info().unwrap();
    assert!(
        free_akhir + 8 * MIB >= free_awal,
        "VRAM tidak kembali: sebelum {free_awal} byte, sesudah {free_akhir} byte (total {total})"
    );

    println!(
        "[commit_256mib] map 128 chunk {:?} ({:.3} ms/chunk) | unmap {:?} ({:.3} ms/chunk) | \
         tulis 256 MiB {:.2} GiB/s | baca 256 MiB {:.2} GiB/s | VRAM bebas {} -> {} MiB",
        dt_map,
        dt_map.as_secs_f64() * 1000.0 / n_chunk as f64,
        dt_unmap,
        dt_unmap.as_secs_f64() * 1000.0 / n_chunk as f64,
        gib_tulis,
        gib_baca,
        free_awal / MIB,
        free_akhir / MIB
    );
}

#[test]
fn commit_melebihi_budget_gagal_rapi() {
    let _serial = kunci_serial();
    let Some(ctx) = ctx_atau_lewati("over_budget") else {
        return;
    };
    let arena = VmmArena::new(ctx, ArenaRole::Expert).expect("reserve window VA gagal");
    let granule = arena.granule();

    // 1) Budget di atas plafon fisik arena -> OverBudget, bukan panic.
    match arena.commit_budget(VRAM_BUDGET_BYTES + granule) {
        Err(MemError::OverBudget { .. }) => {}
        lain => panic!("harusnya OverBudget, dapat {lain:?}"),
    }

    // 2) Budget kecil (2 chunk), chunk ke-3 harus ditolak rapi.
    arena.commit_budget(2 * granule).unwrap();
    assert_eq!(arena.budget_bytes(), 2 * granule);
    arena.map_chunk(0).unwrap();
    arena.map_chunk(1).unwrap();
    match arena.map_chunk(2) {
        Err(MemError::OverBudget { diminta, batas }) => {
            assert_eq!(diminta, 3 * granule);
            assert_eq!(batas, 2 * granule);
        }
        lain => panic!("harusnya OverBudget, dapat {lain:?}"),
    }
    assert_eq!(
        arena.mapped_chunks(),
        2,
        "chunk ke-3 tidak boleh terpetakan"
    );

    // 3) Budget tidak boleh diturunkan di bawah pemakaian saat ini.
    match arena.commit_budget(granule) {
        Err(MemError::OverBudget { .. }) => {}
        lain => panic!("harusnya OverBudget, dapat {lain:?}"),
    }

    // 4) Indeks di luar jangkauan & operasi pada chunk kosong: galat rapi.
    assert!(matches!(
        arena.map_chunk(4096),
        Err(MemError::ChunkIndex(4096))
    ));
    assert!(matches!(
        arena.unmap_chunk(7),
        Err(MemError::ChunkNotMapped(7))
    ));
    assert!(matches!(arena.pin(7), Err(MemError::ChunkNotMapped(7))));
    assert!(matches!(
        arena.map_chunk(0),
        Err(MemError::ChunkAlreadyMapped(0))
    ));

    // Galat bisa dicetak sebagai pesan Indonesia tanpa panik.
    let pesan = MemError::OverBudget {
        diminta: 3 * granule,
        batas: 2 * granule,
    }
    .to_string();
    assert!(pesan.contains("melebihi budget"), "pesan: {pesan}");
    println!("[over_budget] pesan galat: {pesan}");
}

#[test]
fn pin_chunk_mencegah_evict_dan_unpin_mengizinkan() {
    let _serial = kunci_serial();
    let Some(ctx) = ctx_atau_lewati("pin") else {
        return;
    };
    let arena = VmmArena::new(ctx, ArenaRole::Kv).expect("reserve window VA gagal");
    arena.map_chunk(5).unwrap();
    arena.pin(5).unwrap();
    assert!(arena.is_pinned(5).unwrap());
    assert_eq!(arena.stats().pinned_chunks, 1);
    assert!(matches!(
        arena.unmap_chunk(5),
        Err(MemError::ChunkPinned(5))
    ));
    arena.unpin(5).unwrap();
    assert!(!arena.is_pinned(5).unwrap());
    arena.unmap_chunk(5).unwrap();
    assert!(!arena.is_mapped(5).unwrap());
    println!("[pin] pin/unpin chunk 5 OK");
}

#[test]
fn drop_arena_mengembalikan_seluruh_vram() {
    let _serial = kunci_serial();
    let Some(ctx) = ctx_atau_lewati("drop") else {
        return;
    };
    let (free_awal, _) = ctx.mem_get_info().unwrap();
    {
        let arena = VmmArena::new(ctx.clone(), ArenaRole::Core).expect("reserve window VA gagal");
        for idx in 0..32 {
            arena.map_chunk(idx).unwrap();
        }
        arena.pin(0).unwrap();
    }
    let (free_akhir, _) = ctx.mem_get_info().unwrap();
    assert!(
        free_akhir + 8 * MIB >= free_awal,
        "Drop arena tidak mengembalikan VRAM: {free_awal} -> {free_akhir}"
    );
    println!(
        "[drop] 64 MiB ter-commit lalu Drop: VRAM bebas {} -> {} MiB",
        free_awal / MIB,
        free_akhir / MIB
    );
}

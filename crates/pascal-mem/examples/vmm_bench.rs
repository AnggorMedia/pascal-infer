//! Bench `VmmArena`: waktu reserve/commit/unmap per chunk 2 MiB dan throughput
//! tulis-baca device.
//!
//! Dijalankan oleh `bench/vmm_arena.sh`:
//! `cargo run -p pascal-mem --release --example vmm_bench [-- --chunks 128]`
//!
//! Keluaran: tabel markdown siap tempel ke `bench/RESULTS.md`.

use std::time::{Duration, Instant};

use pascal_kernels_ffi as ffi;
use pascal_mem::{ArenaRole, VmmArena, VRAM_VA_WINDOW_BYTES};

const MIB: u64 = 1024 * 1024;

fn pola(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8) ^ seed).collect()
}

fn ms_per(d: Duration, n: usize) -> f64 {
    d.as_secs_f64() * 1000.0 / n as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut n_chunk = 128usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--chunks" {
            if let Some(v) = args.next() {
                n_chunk = v.parse()?;
            }
        }
    }

    let ctx = ffi::Context::new()?;
    let caps = ctx.caps();
    println!(
        "# GPU sm_{}.{} | vmm_supported={} | granule={} B | VRAM bebas={} MiB / total={} MiB",
        caps.sm_major,
        caps.sm_minor,
        caps.vmm_supported,
        caps.granularity_bytes,
        caps.vram_free_bytes / MIB,
        caps.vram_total_bytes / MIB
    );
    if caps.vmm_supported == 0 {
        return Err("VMM tidak didukung driver ini".into());
    }

    let (free_awal, _total) = ctx.mem_get_info()?;

    // --- reserve window VA 8 GiB ---
    let t0 = Instant::now();
    let arena = VmmArena::new(ctx.clone(), ArenaRole::Core)?;
    let dt_reserve = t0.elapsed();
    let granule = arena.granule() as usize;
    if n_chunk as u64 * arena.granule() > VRAM_VA_WINDOW_BYTES {
        return Err("chunk melebihi window VA".into());
    }

    // --- commit (map) per chunk ---
    let t1 = Instant::now();
    for idx in 0..n_chunk {
        arena.map_chunk(idx)?;
    }
    let dt_map = t1.elapsed();

    let (free_peta, _) = ctx.mem_get_info()?;

    // --- tulis: pola host -> device, per chunk ---
    let isi = pola(n_chunk * granule, 0x5A);
    let t2 = Instant::now();
    for idx in 0..n_chunk {
        let va = arena.chunk_va(idx)?;
        let lo = idx * granule;
        ctx.copy_h2d(va, &isi[lo..lo + granule])?;
    }
    let dt_tulis = t2.elapsed();

    // --- baca: device -> host, per chunk ---
    let mut balik = vec![0u8; isi.len()];
    let t3 = Instant::now();
    for idx in 0..n_chunk {
        let va = arena.chunk_va(idx)?;
        let lo = idx * granule;
        ctx.copy_d2h(&mut balik[lo..lo + granule], va)?;
    }
    let dt_baca = t3.elapsed();
    if balik != isi {
        return Err("pola tulis-baca tidak identik".into());
    }

    // --- unmap + release per chunk ---
    let t4 = Instant::now();
    for idx in 0..n_chunk {
        arena.unmap_chunk(idx)?;
    }
    let dt_unmap = t4.elapsed();

    let (free_akhir, _) = ctx.mem_get_info()?;
    let stats = arena.stats();

    let mib = (n_chunk as u64 * arena.granule()) as f64 / MIB as f64;
    let gib_tulis = mib / 1024.0 / dt_tulis.as_secs_f64();
    let gib_baca = mib / 1024.0 / dt_baca.as_secs_f64();

    println!();
    println!("| Metrik | Nilai |");
    println!("| --- | --- |");
    println!(
        "| Window VA | {:.0} GiB (`{}` chunk) |",
        VRAM_VA_WINDOW_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
        arena.capacity_chunks()
    );
    println!(
        "| Chunk | {} B ({} MiB) |",
        arena.granule(),
        arena.granule() / MIB
    );
    println!("| Chunk di-commit | {} ({:.0} MiB) |", n_chunk, mib);
    println!(
        "| Reserve window VA | {:.3} ms (`{:.1} µs`) |",
        dt_reserve.as_secs_f64() * 1000.0,
        dt_reserve.as_secs_f64() * 1e6
    );
    println!(
        "| Map (commit) | {:.3} ms total → **{:.4} ms/chunk** |",
        dt_map.as_secs_f64() * 1000.0,
        ms_per(dt_map, n_chunk)
    );
    println!(
        "| Unmap + release | {:.3} ms total → **{:.4} ms/chunk** |",
        dt_unmap.as_secs_f64() * 1000.0,
        ms_per(dt_unmap, n_chunk)
    );
    println!(
        "| Tulis H2D | **{:.2} GiB/s** ({:.1} ms) |",
        gib_tulis,
        dt_tulis.as_secs_f64() * 1000.0
    );
    println!(
        "| Baca D2H | **{:.2} GiB/s** ({:.1} ms) |",
        gib_baca,
        dt_baca.as_secs_f64() * 1000.0
    );
    println!(
        "| VRAM bebas: awal → commit → unmap | {} → {} → {} MiB |",
        free_awal / MIB,
        free_peta / MIB,
        free_akhir / MIB
    );
    println!(
        "| High-water | {} chunk ({:.0} MiB) |",
        stats.high_water_chunks,
        stats.high_water_bytes as f64 / MIB as f64
    );
    println!();
    println!("stats JSON: {}", stats.to_json());
    Ok(())
}

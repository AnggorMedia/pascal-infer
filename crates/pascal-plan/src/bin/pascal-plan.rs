//! CLI `pascal-plan`: cetak tabel chunk `2 MiB` untuk satu model GGUF.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use pascal_gguf::GgufSet;
use pascal_mem::{VENDOR_GUARD_BYTES, VRAM_BUDGET_BYTES};
use pascal_plan::{Konfigurasi, KvDtype, LayoutPlanner, Rencana, GRANULE_BYTES, RAM_BUDGET_MIB};

fn usage() -> String {
    vec![
        "penggunaan: pascal-plan --model <file.gguf> [opsi]",
        "",
        "  --model <path>      file GGUF; boleh shard pertama (-00001-of-000NN)",
        "  --ctx <n>           panjang konteks KV cache (default 4096)",
        "  --kv-dtype <t>      f16 | q8_0 | q4_0 (default q8_0)",
        "  --gpu-layers <n>    batas lapisan yang boleh di VRAM (default semua)",
        "  --reserve-ram-mib <n>  RAM dicadangkan, dikurangi dari 14500 MiB (default 1024)",
        "  --json              cetak ringkasan + baris sebagai JSON",
        "  --bandingkan        cetak tabel dua kolom: VRAM 7.424 MiB vs RAM 14.500 MiB",
        "",
        "keluar 0 bila rencana muat, 2 bila tidak.",
    ]
    .join("\n")
}

struct Args {
    model: PathBuf,
    konf: Konfigurasi,
    json: bool,
    bandingkan: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut konf = Konfigurasi::default();
    let mut json = false;
    let mut bandingkan = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--help" | "-h" => return Err(usage()),
            "--model" | "-m" => {
                model = Some(PathBuf::from(it.next().ok_or("--model butuh argumen")?))
            }
            "--ctx" => {
                konf.ctx = it
                    .next()
                    .ok_or("--ctx butuh argumen")?
                    .parse()
                    .map_err(|_| "--ctx harus bilangan bulat")?;
            }
            "--kv-dtype" => {
                let v = it.next().ok_or("--kv-dtype butuh argumen")?;
                konf.kv_dtype = KvDtype::parse(&v).ok_or_else(|| {
                    format!("--kv-dtype tidak dikenal: {v} (pakai f16|q8_0|q4_0)")
                })?;
            }
            "--gpu-layers" | "-ngl" => {
                konf.gpu_layers = Some(
                    it.next()
                        .ok_or("--gpu-layers butuh argumen")?
                        .parse()
                        .map_err(|_| "--gpu-layers harus bilangan bulat")?,
                );
            }
            "--reserve-ram-mib" => {
                konf.reserve_ram_mib = it
                    .next()
                    .ok_or("--reserve-ram-mib butuh argumen")?
                    .parse()
                    .map_err(|_| "--reserve-ram-mib harus bilangan bulat")?;
            }
            "--json" => json = true,
            "--bandingkan" => bandingkan = true,
            lain => return Err(format!("argumen tidak dikenal: {lain}\n\n{}", usage())),
        }
    }
    Ok(Args {
        model: model.ok_or_else(|| format!("--model wajib diisi\n\n{}", usage()))?,
        konf,
        json,
        bandingkan,
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(m) => {
            eprintln!("{m}");
            return ExitCode::from(1);
        }
    };

    let mulai = Instant::now();
    let set = match pascal_plan::buka_model(&args.model) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("gagal membuka {}: {e}", args.model.display());
            return ExitCode::from(1);
        }
    };
    let rencana = match LayoutPlanner::rencana(&set, &args.konf) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gagal merencanakan: {e}");
            return ExitCode::from(1);
        }
    };
    let us = mulai.elapsed().as_micros();

    if args.json {
        println!("{}", rencana.to_json());
    } else if args.bandingkan {
        cetak_bandingkan(&rencana);
    } else {
        cetak_tabel(&set, &args, &rencana, us);
    }

    if rencana.ringkasan.muat {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    }
}

fn cetak_tabel(set: &GgufSet, args: &Args, r: &Rencana, us: u128) {
    println!(
        "model   : {} ({} shard, {} tensor)",
        args.model.display(),
        set.shards.len(),
        r.baris.len()
    );
    println!(
        "arsitektur: {} | ctx {} | kv {} | gpu-layers {}",
        set.arch().unwrap_or("?"),
        args.konf.ctx,
        args.konf.kv_dtype,
        match args.konf.gpu_layers {
            Some(n) => n.to_string(),
            None => "semua".to_string(),
        }
    );
    println!(
        "budget  : VRAM {} MiB (guard {} MiB) | RAM {} MiB (reserve {} MiB) | chunk {} MiB",
        VRAM_BUDGET_BYTES / (1024 * 1024),
        VENDOR_GUARD_BYTES / (1024 * 1024),
        RAM_BUDGET_MIB,
        args.konf.reserve_ram_mib,
        GRANULE_BYTES / (1024 * 1024),
    );
    println!();
    println!(
        "{:<44} {:<7} {:<6} {:>12} {:>6} {:<6} alasan",
        "tensor", "role", "dtype", "byte", "chunk", "tier"
    );
    println!("{}", "-".repeat(120));
    for b in &r.baris {
        println!(
            "{:<44} {:<7} {:<6} {:>12} {:>6} {:<6} {}",
            potong(&b.nama, 44),
            b.role.as_str(),
            b.dtype.to_string(),
            b.bytes,
            b.chunk,
            if b.di_vram { "VRAM" } else { "RAM" },
            b.alasan
        );
    }
    println!("{}", "-".repeat(120));
    let rk = &r.ringkasan;
    println!(
        "{:<44} {:<7} {:<6} {:>12} {:>6}",
        "TOTAL",
        "",
        "",
        rk.vram_mib + rk.ram_mib + rk.nvme_mib,
        rk.chunk_vram + rk.chunk_ram
    );
    println!();
    println!(
        "VRAM    : {:>8.1} MiB = {:>5} chunk  (sisa {:.1} MiB)",
        rk.vram_mib, rk.chunk_vram, rk.sisa_vram_mib
    );
    println!(
        "RAM     : {:>8.1} MiB = {:>5} chunk",
        rk.ram_mib, rk.chunk_ram
    );
    println!("NVMe    : {:>8.1} MiB", rk.nvme_mib);
    println!("total   : {:>8.1} MiB", rk.total_model_mib);
    println!("waktu   : {us} us");
    println!(
        "status  : {}",
        if rk.muat {
            "MUAT"
        } else {
            "TIDAK MUAT (lihat baris NVMe)"
        }
    );
}

fn cetak_bandingkan(r: &Rencana) {
    let rk = &r.ringkasan;
    println!(
        "{:<28} {:>16} {:>16}",
        "metrik", "VRAM 7.424 MiB", "RAM 14.500 MiB"
    );
    println!("{}", "-".repeat(62));
    println!(
        "{:<28} {:>16} {:>16}",
        "chunk terpakai", rk.chunk_vram, rk.chunk_ram
    );
    println!(
        "{:<28} {:>16.1} {:>16.1}",
        "MiB terpakai", rk.vram_mib, rk.ram_mib
    );
    println!(
        "{:<28} {:>16.1} {:>16.1}",
        "MiB sisa",
        rk.sisa_vram_mib,
        RAM_BUDGET_MIB as f64 - rk.ram_mib
    );
}

fn potong(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut o: String = s.chars().take(n - 1).collect();
        o.push('~');
        o
    }
}

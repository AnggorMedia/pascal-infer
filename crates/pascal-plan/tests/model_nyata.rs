//! Uji integrasi memakai model GGUF nyata di CT 102.
//!
//! Model acuan:
//!  * dense: `/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf` (qwen2, 28 lapisan)
//!  * MoE  : `/root/gguf-qwen36/Qwen3.6-35B-A3B-MTP-GGUF.gguf` (qwen35moe, 256 expert)
//!
//! Bila berkas tidak ada, uji dilewati dengan pesan (bukan gagal palsu).

use std::path::Path;
use std::time::Instant;

use pascal_mem::ArenaRole;
use pascal_plan::{buka_model, Konfigurasi, KvDtype, LayoutPlanner, GRANULE_BYTES};

const DENSE: &str = "/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf";
const MOE: &str = "/root/gguf-qwen36/Qwen3.6-35B-A3B-MTP-GGUF.gguf";

/// Budget VRAM Tier 0 dalam MiB (7.424 MiB sesuai `docs/03` §2).
const BUDGET_VRAM_MIB: f64 = 7424.0;

fn konf_dense() -> Konfigurasi {
    Konfigurasi {
        ctx: 4096,
        kv_dtype: KvDtype::Q8_0,
        gpu_layers: None,
        reserve_ram_mib: 1024,
    }
}

#[test]
fn dense_7b_ctx4096_kv_q8_muat_di_tier0() {
    if !Path::new(DENSE).exists() {
        eprintln!("lewati: {DENSE} tidak ada");
        return;
    }
    let mulai = Instant::now();
    let set = buka_model(Path::new(DENSE)).expect("model dense harus terbuka");
    let r = LayoutPlanner::rencana(&set, &konf_dense()).expect("rencana dense");
    let us = mulai.elapsed().as_micros();

    assert!(r.ringkasan.muat, "dense 7B ctx 4096 KV Q8_0 harus muat");
    assert!(
        r.ringkasan.vram_mib <= BUDGET_VRAM_MIB,
        "VRAM {} MiB melebihi {BUDGET_VRAM_MIB} MiB",
        r.ringkasan.vram_mib
    );
    assert_eq!(r.ringkasan.nvme_mib, 0.0);

    // Setiap baris harus konsisten: chunk = ceil(bytes / granule).
    for b in &r.baris {
        let chunk = if b.bytes == 0 {
            0
        } else {
            b.bytes.div_ceil(GRANULE_BYTES)
        };
        assert_eq!(b.chunk, chunk, "chunk tidak konsisten untuk {}", b.nama);
    }

    // Total chunk VRAM = jumlah chunk baris yang di VRAM.
    let chunk_vram: u64 = r.baris.iter().filter(|b| b.di_vram).map(|b| b.chunk).sum();
    assert_eq!(chunk_vram, r.ringkasan.chunk_vram);
    assert_eq!(chunk_vram as f64 * 2.0, r.ringkasan.vram_mib);

    let kv = r
        .baris
        .iter()
        .find(|b| b.role == ArenaRole::Kv)
        .expect("baris KV harus ada");
    assert_eq!(kv.chunk, 60, "28 lapisan x 4 KV head x 128 x 4096 Q8_0");
    assert!(kv.di_vram);

    // Model dense tidak punya tensor expert.
    assert!(!r.baris.iter().any(|b| b.role == ArenaRole::Expert));
    // 339 tensor + 1 baris KV sintetis.
    assert_eq!(r.baris.len(), 340);

    eprintln!(
        "dense: vram {:.1} MiB / {} chunk, total model {:.1} MiB, {} us",
        r.ringkasan.vram_mib, r.ringkasan.chunk_vram, r.ringkasan.total_model_mib, us
    );
}

#[test]
fn moe_menandai_tensor_exps_sebagai_expert() {
    if !Path::new(MOE).exists() {
        eprintln!("lewati: {MOE} tidak ada");
        return;
    }
    let set = buka_model(Path::new(MOE)).expect("model MoE harus terbuka");
    let r = LayoutPlanner::rencana(&set, &konf_dense()).expect("rencana MoE");

    let expert: Vec<&pascal_plan::BarisRencana> = r
        .baris
        .iter()
        .filter(|b| b.role == ArenaRole::Expert)
        .collect();
    assert!(!expert.is_empty(), "MoE harus punya baris Expert");
    assert!(expert.iter().all(|b| b.nama.contains("_exps")));
    for b in &expert {
        assert!(
            b.nama.contains("ffn_gate_exps")
                || b.nama.contains("ffn_up_exps")
                || b.nama.contains("ffn_down_exps"),
            "tensor expert tak terduga: {}",
            b.nama
        );
    }

    // Setiap tensor `*_exps` di GGUF harus jadi baris Expert.
    let mut jumlah_exps = 0usize;
    for t in &set.tensors {
        if t.info.name.contains("_exps") {
            jumlah_exps += 1;
            let baris = r
                .baris
                .iter()
                .find(|b| b.nama == t.info.name)
                .expect("tensor _exps harus punya baris");
            assert_eq!(baris.role, ArenaRole::Expert, "{}", t.info.name);
        }
    }
    assert!(jumlah_exps > 0, "_exps harus ditemukan di metadata GGUF");
    assert_eq!(jumlah_exps, expert.len());

    // Core tetap dapat prioritas: seluruh baris Core ada di VRAM.
    assert!(r
        .baris
        .iter()
        .filter(|b| b.role == ArenaRole::Core)
        .all(|b| b.di_vram),);
    assert!(r.ringkasan.vram_mib <= BUDGET_VRAM_MIB);

    eprintln!(
        "moe: vram {:.1} MiB / {} chunk, ram {:.1} MiB, nvme {:.1} MiB, {} tensor expert",
        r.ringkasan.vram_mib,
        r.ringkasan.chunk_vram,
        r.ringkasan.ram_mib,
        r.ringkasan.nvme_mib,
        expert.len()
    );
}

#[test]
fn kv_dtype_mempengaruhi_chunk_kv() {
    if !Path::new(DENSE).exists() {
        eprintln!("lewati: {DENSE} tidak ada");
        return;
    }
    let set = buka_model(Path::new(DENSE)).expect("model dense harus terbuka");
    let mut chunk = Vec::new();
    for dt in [KvDtype::F16, KvDtype::Q8_0, KvDtype::Q4_0] {
        let konf = Konfigurasi {
            kv_dtype: dt,
            ..konf_dense()
        };
        let r = LayoutPlanner::rencana(&set, &konf).expect("rencana");
        let kv = r
            .baris
            .iter()
            .find(|b| b.role == ArenaRole::Kv)
            .expect("baris KV");
        chunk.push((dt, kv.chunk));
    }
    assert!(
        chunk[2].1 < chunk[1].1 && chunk[1].1 < chunk[0].1,
        "{chunk:?}"
    );
    assert_eq!(chunk[1].1, 60);
    assert_eq!(chunk[0].1, 112);
}

//! Uji aritmetika chunk, klasifikasi role, geometri KV, dan prioritas budget
//! memakai model palsu (tanpa berkas GGUF).

use pascal_gguf::GgmlType;
use pascal_mem::ArenaRole;
use pascal_plan::{
    chunk_dari, indeks_layer, klasifikasi, rencana_dari_tensor, Konfigurasi, KvDtype, KvGeometri,
    TensorRingkas, GRANULE_BYTES, RAM_BUDGET_MIB,
};

const MIB: u64 = 1024 * 1024;

fn tensor(nama: &str, mib: u64) -> TensorRingkas {
    TensorRingkas {
        nama: nama.to_string(),
        nbytes: mib * MIB,
        dtype: GgmlType::F16,
        layer: indeks_layer(nama),
    }
}

#[test]
fn chunk_selalu_ceil_ke_granule_2_mib() {
    assert_eq!(GRANULE_BYTES, 2 * MIB);
    assert_eq!(chunk_dari(0), 0);
    assert_eq!(chunk_dari(1), 1);
    assert_eq!(chunk_dari(GRANULE_BYTES), 1);
    assert_eq!(chunk_dari(GRANULE_BYTES + 1), 2);
    assert_eq!(chunk_dari(7 * MIB), 4);
    assert_eq!(chunk_dari(7424 * MIB), 3712);
}

#[test]
fn klasifikasi_memisahkan_expert_dari_core() {
    assert_eq!(klasifikasi("token_embd.weight"), ArenaRole::Core);
    assert_eq!(klasifikasi("blk.0.attn_q.weight"), ArenaRole::Core);
    assert_eq!(klasifikasi("blk.0.ffn_down.weight"), ArenaRole::Core);
    assert_eq!(klasifikasi("blk.7.ffn_gate_exps.weight"), ArenaRole::Expert);
    assert_eq!(klasifikasi("blk.7.ffn_down_exps.weight"), ArenaRole::Expert);
    assert_eq!(klasifikasi("blk.7.ffn_up_exps.weight"), ArenaRole::Expert);
    assert_eq!(klasifikasi("blk.7.ffn_gate_inp.weight"), ArenaRole::Core);
}

#[test]
fn indeks_layer_hanya_untuk_blk() {
    assert_eq!(indeks_layer("blk.12.attn_q.weight"), Some(12));
    assert_eq!(indeks_layer("blk.0.ssm_a"), Some(0));
    assert_eq!(indeks_layer("token_embd.weight"), None);
    assert_eq!(indeks_layer("output.weight"), None);
}

#[test]
fn geometri_kv_qwen2_7b_per_dtype() {
    // qwen2.5-coder-7b: 28 lapisan, 4 KV head, head_dim 128, ctx 4096.
    let g = KvGeometri {
        n_layer: 28,
        n_head_kv: 4,
        head_dim: 128,
        ctx: 4096,
    };
    // 28*4*128*4096*2 = 117_440_512 elemen.
    let q8 = g.bytes(KvDtype::Q8_0);
    let f16 = g.bytes(KvDtype::F16);
    let q4 = g.bytes(KvDtype::Q4_0);
    assert_eq!(f16, 234_881_024);
    assert_eq!(q8, 124_780_544);
    assert_eq!(q4, 66_060_288);
    assert!(q4 < q8 && q8 < f16);
}

#[test]
fn geometri_kv_skala_linear_terhadap_ctx() {
    let dasar = KvGeometri {
        n_layer: 10,
        n_head_kv: 2,
        head_dim: 64,
        ctx: 1024,
    };
    let dua = KvGeometri { ctx: 2048, ..dasar };
    assert_eq!(dua.bytes(KvDtype::F16), 2 * dasar.bytes(KvDtype::F16));
}

#[test]
fn core_didahulukan_lalu_expert_sampai_budget_habis() {
    // Budget VRAM efektif 7424-596 = 6828 MiB = 3414 chunk.
    let mut tensors = Vec::new();
    for i in 0..10 {
        tensors.push(tensor(&format!("blk.{i}.attn_q.weight"), 200));
    }
    for i in 0..30 {
        tensors.push(tensor(&format!("blk.{i}.ffn_gate_exps.weight"), 200));
    }
    let r = rencana_dari_tensor(&tensors, &Konfigurasi::default());

    let core_vram = r
        .baris
        .iter()
        .filter(|b| b.role == ArenaRole::Core && b.di_vram)
        .count();
    let expert_vram = r
        .baris
        .iter()
        .filter(|b| b.role == ArenaRole::Expert && b.di_vram)
        .count();
    // Core 1000 chunk selalu masuk; sisa 2414 chunk = 24 expert utuh (2400 chunk).
    assert_eq!(core_vram, 10);
    assert_eq!(expert_vram, 24);
    assert_eq!(r.ringkasan.chunk_vram, 3400);
    assert_eq!(r.ringkasan.vram_mib, 6800.0);
    assert_eq!(r.ringkasan.sisa_vram_mib, 28.0);
    assert_eq!(r.ringkasan.ram_mib, 1200.0);
    assert_eq!(r.ringkasan.nvme_mib, 0.0);
    assert!(r.ringkasan.muat);
}

#[test]
fn kelebihan_expert_tumpah_ke_ram_lalu_nvme() {
    // 200 expert @200 MiB = 40_000 MiB jauh melebihi VRAM + RAM Tier 1.
    let mut tensors = vec![tensor("token_embd.weight", 200)];
    for i in 0..200 {
        tensors.push(tensor(&format!("blk.{i}.ffn_down_exps.weight"), 200));
    }
    let konf = Konfigurasi {
        reserve_ram_mib: 1024,
        ..Konfigurasi::default()
    };
    let r = rencana_dari_tensor(&tensors, &konf);

    let ram_batas = (RAM_BUDGET_MIB - konf.reserve_ram_mib) as f64;
    assert!(r.ringkasan.ram_mib <= ram_batas);
    assert!(r.ringkasan.vram_mib <= 6828.0);
    assert!(r.ringkasan.nvme_mib > 0.0, "kelebihan harus tumpah ke NVMe");
    assert!(!r.ringkasan.muat);

    let nvme_bytes: u64 = r
        .baris
        .iter()
        .filter(|b| b.alasan.contains("NVMe"))
        .map(|b| b.bytes)
        .sum();
    assert_eq!(nvme_bytes as f64 / MIB as f64, r.ringkasan.nvme_mib);

    let jumlah_mib = r.ringkasan.vram_mib + r.ringkasan.ram_mib + r.ringkasan.nvme_mib;
    assert_eq!(jumlah_mib, r.ringkasan.total_model_mib);
}

#[test]
fn gpu_layers_membatasi_tensor_lapisan() {
    let mut tensors = vec![tensor("token_embd.weight", 100)];
    for i in 0..10 {
        tensors.push(tensor(&format!("blk.{i}.attn_q.weight"), 100));
    }
    let konf = Konfigurasi {
        gpu_layers: Some(4),
        ..Konfigurasi::default()
    };
    let r = rencana_dari_tensor(&tensors, &konf);
    let di_vram: Vec<&str> = r
        .baris
        .iter()
        .filter(|b| b.di_vram)
        .map(|b| b.nama.as_str())
        .collect();
    assert!(di_vram.contains(&"token_embd.weight"));
    assert!(di_vram.contains(&"blk.3.attn_q.weight"));
    assert!(!di_vram.contains(&"blk.4.attn_q.weight"));
    assert_eq!(di_vram.len(), 5);
    assert_eq!(r.ringkasan.vram_mib, 500.0);
    assert_eq!(r.ringkasan.ram_mib, 600.0);
}

#[test]
fn json_memuat_ringkasan_dan_baris() {
    let tensors = vec![
        tensor("output.weight", 100),
        tensor("blk.0.ffn_up_exps.weight", 100),
    ];
    let r = rencana_dari_tensor(&tensors, &Konfigurasi::default());
    let j = r.to_json();
    assert!(j.starts_with('{') && j.ends_with('}'));
    assert_eq!(j.matches('{').count(), j.matches('}').count());
    assert_eq!(j.matches('[').count(), j.matches(']').count());
    assert!(j.contains("\"ringkasan\""));
    assert!(j.contains("\"baris\""));
    assert!(j.contains("\"role\":\"expert\""));
    assert!(j.contains("\"role\":\"core\""));
    assert!(j.contains("\"muat\":true"));
    assert!(j.contains("\"chunk_vram\""));
}

#[test]
fn kv_dtype_parse_dan_nama() {
    assert_eq!(KvDtype::parse("f16").map(|k| k.as_str()), Some("f16"));
    assert_eq!(KvDtype::parse("q8_0").map(|k| k.as_str()), Some("q8_0"));
    assert_eq!(KvDtype::parse("Q4_0").map(|k| k.as_str()), Some("q4_0"));
    assert_eq!(KvDtype::parse("fp16").map(|k| k.as_str()), Some("f16"));
    assert_eq!(KvDtype::parse("q8").map(|k| k.as_str()), Some("q8_0"));
    assert_eq!(KvDtype::parse("q9_9"), None);
}

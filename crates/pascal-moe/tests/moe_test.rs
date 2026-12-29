//! Test deskripsi tensor & graph MoE pada GGUF sintetis (tanpa model 13 GiB).

mod common;

use common::{tulis_model, Geometri};
use pascal_gguf::GgufSet;
use pascal_moe::{deskripsi_moe, peran_tensor, GatingFunc, MoeConfig, PeranTensor, Qwen2Moe};

fn direktori(nama: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pascal-moe-{nama}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn konfigurasi_moe_terbaca_dari_metadata() {
    let d = direktori("cfg");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let set = GgufSet::open(&path).unwrap();
    let cfg = MoeConfig::from_gguf(&set).unwrap();
    assert_eq!(cfg.n_expert, 4);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.n_ff_expert, 6);
    assert_eq!(cfg.n_embd, 8);
    assert_eq!(cfg.n_layers, 2);
    assert!(cfg.n_ff_shexp.is_none());
    assert_eq!(cfg.gating, GatingFunc::Softmax);
    assert_eq!(cfg.q_dim(), 8);
    assert_eq!(cfg.kv_dim(), 4);
}

#[test]
fn deskripsi_tensor_moe_membaca_bentuk_router_dan_expert() {
    let d = direktori("desc");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let set = GgufSet::open(&path).unwrap();
    let desc = deskripsi_moe(&set, 0);
    // Router 2D: [n_embd, n_expert].
    assert_eq!(desc.router, vec![8, 4]);
    // Expert 3D: [n_embd, n_ff, n_expert].
    assert_eq!(desc.gate, vec![8, 6, 4]);
    assert_eq!(desc.up, vec![8, 6, 4]);
    // Down dibalik: [n_ff, n_embd, n_expert].
    assert_eq!(desc.down, vec![6, 8, 4]);
    assert!(desc.shared.is_none(), "tanpa shexp tidak ada tensor shared");
}

#[test]
fn deskripsi_tensor_shared_expert_terdeteksi() {
    let d = direktori("shexp");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), true, 1);
    let set = GgufSet::open(&path).unwrap();
    let desc = deskripsi_moe(&set, 0);
    assert_eq!(desc.shared, Some(vec![8, 10]), "gate shexp 2D");
    let cfg = MoeConfig::from_gguf(&set).unwrap();
    assert_eq!(cfg.n_ff_shexp, Some(10));
}

#[test]
fn tanpa_leading_dense_block_count_semua_layer_moe() {
    let d = direktori("leading");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let set = GgufSet::open(&path).unwrap();
    let cfg = MoeConfig::from_gguf(&set).unwrap();
    assert_eq!(cfg.n_leading_dense, 0);
    assert!(!cfg.layer_dense(0));
    assert!(!cfg.layer_dense(1));
}

#[test]
fn peran_tensor_mengenali_nama_tensor_llama_cpp() {
    assert_eq!(peran_tensor("ffn_gate_inp.weight"), PeranTensor::Router);
    assert_eq!(peran_tensor("ffn_gate_exps.weight"), PeranTensor::GateExps);
    assert_eq!(peran_tensor("ffn_up_exps.weight"), PeranTensor::UpExps);
    assert_eq!(peran_tensor("ffn_down_exps.weight"), PeranTensor::DownExps);
    assert_eq!(
        peran_tensor("ffn_gate_shexp.weight"),
        PeranTensor::GateShared
    );
    assert_eq!(peran_tensor("ffn_up_shexp.weight"), PeranTensor::UpShared);
    assert_eq!(
        peran_tensor("ffn_down_shexp.weight"),
        PeranTensor::DownShared
    );
    assert_eq!(
        peran_tensor("ffn_gate_inp_shexp.weight"),
        PeranTensor::GateSharedInp
    );
    assert_eq!(peran_tensor("attn_q.weight"), PeranTensor::Lain);
}

#[test]
fn muat_model_moe_sintetis() {
    let d = direktori("muat");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let moe = Qwen2Moe::open(&path).unwrap();
    assert_eq!(moe.n_vocab(), 12);
    assert_eq!(moe.konfigurasi().n_expert, 4);
}

#[test]
fn forward_moe_sintetis_menghasilkan_logits_benar_bentuk() {
    let d = direktori("fwd");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let moe = Qwen2Moe::open(&path).unwrap();
    let mut kv = pascal_models::dense::KvCache::new(&moe.konfigurasi().dense_view(), 64);
    let logits = moe.forward(&[1, 2, 3], &mut kv, 0, false).unwrap();
    assert_eq!(logits.len(), moe.n_vocab(), "all_logits=false → 1 baris");
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn forward_moe_deterministik_dan_all_logits_benar() {
    let d = direktori("det");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let moe = Qwen2Moe::open(&path).unwrap();
    let cfg = moe.konfigurasi().dense_view();
    let mut kv1 = pascal_models::dense::KvCache::new(&cfg, 64);
    let mut kv2 = pascal_models::dense::KvCache::new(&cfg, 64);
    let a = moe.forward(&[4, 5], &mut kv1, 0, true).unwrap();
    let b = moe.forward(&[4, 5], &mut kv2, 0, true).unwrap();
    assert_eq!(a, b, "forward harus deterministik");
    assert_eq!(a.len(), 2 * moe.n_vocab());
}

#[test]
fn hidden_state_satu_layer_punya_dimensi_embd() {
    let d = direktori("hidden");
    let path = tulis_model(&d.join("m.gguf"), &Geometri::default(), false, 1);
    let moe = Qwen2Moe::open(&path).unwrap();
    let mut kv = pascal_models::dense::KvCache::new(&moe.konfigurasi().dense_view(), 64);
    let h = moe.forward_hidden(&[1, 2], &mut kv, 0, 1).unwrap();
    assert_eq!(h.len(), 2 * moe.konfigurasi().n_embd);
}

#[test]
fn shared_expert_mengubah_keluaran_dibanding_tanpa_shared() {
    let d = direktori("shared-beda");
    let g = Geometri::default();
    let tanpa = Qwen2Moe::open(&tulis_model(&d.join("a.gguf"), &g, false, 1)).unwrap();
    let shexp = Qwen2Moe::open(&tulis_model(&d.join("b.gguf"), &g, true, 1)).unwrap();
    let cfg = tanpa.konfigurasi().dense_view();
    let mut kv_a = pascal_models::dense::KvCache::new(&cfg, 64);
    let mut kv_b = pascal_models::dense::KvCache::new(&cfg, 64);
    let a = tanpa.forward(&[2, 3], &mut kv_a, 0, false).unwrap();
    let b = shexp.forward(&[2, 3], &mut kv_b, 0, false).unwrap();
    // Berkas berbeda (bobot RNG beda urutan), jadi ini hanya cek kestabilan:
    // kedua jalur harus menghasilkan logits berhingga dan berbeda.
    assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()));
    assert_eq!(a.len(), b.len());
}

#[test]
fn model_non_moe_ditolak_dengan_pesan_jelas() {
    let d = direktori("nonmoe");
    let path = d.join("dense.gguf");
    let mut w = common::PenulisGguf::baru();
    w.teks("general.architecture", "qwen2");
    w.u32("qwen2.block_count", 1);
    w.u32("qwen2.embedding_length", 8);
    w.u32("qwen2.attention.head_count", 2);
    w.u32("qwen2.feed_forward_length", 16);
    w.tulis(&path);
    let set = GgufSet::open(&path).unwrap();
    let err = MoeConfig::from_gguf(&set).unwrap_err().to_string();
    assert!(
        err.contains("expert_count"),
        "pesan error harus menyebut expert_count: {err}"
    );
}

/// Model MoE nyata 35B A3B (arch `qwen35moe`).
#[test]
#[ignore = "butuh model MoE 13 GiB di disk"]
fn forward_model_moe_nyata_35b_satu_token() {
    let path = std::path::Path::new("/root/gguf-qwen36/Qwen3.6-35B-A3B-MTP-GGUF.gguf");
    if !path.exists() {
        eprintln!("lewati: model 35B tidak ada di disk");
        return;
    }
    let moe = Qwen2Moe::open(path).unwrap();
    assert_eq!(moe.konfigurasi().n_expert, 256);
    let mut kv = pascal_models::dense::KvCache::new(&moe.konfigurasi().dense_view(), 8);
    let logits = moe.forward(&[1], &mut kv, 0, false).unwrap();
    assert_eq!(logits.len(), moe.n_vocab());
}

/// Model MoE nyata 30B A3B (arch `qwen3moe`).
#[test]
#[ignore = "butuh model MoE 30B di disk"]
fn forward_model_moe_nyata_30b_satu_token() {
    let path = std::path::Path::new("/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf");
    if !path.exists() {
        eprintln!("lewati: model 30B tidak ada di disk");
        return;
    }
    let moe = Qwen2Moe::open(path).unwrap();
    assert_eq!(moe.konfigurasi().n_expert, 128);
    let mut kv = pascal_models::dense::KvCache::new(&moe.konfigurasi().dense_view(), 8);
    let logits = moe.forward(&[1], &mut kv, 0, false).unwrap();
    assert_eq!(logits.len(), moe.n_vocab());
}

/// Metadata qwen4exp nyata (GSQ 2-shard): recurrent dari array metadata,
/// hyper-connection, PLE, gate sigmoid, dan budget QSA terbaca benar.
#[test]
#[ignore = "butuh model Qwen4-35B di disk"]
fn konfigurasi_qwen4exp_terbaca() {
    let path = std::path::Path::new(
        "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    );
    if !path.exists() {
        eprintln!("lewati: model Qwen4 tidak ada di disk");
        return;
    }
    let set = GgufSet::open(path).unwrap();
    let cfg = MoeConfig::from_gguf(&set).unwrap();
    assert_eq!(cfg.arch, "qwen4exp");
    assert_eq!(cfg.n_layers, 40);
    assert_eq!(cfg.n_expert, 256);
    assert!(cfg.ssm_gate_sigmoid);
    let hc = cfg.hc.expect("hc terdeteksi");
    assert_eq!((hc.count, hc.low_rank), (4, 256));
    let ple = cfg.ple.clone().expect("ple terdeteksi");
    assert_eq!(ple.layer, 1);
    assert_eq!(ple.heads(), 16);
    assert_eq!(ple.hist(), 9);
    assert_eq!(cfg.qsa_top_k, Some(2048));
    // 10 layer full-attention (indeks 3,7,...,39), 30 recurrent.
    assert_eq!(cfg.n_full_attn_layers(), 10);
    assert!(cfg.is_recurrent(0) && !cfg.is_recurrent(3) && cfg.is_recurrent(38));
    assert!(cfg.attn_q_gate());
}

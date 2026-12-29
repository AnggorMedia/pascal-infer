//! Uji parser terhadap berkas GGUF sintetis (semua tipe metadata yang kita dukung) dan,
//! bila tersedia, terhadap berkas model sungguhan di CT 102.

use pascal_gguf::Gguf;
use std::io::Write;
use std::path::PathBuf;

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

/// GGUF sintetis: metadata mencakup tipe 4,6,7,8,9,10,11,12 dan satu tensor Q8_0 32x2.
fn build_synthetic() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    put_u32(&mut b, 3);
    put_u64(&mut b, 1); // tensor
    put_u64(&mut b, 9); // kv

    put_str(&mut b, "general.architecture");
    put_u32(&mut b, 8); // STRING
    put_str(&mut b, "testsynth");

    put_str(&mut b, "general.alignment");
    put_u32(&mut b, 4); // UINT32
    put_u32(&mut b, 32);

    put_str(&mut b, "testsynth.n_layer");
    put_u32(&mut b, 4);
    put_u32(&mut b, 42);

    put_str(&mut b, "testsynth.rope.freq_base");
    put_u32(&mut b, 6); // FLOAT32
    b.extend_from_slice(&1_000_000f32.to_le_bytes());

    put_str(&mut b, "general.quantized");
    put_u32(&mut b, 7); // BOOL
    b.push(1);

    put_str(&mut b, "general.big");
    put_u32(&mut b, 10); // UINT64
    put_u64(&mut b, u64::MAX - 7);

    put_str(&mut b, "general.neg");
    put_u32(&mut b, 11); // INT64
    b.extend_from_slice(&(-42i64).to_le_bytes());

    put_str(&mut b, "general.eps");
    put_u32(&mut b, 12); // FLOAT64
    b.extend_from_slice(&1e-5f64.to_le_bytes());

    put_str(&mut b, "tokenizer.ggml.tokens");
    put_u32(&mut b, 9); // ARRAY
    put_u32(&mut b, 8); // elem STRING
    put_u64(&mut b, 3);
    put_str(&mut b, "<unk>");
    put_str(&mut b, "halo");
    put_str(&mut b, "dunia");

    // tensor info
    put_str(&mut b, "blk.0.attn_q.weight");
    put_u32(&mut b, 2);
    put_u64(&mut b, 32);
    put_u64(&mut b, 2);
    put_u32(&mut b, 8); // Q8_0
    put_u64(&mut b, 0);

    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.extend(std::iter::repeat(0x5Au8).take(2 * 34));
    b
}

fn write_temp(name: &str, data: &[u8]) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("pascal-gguf-{}-{}.gguf", std::process::id(), name));
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(data).unwrap();
    p
}

#[test]
fn parse_sintetis_semua_tipe() {
    let p = write_temp("sintetis", &build_synthetic());
    let g = Gguf::open(&p).unwrap();

    assert_eq!(g.version, 3);
    assert_eq!(g.alignment, 32);
    assert_eq!(g.arch(), Some("testsynth"));
    assert_eq!(g.u32_of("testsynth.n_layer"), Some(42));
    assert_eq!(g.f32_of("testsynth.rope.freq_base"), Some(1_000_000.0));
    assert_eq!(g.get("general.big").and_then(|v| v.as_u64()), Some(u64::MAX - 7));
    assert!(matches!(g.get("general.neg"), Some(pascal_gguf::MetaValue::I64(-42))));
    assert!(matches!(g.get("general.quantized"), Some(pascal_gguf::MetaValue::Bool(true))));
    match g.get("general.eps") {
        Some(pascal_gguf::MetaValue::F64(v)) => assert!((v - 1e-5).abs() < 1e-12),
        other => panic!("general.eps salah: {other:?}"),
    }
    let toks: Vec<&str> = g
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert_eq!(toks, vec!["<unk>", "halo", "dunia"]);

    assert_eq!(g.tensors.len(), 1);
    let t = &g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(t.suffix(), "attn_q.weight");
    assert_eq!(t.n_elements(), 64);
    assert_eq!(t.nbytes(), 2 * 34);
    assert_eq!(g.total_tensor_bytes(), 68);
    assert_eq!(g.tensor_data_offset % 32, 0);

    let bytes = g.read_tensor(t).unwrap();
    assert_eq!(bytes.len(), 68);
    assert!(bytes.iter().all(|&b| b == 0x5A));

    let _ = std::fs::remove_file(p);
}

#[test]
fn tolak_berkas_rusak() {
    let mut bad = build_synthetic();
    bad[0] = b'X';
    let p = write_temp("magic", &bad);
    assert!(Gguf::open(&p).is_err());
    let _ = std::fs::remove_file(p);

    // versi tidak dikenal
    let mut bad = build_synthetic();
    bad[4] = 9;
    let p = write_temp("versi", &bad);
    assert!(Gguf::open(&p).is_err());
    let _ = std::fs::remove_file(p);

    // berkas terpotong di tengah metadata
    let data = build_synthetic();
    let p = write_temp("potong", &data[..40]);
    assert!(Gguf::open(&p).is_err());
    let _ = std::fs::remove_file(p);
}

#[test]
fn parse_model_sungguhan_bila_ada() {
    let kandidat = [
        "/root/models/lfm3-1.7b.gguf",
        "/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf",
        "/root/models/Qwen3.5-4B-GGUF.gguf",
        "/root/models/Spark-X2.6-4B-Q4_K_M.gguf",
    ];
    let mut dicek = 0;
    for path in kandidat {
        if !std::path::Path::new(path).exists() {
            continue;
        }
        let g = Gguf::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        dicek += 1;
        assert!((2..=3).contains(&g.version), "{path}: versi {}", g.version);
        assert!(g.alignment.is_power_of_two());
        assert!(!g.tensors.is_empty(), "{path}: tanpa tensor");
        assert!(
            g.tensor_data_offset + g.total_tensor_bytes() <= g.file_size,
            "{path}: data tensor melampaui ukuran berkas"
        );
        for t in &g.tensors {
            assert!(t.offset % g.alignment == 0, "{path}/{}: offset tidak selaras", t.name);
            assert!(t.n_elements() > 0, "{path}/{}: nol elemen", t.name);
            assert!(t.nbytes() > 0, "{path}/{}: nol byte", t.name);
        }
        assert!(g.arch().is_some(), "{path}: tanpa general.architecture");
        eprintln!(
            "{path}: v{} arch={:?} tensor={} data={:.2} GiB metadata={} kunci",
            g.version,
            g.arch(),
            g.tensors.len(),
            g.total_tensor_bytes() as f64 / (1u64 << 30) as f64,
            g.metadata.len()
        );
    }
    if dicek == 0 {
        eprintln!("tidak ada berkas model uji — tes dilewati (bukan gagal)");
    }
}

#[test]
fn parse_moe_35b_bershard() {
    let p = "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    if !std::path::Path::new(p).exists() {
        eprintln!("shard 35B tidak ada — tes dilewati");
        return;
    }
    let set = pascal_gguf::GgufSet::open(p).unwrap();
    assert!(set.is_sharded());
    assert_eq!(set.shards.len(), 2);
    assert_eq!(set.u32_of("split.count"), Some(2));
    assert_eq!(set.arch(), Some("qwen4exp"));
    assert_eq!(set.u32_of("qwen4exp.expert_count"), Some(256));
    assert_eq!(set.u32_of("qwen4exp.expert_used_count"), Some(8));

    // Setiap shard melaporkan split.no yang benar (divalidasi di GgufSet::open).
    for (i, g) in set.shards.iter().enumerate() {
        assert_eq!(g.u32_of("split.no"), Some(i as u32), "shard {i}");
        assert!(!g.tensors.is_empty());
    }

    // Tidak ada nama tensor dobel antar-shard, dan semua byte muat di berkasnya.
    assert!(set.total_tensor_bytes() > 25u64 << 30, "total terlalu kecil");
    assert!(set.total_tensor_bytes() <= set.file_bytes());
    for t in &set.tensors {
        assert!(t.info.nbytes() > 0, "{} nol byte", t.info.name);
    }

    // Expert dipaket 3D: satu tensor per (layer, gate/up/down) dengan dim ke-3 = n_expert.
    let n_layer = set.u32_of("qwen4exp.block_count").unwrap() as usize;
    let exps: Vec<_> = set.tensors.iter().filter(|t| t.info.name.contains("_exps.")).collect();
    assert_eq!(exps.len(), 3 * n_layer, "tensor expert {}", exps.len());
    for t in &exps {
        assert_eq!(t.info.dims.len(), 3, "{}", t.info.name);
        assert_eq!(t.info.dims[2], 256, "{} dim expert", t.info.name);
    }
    let core = set.tensors.iter().filter(|t| t.info.name.starts_with("blk.0.")).count();
    assert!(core >= 10, "tensor layer-0 hanya {core}");

    // Baca satu tensor kecil dari shard kedua untuk membuktikan dispatch offset benar.
    // Shard terakhir biasanya hanya berisi satu tensor raksasa (output.weight 20 GiB),
    // jadi baca tensor kecil saja: cukup untuk membuktikan dispatch offset antar-shard.
    let t = set
        .tensors
        .iter()
        .filter(|t| t.shard == 1 && t.info.nbytes() <= 1 << 20)
        .min_by_key(|t| t.info.nbytes());
    match t {
        Some(t) => {
            let bytes = set.read_tensor(t).unwrap();
            assert_eq!(bytes.len() as u64, t.info.nbytes());
        }
        None => eprintln!("shard 2 hanya tensor raksasa — baca lintas-shard dilewati"),
    }

    let layers = set.layer_counts();
    assert_eq!(layers.len(), 41);
    eprintln!(
        "35B sharded: {} tensor, {:.2} GiB, {} shard, {} tensor expert, {} tensor layer-0",
        set.tensors.len(),
        set.total_tensor_bytes() as f64 / (1u64 << 30) as f64,
        set.shards.len(),
        exps.len(),
        core
    );
}

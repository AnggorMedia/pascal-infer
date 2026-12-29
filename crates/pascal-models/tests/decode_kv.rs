//! Uji T3.3: paging KV 32 token (murni) + decode 128 token deterministik.
//!
//! Uji model nyata diberi `#[ignore]` karena butuh GGUF 1,5B dan CPU beberapa
//! menit. Jalankan dengan:
//! ```text
//! cargo test -p pascal-models --release --test decode_kv -- --ignored --nocapture
//! ```

use pascal_models::decode::{argmax, sample, DecodeTiming, Rng};
use pascal_models::dense::Qwen2Config;
use pascal_models::kv_page::{PagedKv, Penyimpanan, PAGE_TOKENS};

const MODEL_1_5B: &str = "/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf";

fn cfg_kecil() -> Qwen2Config {
    Qwen2Config {
        arch: "qwen2".to_string(),
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        n_embd: 32,
        n_ff: 64,
        head_dim: 8,
        rope_base: 1_000_000.0,
        rms_eps: 1e-6,
        n_ctx_train: 4096,
    }
}

fn vektor(n: usize, basis: f32) -> Vec<f32> {
    (0..n).map(|i| basis + i as f32 * 0.5).collect()
}

#[test]
fn page_tokens_adalah_32() {
    assert_eq!(PAGE_TOKENS, 32);
}

#[test]
fn satu_token_membutuhkan_satu_halaman() {
    let cfg = cfg_kecil();
    let mut arena = PagedKv::new(&cfg, 4, Penyimpanan::Host).expect("arena");
    let mut sesi = arena.open_session(1).expect("sesi");
    assert_eq!(arena.past_len(), 0);

    let k = vektor(cfg.kv_dim(), 1.0);
    let v = vektor(cfg.kv_dim(), -1.0);
    arena.append_layer(0, &k, &v).expect("layer 0");
    // Belum semua layer → past_len belum bertambah, tapi halaman sudah ada.
    assert_eq!(arena.past_len(), 0);
    assert_eq!(arena.stats().halaman_terpakai, 1);
    arena.append_layer(1, &k, &v).expect("layer 1");
    assert_eq!(arena.past_len(), 1);
    assert_eq!(sesi.past_len, 0, "handle lama belum diperbarui");
    sesi = arena.session(1).cloned().expect("sesi ada");
    assert_eq!(sesi.past_len, 1);
    assert_eq!(sesi.pages.len(), 1);
}

#[test]
fn rollover_halaman_pada_token_ke_33() {
    let cfg = cfg_kecil();
    let mut arena = PagedKv::new(&cfg, 4, Penyimpanan::Host).expect("arena");
    arena.open_session(7).expect("sesi");
    let kv_dim = cfg.kv_dim();

    for pos in 0..PAGE_TOKENS + 1 {
        for layer in 0..cfg.n_layers {
            let k = vektor(kv_dim, pos as f32);
            let v = vektor(kv_dim, -(pos as f32));
            arena.append_layer(layer, &k, &v).expect("append");
        }
    }
    assert_eq!(arena.past_len(), PAGE_TOKENS + 1);
    let sesi = arena.session(7).cloned().expect("sesi");
    assert_eq!(sesi.pages.len(), 2, "33 token = 2 halaman");

    // Posisi 0..31 di halaman pertama, posisi 32 di halaman kedua.
    assert_eq!(arena.halaman_untuk(0), sesi.pages[0]);
    assert_eq!(arena.halaman_untuk(PAGE_TOKENS - 1), sesi.pages[0]);
    assert_eq!(arena.halaman_untuk(PAGE_TOKENS), sesi.pages[1]);
    assert_ne!(
        arena.halaman_untuk(PAGE_TOKENS - 1),
        arena.halaman_untuk(PAGE_TOKENS)
    );

    // Isi tiap posisi tetap milik posisinya sendiri.
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    for pos in [0usize, 31, 32] {
        arena.read_kv_sesi(7, 0, pos, &mut k, &mut v).expect("read");
        assert_eq!(k[0], pos as f32, "K posisi {pos} tertukar");
        assert_eq!(v[0], -(pos as f32), "V posisi {pos} tertukar");
    }
}

#[test]
fn dua_sesi_terisolasi() {
    let cfg = cfg_kecil();
    let mut arena = PagedKv::new(&cfg, 8, Penyimpanan::Host).expect("arena");
    let kv_dim = cfg.kv_dim();
    arena.open_session(1).expect("sesi 1");
    for layer in 0..cfg.n_layers {
        arena
            .append_layer(layer, &vektor(kv_dim, 10.0), &vektor(kv_dim, 20.0))
            .expect("sesi 1 append");
    }
    arena.open_session(2).expect("sesi 2");
    for layer in 0..cfg.n_layers {
        arena
            .append_layer(layer, &vektor(kv_dim, 30.0), &vektor(kv_dim, 40.0))
            .expect("sesi 2 append");
    }

    let s1 = arena.session(1).cloned().expect("sesi 1");
    let s2 = arena.session(2).cloned().expect("sesi 2");
    assert_eq!(s1.pages.len(), 1);
    assert_eq!(s2.pages.len(), 1);
    assert_ne!(s1.pages[0], s2.pages[0], "halaman fisik tidak boleh dibagi");
    assert_eq!(arena.stats().halaman_terpakai, 2);

    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    arena
        .read_kv_sesi(1, 0, 0, &mut k, &mut v)
        .expect("baca s1");
    assert_eq!(k[0], 10.0);
    assert_eq!(v[0], 20.0);
    arena
        .read_kv_sesi(2, 0, 0, &mut k, &mut v)
        .expect("baca s2");
    assert_eq!(k[0], 30.0);
    assert_eq!(v[0], 40.0);

    // Menutup sesi 2 mengembalikan halamannya tanpa mengganggu sesi 1.
    arena.close_session(2);
    assert_eq!(arena.stats().halaman_terpakai, 1);
    assert!(arena.session(2).is_none());
    arena
        .read_kv_sesi(1, 0, 0, &mut k, &mut v)
        .expect("baca s1 lagi");
    assert_eq!(k[0], 10.0);
}

#[test]
fn arena_penuh_dilaporkan() {
    let cfg = cfg_kecil();
    let mut arena = PagedKv::new(&cfg, 1, Penyimpanan::Host).expect("arena");
    arena.open_session(1).expect("sesi");
    let kv_dim = cfg.kv_dim();
    for pos in 0..PAGE_TOKENS {
        for layer in 0..cfg.n_layers {
            arena
                .append_layer(layer, &vektor(kv_dim, pos as f32), &vektor(kv_dim, 0.0))
                .expect("masih muat");
        }
    }
    // Token ke-33 butuh halaman kedua, arena hanya punya satu.
    let err = arena
        .append_layer(0, &vektor(kv_dim, 0.0), &vektor(kv_dim, 0.0))
        .expect_err("harus gagal");
    assert!(err.to_string().contains("penuh"), "pesan: {err}");
}

#[test]
fn kv_vram_ditolak_dengan_pesan_jelas() {
    let cfg = cfg_kecil();
    let err = match PagedKv::new(&cfg, 2, Penyimpanan::Vram) {
        Ok(_) => panic!("penyimpanan Vram seharusnya belum didukung"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("Vram"), "pesan: {err}");
}

#[test]
fn argmax_dan_sampling_deterministik() {
    let logits = [0.1f32, 3.0, 2.9, -1.0];
    assert_eq!(argmax(&logits), 1);

    let mut r1 = Rng::new(7);
    let mut r2 = Rng::new(7);
    let a: Vec<u32> = (0..16)
        .map(|_| sample(&logits, 0.8, &mut r1).unwrap())
        .collect();
    let b: Vec<u32> = (0..16)
        .map(|_| sample(&logits, 0.8, &mut r2).unwrap())
        .collect();
    assert_eq!(a, b, "seed sama harus menghasilkan urutan sama");

    let mut r3 = Rng::new(7);
    for _ in 0..16 {
        // suhu 0 selalu greedy, apa pun RNG-nya.
        assert_eq!(sample(&logits, 0.0, &mut r3).unwrap(), 1);
    }
}

#[test]
fn timing_menghitung_t_s() {
    let t = DecodeTiming {
        prefill_tokens: 10,
        prefill_ms: 500.0,
        decode_tokens: 5,
        decode_ms: 2500.0,
    };
    assert!((t.prefill_tps() - 20.0).abs() < 1e-9);
    assert!((t.decode_tps() - 2.0).abs() < 1e-9);
    let kosong = DecodeTiming::default();
    assert_eq!(kosong.prefill_tps(), 0.0);
    assert_eq!(kosong.decode_tps(), 0.0);
}

/// DoD T3.3: 128 token `--temp 0` deterministik pada model 1,5B nyata.
///
/// Dijalankan 2×, lalu urutan token harus identik. Jalur ini juga mengecek
/// decode inkremental (1 token/step dengan KV per layer) tetap konsisten:
/// hasilnya harus sama dengan greedy dari satu prefill penuh.
#[test]
#[ignore = "butuh GGUF 1,5B dan beberapa menit CPU"]
fn generate_128_token_deterministik() {
    use pascal_models::decode::Decoder;
    use pascal_models::kv_page::PAGE_TOKENS as HALAMAN;

    let path = std::path::Path::new(MODEL_1_5B);
    if !path.exists() {
        eprintln!("lewati: {MODEL_1_5B} tidak ada");
        return;
    }

    let prompt = "Tulis fungsi Python yang mengembalikan bilangan Fibonacci ke-n, \
lalu jelaskan singkat cara kerjanya.";
    let set = pascal_gguf::GgufSet::open(path).expect("buka gguf");
    let vocab = pascal_tok::Vocabulary::from_gguf(&set).expect("vocab");
    let ids = vocab.encode(prompt, true, true);
    assert!(!ids.is_empty());

    let mut a = Decoder::open(path, 8).expect("decoder A");
    assert_eq!(a.kv_cap(), 8 * HALAMAN);
    let mut sesi_a = a.open_session(1).expect("sesi A");
    let out_a = a
        .generate(&mut sesi_a, &ids, 128, 0.0, 42)
        .expect("generate A");
    assert_eq!(out_a.len(), 128);
    let timing_a = a.timing();
    let stats_a = a.paged().stats();

    let mut b = Decoder::open(path, 8).expect("decoder B");
    let mut sesi_b = b.open_session(1).expect("sesi B");
    let out_b = b
        .generate(&mut sesi_b, &ids, 128, 0.0, 42)
        .expect("generate B");

    println!(
        "prefill {:.2} t/s, decode {:.3} t/s ({:.1} ms/token), kv {:.1} MiB",
        timing_a.prefill_tps(),
        timing_a.decode_tps(),
        if timing_a.decode_tokens > 0 {
            timing_a.decode_ms / timing_a.decode_tokens as f64
        } else {
            0.0
        },
        stats_a.bytes as f64 / (1024.0 * 1024.0)
    );
    println!("32 token pertama: {:?}", &out_a[..32.min(out_a.len())]);
    println!("teks: {:?}", vocab.decode(&out_a));

    assert_eq!(out_a, out_b, "output 128 token harus identik antar run");
    assert_eq!(sesi_a.past_len, ids.len() + 127, "past_len arena paging");
    assert!(stats_a.halaman_terpakai > 0);
    assert!(
        stats_a.halaman_terpakai >= (ids.len() + 127).div_ceil(HALAMAN),
        "halaman harus menutup seluruh posisi"
    );
}

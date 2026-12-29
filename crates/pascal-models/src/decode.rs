//! Decode loop inkremental + jembatan KV paging untuk `pascal-models` (T3.3).
//!
//! Alur satu sesi:
//! 1. **prefill** prompt lewat `dense::forward(prompt, kv, 0, false)`;
//! 2. **decode**: ambil token dari logits (`argmax` bila `suhu == 0.0`, sampel
//!    suhu bila tidak), lalu jalankan graph untuk **satu** token baru pada
//!    posisi `past`, yang membaca KV seluruh layer dari slot `KvCache`;
//! 3. setiap posisi yang sudah dihitung dicatat ke [`PagedKv`] lewat
//!    [`Decoder`] (semua layer), sehingga page table dan `past_len` per sesi
//!    nyata, bukan akuntansi kosong.
//!
//! Decode inkremental ini sah karena `KvCache` sekarang menyimpan slot
//! per-layer (`[n_layers][n_kv_heads][kv_cap][head_dim]`, lihat
//! `dense.rs:141`) dan penulisan KV memakai offset layer.
//!
//! `PagedKv` adalah bayangan KV yang dipakai decoder. Sumber kebenaran
//! komputasi tetap slot `KvCache`; arena paging menyediakan alamat per
//! `(layer, halaman 32 token)` yang nanti dipetakan ke `VmmArena`
//! (`ArenaRole::Kv`) pada jalur GPU — lihat `docs/09-DECODE-AND-KV-PAGING.md`.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::dense::{KvCache, Qwen2Config, Qwen2Dense};
use crate::kv_page::{PagedKv, Penyimpanan, SesiKv, PAGE_TOKENS};
use crate::Result as ModelResult;

/// Statistik satu panggilan [`Decoder::generate`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DecodeTiming {
    /// Token prompt yang diproses pada fase prefill.
    pub prefill_tokens: usize,
    /// Durasi prefill (ms).
    pub prefill_ms: f64,
    /// Token hasil decode yang memicu satu langkah graph (di luar token pertama).
    pub decode_tokens: usize,
    /// Total durasi langkah decode (ms).
    pub decode_ms: f64,
}

impl DecodeTiming {
    /// Prefill token/detik.
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            0.0
        } else {
            self.prefill_tokens as f64 * 1000.0 / self.prefill_ms
        }
    }

    /// Decode token/detik.
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            0.0
        } else {
            self.decode_tokens as f64 * 1000.0 / self.decode_ms
        }
    }
}

/// Pembangkit acak deterministik (xorshift64*) untuk sampling suhu.
///
/// Deterministik per `seed`, jadi `--temp > 0` pun bisa direproduksi.
pub struct Rng(u64);

impl Rng {
    /// Buat RNG dengan `seed`; `0` diganti konstanta tetap agar state tidak nol.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Bilangan acak f32 di `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 bit tertinggi → [0, 1).
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Indeks nilai terbesar; seri dimenangkan indeks terkecil (deterministik).
pub fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in xs.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// Ambil satu token dari logits.
///
/// `suhu == 0.0` → greedy (`argmax`), selain itu softmax `logits / suhu` lalu
/// sampling kumulatif memakai `rng`. NaN diperlakukan sebagai `-inf` supaya
/// hasil tetap deterministik.
pub fn sample(logits: &[f32], suhu: f32, rng: &mut Rng) -> Result<u32> {
    if logits.is_empty() {
        bail!("logits kosong: tidak ada token untuk diambil");
    }
    if suhu < 0.0 || !suhu.is_finite() {
        bail!("suhu tidak valid: {suhu} (harus >= 0 dan berhingga)");
    }
    if suhu == 0.0 || logits.iter().all(|l| !l.is_finite()) {
        return Ok(argmax(logits) as u32);
    }
    let inv = 1.0 / suhu;
    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let x = if l.is_finite() {
            l * inv
        } else {
            f32::NEG_INFINITY
        };
        if x > max_v {
            max_v = x;
        }
    }
    if !max_v.is_finite() {
        return Ok(argmax(logits) as u32);
    }
    let mut total = 0.0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &l in logits {
        let x = if l.is_finite() {
            l * inv
        } else {
            f32::NEG_INFINITY
        };
        let p = if x == f32::NEG_INFINITY {
            0.0
        } else {
            (x - max_v).exp() as f64
        };
        total += p;
        probs.push(p);
    }
    if total <= 0.0 {
        return Ok(argmax(logits) as u32);
    }
    let target = rng.next_f32() as f64 * total;
    let mut acc = 0.0f64;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if acc >= target {
            return Ok(i as u32);
        }
    }
    Ok((logits.len() - 1) as u32)
}

/// Mesin decode: model dense + slot KV inkremental + arena KV berpaging.
pub struct Decoder {
    model: Qwen2Dense,
    cfg: Qwen2Config,
    n_vocab: usize,
    kv_cap: usize,
    slot: KvCache,
    paged: PagedKv,
    timing: DecodeTiming,
}

impl Decoder {
    /// Buka model GGUF dan siapkan arena KV `max_pages` halaman.
    pub fn open(path: impl AsRef<std::path::Path>, max_pages: usize) -> ModelResult<Self> {
        let model = Qwen2Dense::open(path)?;
        Self::from_model(model, max_pages)
    }

    /// Bentuk `Decoder` dari model yang sudah dibuka.
    pub fn from_model(model: Qwen2Dense, max_pages: usize) -> ModelResult<Self> {
        let cfg = model.cfg.clone();
        let n_vocab = model.n_vocab()?;
        let kv_cap = max_pages * PAGE_TOKENS;
        let paged = PagedKv::new(&cfg, max_pages, Penyimpanan::Host)?;
        let slot = KvCache::new(&cfg, kv_cap);
        Ok(Self {
            model,
            cfg,
            n_vocab,
            kv_cap,
            slot,
            paged,
            timing: DecodeTiming::default(),
        })
    }

    /// Konfigurasi model.
    pub fn cfg(&self) -> &Qwen2Config {
        &self.cfg
    }

    /// Ukuran kosakata.
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// Kapasitas KV (token) yang bisa dilayani satu sesi.
    pub fn kv_cap(&self) -> usize {
        self.kv_cap
    }

    /// Arena KV berpaging.
    pub fn paged(&self) -> &PagedKv {
        &self.paged
    }

    /// Statistik timing panggilan `generate` terakhir.
    pub fn timing(&self) -> DecodeTiming {
        self.timing
    }

    /// Buka sesi KV baru (id unik).
    pub fn open_session(&mut self, id: u64) -> Result<SesiKv> {
        self.paged.open_session(id)
    }

    /// Lepas sesi KV dan kembalikan halamannya.
    pub fn close_session(&mut self, id: u64) {
        self.paged.close_session(id);
    }

    /// Prefill prompt lalu decode `maks_token` token.
    ///
    /// Sesi harus masih kosong (`past_len == 0`) karena `SesiKv` hanya menyimpan
    /// page table, bukan riwayat token; panggilan pada sesi berisi ditolak
    /// dengan pesan jelas supaya KV tidak pernah tidak konsisten.
    pub fn generate(
        &mut self,
        sesi: &mut SesiKv,
        prompt: &[u32],
        maks_token: usize,
        suhu: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            bail!("prompt kosong: butuh minimal satu token");
        }
        if maks_token == 0 {
            bail!("maks_token harus > 0");
        }
        if suhu < 0.0 || !suhu.is_finite() {
            bail!("suhu tidak valid: {suhu}");
        }
        if sesi.past_len != 0 {
            bail!(
                "sesi {} sudah berisi {} token; decoder belum menyimpan riwayat token, \
                 jadi decode lanjutan harus memakai sesi baru",
                sesi.id,
                sesi.past_len
            );
        }
        let butuh = prompt.len() + maks_token - 1;
        if butuh > self.kv_cap {
            bail!(
                "kapasitas KV {} token tidak cukup untuk prompt {} + decode {} (butuh {}); \
                 perbesar max_pages",
                self.kv_cap,
                prompt.len(),
                maks_token - 1,
                butuh
            );
        }

        self.paged.restore_session(sesi)?;
        let mut rng = Rng::new(seed);
        let mut tokens: Vec<u32> = prompt.to_vec();
        let mut timing = DecodeTiming::default();

        // --- prefill ---
        let t0 = Instant::now();
        let mut logits = self.model.forward(&tokens, &mut self.slot, 0, false)?;
        timing.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        timing.prefill_tokens = tokens.len();
        self.catat_halaman(sesi.id, 0, tokens.len())?;

        // --- decode inkremental ---
        let mut out = Vec::with_capacity(maks_token);
        for i in 0..maks_token {
            let tok = sample(&logits, suhu, &mut rng)?;
            if tok as usize >= self.n_vocab {
                bail!("token {} di luar kosakata ({})", tok, self.n_vocab);
            }
            out.push(tok);
            if i + 1 == maks_token {
                break;
            }
            let pos = tokens.len();
            tokens.push(tok);
            let t = Instant::now();
            logits = self
                .model
                .forward(&tokens[tokens.len() - 1..], &mut self.slot, pos, false)?;
            timing.decode_ms += t.elapsed().as_secs_f64() * 1000.0;
            timing.decode_tokens += 1;
            self.catat_halaman(sesi.id, pos, 1)?;
        }

        self.timing = timing;
        *sesi = self
            .paged
            .session(sesi.id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("sesi KV {} hilang setelah generate", sesi.id))?;
        Ok(out)
    }

    /// Catat `n` posisi mulai `pos` dari slot KV ke arena paging (semua layer).
    fn catat_halaman(&mut self, id: u64, pos: usize, n: usize) -> Result<()> {
        let hd = self.cfg.head_dim;
        let kv_dim = self.cfg.kv_dim();
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        for p in pos..pos + n {
            for layer in 0..self.cfg.n_layers {
                for head in 0..self.cfg.n_kv_heads {
                    let off = ((layer * self.cfg.n_kv_heads + head) * self.slot.kv_cap + p) * hd;
                    let dst = head * hd;
                    k[dst..dst + hd].copy_from_slice(&self.slot.k[off..off + hd]);
                    v[dst..dst + hd].copy_from_slice(&self.slot.v[off..off + hd]);
                }
                self.paged.append_layer_sesi(id, layer, &k, &v)?;
            }
        }
        Ok(())
    }
}

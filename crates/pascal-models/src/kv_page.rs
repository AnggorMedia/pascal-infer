//! KV paging **32 token per halaman** (T3.3).
//!
//! Desain:
//! * Satu halaman fisik menyimpan `PAGE_TOKENS = 32` posisi untuk **semua**
//!   layer sekaligus, sehingga alamat `(layer, halaman)` tetap satu blok
//!   bersambung dan bisa dipetakan langsung ke `pascal_mem::VmmArena`
//!   (`ArenaRole::Kv`) saat jalur GPU aktif.
//! * Setiap sesi punya *page table* sendiri (`SesiKv::pages`): indeks logis
//!   `seq_pos / PAGE_TOKENS` → indeks halaman fisik. Dua sesi bersamaan tidak
//!   pernah berbagi halaman, dan `close_session` mengembalikan halaman ke
//!   daftar bebas.
//! * Jalur CPU f32 saat ini memakai buffer host. `Penyimpanan::Vram` sengaja
//!   mengembalikan error: crate ini belum bergantung pada `pascal-mem`, jadi
//!   memetakan arena VRAM di sini akan menipu (lihat `docs/09`).
//!
//! Catatan penting: `SesiKv` adalah **handle**. Pemilik state kanonik adalah
//! `PagedKv`; pakai `PagedKv::restore_session` bila handle datang dari luar
//! (mis. `Decoder::generate`).

use anyhow::{bail, Result};

use crate::dense::Qwen2Config;

/// Jumlah posisi sekuens per halaman KV.
pub const PAGE_TOKENS: usize = 32;

/// Di mana halaman KV dialokasikan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Penyimpanan {
    /// Arena VRAM (`VmmArena` role `Kv`) — belum tersedia di task ini.
    Vram,
    /// Buffer host (jalur CPU f32 yang sedang dipakai).
    Host,
}

/// Handle satu sesi inferensi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SesiKv {
    pub id: u64,
    /// Jumlah token yang KV-nya sudah lengkap untuk **semua** layer.
    pub past_len: usize,
    /// Halaman fisik yang dipakai sesi ini (indeks logis → fisik).
    pub pages: Vec<usize>,
}

/// Ringkasan pemakaian arena KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvStats {
    /// Halaman fisik yang sedang dipakai (akumulasi semua sesi).
    pub halaman_terpakai: usize,
    /// Kapasitas halaman arena.
    pub halaman_total: usize,
    /// Byte KV terpakai (`k` + `v`) untuk halaman terpakai.
    pub bytes: u64,
}

/// State internal per sesi: handle + posisi tulis yang sedang berjalan.
#[derive(Clone, Debug)]
struct SesiState {
    sesi: SesiKv,
    /// Posisi yang sedang diisi bila `append_layer` belum mencapai layer akhir.
    pos_tulis: Option<usize>,
}

/// Arena KV berpaging.
pub struct PagedKv {
    cfg: Qwen2Config,
    penyimpanan: Penyimpanan,
    max_pages: usize,
    kv_dim: usize,
    /// `[page][layer][row][kv_dim]`, `k` dan `v` terpisah.
    k: Vec<f32>,
    v: Vec<f32>,
    /// Pemilik tiap halaman fisik (`None` = bebas).
    owner: Vec<Option<u64>>,
    halaman_bebas: Vec<usize>,
    sesi: Vec<SesiState>,
    aktif: Option<u64>,
}

impl PagedKv {
    /// Buat arena KV. `max_pages` halaman × `PAGE_TOKENS` posisi × `n_layers`.
    pub fn new(cfg: &Qwen2Config, max_pages: usize, penyimpanan: Penyimpanan) -> Result<Self> {
        if max_pages == 0 {
            bail!("max_pages harus > 0");
        }
        if cfg.n_layers == 0 || cfg.kv_dim() == 0 {
            bail!("konfigurasi model tidak valid untuk arena KV (layer/kv_dim = 0)");
        }
        if penyimpanan == Penyimpanan::Vram {
            bail!(
                "penyimpanan Vram belum tersedia: pascal-models belum memetakan VmmArena \
                 (ArenaRole::Kv); pakai Penyimpanan::Host pada jalur CPU f32"
            );
        }
        let kv_dim = cfg.kv_dim();
        let n = max_pages * cfg.n_layers * PAGE_TOKENS * kv_dim;
        Ok(Self {
            cfg: cfg.clone(),
            penyimpanan,
            max_pages,
            kv_dim,
            k: vec![0.0; n],
            v: vec![0.0; n],
            owner: vec![None; max_pages],
            halaman_bebas: (0..max_pages).rev().collect(),
            sesi: Vec::new(),
            aktif: None,
        })
    }

    /// Jumlah halaman arena.
    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Penyimpanan yang dipakai arena ini.
    pub fn penyimpanan(&self) -> Penyimpanan {
        self.penyimpanan
    }

    /// Buka sesi baru dan jadikan aktif. Error bila `id` sudah dipakai.
    pub fn open_session(&mut self, id: u64) -> Result<SesiKv> {
        if self.sesi.iter().any(|s| s.sesi.id == id) {
            bail!("sesi KV {id} sudah dibuka");
        }
        let state = SesiState {
            sesi: SesiKv {
                id,
                past_len: 0,
                pages: Vec::new(),
            },
            pos_tulis: None,
        };
        let handle = state.sesi.clone();
        self.sesi.push(state);
        self.aktif = Some(id);
        Ok(handle)
    }

    /// Daftarkan handle dari luar sebagai sesi aktif (lanjutkan `past_len`).
    pub fn restore_session(&mut self, sesi: &SesiKv) -> Result<()> {
        if sesi.pages.len() > self.max_pages {
            bail!(
                "page table sesi {} ({} halaman) melebihi arena ({} halaman)",
                sesi.id,
                sesi.pages.len(),
                self.max_pages
            );
        }
        for (logis, fisik) in sesi.pages.iter().enumerate() {
            if *fisik >= self.max_pages {
                bail!(
                    "halaman fisik {fisik} sesi {} di luar arena (max {})",
                    sesi.id,
                    self.max_pages
                );
            }
            match self.owner[*fisik] {
                Some(pemilik) if pemilik != sesi.id => bail!(
                    "halaman fisik {fisik} sudah dipakai sesi {pemilik}, tidak bisa dipakai sesi {}",
                    sesi.id
                ),
                Some(_) => {}
                None => {
                    self.halaman_bebas.retain(|p| p != fisik);
                }
            }
            let _ = logis;
        }
        let state = SesiState {
            sesi: sesi.clone(),
            pos_tulis: None,
        };
        match self.sesi.iter_mut().find(|s| s.sesi.id == sesi.id) {
            Some(slot) => *slot = state,
            None => self.sesi.push(state),
        }
        for fisik in &sesi.pages {
            self.owner[*fisik] = Some(sesi.id);
        }
        self.aktif = Some(sesi.id);
        Ok(())
    }

    /// Lepas sesi dan kembalikan halamannya ke daftar bebas.
    pub fn close_session(&mut self, id: u64) {
        if let Some(pos) = self.sesi.iter().position(|s| s.sesi.id == id) {
            let state = self.sesi.remove(pos);
            for fisik in state.sesi.pages {
                self.owner[fisik] = None;
                self.halaman_bebas.push(fisik);
            }
        }
        if self.aktif == Some(id) {
            self.aktif = self.sesi.first().map(|s| s.sesi.id);
        }
    }

    /// Jadikan sesi `id` sebagai sesi aktif.
    pub fn set_active_session(&mut self, id: u64) -> Result<()> {
        if !self.sesi.iter().any(|s| s.sesi.id == id) {
            bail!("sesi KV {id} belum dibuka");
        }
        self.aktif = Some(id);
        Ok(())
    }

    /// Sesi aktif.
    pub fn active_session_id(&self) -> Option<u64> {
        self.aktif
    }

    /// Handle sesi `id`.
    pub fn session(&self, id: u64) -> Option<&SesiKv> {
        self.sesi.iter().find(|s| s.sesi.id == id).map(|s| &s.sesi)
    }

    /// `past_len` sesi aktif.
    pub fn past_len(&self) -> usize {
        self.active().map(|s| s.sesi.past_len).unwrap_or(0)
    }

    /// `past_len` sesi `id`.
    pub fn past_len_of(&self, id: u64) -> usize {
        self.session(id).map(|s| s.past_len).unwrap_or(0)
    }

    /// Indeks halaman fisik untuk `seq_pos` pada sesi aktif.
    ///
    /// Mengembalikan [`usize::MAX`] bila posisi di luar jangkauan page table
    /// sesi aktif (mis. halaman belum dialokasikan).
    pub fn halaman_untuk(&self, seq_pos: usize) -> usize {
        let logis = seq_pos / PAGE_TOKENS;
        match self.active() {
            Some(s) => s.sesi.pages.get(logis).copied().unwrap_or(usize::MAX),
            None => usize::MAX,
        }
    }

    /// Indeks halaman fisik untuk `seq_pos` pada sesi `id`.
    pub fn halaman_untuk_sesi(&self, id: u64, seq_pos: usize) -> usize {
        let logis = seq_pos / PAGE_TOKENS;
        match self.session(id) {
            Some(s) => s.pages.get(logis).copied().unwrap_or(usize::MAX),
            None => usize::MAX,
        }
    }

    /// Catat K/V satu token untuk satu `layer` pada sesi aktif.
    ///
    /// `k` dan `v` harus sepanjang `kv_dim`. `past_len` bertambah setelah
    /// layer terakhir (`cfg.n_layers - 1`) ditulis, jadi urutan layer tidak
    /// wajib 0..n tetapi harus lengkap.
    pub fn append_layer(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let id = match self.aktif {
            Some(id) => id,
            None => bail!("belum ada sesi KV aktif"),
        };
        self.append_layer_sesi(id, layer, k, v)
    }

    /// Catat K/V satu token untuk satu `layer` pada sesi `id`.
    pub fn append_layer_sesi(&mut self, id: u64, layer: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let n_layers = self.cfg.n_layers;
        if layer >= n_layers {
            bail!("layer {layer} di luar jangkauan model ({n_layers} layer)");
        }
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            bail!(
                "panjang K/V harus kv_dim={}, didapat k={} v={}",
                self.kv_dim,
                k.len(),
                v.len()
            );
        }
        let idx = match self.sesi.iter().position(|s| s.sesi.id == id) {
            Some(i) => i,
            None => bail!("sesi KV {id} belum dibuka"),
        };

        // Tentukan posisi tulis: token baru, atau lanjutan token yang sama.
        let pos = match self.sesi[idx].pos_tulis {
            Some(p) => p,
            None => self.sesi[idx].sesi.past_len,
        };
        let logis = pos / PAGE_TOKENS;
        if logis >= self.sesi[idx].sesi.pages.len() {
            let fisik = match self.halaman_bebas.pop() {
                Some(h) => h,
                None => bail!(
                    "arena KV penuh: {} halaman habis (sesi {} butuh posisi {})",
                    self.max_pages,
                    id,
                    pos
                ),
            };
            self.owner[fisik] = Some(id);
            self.sesi[idx].sesi.pages.push(fisik);
        }
        let fisik = self.sesi[idx].sesi.pages[logis];
        let row = pos % PAGE_TOKENS;
        let off = ((fisik * n_layers + layer) * PAGE_TOKENS + row) * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k);
        self.v[off..off + self.kv_dim].copy_from_slice(v);

        if layer + 1 == n_layers {
            self.sesi[idx].sesi.past_len = pos + 1;
            self.sesi[idx].pos_tulis = None;
        } else {
            self.sesi[idx].pos_tulis = Some(pos);
        }
        Ok(())
    }

    /// Salin K/V satu posisi untuk `layer` ke buffer `out` (untuk uji/inspeksi).
    pub fn read_kv_sesi(
        &self,
        id: u64,
        layer: usize,
        seq_pos: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<()> {
        let sesi = match self.session(id) {
            Some(s) => s,
            None => bail!("sesi KV {id} belum dibuka"),
        };
        if layer >= self.cfg.n_layers {
            bail!("layer {layer} di luar jangkauan model");
        }
        if seq_pos >= sesi.past_len {
            bail!(
                "posisi {seq_pos} belum ada di sesi {id} (past_len {})",
                sesi.past_len
            );
        }
        if k_out.len() != self.kv_dim || v_out.len() != self.kv_dim {
            bail!("buffer keluaran harus sepanjang kv_dim={}", self.kv_dim);
        }
        let fisik = sesi.pages[seq_pos / PAGE_TOKENS];
        let row = seq_pos % PAGE_TOKENS;
        let off = ((fisik * self.cfg.n_layers + layer) * PAGE_TOKENS + row) * self.kv_dim;
        k_out.copy_from_slice(&self.k[off..off + self.kv_dim]);
        v_out.copy_from_slice(&self.v[off..off + self.kv_dim]);
        Ok(())
    }

    /// Ringkasan pemakaian arena.
    pub fn stats(&self) -> PagedKvStats {
        let halaman_terpakai = self.owner.iter().filter(|o| o.is_some()).count();
        let per_page = (self.cfg.n_layers * PAGE_TOKENS * self.kv_dim) as u64;
        PagedKvStats {
            halaman_terpakai,
            halaman_total: self.max_pages,
            bytes: halaman_terpakai as u64 * per_page * 2 * 4,
        }
    }

    fn active(&self) -> Option<&SesiState> {
        let id = self.aktif?;
        self.sesi.iter().find(|s| s.sesi.id == id)
    }
}

//! `ExpertStore` — penyimpan expert MoE berlapis (Tier 0..3).
//!
//! # Lapisan
//!
//! | Lapisan | Media | Isi | Lokasi di [`Lokasi`] |
//! | --- | --- | --- | --- |
//! | 0 | VRAM (`VmmArena` peran [`ArenaRole::Expert`]) | blok 2 MiB terpetakan, dipakai kernel langsung | [`Lokasi::Vram`] |
//! | 1 | host `mlock` (pool 16 GiB, dapat dikonfigurasi) | salinan siap-DMA, ~12 GB/s lewat PCIe | [`Lokasi::PinnedRam`] |
//! | 2 | RAM terkompresi (zstd) | blob hasil kompresi, rasio ~0,3–0,5 | [`Lokasi::Zram`] |
//! | 3 | file `.pskv` di `nvme-cache/` (`mmap`) | salinan otoritatif seluruh expert | [`Lokasi::Nvme`] |
//!
//! Tier 3 adalah **backing** yang tidak pernah dievict: begitu expert
//! didaftarkan dengan [`Lokasi::Nvme`], blok `.pskv`-nya tetap ada, sehingga
//! eviction di Tier 0..2 hanya membuang salinan di atasnya (tidak ada data
//! hilang). Expert yang didaftarkan tanpa backing `.pskv` akan menjadi
//! [`KategoriAkses::Miss`] bila salinan atasnya sudah dibuang.
//!
//! # Arti "hit" dan "miss"
//!
//! Kategori ditentukan dari **tempat data ditemukan sebelum promosi**:
//!
//! * [`KategoriAkses::HitVram`] / `HitRam` / `HitZram` — dilayani dari RAM/VRAM, tanpa disk.
//! * [`KategoriAkses::HitNvme`] — harus dibaca dari `.pskv` (Tier 3). Inilah
//!   **expert miss versi DoD** (`docs/06` T4.2: < 15 % chat, < 30 % coding agent),
//!   karena satu miss = satu `pread` expert dari NVMe.
//! * [`KategoriAkses::Miss`] — tidak ada di tier mana pun dan tidak punya
//!   backing; pemanggil harus mengambilnya dari GGUF model.
//!
//! `hit_rate` = (HitVram + HitRam + HitZram) / total, yaitu porsi akses yang
//! dilayani tanpa menyentuh disk.
//!
//! # Latensi
//!
//! Latensi yang dilaporkan = **waktu kerja terukur** (memcpy, kompresi,
//! dekompresi, eviction) **+ lantai transfer** dari bandwidth terdokumentasi
//! `docs/03-MEMORY-TIERING-AND-KV-SPEC.md`: PCIe ~12 GB/s untuk h2d VRAM
//! tiruan dan NVMe 828 MB/s untuk Tier 3. Tanpa lantai itu, pengukuran pada
//! simulasi akan tampak jauh lebih cepat daripada perangkat nyata.

pub mod arena;
pub mod galat;
pub mod kebijakan;
pub mod kompresor;
pub mod pskv;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use pascal_mem::{round_up, ArenaRole, VmmArena};

pub use arena::{Arena, ALIGN_BYTES};
pub use galat::StoreError;
pub use kebijakan::{EntriKebijakan, DETIK_HALF_BAWAAN};
pub use kompresor::{kompres, urai, zstd_tersedia};
pub use pskv::{crc32, EntriPskv, HeaderPskv, MAGIC, VERSI};

/// Kenaikan jam virtual per akses (milidetik).
///
/// 10 ms ≈ 100 akses/detik, kira-kira laju decode 20–40 t/s dengan 2–4 expert
/// per token. Jam virtual inilah yang dipakai peluruhan LFU, bukan jam dinding,
/// supaya simulasi deterministik dan dapat diulang dengan `seed` yang sama.
pub const LANGKAH_MS: u64 = 10;

/// Bandwidth PCIe efektif untuk salinan host→VRAM (byte/detik), `docs/03`.
const BW_PCIE_BPS: u64 = 12_200_000_000;
/// Bandwidth NVMe terukur `O_DIRECT bs=8M`, `docs/03`.
const BW_NVME_BPS: u64 = 828_000_000;

/// Identitas satu expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertId {
    /// Indeks lapisan model.
    pub layer: u16,
    /// Indeks expert di dalam lapisan.
    pub expert: u16,
}

impl ExpertId {
    /// Bangun identitas expert.
    pub fn baru(layer: u16, expert: u16) -> Self {
        Self { layer, expert }
    }

    /// Kunci numerik untuk pemutus seri deterministik.
    pub fn mentah(&self) -> u64 {
        ((self.layer as u64) << 32) | self.expert as u64
    }
}

/// Lapisan penyimpanan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lokasi {
    /// Tier 0 — VRAM.
    Vram,
    /// Tier 1 — host RAM terkunci (`mlock`).
    PinnedRam,
    /// Tier 2 — RAM terkompresi (zstd).
    Zram,
    /// Tier 3 — file `.pskv` di NVMe.
    Nvme,
}

impl Lokasi {
    /// Nama pendek untuk log/JSON.
    pub fn as_str(&self) -> &'static str {
        match self {
            Lokasi::Vram => "vram",
            Lokasi::PinnedRam => "ram",
            Lokasi::Zram => "zram",
            Lokasi::Nvme => "nvme",
        }
    }
}

/// Kategori satu akses `ambil`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KategoriAkses {
    /// Dilayani dari VRAM.
    HitVram,
    /// Dilayani dari pinned RAM.
    HitRam,
    /// Dilayani dari RAM terkompresi.
    HitZram,
    /// Dibaca dari `.pskv` NVMe.
    HitNvme,
    /// Tidak ada di tier mana pun dan tanpa backing.
    Miss,
}

impl KategoriAkses {
    fn indeks(&self) -> usize {
        match self {
            KategoriAkses::HitVram => 0,
            KategoriAkses::HitRam => 1,
            KategoriAkses::HitZram => 2,
            KategoriAkses::HitNvme => 3,
            KategoriAkses::Miss => 4,
        }
    }

    /// Nama untuk tabel/JSON.
    pub fn as_str(&self) -> &'static str {
        match self {
            KategoriAkses::HitVram => "hit_vram",
            KategoriAkses::HitRam => "hit_ram",
            KategoriAkses::HitZram => "hit_zram",
            KategoriAkses::HitNvme => "hit_nvme",
            KategoriAkses::Miss => "miss",
        }
    }
}

/// Konfigurasi `ExpertStore`.
#[derive(Debug, Clone)]
pub struct KonfigurasiStore {
    /// Anggaran Tier 0 (VRAM). `0` = tier VRAM tidak dipakai.
    pub vram_bytes: u64,
    /// Anggaran Tier 1 (host `mlock`). Bawaan 14 GiB, di bawah 16 GiB agar
    /// tidak OOM pada CT dengan RAM 24 GiB.
    pub ram_bytes: u64,
    /// Anggaran Tier 2 (RAM terkompresi, ukuran blob).
    pub zram_bytes: u64,
    /// Direktori file `.pskv` (Tier 3); kuota 32 GiB sesuai `docs/03`.
    pub nvme_dir: PathBuf,
    /// Kapasitas file cache `.pskv`.
    pub nvme_bytes: u64,
    /// Jumlah maksimum expert yang boleh didaftarkan.
    pub kapasitas: usize,
    /// Seed pemutus seri eviction (deterministik).
    pub seed: u64,
    /// Coba pakai `VmmArena` nyata. `false` → Tier 0 tiruan (host arena) agar
    /// `cargo test` tidak membutuhkan GPU.
    pub gpu: bool,
    /// Half-life peluruhan LFU (detik).
    pub detik_half: f64,
}

impl KonfigurasiStore {
    /// Konfigurasi bawaan sesuai `docs/03` (VRAM 7.424 GiB, RAM 14 GiB,
    /// zram 7,7 GiB, NVMe 32 GiB), tanpa GPU.
    pub fn bawaan() -> Self {
        Self {
            vram_bytes: pascal_mem::VRAM_BUDGET_BYTES,
            ram_bytes: 14 * 1024 * 1024 * 1024,
            zram_bytes: 7_700 * 1024 * 1024,
            nvme_dir: PathBuf::from("/opt/ai-stack/pascal-infer/nvme-cache"),
            nvme_bytes: 32 * 1024 * 1024 * 1024,
            kapasitas: 4096,
            seed: 0x5EED_2026,
            gpu: false,
            detik_half: DETIK_HALF_BAWAAN,
        }
    }
}

/// Handle yang dikembalikan [`ExpertStore::ambil`], siap dipakai kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevRef {
    /// Expert yang diambil.
    pub id: ExpertId,
    /// Tier tempat handle menunjuk (selalu [`Lokasi::Vram`] atau [`Lokasi::PinnedRam`]).
    pub lokasi: Lokasi,
    /// Alamat host atau VA VRAM.
    pub ptr: u64,
    /// Ukuran asli blok (byte).
    pub bytes: u64,
}

/// Ringkasan latensi satu kategori akses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatensiTier {
    /// Nama tier (`"vram"`, `"ram"`, `"zram"`, `"nvme"`, `"miss"`).
    pub nama: &'static str,
    /// Jumlah sampel.
    pub n: u64,
    /// Persentil 50 (µs).
    pub p50_us: u32,
    /// Persentil 95 (µs).
    pub p95_us: u32,
}

/// Potret statistik `ExpertStore`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Statistik {
    /// Akses yang dilayani dari VRAM.
    pub hit_vram: u64,
    /// Akses yang dilayani dari pinned RAM.
    pub hit_ram: u64,
    /// Akses yang dilayani dari RAM terkompresi.
    pub hit_zram: u64,
    /// Akses yang harus membaca `.pskv` NVMe.
    pub hit_nvme: u64,
    /// Akses tanpa data di tier mana pun.
    pub miss: u64,
    /// Jumlah expert yang dievict.
    pub evict: u64,
    /// Byte VRAM terpakai.
    pub bytes_vram: u64,
    /// Byte pinned RAM terpakai.
    pub bytes_ram: u64,
    /// Byte blob zram terpakai (setelah kompresi).
    pub bytes_zram: u64,
    /// Byte `.pskv` terpakai.
    pub bytes_nvme: u64,
    /// Total akses.
    pub total: u64,
    /// Persentil 50 latensi seluruh akses (µs).
    pub latency_us_p50: u32,
    /// Persentil 95 latensi seluruh akses (µs).
    pub latency_us_p95: u32,
}

impl Statistik {
    /// Porsi akses yang dilayani tanpa menyentuh disk.
    pub fn hit_rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        (self.hit_vram + self.hit_ram + self.hit_zram) as f64 / self.total as f64
    }

    /// Porsi akses yang menjadi **expert miss versi DoD** (harus ke NVMe/disk).
    pub fn expert_miss_pct(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        (self.hit_nvme + self.miss) as f64 * 100.0 / self.total as f64
    }

    /// Serialisasi JSON satu baris.
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"hit_vram\":{},\"hit_ram\":{},\"hit_zram\":{},\"hit_nvme\":{},",
                "\"miss\":{},\"hit_rate\":{:.4},\"expert_miss_pct\":{:.2},",
                "\"evict\":{},\"bytes_vram\":{},\"bytes_ram\":{},\"bytes_zram\":{},",
                "\"bytes_nvme\":{},\"latency_us_p50\":{},\"latency_us_p95\":{}}}"
            ),
            self.hit_vram,
            self.hit_ram,
            self.hit_zram,
            self.hit_nvme,
            self.miss,
            self.hit_rate(),
            self.expert_miss_pct(),
            self.evict,
            self.bytes_vram,
            self.bytes_ram,
            self.bytes_zram,
            self.bytes_nvme,
            self.latency_us_p50,
            self.latency_us_p95
        )
    }
}

/// Tier 0; `TidakAda` bila `vram_bytes == 0` atau GPU tidak tersedia.
enum Vram {
    TidakAda,
    /// Tiruan untuk uji/simulasi: arena host + lantai latensi PCIe.
    Tiruan(Arena),
    /// Nyata: `VmmArena` + salinan h2d.
    Nyata(Nyata),
}

struct Nyata {
    arena: VmmArena,
    ctx: Arc<pascal_kernels_ffi::Context>,
    granule: u64,
    terpakai: Vec<bool>,
}

impl Nyata {
    fn baru() -> std::result::Result<Self, String> {
        let ctx = pascal_kernels_ffi::Context::new().map_err(|e| format!("konteks CUDA: {e}"))?;
        let arena = VmmArena::new(ctx.clone(), ArenaRole::Expert)
            .map_err(|e| format!("VmmArena peran expert: {e}"))?;
        let granule = arena.granule();
        let n = arena.capacity_chunks();
        Ok(Self {
            arena,
            ctx,
            granule,
            terpakai: vec![false; n],
        })
    }

    fn kapasitas(&self) -> u64 {
        self.arena.capacity_bytes()
    }

    fn terpakai_bytes(&self) -> u64 {
        self.terpakai.iter().filter(|v| **v).count() as u64 * self.granule
    }

    fn alokasi(&mut self, bytes: u64) -> Option<u64> {
        let butuh = (round_up(bytes, self.granule) / self.granule) as usize;
        if butuh == 0 || butuh > self.terpakai.len() {
            return None;
        }
        let mut run = 0usize;
        let mut mulai = None;
        for (i, dipakai) in self.terpakai.iter().enumerate() {
            if *dipakai {
                run = 0;
                mulai = None;
                continue;
            }
            if mulai.is_none() {
                mulai = Some(i);
            }
            run += 1;
            if run == butuh {
                let m = mulai?;
                for j in m..m + butuh {
                    // Peta + pin granule; gagal → batalkan seluruh run.
                    if let Err(e) = self.arena.map_chunk(j).and_then(|_| self.arena.pin(j)) {
                        log::warn!("ExpertStore: map/pin chunk {j} gagal: {e}");
                        for k in m..j {
                            let _ = self.arena.unmap_chunk(k);
                            self.terpakai[k] = false;
                        }
                        return None;
                    }
                    self.terpakai[j] = true;
                }
                return Some(m as u64 * self.granule);
            }
        }
        None
    }

    fn lepas(&mut self, off: u64) {
        let g = self.granule;
        if g == 0 {
            return;
        }
        let mulai = (off / g) as usize;
        let mut i = mulai;
        while i < self.terpakai.len() && self.terpakai[i] {
            let _ = self.arena.unpin(i);
            let _ = self.arena.unmap_chunk(i);
            self.terpakai[i] = false;
            i += 1;
        }
    }

    fn va(&self, off: u64) -> Option<u64> {
        if self.granule == 0 {
            return None;
        }
        self.arena.chunk_va((off / self.granule) as usize).ok()
    }

    fn tulis(&self, off: u64, data: &[u8]) -> Result<(), StoreError> {
        let va = self.va(off).ok_or_else(|| StoreError::Memori {
            pesan: format!("VA VRAM untuk offset {off} tidak ada"),
        })?;
        self.ctx.copy_h2d(va, data).map_err(|e| StoreError::Memori {
            pesan: format!("copy_h2d {va} ({} byte): {e}", data.len()),
        })
    }

    fn baca(&self, off: u64, len: usize) -> Result<Vec<u8>, StoreError> {
        let va = self.va(off).ok_or_else(|| StoreError::Memori {
            pesan: format!("VA VRAM untuk offset {off} tidak ada"),
        })?;
        let mut buf = vec![0u8; len];
        self.ctx
            .copy_d2h(&mut buf, va)
            .map_err(|e| StoreError::Memori {
                pesan: format!("copy_d2h {va} ({len} byte): {e}"),
            })?;
        Ok(buf)
    }
}

/// Tempat salinan satu expert di Tier 0..2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tempat {
    Vram(u64),
    Ram(u64),
    Zram(u64),
}

struct Slot {
    bytes: u64,
    /// Offset blok `.pskv` (Tier 3), bila expert punya backing di NVMe.
    pskv_off: Option<u64>,
    /// Panjang blob `.pskv` yang tercatat (untuk CRC dan pembacaan).
    tempat: Option<Tempat>,
    kebijakan: EntriKebijakan,
}

/// Penyimpan expert berlapis dengan eviction LRU + LFU-aging.
pub struct ExpertStore {
    konf: KonfigurasiStore,
    vram: Vram,
    ram: Arena,
    /// Blob zram: slot → (data terkompresi, ukuran asli).
    zram: HashMap<u64, (Vec<u8>, u64)>,
    zram_terpakai: u64,
    zram_slot_berikut: u64,
    nvme: Option<Arena>,
    entri: HashMap<ExpertId, Slot>,
    jam_ms: u64,
    evict: u64,
    kategori: [u64; 5],
    latensi: [Vec<u32>; 5],
}

impl ExpertStore {
    /// Siapkan store sesuai `konfigurasi`.
    ///
    /// `Err` hanya untuk kegagalan yang tidak bisa ditoleransi: buffer host
    /// gagal dialokasikan atau file `.pskv` gagal dibuat. Tier VRAM bersifat
    /// opsional — bila `gpu` diminta tetapi `VmmArena` gagal, store memakai
    /// Tier 0 tiruan dan mencatat peringatan.
    pub fn new(konfigurasi: KonfigurasiStore) -> Result<Self, StoreError> {
        if konfigurasi.kapasitas == 0 {
            return Err(StoreError::KapasitasTerlampaui { kapasitas: 0 });
        }
        let ram = if konfigurasi.ram_bytes > 0 {
            Arena::host(konfigurasi.ram_bytes, true)?
        } else {
            Arena::host(0, false)?
        };
        let vram = if konfigurasi.vram_bytes == 0 {
            Vram::TidakAda
        } else if konfigurasi.gpu {
            match Nyata::baru() {
                Ok(n) => Vram::Nyata(n),
                Err(e) => {
                    log::warn!("ExpertStore: jalur VRAM nyata gagal ({e}); memakai Tier 0 tiruan");
                    Vram::Tiruan(Arena::host(konfigurasi.vram_bytes, false)?)
                }
            }
        } else {
            Vram::Tiruan(Arena::host(konfigurasi.vram_bytes, false)?)
        };
        let nvme = if konfigurasi.nvme_bytes > 0 {
            let path = konfigurasi.nvme_dir.join("expert-cache.pskv");
            Some(Arena::berkas(&path, konfigurasi.nvme_bytes)?)
        } else {
            None
        };
        Ok(Self {
            konf: konfigurasi,
            vram,
            ram,
            zram: HashMap::new(),
            zram_terpakai: 0,
            zram_slot_berikut: 1,
            nvme,
            entri: HashMap::new(),
            jam_ms: 0,
            evict: 0,
            kategori: [0; 5],
            latensi: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        })
    }

    /// Tier 0 yang dipakai (`"vram"` nyata, `"tiruan"`, atau `"tidak ada"`).
    pub fn mode_vram(&self) -> &'static str {
        match self.vram {
            Vram::TidakAda => "tidak_ada",
            Vram::Tiruan(_) => "tiruan",
            Vram::Nyata(_) => "nyata",
        }
    }

    /// Apakah pool Tier 1 benar-benar terkunci `mlock`.
    pub fn ram_terkunci(&self) -> bool {
        self.ram.terkunci()
    }

    /// Daftarkan satu expert beserta ukuran dan lokasi otoritatifnya.
    ///
    /// * [`Lokasi::Nvme`] — blok `.pskv` dialokasikan sekarang; isinya ditulis
    ///   pemanggil lewat [`ExpertStore::salin_masuk`]. Tier 3 menjadi backing
    ///   permanen sehingga eviction Tier 0..2 tidak menghilangkan data.
    /// * [`Lokasi::Vram`] / [`Lokasi::PinnedRam`] / [`Lokasi::Zram`] — expert
    ///   ditempatkan di tier itu sekarang. Bila anggaran tier tersebut tidak
    ///   cukup, `daftarkan` mengembalikan [`StoreError::KapasitasPenuh`].
    pub fn daftarkan(
        &mut self,
        expert_id: ExpertId,
        bytes: u64,
        lokasi_awal: Lokasi,
    ) -> Result<(), StoreError> {
        if bytes == 0 {
            return Err(StoreError::UkuranNol);
        }
        if self.entri.contains_key(&expert_id) {
            return Err(StoreError::SudahTerdaftar);
        }
        if self.entri.len() >= self.konf.kapasitas {
            return Err(StoreError::KapasitasTerlampaui {
                kapasitas: self.konf.kapasitas,
            });
        }
        let pskv_off = match lokasi_awal {
            Lokasi::Nvme => Some(self.alokasi_nvme(bytes)?),
            _ => None,
        };
        let tempat = match lokasi_awal {
            Lokasi::Nvme => None,
            Lokasi::Vram => Some(Tempat::Vram(self.alokasi_vram(bytes, expert_id)?)),
            Lokasi::PinnedRam => Some(Tempat::Ram(self.alokasi_ram(bytes, expert_id)?)),
            Lokasi::Zram => {
                let data = vec![0u8; bytes as usize];
                Some(Tempat::Zram(self.simpan_zram(expert_id, &data, bytes)?))
            }
        };
        self.entri.insert(
            expert_id,
            Slot {
                bytes,
                pskv_off,
                tempat,
                kebijakan: EntriKebijakan::default(),
            },
        );
        Ok(())
    }

    /// Ambil handle untuk `expert_id`.
    ///
    /// Bila data ada di tier bawah, terjadi **promosi** ke tier atas
    /// (VRAM lebih dulu, lalu pinned RAM) dan bila tier tujuan penuh, korban
    /// dipilih oleh kebijakan lalu diturunkan satu tier atau dibuang.
    pub fn ambil(&mut self, expert_id: ExpertId) -> Result<DevRef, StoreError> {
        let mulai = Instant::now();
        self.jam_ms += LANGKAH_MS;
        let sekarang = self.jam_ms;
        let (bytes, tempat, pskv) = {
            let e = self
                .entri
                .get_mut(&expert_id)
                .ok_or(StoreError::TidakTerdaftar)?;
            e.kebijakan.sentuh(sekarang, self.konf.detik_half);
            (e.bytes, e.tempat, e.pskv_off)
        };

        let kategori = match tempat {
            Some(Tempat::Vram(_)) => KategoriAkses::HitVram,
            Some(Tempat::Ram(_)) => KategoriAkses::HitRam,
            Some(Tempat::Zram(_)) => KategoriAkses::HitZram,
            None if pskv.is_some() => KategoriAkses::HitNvme,
            None => KategoriAkses::Miss,
        };

        let akhir = self.promosikan(expert_id, tempat, pskv, bytes)?;
        let (lokasi, off) = match akhir {
            Tempat::Vram(o) => (Lokasi::Vram, o),
            Tempat::Ram(o) => (Lokasi::PinnedRam, o),
            Tempat::Zram(_) => {
                return Err(StoreError::KapasitasPenuh {
                    lokasi: Lokasi::PinnedRam,
                    diminta: bytes,
                    tersisa: 0,
                })
            }
        };
        let ptr = self.ptr_pada(lokasi, off, bytes)?;

        let lantai = self.lantai_us(kategori, bytes);
        let terukur = mulai.elapsed().as_micros().min(u32::MAX as u128) as u32;
        let total = terukur.saturating_add(lantai);
        self.kategori[kategori.indeks()] += 1;
        self.latensi[kategori.indeks()].push(total);

        Ok(DevRef {
            id: expert_id,
            lokasi,
            ptr,
            bytes,
        })
    }

    /// Lepas salinan expert dari semua tier atas (Tier 3 tetap utuh).
    pub fn lepas(&mut self, expert_id: ExpertId) {
        let Some(slot) = self.entri.get_mut(&expert_id) else {
            return;
        };
        match slot.tempat.take() {
            Some(Tempat::Vram(off)) => self.bebaskan_vram(off),
            Some(Tempat::Ram(off)) => self.ram.lepas(off, slot.bytes),
            Some(Tempat::Zram(slot_id)) => self.hapus_zram(slot_id),
            None => {}
        }
    }

    /// Salin isi expert ke tempat otoritatifnya (`.pskv` bila ada, jika tidak
    /// ke salinan tier atas). Dipakai jalur nyata saat membaca bobot dari GGUF.
    pub fn salin_masuk(&mut self, expert_id: ExpertId, data: &[u8]) -> Result<(), StoreError> {
        let (tempat, pskv) = {
            let e = self
                .entri
                .get(&expert_id)
                .ok_or(StoreError::TidakTerdaftar)?;
            (e.tempat, e.pskv_off)
        };
        match (pskv, tempat) {
            (Some(off), _) => {
                if let Some(a) = self.nvme.as_mut() {
                    a.tulis(off, data)?;
                    return Ok(());
                }
                Err(StoreError::Nvme {
                    pesan: "arena .pskv tidak aktif".to_string(),
                })
            }
            (None, Some(Tempat::Ram(off))) => self.ram.tulis(off, data),
            (None, Some(Tempat::Vram(off))) => match &mut self.vram {
                Vram::Nyata(n) => n.tulis(off, data),
                Vram::Tiruan(a) => a.tulis(off, data),
                Vram::TidakAda => Err(StoreError::Memori {
                    pesan: "tier VRAM tidak aktif".to_string(),
                }),
            },
            (None, Some(Tempat::Zram(slot_id))) => {
                let blob = kompres(data).map_err(|pesan| StoreError::Kompresi { pesan })?;
                let asli = data.len() as u64;
                if let Some((lama, _)) = self.zram.get(&slot_id) {
                    self.zram_terpakai = self.zram_terpakai.saturating_sub(lama.len() as u64);
                }
                self.zram_terpakai += blob.len() as u64;
                self.zram.insert(slot_id, (blob, asli));
                Ok(())
            }
            (None, None) => Err(StoreError::Memori {
                pesan: "expert belum punya tempat salinan".to_string(),
            }),
        }
    }

    /// Potret statistik saat ini.
    pub fn statistik(&self) -> Statistik {
        let mut semua: Vec<u32> = Vec::new();
        for v in self.latensi.iter() {
            semua.extend_from_slice(v);
        }
        Statistik {
            hit_vram: self.kategori[0],
            hit_ram: self.kategori[1],
            hit_zram: self.kategori[2],
            hit_nvme: self.kategori[3],
            miss: self.kategori[4],
            evict: self.evict,
            bytes_vram: self.terpakai_vram(),
            bytes_ram: self.ram.terpakai(),
            bytes_zram: self.zram_terpakai,
            bytes_nvme: self.nvme.as_ref().map(|a| a.terpakai()).unwrap_or(0),
            total: self.kategori.iter().sum(),
            latency_us_p50: persentil(&semua, 50.0),
            latency_us_p95: persentil(&semua, 95.0),
        }
    }

    /// Statistik dalam JSON satu baris.
    pub fn to_json(&self) -> String {
        self.statistik().to_json()
    }

    /// Latensi p50/p95 per kategori akses.
    pub fn latensi_per_tier(&self) -> [LatensiTier; 5] {
        let nama = ["vram", "ram", "zram", "nvme", "miss"];
        let mut out = [LatensiTier {
            nama: "vram",
            n: 0,
            p50_us: 0,
            p95_us: 0,
        }; 5];
        for i in 0..5 {
            let v = &self.latensi[i];
            out[i] = LatensiTier {
                nama: nama[i],
                n: v.len() as u64,
                p50_us: persentil(v, 50.0),
                p95_us: persentil(v, 95.0),
            };
        }
        out
    }

    /// Catat hit-rate ke log — baris bukti untuk DoD T4.2.
    pub fn log_hit_rate(&self) {
        let s = self.statistik();
        log::info!(
            "ExpertStore hit-rate: vram={} ram={} zram={} nvme={} miss={} total={} \
             hit_rate={:.2}% expert_miss={:.2}% (DoD chat <15%, coding <30%) evict={} p50={}us p95={}us",
            s.hit_vram,
            s.hit_ram,
            s.hit_zram,
            s.hit_nvme,
            s.miss,
            s.total,
            s.hit_rate() * 100.0,
            s.expert_miss_pct(),
            s.evict,
            s.latency_us_p50,
            s.latency_us_p95
        );
    }

    // ---- internal -------------------------------------------------------

    fn promosikan(
        &mut self,
        id: ExpertId,
        tempat: Option<Tempat>,
        pskv: Option<u64>,
        bytes: u64,
    ) -> Result<Tempat, StoreError> {
        if let Some(Tempat::Vram(off)) = tempat {
            return Ok(Tempat::Vram(off));
        }
        if matches!(self.vram, Vram::TidakAda) && tempat.is_some() {
            // Tidak ada VRAM: cukup pastikan ada di pinned RAM.
            if let Some(Tempat::Ram(off)) = tempat {
                return Ok(Tempat::Ram(off));
            }
        }
        // Sumber data: salinan tier bawah, atau blok .pskv.
        let data = match tempat {
            Some(Tempat::Ram(off)) => self.ram.baca(off, bytes as usize),
            Some(Tempat::Zram(slot_id)) => self.baca_zram(slot_id, bytes)?,
            Some(Tempat::Vram(_)) => unreachable!("sudah dikembalikan di atas"),
            None => match pskv {
                Some(off) => match self.nvme.as_ref() {
                    Some(a) => a.baca(off, bytes as usize),
                    None => vec![0u8; bytes as usize],
                },
                None => vec![0u8; bytes as usize],
            },
        };

        // Coba VRAM lebih dulu.
        if !matches!(self.vram, Vram::TidakAda) {
            if let Some(off) = self.alokasi_vram(bytes, id).ok() {
                self.tulis_vram(off, &data)?;
                self.bebaskan(id, tempat);
                self.set_tempat(id, Some(Tempat::Vram(off)));
                return Ok(Tempat::Vram(off));
            }
        }
        if self.konf.ram_bytes == 0 {
            if let Some(t) = tempat {
                return Ok(t);
            }
            return Err(StoreError::KapasitasPenuh {
                lokasi: Lokasi::PinnedRam,
                diminta: bytes,
                tersisa: 0,
            });
        }
        let off = self.alokasi_ram(bytes, id)?;
        self.ram.tulis(off, &data)?;
        self.bebaskan(id, tempat);
        self.set_tempat(id, Some(Tempat::Ram(off)));
        Ok(Tempat::Ram(off))
    }

    /// Kosongkan salinan lama `id` (kecuali tempat tujuan yang baru dipasang).
    fn bebaskan(&mut self, id: ExpertId, tempat: Option<Tempat>) {
        if let Some(t) = tempat {
            match t {
                Tempat::Vram(off) => self.bebaskan_vram(off),
                Tempat::Ram(off) => {
                    if let Some(e) = self.entri.get(&id) {
                        self.ram.lepas(off, e.bytes);
                    }
                }
                Tempat::Zram(slot_id) => self.hapus_zram(slot_id),
            }
        }
    }

    fn set_tempat(&mut self, id: ExpertId, tempat: Option<Tempat>) {
        if let Some(e) = self.entri.get_mut(&id) {
            e.tempat = tempat;
        }
    }

    fn terpakai_vram(&self) -> u64 {
        match &self.vram {
            Vram::TidakAda => 0,
            Vram::Tiruan(a) => a.terpakai(),
            Vram::Nyata(n) => n.terpakai_bytes(),
        }
    }

    fn alokasi_vram(&mut self, bytes: u64, kecuali: ExpertId) -> Result<u64, StoreError> {
        loop {
            if let Some(off) = self.coba_alokasi_vram(bytes) {
                return Ok(off);
            }
            let korban = self.korban(Lokasi::Vram, kecuali);
            match korban {
                Some(v) => self.turunkan(v, Lokasi::Vram),
                None => {
                    return Err(StoreError::KapasitasPenuh {
                        lokasi: Lokasi::Vram,
                        diminta: bytes,
                        tersisa: self.kapasitas_bebas(Lokasi::Vram),
                    })
                }
            }
        }
    }

    fn coba_alokasi_vram(&mut self, bytes: u64) -> Option<u64> {
        match &mut self.vram {
            Vram::TidakAda => None,
            Vram::Tiruan(a) => a.alokasi(bytes),
            Vram::Nyata(n) => n.alokasi(bytes),
        }
    }

    fn bebaskan_vram(&mut self, off: u64) {
        match &mut self.vram {
            Vram::TidakAda => {}
            Vram::Tiruan(a) => a.lepas(off, ALIGN_BYTES),
            Vram::Nyata(n) => n.lepas(off),
        }
    }

    fn tulis_vram(&mut self, off: u64, data: &[u8]) -> Result<(), StoreError> {
        match &mut self.vram {
            Vram::TidakAda => Err(StoreError::Memori {
                pesan: "tier VRAM tidak aktif".to_string(),
            }),
            Vram::Tiruan(a) => a.tulis(off, data),
            Vram::Nyata(n) => n.tulis(off, data),
        }
    }

    fn baca_vram(&self, off: u64, len: usize) -> Result<Vec<u8>, StoreError> {
        match &self.vram {
            Vram::TidakAda => Err(StoreError::Memori {
                pesan: "tier VRAM tidak aktif".to_string(),
            }),
            Vram::Tiruan(a) => Ok(a.baca(off, len)),
            Vram::Nyata(n) => n.baca(off, len),
        }
    }

    fn kapasitas_bebas(&self, lokasi: Lokasi) -> u64 {
        match lokasi {
            Lokasi::Vram => match &self.vram {
                Vram::TidakAda => 0,
                Vram::Tiruan(a) => a.tersisa(),
                Vram::Nyata(n) => n.kapasitas().saturating_sub(n.terpakai_bytes()),
            },
            Lokasi::PinnedRam => self.ram.tersisa(),
            Lokasi::Zram => self.konf.zram_bytes.saturating_sub(self.zram_terpakai),
            Lokasi::Nvme => self.nvme.as_ref().map(|a| a.tersisa()).unwrap_or(0),
        }
    }

    fn alokasi_ram(&mut self, bytes: u64, kecuali: ExpertId) -> Result<u64, StoreError> {
        loop {
            if let Some(off) = self.ram.alokasi(bytes) {
                return Ok(off);
            }
            match self.korban(Lokasi::PinnedRam, kecuali) {
                Some(v) => self.turunkan(v, Lokasi::PinnedRam),
                None => {
                    return Err(StoreError::KapasitasPenuh {
                        lokasi: Lokasi::PinnedRam,
                        diminta: bytes,
                        tersisa: self.ram.tersisa(),
                    })
                }
            }
        }
    }

    fn alokasi_nvme(&mut self, bytes: u64) -> Result<u64, StoreError> {
        match self.nvme.as_mut() {
            Some(a) => a.alokasi(bytes).ok_or(StoreError::KapasitasPenuh {
                lokasi: Lokasi::Nvme,
                diminta: bytes,
                tersisa: a.tersisa(),
            }),
            None => Err(StoreError::Nvme {
                pesan: "kuota .pskv 0 byte".to_string(),
            }),
        }
    }

    /// Simpan blob ke zram, evict blob lain bila kuota penuh.
    fn simpan_zram(
        &mut self,
        kecuali: ExpertId,
        data: &[u8],
        asli: u64,
    ) -> Result<u64, StoreError> {
        let blob = kompres(data).map_err(|pesan| StoreError::Kompresi { pesan })?;
        let butuh = blob.len() as u64;
        if butuh > self.konf.zram_bytes {
            return Err(StoreError::KapasitasPenuh {
                lokasi: Lokasi::Zram,
                diminta: butuh,
                tersisa: self.konf.zram_bytes,
            });
        }
        while self.konf.zram_bytes - self.zram_terpakai < butuh {
            match self.korban(Lokasi::Zram, kecuali) {
                Some(v) => self.turunkan(v, Lokasi::Zram),
                None => {
                    return Err(StoreError::KapasitasPenuh {
                        lokasi: Lokasi::Zram,
                        diminta: butuh,
                        tersisa: self.konf.zram_bytes - self.zram_terpakai,
                    })
                }
            }
        }
        let slot_id = self.zram_slot_berikut;
        self.zram_slot_berikut += 1;
        self.zram_terpakai += butuh;
        self.zram.insert(slot_id, (blob, asli));
        Ok(slot_id)
    }

    fn baca_zram(&self, slot_id: u64, bytes: u64) -> Result<Vec<u8>, StoreError> {
        let (blob, _) = self.zram.get(&slot_id).ok_or(StoreError::Kompresi {
            pesan: format!("blob zram {slot_id} tidak ada"),
        })?;
        urai(blob, bytes as usize).map_err(|pesan| StoreError::Kompresi { pesan })
    }

    fn hapus_zram(&mut self, slot_id: u64) {
        if let Some((blob, _)) = self.zram.remove(&slot_id) {
            self.zram_terpakai = self.zram_terpakai.saturating_sub(blob.len() as u64);
        }
    }

    /// Pindahkan satu expert ke bawah dari `dari`: VRAM → RAM → zram → buang.
    fn turunkan(&mut self, id: ExpertId, dari: Lokasi) {
        self.evict += 1;
        let (bytes, tempat) = match self.entri.get(&id) {
            Some(e) => (e.bytes, e.tempat),
            None => return,
        };
        let data = match tempat {
            Some(Tempat::Vram(off)) => self.baca_vram(off, bytes as usize).ok(),
            Some(Tempat::Ram(off)) => Some(self.ram.baca(off, bytes as usize)),
            Some(Tempat::Zram(slot_id)) => self.baca_zram(slot_id, bytes).ok(),
            None => None,
        };
        match tempat {
            Some(Tempat::Vram(off)) => self.bebaskan_vram(off),
            Some(Tempat::Ram(off)) => self.ram.lepas(off, bytes),
            Some(Tempat::Zram(slot_id)) => self.hapus_zram(slot_id),
            None => {}
        }
        self.set_tempat(id, None);
        if dari == Lokasi::Zram {
            return; // tidak ada tier di bawah zram
        }
        let Some(data) = data else { return };
        // Turun ke RAM (bila dari VRAM dan RAM punya ruang tanpa evict).
        if dari == Lokasi::Vram && self.konf.ram_bytes >= bytes {
            if let Some(off) = self.ram.alokasi(bytes) {
                if self.ram.tulis(off, &data).is_ok() {
                    self.set_tempat(id, Some(Tempat::Ram(off)));
                    return;
                }
                self.ram.lepas(off, bytes);
            }
        }
        // Turun ke zram.
        if self.konf.zram_bytes > 0 {
            if let Ok(slot_id) = self.simpan_zram(id, &data, bytes) {
                self.set_tempat(id, Some(Tempat::Zram(slot_id)));
            }
        }
    }

    /// Pilih korban eviction di `tier`: skor terkecil, seri diputus `jitter`.
    fn korban(&self, tier: Lokasi, kecuali: ExpertId) -> Option<ExpertId> {
        let sekarang = self.jam_ms;
        let mut best: Option<(f64, f64, ExpertId)> = None;
        for (id, e) in self.entri.iter() {
            if *id == kecuali {
                continue;
            }
            let cocok = matches!(
                (tier, e.tempat),
                (Lokasi::Vram, Some(Tempat::Vram(_)))
                    | (Lokasi::PinnedRam, Some(Tempat::Ram(_)))
                    | (Lokasi::Zram, Some(Tempat::Zram(_)))
            );
            if !cocok {
                continue;
            }
            let s = e.kebijakan.skor(sekarang, self.konf.detik_half);
            let j = kebijakan::jitter(self.konf.seed, id.mentah());
            match best {
                None => best = Some((s, j, *id)),
                Some((bs, bj, _)) => {
                    if s < bs || (s == bs && j < bj) {
                        best = Some((s, j, *id));
                    }
                }
            }
        }
        best.map(|(_, _, id)| id)
    }

    fn ptr_pada(&self, lokasi: Lokasi, off: u64, bytes: u64) -> Result<u64, StoreError> {
        let _ = bytes;
        match lokasi {
            Lokasi::Vram => match &self.vram {
                Vram::TidakAda => Err(StoreError::Memori {
                    pesan: "tier VRAM tidak aktif".to_string(),
                }),
                Vram::Tiruan(a) => Ok(a.ptr_pada(off)),
                Vram::Nyata(n) => n.va(off).ok_or_else(|| StoreError::Memori {
                    pesan: format!("VA VRAM {off} tidak tersedia"),
                }),
            },
            Lokasi::PinnedRam => Ok(self.ram.ptr_pada(off)),
            _ => Err(StoreError::Memori {
                pesan: format!("handle untuk tier {} tidak didukung", lokasi.as_str()),
            }),
        }
    }

    /// Lantai latensi model (µs) untuk kategori akses sebesar `bytes`.
    fn lantai_us(&self, kategori: KategoriAkses, bytes: u64) -> u32 {
        let bps = match kategori {
            KategoriAkses::HitVram => match self.vram {
                // h2d nyata sudah terukur di jalur CUDA; tiruan memakai lantai PCIe.
                Vram::Nyata(_) => return 0,
                _ => BW_PCIE_BPS,
            },
            KategoriAkses::HitNvme => BW_NVME_BPS,
            KategoriAkses::Miss => BW_NVME_BPS / 2, // dua kali lipat biaya: baca GGUF + simpan cache
            _ => return 0,
        };
        (bytes.saturating_mul(1_000_000) / bps) as u32
    }
}

fn persentil(data: &[u32], p: f64) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let mut v = data.to_vec();
    v.sort_unstable();
    let idx = ((p / 100.0 * v.len() as f64).ceil() as usize).saturating_sub(1);
    v[idx.min(v.len() - 1)]
}

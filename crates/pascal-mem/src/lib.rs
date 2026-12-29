//! `pascal-mem` — T3.2: `VmmArena`, arena VRAM elastis berbasis CUDA VMM.
//!
//! Desain mengikuti `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` §2:
//!
//! * Satu window VA 8 GiB (`VRAM_VA_WINDOW_BYTES`) direservasi **sekali** per arena
//!   lewat `cuMemAddressReserve`. VA tidak memakan VRAM, jadi pointer device stabil
//!   dan tidak berubah saat arena tumbuh/menyusut.
//! * Fisik baru dialokasikan (`cuMemCreate`) ketika sebuah chunk 2 MiB benar-benar
//!   dipakai, dan dilepas (`cuMemUnmap` + `cuMemRelease`) saat di-unmap sehingga
//!   VRAM benar-benar kembali ke driver (POST `/v1/vram` bisa jujur).
//! * Pagar anti-OOM: sebelum `cuMemCreate` dicek `cuMemGetInfo`; arena menolak
//!   commit bila sisa VRAM tidak cukup untuk chunk + `VENDOR_GUARD_BYTES`
//!   (`596 MiB` guard terukur dari `docs/03` §1, bukan angka karangan).
//!
//! Keamanan thread: state internal dijaga `Mutex`, jadi `&VmmArena` aman dipakai
//! dari banyak thread Rust. Yang **tidak** bisa dipindah antar-thread adalah
//! CUDA context-nya: setiap panggilan `cuMem*` wajib terjadi di thread yang
//! memegang CUDA context *current*. Karena itu [`VmmArena::new`] dan semua metode
//! yang menyentuh driver harus dipanggil dari thread yang sama dengan pembuat
//! `ffi::Context`; jangan bagikan ke thread pekerja CUDA lain tanpa membuat
//! context-nya current lebih dulu (`unsafe` di sisi pemanggil, bukan di API ini).

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use pascal_kernels_ffi as ffi;

/// Batas fisik arena VRAM di Quadro P4000: `7.424 MiB` = `3.712` granule `2 MiB`.
/// Sumber: `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` §1 dan §2 butir 2.
pub const VRAM_BUDGET_BYTES: u64 = 7_424 * 1024 * 1024;

/// Ukuran window VA yang direservasi sekali per arena (tidak memakan VRAM).
/// Sumber: `docs/06-IMPLEMENTATION-WORKPLAN.md` baris T3.2.
pub const VRAM_VA_WINDOW_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Margin VRAM yang tidak boleh disentuh arena: `596 MiB` (terukur) untuk CUDA
/// context, workspace cuBLAS (~64 MiB), buffer aktivasi, dan fragmentasi.
/// Sumber: `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` §1 (tabel Tier 0) dan §2 butir 2.
pub const VENDOR_GUARD_BYTES: u64 = 596 * 1024 * 1024;

/// Peran arena; menentukan siapa pemilik budget di `docs/03` §3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaRole {
    /// Bobot model inti + buffer aktivasi.
    Core,
    /// Paged KV cache per-sesi.
    Kv,
    /// Cache expert elastis (Mode A/B).
    Expert,
}

impl ArenaRole {
    /// Nama stabil untuk JSON/log (huruf kecil).
    pub fn as_str(&self) -> &'static str {
        match self {
            ArenaRole::Core => "core",
            ArenaRole::Kv => "kv",
            ArenaRole::Expert => "expert",
        }
    }
}

impl fmt::Display for ArenaRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Galat `pascal-mem`. Semua varian membawa konteks secukupnya agar bisa dicetak
/// langsung ke log serving tanpa panik.
#[derive(Debug)]
pub enum MemError {
    /// Kegagalan di lapisan FFI/CUDA (sudah berisi pesan driver).
    Ffi(ffi::Error),
    /// Driver tidak mendukung VMM (`vmm_supported == 0`) — pakai `SlabArena`.
    NoVmm,
    /// Tidak ada chunk bebas lagi di window VA.
    Exhausted,
    /// Permintaan melebihi budget commit arena.
    OverBudget { diminta: u64, batas: u64 },
    /// Indeks chunk di luar `0..capacity_chunks()`.
    ChunkIndex(u64),
    /// Chunk sudah terpetakan (fisik sudah dialokasikan).
    ChunkAlreadyMapped(u64),
    /// Chunk belum terpetakan sehingga tidak bisa di-unmap/di-pin.
    ChunkNotMapped(u64),
    /// Chunk sedang di-pin dan tidak boleh di-evict.
    ChunkPinned(u64),
    /// Pagar anti-OOM: `cuMemGetInfo` menyisakan VRAM di bawah margin.
    VramGuard {
        butuh: u64,
        tersedia: u64,
        margin: u64,
    },
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemError::Ffi(e) => write!(f, "galat CUDA/FFI: {e}"),
            MemError::NoVmm => f.write_str("driver tidak mendukung VMM (vmm_supported = 0)"),
            MemError::Exhausted => f.write_str("chunk arena habis"),
            MemError::OverBudget { diminta, batas } => {
                write!(f, "permintaan {diminta} byte melebihi budget {batas} byte")
            }
            MemError::ChunkIndex(i) => write!(f, "indeks chunk {i} di luar jangkauan"),
            MemError::ChunkAlreadyMapped(i) => write!(f, "chunk {i} sudah terpetakan"),
            MemError::ChunkNotMapped(i) => write!(f, "chunk {i} belum terpetakan"),
            MemError::ChunkPinned(i) => write!(f, "chunk {i} di-pin, tidak boleh di-evict"),
            MemError::VramGuard {
                butuh,
                tersedia,
                margin,
            } => write!(
                f,
                "pagar anti-OOM: butuh {butuh} byte (chunk + margin {margin}), tersedia {tersedia}"
            ),
        }
    }
}

impl std::error::Error for MemError {}

impl From<ffi::Error> for MemError {
    fn from(e: ffi::Error) -> Self {
        MemError::Ffi(e)
    }
}

/// Hasil operasi `pascal-mem`.
pub type Result<T> = std::result::Result<T, MemError>;

#[derive(Debug, Clone, Copy)]
struct Chunk {
    handle: u64,
    pinned: bool,
}

struct ArenaState {
    slots: Vec<Option<Chunk>>,
    mapped_chunks: usize,
    pinned_chunks: usize,
    used_bytes: u64,
    high_water_chunks: usize,
    budget_bytes: u64,
}

/// Cuplikan status arena; bisa diserialisasi manual ke JSON (`to_json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    pub role: ArenaRole,
    pub granule_bytes: u64,
    pub capacity_chunks: usize,
    pub capacity_bytes: u64,
    pub mapped_chunks: usize,
    pub pinned_chunks: usize,
    pub used_bytes: u64,
    pub free_bytes: u64,
    pub high_water_chunks: usize,
    pub high_water_bytes: u64,
    pub budget_bytes: u64,
}

impl ArenaStats {
    /// JSON datar (tanpa dependensi serde) untuk log/endpoint status.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"role\":\"{}\",\"granule_bytes\":{},\"capacity_chunks\":{},\"capacity_bytes\":{},\
             \"mapped_chunks\":{},\"pinned_chunks\":{},\"used_bytes\":{},\"free_bytes\":{},\
             \"high_water_chunks\":{},\"high_water_bytes\":{},\"budget_bytes\":{}}}",
            self.role,
            self.granule_bytes,
            self.capacity_chunks,
            self.capacity_bytes,
            self.mapped_chunks,
            self.pinned_chunks,
            self.used_bytes,
            self.free_bytes,
            self.high_water_chunks,
            self.high_water_bytes,
            self.budget_bytes
        )
    }
}

/// Arena VRAM elastis di atas CUDA VMM: satu window VA 8 GiB, chunk 2 MiB,
/// fisik dialokasikan/dilepas per chunk sesuai pemakaian.
pub struct VmmArena {
    ctx: Arc<ffi::Context>,
    role: ArenaRole,
    base: u64,
    granule: u64,
    capacity_chunks: usize,
    state: Mutex<ArenaState>,
    released: Mutex<bool>,
}

impl VmmArena {
    /// Reservasi window VA `VRAM_VA_WINDOW_BYTES` (8 GiB) tanpa memesan fisik.
    ///
    /// Gagal dengan [`MemError::NoVmm`] bila driver melaporkan `vmm_supported = 0`
    /// (mis. driver host turun ke 550) — pemanggil sebaiknya jatuh ke `SlabArena`.
    pub fn new(ctx: Arc<ffi::Context>, role: ArenaRole) -> Result<Self> {
        let caps = ctx.caps();
        if caps.vmm_supported == 0 {
            return Err(MemError::NoVmm);
        }
        let granule = caps.granularity_bytes;
        if granule == 0 || VRAM_VA_WINDOW_BYTES % granule != 0 {
            return Err(MemError::ChunkIndex(VRAM_VA_WINDOW_BYTES));
        }
        let base = ctx.vmm_reserve_va(VRAM_VA_WINDOW_BYTES)?;
        let capacity_chunks = (VRAM_VA_WINDOW_BYTES / granule) as usize;
        let budget = round_up(VRAM_BUDGET_BYTES, granule);
        log::info!(
            "VmmArena[{}]: VA {:.2} GiB @ 0x{:x}, chunk {} B, {} chunk, budget {} B",
            role,
            VRAM_VA_WINDOW_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
            base,
            granule,
            capacity_chunks,
            budget
        );
        Ok(Self {
            ctx,
            role,
            base,
            granule,
            capacity_chunks,
            state: Mutex::new(ArenaState {
                slots: vec![None; capacity_chunks],
                mapped_chunks: 0,
                pinned_chunks: 0,
                used_bytes: 0,
                high_water_chunks: 0,
                budget_bytes: budget,
            }),
            released: Mutex::new(false),
        })
    }

    /// Peran arena (Core/KV/Expert).
    pub fn role(&self) -> ArenaRole {
        self.role
    }

    /// Alamat VA awal window.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Ukuran granule (chunk) dalam byte; di P4000 = 2 MiB.
    pub fn granule(&self) -> u64 {
        self.granule
    }

    /// Jumlah chunk yang tersedia di window VA (8 GiB / 2 MiB = 4096).
    pub fn capacity_chunks(&self) -> usize {
        self.capacity_chunks
    }

    /// Kapasitas total window VA dalam byte (tidak sama dengan VRAM fisik).
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_chunks as u64 * self.granule
    }

    /// Byte fisik yang sedang ter-commit (terpetakan).
    pub fn used_bytes(&self) -> u64 {
        self.lock().used_bytes
    }

    /// Byte yang masih bisa di-commit menurut budget saat ini.
    pub fn free_bytes(&self) -> u64 {
        let st = self.lock();
        st.budget_bytes.saturating_sub(st.used_bytes)
    }

    /// Jumlah chunk yang fisiknya sudah dialokasikan.
    pub fn mapped_chunks(&self) -> usize {
        self.lock().mapped_chunks
    }

    /// Jumlah chunk yang di-pin (tidak boleh di-evict).
    pub fn pinned_chunks(&self) -> usize {
        self.lock().pinned_chunks
    }

    /// Budget commit saat ini dalam byte.
    pub fn budget_bytes(&self) -> u64 {
        self.lock().budget_bytes
    }

    /// Tetapkan ulang budget commit; dibulatkan ke atas ke kelipatan granule.
    ///
    /// Budget tidak boleh melebihi [`VRAM_BUDGET_BYTES`] maupun lebih kecil dari
    /// byte yang sudah terpakai — kedua kasus mengembalikan
    /// [`MemError::OverBudget`] dan arena tidak berubah.
    pub fn commit_budget(&self, bytes: u64) -> Result<()> {
        let rounded = round_up(bytes, self.granule);
        if rounded > round_up(VRAM_BUDGET_BYTES, self.granule) {
            return Err(MemError::OverBudget {
                diminta: rounded,
                batas: round_up(VRAM_BUDGET_BYTES, self.granule),
            });
        }
        let mut st = self.lock();
        if rounded < st.used_bytes {
            return Err(MemError::OverBudget {
                diminta: rounded,
                batas: st.used_bytes,
            });
        }
        st.budget_bytes = rounded;
        Ok(())
    }

    /// Alamat VA chunk ke-`idx`, valid hanya selama chunk tersebut terpetakan.
    pub fn chunk_va(&self, idx: usize) -> Result<u64> {
        self.check_index(idx)?;
        Ok(self.base + idx as u64 * self.granule)
    }

    /// `true` bila fisik chunk ke-`idx` sudah dialokasikan.
    pub fn is_mapped(&self, idx: usize) -> Result<bool> {
        self.check_index(idx)?;
        Ok(self.lock().slots[idx].is_some())
    }

    /// `true` bila chunk ke-`idx` terpetakan dan di-pin.
    pub fn is_pinned(&self, idx: usize) -> Result<bool> {
        self.check_index(idx)?;
        Ok(self
            .lock()
            .slots
            .get(idx)
            .and_then(|c| c.as_ref())
            .map(|c| c.pinned)
            .unwrap_or(false))
    }

    /// Alokasikan fisik untuk chunk ke-`idx` lalu petakan ke window VA.
    ///
    /// Sebelum `cuMemCreate`, `cuMemGetInfo` dicek: commit ditolak dengan
    /// [`MemError::VramGuard`] bila sisa VRAM < granule + [`VENDOR_GUARD_BYTES`].
    pub fn map_chunk(&self, idx: usize) -> Result<u64> {
        self.check_index(idx)?;
        let mut st = self.lock();
        if st.slots[idx].is_some() {
            return Err(MemError::ChunkAlreadyMapped(idx as u64));
        }
        let perlu = st.used_bytes + self.granule;
        if perlu > st.budget_bytes {
            return Err(MemError::OverBudget {
                diminta: perlu,
                batas: st.budget_bytes,
            });
        }
        self.guard_vram(self.granule)?;
        let va = self.base + idx as u64 * self.granule;
        let handle = self.ctx.vmm_create_and_map(va, self.granule)?;
        st.slots[idx] = Some(Chunk {
            handle,
            pinned: false,
        });
        st.mapped_chunks += 1;
        st.used_bytes = perlu;
        if st.mapped_chunks > st.high_water_chunks {
            st.high_water_chunks = st.mapped_chunks;
        }
        Ok(handle)
    }

    /// Lepas pemetaan chunk ke-`idx` dan kembalikan VRAM fisiknya ke driver.
    ///
    /// Chunk yang di-pin menolak di-unmap dengan [`MemError::ChunkPinned`];
    /// panggil [`VmmArena::unpin`] dulu.
    pub fn unmap_chunk(&self, idx: usize) -> Result<()> {
        self.check_index(idx)?;
        let mut st = self.lock();
        let chunk = match st.slots[idx] {
            Some(c) => c,
            None => return Err(MemError::ChunkNotMapped(idx as u64)),
        };
        if chunk.pinned {
            return Err(MemError::ChunkPinned(idx as u64));
        }
        let va = self.base + idx as u64 * self.granule;
        self.ctx.vmm_unmap(va, self.granule)?;
        self.ctx.vmm_release(chunk.handle)?;
        st.slots[idx] = None;
        st.mapped_chunks -= 1;
        st.used_bytes -= self.granule;
        Ok(())
    }

    /// Tandai chunk ke-`idx` tidak boleh di-evict (mis. chunk hot KV).
    pub fn pin(&self, idx: usize) -> Result<()> {
        self.check_index(idx)?;
        let mut st = self.lock();
        match st.slots[idx].as_mut() {
            Some(c) => {
                if !c.pinned {
                    c.pinned = true;
                    st.pinned_chunks += 1;
                }
                Ok(())
            }
            None => Err(MemError::ChunkNotMapped(idx as u64)),
        }
    }

    /// Cabut pin pada chunk ke-`idx`.
    pub fn unpin(&self, idx: usize) -> Result<()> {
        self.check_index(idx)?;
        let mut st = self.lock();
        match st.slots[idx].as_mut() {
            Some(c) => {
                if c.pinned {
                    c.pinned = false;
                    st.pinned_chunks -= 1;
                }
                Ok(())
            }
            None => Err(MemError::ChunkNotMapped(idx as u64)),
        }
    }

    /// Petakan handle fisik yang sudah ada ke rentang VA lain (aliasing, T5.2).
    ///
    /// Handle tetap dimiliki pemanggil; [`VmmArena`] tidak melepasnya.
    pub fn alias(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        self.ctx.vmm_map_existing(va, bytes, handle)?;
        Ok(())
    }

    /// Cuplikan status untuk log/endpoint.
    pub fn stats(&self) -> ArenaStats {
        let st = self.lock();
        ArenaStats {
            role: self.role,
            granule_bytes: self.granule,
            capacity_chunks: self.capacity_chunks,
            capacity_bytes: self.capacity_bytes(),
            mapped_chunks: st.mapped_chunks,
            pinned_chunks: st.pinned_chunks,
            used_bytes: st.used_bytes,
            free_bytes: st.budget_bytes.saturating_sub(st.used_bytes),
            high_water_chunks: st.high_water_chunks,
            high_water_bytes: st.high_water_chunks as u64 * self.granule,
            budget_bytes: st.budget_bytes,
        }
    }

    /// Sisa dan total VRAM fisik menurut driver (byte) — untuk pagar & observasi.
    pub fn vram_free_total(&self) -> Result<(u64, u64)> {
        Ok(self.ctx.mem_get_info()?)
    }

    fn guard_vram(&self, need: u64) -> Result<()> {
        let (free, _total) = self.ctx.mem_get_info()?;
        let butuh = need + VENDOR_GUARD_BYTES;
        if free < butuh {
            return Err(MemError::VramGuard {
                butuh,
                tersedia: free,
                margin: VENDOR_GUARD_BYTES,
            });
        }
        Ok(())
    }

    fn check_index(&self, idx: usize) -> Result<()> {
        if idx >= self.capacity_chunks {
            return Err(MemError::ChunkIndex(idx as u64));
        }
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, ArenaState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for VmmArena {
    fn drop(&mut self) {
        let mut released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        if *released {
            return;
        }
        *released = true;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for idx in 0..st.slots.len() {
            if let Some(chunk) = st.slots[idx].take() {
                let va = self.base + idx as u64 * self.granule;
                if let Err(e) = self.ctx.vmm_unmap(va, self.granule) {
                    log::warn!(
                        "VmmArena[{}]: unmap chunk {idx} saat Drop gagal: {e}",
                        self.role
                    );
                    continue;
                }
                if let Err(e) = self.ctx.vmm_release(chunk.handle) {
                    log::warn!(
                        "VmmArena[{}]: release chunk {idx} saat Drop gagal: {e}",
                        self.role
                    );
                }
            }
        }
        if let Err(e) = self.ctx.vmm_free_va(self.base, VRAM_VA_WINDOW_BYTES) {
            log::warn!("VmmArena[{}]: free_va saat Drop gagal: {e}", self.role);
        }
    }
}

/// Bulatkan `v` ke atas ke kelipatan `align` (`align` tidak boleh 0).
pub fn round_up(v: u64, align: u64) -> u64 {
    if align == 0 {
        return v;
    }
    v.div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_up_works() {
        assert_eq!(round_up(0, 2 * 1024 * 1024), 0);
        assert_eq!(round_up(1, 2 * 1024 * 1024), 2 * 1024 * 1024);
        assert_eq!(round_up(2 * 1024 * 1024, 2 * 1024 * 1024), 2 * 1024 * 1024);
        assert_eq!(
            round_up(2 * 1024 * 1024 + 1, 2 * 1024 * 1024),
            4 * 1024 * 1024
        );
    }

    #[test]
    fn stats_json_datar() {
        let s = ArenaStats {
            role: ArenaRole::Kv,
            granule_bytes: 2 * 1024 * 1024,
            capacity_chunks: 4096,
            capacity_bytes: VRAM_VA_WINDOW_BYTES,
            mapped_chunks: 3,
            pinned_chunks: 1,
            used_bytes: 6 * 1024 * 1024,
            free_bytes: 0,
            high_water_chunks: 3,
            high_water_bytes: 6 * 1024 * 1024,
            budget_bytes: 0,
        };
        let j = s.to_json();
        assert!(j.starts_with("{\"role\":\"kv\""));
        assert!(j.contains("\"mapped_chunks\":3"));
        assert!(j.ends_with('}'));
        assert_eq!(j.matches('{').count(), 1);
    }

    #[test]
    fn galat_budget_dan_index_tanpa_gpu() {
        // Var-rank murni: tidak butuh GPU, jadi jalan di mesin tanpa CUDA.
        assert_eq!(round_up(3, 2), 4);
        let e = MemError::OverBudget {
            diminta: 10,
            batas: 8,
        };
        assert!(e.to_string().contains("melebihi budget"));
        let g = MemError::VramGuard {
            butuh: 100,
            tersedia: 10,
            margin: VENDOR_GUARD_BYTES,
        };
        assert!(g.to_string().contains("pagar anti-OOM"));
    }
}

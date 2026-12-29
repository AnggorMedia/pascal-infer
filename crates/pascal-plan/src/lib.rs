//! Layout planner: memetakan tensor GGUF ke [`ArenaRole`] dan menghitung anggaran
//! chunk granule 2 MiB untuk Tier 0 (VRAM), Tier 1 (RAM), dan Tier 2 (NVMe).
//!
//! Aturan anggaran mengikuti `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` §3:
//!  * budget VRAM = [`VRAM_BUDGET_BYTES`] dikurangi margin vendor [`VENDOR_GUARD_BYTES`],
//!  * setiap tensor memakan granule utuh (ceil), sama seperti `VmmArena::map_chunk`,
//!  * urutan prioritas VRAM: `Core` → `Kv` → `Expert`; expert boleh nol,
//!  * sisa yang tidak masuk VRAM turun ke RAM (budget RAM), lalu ke NVMe.
//!
//! Planner murni aritmetika: tidak membuat CUDA context dan tidak menyentuh
//! `VmmArena::new`, jadi aman dipanggil tanpa GPU.

use std::fmt;

use pascal_gguf::{GgmlType, GgufSet};
use pascal_mem::{round_up, ArenaRole, VENDOR_GUARD_BYTES, VRAM_BUDGET_BYTES};

/// Granule VMM; satu chunk = satu granule 2 MiB (`docs/03` §2).
pub const GRANULE_BYTES: u64 = 2 * 1024 * 1024;

/// Budget RAM Tier 1 (pinned host DDR4) dalam MiB, `docs/03` §3.
pub const RAM_BUDGET_MIB: u64 = 14_500;

const MIB: u64 = 1024 * 1024;

/// Presisi KV cache yang didukung planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    Q8_0,
    Q4_0,
}

impl KvDtype {
    /// `(byte per blok, elemen per blok)` — sama dengan [`GgmlType::block`].
    pub fn block(self) -> (u64, u64) {
        match self {
            KvDtype::F16 => (2, 1),
            KvDtype::Q8_0 => (34, 32),
            KvDtype::Q4_0 => (18, 32),
        }
    }

    /// Tipe ggml padanannya, dipakai untuk kolom `dtype` pada tabel.
    pub fn ggml(self) -> GgmlType {
        match self {
            KvDtype::F16 => GgmlType::F16,
            KvDtype::Q8_0 => GgmlType::Q8_0,
            KvDtype::Q4_0 => GgmlType::Q4_0,
        }
    }

    /// Nama kanonik untuk CLI/JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            KvDtype::F16 => "f16",
            KvDtype::Q8_0 => "q8_0",
            KvDtype::Q4_0 => "q4_0",
        }
    }

    /// Parse nama dari `--kv-dtype`; `None` bila tidak dikenal.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(KvDtype::F16),
            "q8_0" | "q8" => Some(KvDtype::Q8_0),
            "q4_0" | "q4" => Some(KvDtype::Q4_0),
            _ => None,
        }
    }
}

impl fmt::Display for KvDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parameter perencanaan yang berasal dari pengguna/CLI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Konfigurasi {
    /// Panjang konteks efektif untuk KV cache.
    pub ctx: usize,
    /// Presisi KV cache.
    pub kv_dtype: KvDtype,
    /// Batas jumlah lapisan yang boleh masuk VRAM; `None` = semua lapisan.
    pub gpu_layers: Option<usize>,
    /// RAM yang dicadangkan untuk OS/proses lain, dikurangi dari [`RAM_BUDGET_MIB`].
    pub reserve_ram_mib: u64,
}

impl Default for Konfigurasi {
    fn default() -> Self {
        Konfigurasi {
            ctx: 4096,
            kv_dtype: KvDtype::Q8_0,
            gpu_layers: None,
            reserve_ram_mib: 1024,
        }
    }
}

/// Geometri KV cache hasil pembacaan metadata GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGeometri {
    pub n_layer: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub ctx: usize,
}

impl KvGeometri {
    /// Byte KV cache untuk K dan V sekaligus pada `ctx` token.
    pub fn bytes(&self, kv_dtype: KvDtype) -> u64 {
        let elemen = self.n_layer as u64
            * self.n_head_kv as u64
            * self.head_dim as u64
            * self.ctx as u64
            * 2;
        let (per_blok_byte, per_blok_elemen) = kv_dtype.block();
        elemen.div_ceil(per_blok_elemen) * per_blok_byte
    }
}

/// Tensor minimal yang dibutuhkan planner. Memisahkan aritmetika anggaran dari
/// pembacaan GGUF sehingga bisa diuji tanpa file model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorRingkas {
    pub nama: String,
    pub nbytes: u64,
    pub dtype: GgmlType,
    /// Indeks lapisan `blk.N.*`; `None` untuk tensor global.
    pub layer: Option<usize>,
}

/// Satu baris tabel rencana.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarisRencana {
    pub nama: String,
    pub role: ArenaRole,
    pub dtype: GgmlType,
    pub bytes: u64,
    pub chunk: u64,
    pub di_vram: bool,
    pub alasan: &'static str,
}

/// Rekap anggaran seluruh rencana.
#[derive(Debug, Clone, PartialEq)]
pub struct Ringkasan {
    pub total_model_mib: f64,
    pub vram_mib: f64,
    pub ram_mib: f64,
    pub nvme_mib: f64,
    pub chunk_vram: u64,
    pub chunk_ram: u64,
    /// Sisa budget VRAM setelah alokasi prioritas Core → Kv → Expert.
    pub sisa_vram_mib: f64,
    pub muat: bool,
}

/// Hasil lengkap [`LayoutPlanner::rencana`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rencana {
    pub baris: Vec<BarisRencana>,
    pub ringkasan: Ringkasan,
}

impl Rencana {
    /// Serialisasi JSON manual (tanpa serde) untuk `/v1/stats`.
    pub fn to_json(&self) -> String {
        let r = &self.ringkasan;
        let mut out = String::with_capacity(256 + self.baris.len() * 160);
        out.push_str("{\"ringkasan\":{");
        out.push_str(&format!(
            "\"total_model_mib\":{:.1},\"vram_mib\":{:.1},\"ram_mib\":{:.1},\"nvme_mib\":{:.1},",
            r.total_model_mib, r.vram_mib, r.ram_mib, r.nvme_mib
        ));
        out.push_str(&format!(
            "\"chunk_vram\":{},\"chunk_ram\":{},\"sisa_vram_mib\":{:.1},\"muat\":{}}},",
            r.chunk_vram, r.chunk_ram, r.sisa_vram_mib, r.muat
        ));
        out.push_str("\"baris\":[");
        for (i, b) in self.baris.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"nama\":");
            push_json_str(&mut out, &b.nama);
            out.push_str(&format!(
                ",\"role\":\"{}\",\"dtype\":\"{}\",\"bytes\":{},\"chunk\":{},\"di_vram\":{},\"alasan\":",
                b.role.as_str(),
                b.dtype,
                b.bytes,
                b.chunk,
                b.di_vram
            ));
            push_json_str(&mut out, b.alasan);
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Kesalahan perencanaan.
#[derive(Debug)]
pub enum PlanError {
    /// Gagal membuka/membaca GGUF.
    Gguf(pascal_gguf::Error),
    /// Metadata wajib tidak ada atau tidak masuk akal.
    Metadata(String),
    /// Model tidak punya tensor sama sekali.
    TanpaTensor,
}

/// Buka model GGUF, termasuk berkas tunggal yang tetap membawa metadata
/// `split.count=0`.
///
/// [`GgufSet::open`] menolak kasus itu (`split.count=0` dianggap tidak konsisten),
/// padahal banyak berkas hasil konversi menuliskannya. Fallback di sini menyusun
/// `GgufSet` sendiri dari shard yang benar-benar ada.
pub fn buka_model(path: &std::path::Path) -> Result<GgufSet, PlanError> {
    match GgufSet::open(path) {
        Ok(set) => Ok(set),
        Err(asli) => match susun_manual(path) {
            Some(Ok(set)) => Ok(set),
            _ => Err(PlanError::Gguf(asli)),
        },
    }
}

fn susun_manual(path: &std::path::Path) -> Option<Result<GgufSet, PlanError>> {
    let jalur: Vec<std::path::PathBuf> = match pola_shard(path) {
        Some((prefix, total)) => (1..=total)
            .map(|i| {
                let mut p = prefix.clone().into_os_string();
                p.push(format!("-{i:05}-of-{total:05}.gguf"));
                std::path::PathBuf::from(p)
            })
            .collect(),
        None => vec![path.to_path_buf()],
    };
    if jalur.iter().any(|p| !p.exists()) {
        return None;
    }
    let mut shards = Vec::with_capacity(jalur.len());
    for p in &jalur {
        match pascal_gguf::Gguf::open(p) {
            Ok(g) => shards.push(g),
            Err(e) => return Some(Err(PlanError::Gguf(e))),
        }
    }
    let mut tensors = Vec::new();
    for (i, g) in shards.iter().enumerate() {
        for info in &g.tensors {
            tensors.push(pascal_gguf::TensorRef {
                shard: i,
                info: info.clone(),
            });
        }
    }
    Some(Ok(GgufSet { shards, tensors }))
}

/// Pisahkan pola `model-00001-of-00003.gguf` → (prefix `model`, total 3).
fn pola_shard(path: &std::path::Path) -> Option<(std::path::PathBuf, u32)> {
    let nama = path.file_name()?.to_str()?;
    let tanpa_ekstensi = nama.strip_suffix(".gguf")?;
    let (sisa, total) = tanpa_ekstensi.rsplit_once("-of-")?;
    let (prefix, nomor) = sisa.rsplit_once('-')?;
    if nomor.len() != 5 {
        return None;
    }
    let total: u32 = total.parse().ok()?;
    let nomor: u32 = nomor.parse().ok()?;
    if nomor == 0 || total == 0 {
        return None;
    }
    Some((path.with_file_name(prefix), total))
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::Gguf(e) => write!(f, "gagal membaca GGUF: {e}"),
            PlanError::Metadata(m) => write!(f, "metadata model tidak lengkap: {m}"),
            PlanError::TanpaTensor => write!(f, "model tidak memuat satu tensor pun"),
        }
    }
}

impl std::error::Error for PlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PlanError::Gguf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<pascal_gguf::Error> for PlanError {
    fn from(e: pascal_gguf::Error) -> Self {
        PlanError::Gguf(e)
    }
}

/// Planner utama.
pub struct LayoutPlanner;

impl LayoutPlanner {
    /// Susun rencana alokasi dari model GGUF (boleh bershard) dan konfigurasi.
    pub fn rencana(model: &GgufSet, konfigurasi: &Konfigurasi) -> Result<Rencana, PlanError> {
        let tensors = kumpulkan_tensor(model)?;
        let kv = geometri_kv(model, konfigurasi)?;
        let kv_bytes = kv.bytes(konfigurasi.kv_dtype);
        let kv_nama = format!(
            "kv_cache(ctx={},layers={},kv_heads={},head_dim={})",
            kv.ctx, kv.n_layer, kv.n_head_kv, kv.head_dim
        );
        Ok(susun(&tensors, Some((&kv_nama, kv_bytes)), konfigurasi))
    }
}

/// Susun rencana dari daftar tensor ringkas saja (tanpa baris KV). Dipakai unit
/// test untuk menguji aritmetika chunk dan prioritas tanpa file model.
pub fn rencana_dari_tensor(tensors: &[TensorRingkas], konfigurasi: &Konfigurasi) -> Rencana {
    susun(tensors, None, konfigurasi)
}

fn susun(tensors: &[TensorRingkas], kv: Option<(&str, u64)>, konfigurasi: &Konfigurasi) -> Rencana {
    let mut baris: Vec<BarisRencana> = tensors
        .iter()
        .map(|t| BarisRencana {
            nama: t.nama.clone(),
            role: klasifikasi(&t.nama),
            dtype: t.dtype,
            bytes: t.nbytes,
            chunk: chunk_dari(t.nbytes),
            di_vram: false,
            alasan: "belum dialokasikan",
        })
        .collect();
    let mut total_bytes: u64 = tensors.iter().map(|t| t.nbytes).sum();
    if let Some((nama, bytes)) = kv {
        baris.push(BarisRencana {
            nama: nama.to_string(),
            role: ArenaRole::Kv,
            dtype: konfigurasi.kv_dtype.ggml(),
            bytes,
            chunk: chunk_dari(bytes),
            di_vram: false,
            alasan: "kv: cache sesi",
        });
        total_bytes += bytes;
    }
    let mut rencana = Rencana {
        baris,
        ringkasan: Ringkasan {
            total_model_mib: mib(total_bytes),
            vram_mib: 0.0,
            ram_mib: 0.0,
            nvme_mib: 0.0,
            chunk_vram: 0,
            chunk_ram: 0,
            sisa_vram_mib: 0.0,
            muat: false,
        },
    };
    alokasikan(&mut rencana, konfigurasi);
    rencana
}

fn kumpulkan_tensor(model: &GgufSet) -> Result<Vec<TensorRingkas>, PlanError> {
    if model.tensors.is_empty() {
        return Err(PlanError::TanpaTensor);
    }
    Ok(model
        .tensors
        .iter()
        .map(|t| TensorRingkas {
            nama: t.info.name.clone(),
            nbytes: t.info.nbytes(),
            dtype: t.info.dtype,
            layer: indeks_layer(&t.info.name),
        })
        .collect())
}

fn geometri_kv(model: &GgufSet, konf: &Konfigurasi) -> Result<KvGeometri, PlanError> {
    let n_layer = meta_u32(model, "block_count")
        .ok_or_else(|| PlanError::Metadata("<arch>.block_count".to_string()))?;
    let n_head = meta_u32(model, "attention.head_count")
        .ok_or_else(|| PlanError::Metadata("<arch>.attention.head_count".to_string()))?;
    let n_head_kv = meta_u32(model, "attention.head_count_kv").unwrap_or(n_head);
    let embed = meta_u32(model, "embedding_length")
        .ok_or_else(|| PlanError::Metadata("<arch>.embedding_length".to_string()))?;
    let head_dim = meta_u32(model, "attention.key_length")
        .or_else(|| meta_u32(model, "attention.value_length"))
        .unwrap_or_else(|| embed / n_head.max(1));
    if n_head_kv == 0 || head_dim == 0 {
        return Err(PlanError::Metadata(
            "attention.head_count_kv / head_dim bernilai nol".to_string(),
        ));
    }
    Ok(KvGeometri {
        n_layer,
        n_head_kv,
        head_dim,
        ctx: konf.ctx,
    })
}

/// Metadata GGUF berada di namespace arsitektur (`qwen2.block_count`).
fn meta_u32(model: &GgufSet, key: &str) -> Option<u32> {
    if let Some(arch) = model.arch() {
        if let Some(v) = model.u32_of(&format!("{arch}.{key}")) {
            return Some(v);
        }
    }
    model.u32_of(key)
}

/// Jumlah chunk granule 2 MiB untuk `bytes` (ceil).
pub fn chunk_dari(bytes: u64) -> u64 {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(GRANULE_BYTES)
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

/// Indeks lapisan dari nama `blk.N....`; `None` untuk tensor global.
pub fn indeks_layer(nama: &str) -> Option<usize> {
    let sisa = nama.strip_prefix("blk.")?;
    let (idx, _) = sisa.split_once('.')?;
    idx.parse().ok()
}

/// Klasifikasi tensor → [`ArenaRole`].
///
/// `Core` = tensor yang selalu dipakai tiap token: embedding, seluruh norm,
/// proyeksi attention/FFN dense, router MoE, dan kepala output. `Expert` =
/// bobot expert (`*_exps`). `Kv` tidak pernah berasal dari tensor model.
pub fn klasifikasi(nama: &str) -> ArenaRole {
    if nama.contains("_exps") {
        return ArenaRole::Expert;
    }
    ArenaRole::Core
}

/// Alokasikan baris ke VRAM (Core → Kv → Expert), lalu RAM, lalu NVMe.
fn alokasikan(rencana: &mut Rencana, konf: &Konfigurasi) {
    let budget_vram = round_up(
        VRAM_BUDGET_BYTES.saturating_sub(VENDOR_GUARD_BYTES),
        GRANULE_BYTES,
    );
    let budget_ram = (RAM_BUDGET_MIB.saturating_sub(konf.reserve_ram_mib)) * MIB;

    let urutan = [ArenaRole::Core, ArenaRole::Kv, ArenaRole::Expert];
    let mut terpakai_vram: u64 = 0;
    let mut terpakai_ram: u64 = 0;
    let mut nvme: u64 = 0;

    // Putaran 1: VRAM dengan prioritas role.
    for role in urutan {
        for i in 0..rencana.baris.len() {
            if rencana.baris[i].role != role || rencana.baris[i].di_vram {
                continue;
            }
            let wajib_ram = di_luar_gpu_layers(&rencana.baris[i].nama, rencana.baris[i].role, konf);
            let chunk_bytes = rencana.baris[i].chunk * GRANULE_BYTES;
            if !wajib_ram && terpakai_vram + chunk_bytes <= budget_vram {
                rencana.baris[i].di_vram = true;
                rencana.baris[i].alasan = alasan_muat(role);
                terpakai_vram += chunk_bytes;
            } else if wajib_ram {
                rencana.baris[i].alasan = "lapisan di luar --gpu-layers, turun ke RAM";
            } else {
                rencana.baris[i].alasan = "tidak muat: budget Tier 0 habis";
            }
        }
    }

    // Putaran 2: RAM untuk sisa, sisanya NVMe.
    let mut chunk_ram: u64 = 0;
    for b in rencana.baris.iter_mut() {
        if b.di_vram {
            continue;
        }
        let chunk_bytes = b.chunk * GRANULE_BYTES;
        if terpakai_ram + chunk_bytes <= budget_ram {
            terpakai_ram += chunk_bytes;
            chunk_ram += b.chunk;
            if b.alasan == "lapisan di luar --gpu-layers, turun ke RAM" {
                b.alasan = "lapisan di luar --gpu-layers, di RAM";
            } else {
                b.alasan = "tidak muat di VRAM, di RAM (Tier 1)";
            }
        } else {
            nvme += b.bytes;
            b.alasan = "RAM Tier 1 penuh, di NVMe (Tier 2)";
        }
    }

    let chunk_vram: u64 = rencana
        .baris
        .iter()
        .filter(|b| b.di_vram)
        .map(|b| b.chunk)
        .sum();

    rencana.ringkasan.vram_mib = mib(terpakai_vram);
    rencana.ringkasan.ram_mib = mib(terpakai_ram);
    rencana.ringkasan.nvme_mib = mib(nvme);
    rencana.ringkasan.chunk_vram = chunk_vram;
    rencana.ringkasan.chunk_ram = chunk_ram;
    rencana.ringkasan.sisa_vram_mib = mib(budget_vram.saturating_sub(terpakai_vram));
    rencana.ringkasan.muat = nvme == 0 && terpakai_vram <= budget_vram;
}

fn di_luar_gpu_layers(nama: &str, role: ArenaRole, konf: &Konfigurasi) -> bool {
    if role == ArenaRole::Kv {
        return false;
    }
    let Some(batas) = konf.gpu_layers else {
        return false;
    };
    match indeks_layer(nama) {
        Some(l) => l >= batas,
        None => false,
    }
}

fn alasan_muat(role: ArenaRole) -> &'static str {
    match role {
        ArenaRole::Core => "core: selalu dipakai, di VRAM",
        ArenaRole::Kv => "kv: cache sesi, di VRAM",
        ArenaRole::Expert => "expert: muat dalam sisa budget, di VRAM",
    }
}

//! pascal-gguf — parser GGUF minimal tapi ketat (T2.1).
//!
//! Prinsip:
//!  * tidak pernah memuat seluruh berkas: header + metadata dibaca berurutan, data tensor
//!    dibaca on-demand via `read_at` (model 35B bisa 20+ GB, RAM 24 GB dibagi ke KV & swap).
//!  * setiap offset/panjang divalidasi terhadap ukuran berkas — berkas rusak harus gagal
//!    cepat dengan pesan jelas, bukan panic atau baca liar.
//!  * tipe tensor yang tidak dikenal ditolak saat parse, bukan saat inferensi berjalan.

pub mod shard;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated(&'static str),
    BadUtf8,
    UnknownType(u32),
    BadDims(String),
    OutOfRange(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::BadMagic(m) => write!(f, "magic bukan GGUF: {:?}", String::from_utf8_lossy(m)),
            Error::UnsupportedVersion(v) => write!(f, "versi GGUF tidak didukung: {v}"),
            Error::Truncated(what) => write!(f, "berkas terpotong saat membaca {what}"),
            Error::BadUtf8 => write!(f, "string metadata bukan UTF-8"),
            Error::UnknownType(t) => write!(f, "tipe ggml tidak dikenal: {t}"),
            Error::BadDims(n) => write!(f, "dimensi tensor tidak sah: {n}"),
            Error::OutOfRange(n) => write!(f, "di luar jangkauan berkas: {n}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

pub use shard::{GgufSet, TensorRef};

/// Tipe ggml yang kita dukung. `(elemen per blok, byte per blok)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    IQ1M,
    TQ1_0,
    TQ2_0,
    MXFP4,
    I8,
    I16,
    I32,
    I64,
    F64,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            29 => Self::IQ1M,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            30 => Self::BF16,
            other => return Err(Error::UnknownType(other)),
        })
    }

    /// (elemen, byte) per blok.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ3XXS => (256, 98),
            Self::IQ1S => (256, 50),
            Self::IQ4NL => (32, 18),
            Self::IQ3S => (256, 110),
            Self::IQ2S => (256, 82),
            Self::IQ4XS => (256, 136),
            Self::IQ1M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::MXFP4 => (32, 17),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::F64 => (1, 8),
        }
    }

    pub fn is_quant_8bit(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q8K)
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensi seperti di berkas (paling cepat lebih dulu, seperti ggml: ne0, ne1, ...).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub dtype_raw: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn nbytes(&self) -> u64 {
        let (be, bb) = self.dtype.block();
        nbytes_for(self.n_elements(), be, bb)
    }
    /// Nama tanpa indeks layer/expert, mis. `blk.12.ffn_gate_exps.weight` -> `ffn_gate_exps.weight`.
    pub fn suffix(&self) -> &str {
        match self.name.find('.') {
            Some(p) if self.name.starts_with("blk.") => {
                let rest = &self.name[p + 1..];
                match rest.find('.') {
                    Some(q) => &rest[q + 1..],
                    None => rest,
                }
            }
            _ => &self.name,
        }
    }
}

fn nbytes_for(n: u64, block_elems: u64, block_bytes: u64) -> u64 {
    if block_elems == 1 {
        n * block_bytes
    } else {
        (n / block_elems) * block_bytes
    }
}

pub struct Gguf {
    path: PathBuf,
    file: File,
    pub version: u32,
    pub alignment: u64,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_data_offset: u64,
    pub file_size: u64,
}

struct Cursor<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Cursor<R> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.r
            .read_exact(&mut buf)
            .map_err(|_| Error::Truncated("byte"))?;
        self.pos += n as u64;
        Ok(buf)
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 1 << 24 {
            return Err(Error::Truncated("string terlalu panjang"));
        }
        let b = self.take(n as usize)?;
        String::from_utf8(b).map_err(|_| Error::BadUtf8)
    }
}

fn read_value<R: Read>(c: &mut Cursor<R>, ty: u32) -> Result<MetaValue> {
    Ok(match ty {
        0 => MetaValue::U8(c.take(1)?[0]),
        1 => MetaValue::I8(c.take(1)?[0] as i8),
        2 => {
            let b = c.take(2)?;
            MetaValue::U16(u16::from_le_bytes([b[0], b[1]]))
        }
        3 => {
            let b = c.take(2)?;
            MetaValue::I16(i16::from_le_bytes([b[0], b[1]]))
        }
        4 => MetaValue::U32(c.u32()?),
        5 => MetaValue::I32(c.u32()? as i32),
        6 => {
            let b = c.take(4)?;
            MetaValue::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        7 => MetaValue::Bool(c.take(1)?[0] != 0),
        8 => MetaValue::Str(c.string()?),
        9 => {
            let elem_ty = c.u32()?;
            let n = c.u64()?;
            if n > 1 << 26 {
                return Err(Error::Truncated("array metadata terlalu besar"));
            }
            let mut v = Vec::with_capacity(n.min(4096) as usize);
            for _ in 0..n {
                v.push(read_value(c, elem_ty)?);
            }
            MetaValue::Array(v)
        }
        10 => MetaValue::U64(c.u64()?),
        11 => MetaValue::I64(c.u64()? as i64),
        12 => {
            let b = c.take(8)?;
            MetaValue::F64(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        other => return Err(Error::UnknownType(other)),
    })
}

impl Gguf {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_size = file.metadata()?.len();
        let mut c = Cursor {
            r: BufReader::with_capacity(1 << 20, file.try_clone()?),
            pos: 0,
        };

        let magic = c.take(4)?;
        if magic != *b"GGUF" {
            return Err(Error::BadMagic([magic[0], magic[1], magic[2], magic[3]]));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        if n_tensors > 1 << 20 || n_kv > 1 << 20 {
            return Err(Error::Truncated("jumlah tensor/kv tidak masuk akal"));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = read_value(&mut c, ty)?;
            metadata.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims == 0 || n_dims > 8 {
                return Err(Error::BadDims(format!("{name}: n_dims={n_dims}")));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let dtype_raw = c.u32()?;
            let dtype = GgmlType::from_u32(dtype_raw)?;
            let offset = c.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                dtype_raw,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::BadDims(format!("alignment tidak sah: {alignment}")));
        }
        let tensor_data_offset = c.pos.div_ceil(alignment) * alignment;

        for t in &tensors {
            let end = tensor_data_offset + t.offset + t.nbytes();
            if end > file_size {
                return Err(Error::OutOfRange(format!(
                    "{}: butuh sampai {} > ukuran berkas {}",
                    t.name, end, file_size
                )));
            }
            if t.offset % alignment != 0 {
                return Err(Error::OutOfRange(format!(
                    "{}: offset {} tidak selaras {alignment}",
                    t.name, t.offset
                )));
            }
        }

        Ok(Self {
            path,
            file,
            version,
            alignment,
            metadata,
            tensors,
            tensor_data_offset,
            file_size,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Salinan handle berkas untuk pembacaan acak (`pread`) oleh pemanggil.
    pub fn try_clone_file(&self) -> std::io::Result<File> {
        self.file.try_clone()
    }

    /// Offset absolut tensor di dalam berkas (sudah termasuk `tensor_data_offset`).
    pub fn tensor_file_offset(&self, t: &TensorInfo) -> u64 {
        self.tensor_data_offset + t.offset
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn arch(&self) -> Option<&str> {
        self.get("general.architecture").and_then(|v| v.as_str())
    }

    pub fn u32_of(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(|v| v.as_u64()).map(|v| v as u32)
    }

    pub fn f32_of(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f32())
    }

    pub fn str_of(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Total byte data tensor (tidak termasuk header/metadata).
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.nbytes()).sum()
    }

    /// Byte tensor pada posisinya di berkas (tanpa alokasi).
    pub fn read_tensor_into(&self, t: &TensorInfo, dst: &mut [u8]) -> Result<()> {
        let nb = t.nbytes() as usize;
        if dst.len() < nb {
            return Err(Error::OutOfRange(format!(
                "buffer {} < {} byte",
                dst.len(),
                nb
            )));
        }
        let mut f = self.file.try_clone()?;
        f.seek(SeekFrom::Start(self.tensor_data_offset + t.offset))?;
        f.read_exact(&mut dst[..nb])?;
        Ok(())
    }

    pub fn read_tensor(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; t.nbytes() as usize];
        self.read_tensor_into(t, &mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nbytes_quantized() {
        // 4096 x 2048 Q8_0 = 4096*2048/32*34
        assert_eq!(nbytes_for(4096 * 2048, 32, 34), 4096 * 2048 / 32 * 34);
        assert_eq!(nbytes_for(256 * 8, 256, 144), 8 * 144);
        assert_eq!(nbytes_for(10, 1, 4), 40);
    }

    #[test]
    fn suffix_nama_tensor() {
        let t = TensorInfo {
            name: "blk.12.ffn_gate_exps.weight".into(),
            dims: vec![1],
            dtype: GgmlType::F32,
            dtype_raw: 0,
            offset: 0,
        };
        assert_eq!(t.suffix(), "ffn_gate_exps.weight");
        let t2 = TensorInfo {
            name: "token_embd.weight".into(),
            ..t.clone()
        };
        assert_eq!(t2.suffix(), "token_embd.weight");
    }

    #[test]
    fn tipe_tidak_dikenal_ditolak() {
        assert!(matches!(
            GgmlType::from_u32(999),
            Err(Error::UnknownType(999))
        ));
    }
}

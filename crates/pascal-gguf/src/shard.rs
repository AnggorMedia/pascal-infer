//! Dukungan GGUF bershard `model-00001-of-00002.gguf`.
//!
//! Aturan yang kita pakai (mengikuti llama.cpp):
//!  * setiap shard punya header+metadata sendiri; metadata diambil dari shard pertama,
//!  * `split.count` = jumlah shard, `split.no` = indeks 0-based shard itu,
//!  * daftar tensor di shard-shard harus saling lepas (tidak ada nama dobel),
//!  * offset tensor relatif terhadap `tensor_data_offset` shard masing-masing.

use crate::{Error, Gguf, Result, TensorInfo};
use std::path::{Path, PathBuf};

/// Satu tensor beserta shard asalnya.
#[derive(Debug, Clone)]
pub struct TensorRef {
    pub shard: usize,
    pub info: TensorInfo,
}

pub struct GgufSet {
    pub shards: Vec<Gguf>,
    pub tensors: Vec<TensorRef>,
}

/// Pisahkan pola `-00001-of-00002.gguf` → (prefix, nomor, total, sufiks).
fn split_pattern(path: &Path) -> Option<(PathBuf, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let idx = stem.rfind("-of-")?;
    let (left, right) = stem.split_at(idx);
    let total: u32 = right.strip_prefix("-of-")?.parse().ok()?;
    let dash = left.rfind('-')?;
    let no: u32 = left[dash + 1..].parse().ok()?;
    if total == 0 || no == 0 || no > total {
        return None;
    }
    let stem_prefix = &left[..dash];
    let dir = path.parent().unwrap_or(Path::new("."));
    Some((dir.join(stem_prefix), no, total))
}

impl GgufSet {
    /// Buka satu berkas; bila ia bagian dari set bershard, seluruh shard dimuat.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let paths = match split_pattern(path) {
            Some((prefix, _, total)) => {
                let mut v = Vec::with_capacity(total as usize);
                for i in 1..=total {
                    let p = PathBuf::from(format!("{}-{:05}-of-{:05}.gguf", prefix.display(), i, total));
                    if !p.exists() {
                        return Err(Error::OutOfRange(format!("shard hilang: {}", p.display())));
                    }
                    v.push(p);
                }
                v
            }
            None => vec![path.to_path_buf()],
        };

        let mut shards = Vec::with_capacity(paths.len());
        for (i, p) in paths.iter().enumerate() {
            let g = Gguf::open(p)?;
            if let Some(no) = g.u32_of("split.no") {
                if no as usize != i {
                    return Err(Error::OutOfRange(format!(
                        "{}: split.no={} tapi urutan berkas {}",
                        p.display(),
                        no,
                        i
                    )));
                }
            }
            shards.push(g);
        }
        if let Some(count) = shards[0].u32_of("split.count") {
            // Beberapa penulis GGUF menulis split.count=0 untuk berkas
            // tunggal (terukur: qwen2.5-coder-7b-instruct-q4_k_m) — 0
            // berarti "satu shard", bukan nol shard.
            if count > 0 && count as usize != shards.len() {
                return Err(Error::OutOfRange(format!(
                    "split.count={} tapi menemukan {} shard",
                    count,
                    shards.len()
                )));
            }
        }
        for (i, g) in shards.iter().enumerate().skip(1) {
            if g.alignment != shards[0].alignment {
                return Err(Error::OutOfRange(format!("shard {i}: alignment berbeda")));
            }
            // Sebagian konverter hanya menulis metadata arsitektur di shard pertama;
            // yang penting tidak ada konflik bila shard lain memuatnya.
            if let (Some(a), Some(b)) = (g.arch(), shards[0].arch()) {
                if a != b {
                    return Err(Error::OutOfRange(format!("shard {i}: arsitektur berbeda")));
                }
            }
        }

        let mut tensors = Vec::new();
        for (si, g) in shards.iter().enumerate() {
            for t in &g.tensors {
                tensors.push(TensorRef { shard: si, info: t.clone() });
            }
        }
        // Urutan asli dipertahankan (mengikuti urutan layer) — penting untuk memuat bobot
        // secara berurutan ke arena VRAM. Duplikat dideteksi lewat HashSet, bukan sort.
        let mut seen = std::collections::HashSet::with_capacity(tensors.len());
        for t in &tensors {
            if !seen.insert(t.info.name.as_str()) {
                return Err(Error::OutOfRange(format!("tensor dobel: {}", t.info.name)));
            }
        }

        Ok(Self { shards, tensors })
    }

    pub fn is_sharded(&self) -> bool {
        self.shards.len() > 1
    }

    pub fn arch(&self) -> Option<&str> {
        self.shards[0].arch()
    }

    /// Metadata shard pertama (mengikuti aturan shard di atas).
    pub fn get(&self, key: &str) -> Option<&crate::MetaValue> {
        self.shards[0].get(key)
    }

    pub fn u32_of(&self, key: &str) -> Option<u32> {
        self.shards[0].u32_of(key)
    }

    pub fn f32_of(&self, key: &str) -> Option<f32> {
        self.shards[0].f32_of(key)
    }

    pub fn str_of(&self, key: &str) -> Option<&str> {
        self.shards[0].str_of(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorRef> {
        self.tensors.iter().find(|t| t.info.name == name)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.info.nbytes()).sum()
    }

    pub fn file_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.file_size).sum()
    }

    pub fn read_tensor_into(&self, t: &TensorRef, dst: &mut [u8]) -> Result<()> {
        self.shards[t.shard].read_tensor_into(&t.info, dst)
    }

    pub fn read_tensor(&self, t: &TensorRef) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; t.info.nbytes() as usize];
        self.read_tensor_into(t, &mut buf)?;
        Ok(buf)
    }

    /// Handle berkas + offset absolut tensor, untuk pembacaan per-slice
    /// (`pread`) tanpa menyalin keseluruhan tensor ke RAM.
    pub fn tensor_file(&self, t: &TensorRef) -> Result<(std::fs::File, u64)> {
        let g = &self.shards[t.shard];
        Ok((g.try_clone_file()?, g.tensor_file_offset(&t.info)))
    }

    /// Kelompokkan tensor per-layer: `blk.<n>.*` → Some(n), selain itu None.
    pub fn layer_counts(&self) -> Vec<usize> {
        let mut per_layer: std::collections::BTreeMap<usize, usize> = Default::default();
        for t in &self.tensors {
            if let Some(rest) = t.info.name.strip_prefix("blk.") {
                if let Some((n, _)) = rest.split_once('.') {
                    if let Ok(n) = n.parse::<usize>() {
                        *per_layer.entry(n).or_default() += 1;
                    }
                }
            }
        }
        per_layer.into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::split_pattern;
    use std::path::Path;

    #[test]
    fn pola_shard_dikenali() {
        let (p, no, total) =
            split_pattern(Path::new("/m/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")).unwrap();
        assert_eq!(p, Path::new("/m/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"));
        assert_eq!((no, total), (2, 2));
        assert!(split_pattern(Path::new("/m/lfm3-1.7b.gguf")).is_none());
    }
}

//! Alokator blok di atas satu wilayah byte tetap (host `mmap`, atau file `.pskv`).
//!
//! Semua blok disejajarkan ke [`ALIGN_BYTES`] (2 MiB = granule VMM P4000) supaya
//! satu expert selalu menempati granule utuh; ini yang membuat promosi
//! VRAM↔RAM bisa memakai `cuMemMap` per granule tanpa copy parsial.

use crate::galat::StoreError;

/// Alignment blok = granule VMM P4000 (2 MiB).
pub const ALIGN_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct Blok {
    off: u64,
    len: u64,
}

/// Wilayah byte tetap dengan alokator first-fit + penggabungan blok bebas.
pub struct Arena {
    ptr: *mut u8,
    kapasitas: u64,
    bebas: Vec<Blok>,
    terkunci: bool,
    berkas: bool,
}

// `Arena` hanya diakses dari `&mut ExpertStore`; pointer tidak dibagikan lintas
// thread tanpa sinkronisasi.
unsafe impl Send for Arena {}

impl Arena {
    /// Arena host (`mmap` anonim). `kunci == true` mencoba `mlock` seluruh wilayah.
    ///
    /// `mlock` boleh gagal (mis. `RLIMIT_MEMLOCK` kecil): arena tetap dipakai
    /// sebagai buffer host biasa dan kegagalan hanya dicatat di log, karena
    /// Tier 1 tetap benar secara fungsional walau halaman bisa di-swap.
    pub fn host(bytes: u64, kunci: bool) -> Result<Self, StoreError> {
        let bytes = bytes.max(ALIGN_BYTES);
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(StoreError::Memori {
                pesan: format!("mmap {} byte gagal", bytes),
            });
        }
        let mut terkunci = false;
        if kunci {
            let st = unsafe { libc::mlock(ptr, bytes as usize) };
            if st == 0 {
                terkunci = true;
            } else {
                log::warn!(
                    "ExpertStore: mlock {} MiB gagal (errno {}), Tier 1 tetap dipakai sebagai buffer host",
                    bytes / (1024 * 1024),
                    std::io::Error::last_os_error()
                );
            }
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            kapasitas: bytes,
            bebas: vec![Blok { off: 0, len: bytes }],
            terkunci,
            berkas: false,
        })
    }

    /// Arena di atas file `.pskv` yang di-`mmap` `MAP_SHARED`.
    pub fn berkas(path: &std::path::Path, bytes: u64) -> Result<Self, StoreError> {
        let bytes = bytes.max(ALIGN_BYTES);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| StoreError::Nvme {
                pesan: format!("buat direktori {}: {e}", dir.display()),
            })?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|e| StoreError::Nvme {
                pesan: format!("buka {}: {e}", path.display()),
            })?;
        file.set_len(bytes).map_err(|e| StoreError::Nvme {
            pesan: format!("set_len {}: {e}", path.display()),
        })?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                std::os::unix::io::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(StoreError::Nvme {
                pesan: format!("mmap {} gagal", path.display()),
            });
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            kapasitas: bytes,
            bebas: vec![Blok { off: 0, len: bytes }],
            terkunci: false,
            berkas: true,
        })
    }

    /// Kapasitas total (byte).
    pub fn kapasitas(&self) -> u64 {
        self.kapasitas
    }

    /// Apakah wilayah ini benar-benar terkunci di RAM (`mlock` sukses).
    pub fn terkunci(&self) -> bool {
        self.terkunci
    }

    /// Apakah wilayah ini di-`mmap` dari file `.pskv`.
    pub fn berbasis_berkas(&self) -> bool {
        self.berkas
    }

    /// Total byte yang sedang dialokasikan.
    pub fn terpakai(&self) -> u64 {
        self.kapasitas - self.bebas.iter().map(|b| b.len).sum::<u64>()
    }

    /// Byte yang masih bebas.
    pub fn tersisa(&self) -> u64 {
        self.bebas.iter().map(|b| b.len).sum()
    }

    /// Alokasikan blok `bytes` (dibulatkan ke atas ke [`ALIGN_BYTES`]).
    pub fn alokasi(&mut self, bytes: u64) -> Option<u64> {
        let butuh = bulatkan(bytes)?;
        let mut pilih = None;
        for (i, b) in self.bebas.iter().enumerate() {
            if b.len >= butuh {
                pilih = Some(i);
                break;
            }
        }
        let i = pilih?;
        let off = self.bebas[i].off;
        if self.bebas[i].len == butuh {
            self.bebas.remove(i);
        } else {
            self.bebas[i].off += butuh;
            self.bebas[i].len -= butuh;
        }
        Some(off)
    }

    /// Kembalikan blok `off..off+bytes` ke daftar bebas (digabung bila bersebelahan).
    pub fn lepas(&mut self, off: u64, bytes: u64) {
        let len = match bulatkan(bytes) {
            Some(v) => v,
            None => return,
        };
        let pos = self
            .bebas
            .iter()
            .position(|b| b.off > off)
            .unwrap_or(self.bebas.len());
        self.bebas.insert(pos, Blok { off, len });
        // Gabung dengan blok sesudah lalu sebelumnya.
        let mut i = 0;
        while i + 1 < self.bebas.len() {
            if self.bebas[i].off + self.bebas[i].len >= self.bebas[i + 1].off {
                let lanjut = self.bebas.remove(i + 1);
                let akhir = (self.bebas[i].off + self.bebas[i].len).max(lanjut.off + lanjut.len);
                self.bebas[i].len = akhir - self.bebas[i].off;
            } else {
                i += 1;
            }
        }
    }

    /// Pointer mentah ke awal blok (0 bila arena tidak aktif).
    pub fn ptr_pada(&self, off: u64) -> u64 {
        self.ptr as u64 + off
    }

    /// Tulis byte `isi` ke blok mulai `off`.
    pub fn tulis(&mut self, off: u64, isi: &[u8]) -> Result<(), StoreError> {
        if off + isi.len() as u64 > self.kapasitas {
            return Err(StoreError::Memori {
                pesan: "tulis melewati kapasitas arena".to_string(),
            });
        }
        unsafe {
            std::ptr::copy_nonoverlapping(isi.as_ptr(), self.ptr.add(off as usize), isi.len());
        }
        Ok(())
    }

    /// Baca blok menjadi `Vec`.
    pub fn baca(&self, off: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        if len == 0 || off + len as u64 > self.kapasitas {
            return out;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(off as usize), out.as_mut_ptr(), len);
        }
        out
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if self.terkunci {
            unsafe {
                libc::munlock(self.ptr as *const libc::c_void, self.kapasitas as usize);
            }
        }
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.kapasitas as usize);
        }
        self.ptr = std::ptr::null_mut();
    }
}

fn bulatkan(bytes: u64) -> Option<u64> {
    if bytes == 0 {
        return None;
    }
    Some(bytes.div_ceil(ALIGN_BYTES) * ALIGN_BYTES)
}

#[cfg(test)]
mod uji {
    use super::*;

    #[test]
    fn alokasi_lepas_dan_gabung() {
        let mut a = Arena::host(3 * ALIGN_BYTES, false).unwrap();
        let x = a.alokasi(ALIGN_BYTES).unwrap();
        let y = a.alokasi(ALIGN_BYTES).unwrap();
        assert_eq!(x, 0);
        assert_eq!(y, ALIGN_BYTES);
        a.lepas(x, ALIGN_BYTES);
        a.lepas(y, ALIGN_BYTES);
        assert_eq!(a.tersisa(), a.kapasitas());
        // Setelah digabung, blok besar muat lagi di offset 0.
        let z = a.alokasi(3 * ALIGN_BYTES).unwrap();
        assert_eq!(z, 0);
    }

    #[test]
    fn blok_dibulatkan_ke_granule() {
        let mut a = Arena::host(2 * ALIGN_BYTES, false).unwrap();
        let off = a.alokasi(1).unwrap();
        assert_eq!(off, 0);
        assert!(a.alokasi(ALIGN_BYTES + 1).is_none());
    }
}

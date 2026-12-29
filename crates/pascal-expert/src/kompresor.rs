//! Kompresor blok untuk Tier 2 (zram).
//!
//! Memakai **zstd** dari pustaka sistem (`libzstd.so.1`) lewat `dlopen`, bukan
//! crate `zstd`: crate itu menarik `jobserver` yang butuh rustc 1.85 sementara
//! rustc di CT 102 = 1.83.0, dan itu akan mengubah `Cargo.lock` root yang
//! dipakai bersama crate lain. Dengan `dlopen` tidak ada dependensi build baru.
//!
//! Bila `libzstd.so.1` tidak tersedia, kompresor jatuh ke mode *mentah*
//! (rasio 1:1) dan tetap benar secara fungsional; rasio dilaporkan di
//! `Statistik.rasio_zram`.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr};
use std::sync::OnceLock;

/// Level kompresi zstd yang dipakai Tier 2. Level 3 = kompromi bawaan zstd:
/// pada data bobot terkuantisasi rasio hanya naik tipis di level lebih tinggi
/// sementara biaya CPU naik tajam, dan Tier 2 terikat CPU (bukan disk).
const LEVEL_ZSTD: c_int = 3;

type FnCompressBound = unsafe extern "C" fn(c_ulong) -> c_ulong;
type FnCompress =
    unsafe extern "C" fn(*mut c_void, c_ulong, *const c_void, c_ulong, c_int) -> c_ulong;
type FnDecompress = unsafe extern "C" fn(*mut c_void, c_ulong, *const c_void, c_ulong) -> c_ulong;
type FnIsError = unsafe extern "C" fn(c_ulong) -> c_uint;
type FnErrName = unsafe extern "C" fn(c_ulong) -> *const c_char;

/// Penanda satu byte di awal blob zram.
const TANDA_MENTAH: u8 = 0;
/// Penanda blob terkompresi zstd.
const TANDA_ZSTD: u8 = 1;

struct Zstd {
    compress_bound: FnCompressBound,
    compress: FnCompress,
    decompress: FnDecompress,
    is_error: FnIsError,
    err_name: FnErrName,
    // Handle dlopen dibiarkan terbuka selama proses hidup; tidak di-dlclose
    // karena tidak ada urutan aman untuk menutupnya di tengah pemakaian.
    _handle: *mut c_void,
}

// Pointer fungsi dari dlopen valid untuk seluruh umur proses.
unsafe impl Send for Zstd {}
unsafe impl Sync for Zstd {}

impl Zstd {
    fn buka() -> Option<Self> {
        unsafe {
            let nama = CStr::from_bytes_with_nul(b"libzstd.so.1\0").ok()?;
            let handle = libc::dlopen(nama.as_ptr(), libc::RTLD_NOW);
            if handle.is_null() {
                return None;
            }
            let sim = |n: &[u8]| -> *mut c_void {
                let c = CStr::from_bytes_with_nul(n).ok();
                match c {
                    Some(c) => libc::dlsym(handle, c.as_ptr()),
                    None => std::ptr::null_mut(),
                }
            };
            let compress_bound = sim(b"ZSTD_compressBound\0");
            let compress = sim(b"ZSTD_compress\0");
            let decompress = sim(b"ZSTD_decompress\0");
            let is_error = sim(b"ZSTD_isError\0");
            let err_name = sim(b"ZSTD_getErrorName\0");
            if compress_bound.is_null()
                || compress.is_null()
                || decompress.is_null()
                || is_error.is_null()
                || err_name.is_null()
            {
                libc::dlclose(handle);
                return None;
            }
            Some(Self {
                compress_bound: std::mem::transmute::<*mut c_void, FnCompressBound>(compress_bound),
                compress: std::mem::transmute::<*mut c_void, FnCompress>(compress),
                decompress: std::mem::transmute::<*mut c_void, FnDecompress>(decompress),
                is_error: std::mem::transmute::<*mut c_void, FnIsError>(is_error),
                err_name: std::mem::transmute::<*mut c_void, FnErrName>(err_name),
                _handle: handle,
            })
        }
    }

    fn nama_galat(&self, kode: c_ulong) -> String {
        unsafe {
            let p = (self.err_name)(kode);
            if p.is_null() {
                return format!("kode zstd {kode}");
            }
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn zstd_global() -> Option<&'static Zstd> {
    static Z: OnceLock<Option<Zstd>> = OnceLock::new();
    Z.get_or_init(Zstd::buka).as_ref()
}

/// Apakah zstd sistem terdeteksi (dipakai `uji_tiering` untuk laporan).
pub fn zstd_tersedia() -> bool {
    zstd_global().is_some()
}

/// Kompres `isi` menjadi blob zram (diawali penanda satu byte).
///
/// Blob **selalu** mengandung data yang bisa diuraikan [`urai`], termasuk saat
/// kompresi tidak menguntungkan (maka disimpan mentah) — Tier 2 tidak boleh
/// memperbesar pemakaian fisik tanpa batas.
pub fn kompres(isi: &[u8]) -> Result<Vec<u8>, String> {
    let Some(z) = zstd_global() else {
        let mut out = Vec::with_capacity(isi.len() + 1);
        out.push(TANDA_MENTAH);
        out.extend_from_slice(isi);
        return Ok(out);
    };
    unsafe {
        let batas = (z.compress_bound)(isi.len() as c_ulong) as usize;
        let mut buf = vec![0u8; batas + 1];
        buf[1] = 0;
        let n = (z.compress)(
            buf.as_mut_ptr().add(1) as *mut c_void,
            batas as c_ulong,
            isi.as_ptr() as *const c_void,
            isi.len() as c_ulong,
            LEVEL_ZSTD,
        );
        if (z.is_error)(n) != 0 {
            return Err(format!("zstd compress: {}", z.nama_galat(n)));
        }
        let n = n as usize;
        if 1 + n >= 1 + isi.len() {
            // Tidak menguntungkan: simpan mentah.
            let mut out = Vec::with_capacity(isi.len() + 1);
            out.push(TANDA_MENTAH);
            out.extend_from_slice(isi);
            return Ok(out);
        }
        buf.truncate(1 + n);
        buf[0] = TANDA_ZSTD;
        Ok(buf)
    }
}

/// Urai blob dari [`kompres`] menjadi `ukuran` byte asli.
pub fn urai(blob: &[u8], ukuran: usize) -> Result<Vec<u8>, String> {
    let (&tanda, badan) = match blob.split_first() {
        Some(v) => v,
        None => return Err("blob zram kosong".to_string()),
    };
    match tanda {
        TANDA_MENTAH => {
            if badan.len() < ukuran {
                return Err(format!(
                    "blob mentah {} byte < ukuran asli {} byte",
                    badan.len(),
                    ukuran
                ));
            }
            Ok(badan[..ukuran].to_vec())
        }
        TANDA_ZSTD => {
            let z = zstd_global().ok_or_else(|| "zstd tidak tersedia saat urai".to_string())?;
            let mut out = vec![0u8; ukuran];
            let n = unsafe {
                (z.decompress)(
                    out.as_mut_ptr() as *mut c_void,
                    ukuran as c_ulong,
                    badan.as_ptr() as *const c_void,
                    badan.len() as c_ulong,
                )
            };
            if unsafe { (z.is_error)(n) } != 0 {
                return Err(format!("zstd decompress: {}", z.nama_galat(n)));
            }
            if n as usize != ukuran {
                return Err(format!("zstd decompress {} byte != {ukuran}", n));
            }
            Ok(out)
        }
        lain => Err(format!("penanda blob zram tidak dikenal: {lain}")),
    }
}

#[cfg(test)]
mod uji {
    use super::*;

    fn contoh(n: usize) -> Vec<u8> {
        // Data menyerupai bobot terkuantisasi: nilai kecil berulang.
        (0..n).map(|i| ((i / 7) % 13) as u8).collect()
    }

    #[test]
    fn bolak_balik_data_terkompresi() {
        let asli = contoh(64 * 1024);
        let blob = kompres(&asli).unwrap();
        let lagi = urai(&blob, asli.len()).unwrap();
        assert_eq!(asli, lagi);
        assert_eq!(blob[0], TANDA_ZSTD, "data berulang harus terkompresi zstd");
        assert!(blob.len() < asli.len() / 4);
    }

    #[test]
    fn bolak_balik_data_acak_tetap_benar() {
        let mut asli = vec![0u8; 4096];
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        for b in asli.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s >> 24) as u8;
        }
        let blob = kompres(&asli).unwrap();
        assert_eq!(urai(&blob, asli.len()).unwrap(), asli);
    }
}

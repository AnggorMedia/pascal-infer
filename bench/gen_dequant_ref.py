#!/usr/bin/env python3
"""Tulis dump dequantisasi acuan memakai gguf-py (referensi paritas pascal-quant).

Dua kelompok dump dihasilkan:

1. **Blok sintetis** untuk semua tipe yang didukung `pascal-quant`. Model
   Q4_K_M tidak memuat Q4_0/Q5_0/Q8_0/BF16/Q8_K, jadi tipe tersebut hanya bisa
   diuji lewat blok buatan yang deterministik.
2. **Prefix blok tensor nyata** dari model GGUF (Q4_K, Q6_K, dst.) supaya
   terbukti cocok pada data produksi, bukan hanya data buatan.

Setiap entri menghasilkan `<dasar>.raw` (byte blok apa adanya) dan
`<dasar>.f32` (hasil dequantisasi gguf-py). `manifest.tsv` merekam metadatanya
sehingga test Rust dapat membacanya tanpa dependensi numpy.
"""

import argparse
import pathlib
import sys

import numpy as np
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize

# Kunci `GGML_QUANT_SIZES` adalah anggota enum, bukan string.
UKURAN = {t.name: ukuran for t, ukuran in GGML_QUANT_SIZES.items()}

# Tipe yang diuji memakai blok sintetis (seluruh tipe yang didukung crate).
TIPE_SINTETIS = [
    "F32",
    "F16",
    "BF16",
    "Q4_0",
    "Q5_0",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "IQ2_S",
    "IQ3_S",
    "IQ4_XS",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_K",
]

# Tipe tensor nyata yang diambil dari model, urut prioritas.
PRIORITAS = [
    "Q4_K",
    "Q6_K",
    "Q5_K",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "IQ2_S",
    "IQ3_S",
    "IQ4_XS",
    "Q5_0",
    "Q4_0",
    "Q8_K",
    "F16",
    "BF16",
]

# Letak field skala di dalam satu blok, supaya blok sintetis tidak berisi
# f16 acak yang bisa menjadi NaN/inf dan merusak cosine similarity.
SKALA = {
    "Q4_0": [(0, 2)],
    "Q5_0": [(0, 2)],
    "Q8_0": [(0, 2)],
    "Q2_K": [(80, 2), (82, 2)],
    "Q3_K": [(108, 2)],
    "IQ2_S": [(0, 2)],
    "IQ3_S": [(0, 2)],
    "IQ4_XS": [(0, 2)],
    "Q4_K": [(0, 2), (2, 2)],
    "Q5_K": [(0, 2), (2, 2)],
    "Q6_K": [(208, 2)],
    "Q8_K": [(0, 4)],
}

SKALA_F16 = np.float16(0.0625).tobytes()
SKALA_F32 = np.float32(0.0625).tobytes()

HEADER = ["tipe", "nama", "blok_elemen", "blok_byte", "blok", "elemen", "dasar"]


def dequant_manual(blok: np.ndarray, tipe: str) -> np.ndarray:
    """Cadangan untuk tipe yang belum diimplementasikan gguf-py."""
    if tipe == "Q8_K":
        d = np.frombuffer(blok[:4].tobytes(), dtype=np.float32)[0]
        qs = np.frombuffer(blok[4:260].tobytes(), dtype=np.int8).astype(np.float32)
        return d * qs
    if tipe == "BF16":
        return (blok.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise NotImplementedError(f"dequant manual untuk {tipe} belum ada")


def dequant(blok: np.ndarray, tipe: str) -> np.ndarray:
    """Dequantisasi satu deret blok; pakai gguf-py, fallback ke dequant_manual."""
    blok = np.ascontiguousarray(blok, dtype=np.uint8)
    try:
        hasil = dequantize(blok, GGMLQuantizationType[tipe])
    except (NotImplementedError, KeyError, ValueError):
        hasil = dequant_manual(blok, tipe)
    return np.asarray(hasil, dtype=np.float32)


def blok_sintetis(tipe: str, n_blok: int, rng: np.random.Generator) -> np.ndarray:
    """Bangun byte blok sintetis deterministik untuk satu tipe."""
    blok_elemen, blok_byte = UKURAN[tipe]
    n = n_blok * blok_elemen
    if tipe == "F32":
        return np.frombuffer(rng.uniform(-1.0, 1.0, n).astype(np.float32).tobytes(), np.uint8)
    if tipe == "F16":
        return np.frombuffer(rng.uniform(-1.0, 1.0, n).astype(np.float16).tobytes(), np.uint8)
    if tipe == "BF16":
        f32 = rng.uniform(-1.0, 1.0, n).astype(np.float32)
        return np.frombuffer((f32.view(np.uint32) >> 16).astype(np.uint16).tobytes(), np.uint8)

    mentah = bytearray(rng.integers(0, 256, n_blok * blok_byte, dtype=np.uint8).tobytes())
    for b in range(n_blok):
        for offset, lebar in SKALA[tipe]:
            pos = b * blok_byte + offset
            mentah[pos : pos + lebar] = SKALA_F16 if lebar == 2 else SKALA_F32
    return np.frombuffer(bytes(mentah), dtype=np.uint8)


def tulis_dump(
    dir_keluar: pathlib.Path,
    tipe: str,
    nama: str,
    dasar: str,
    blok: np.ndarray,
    n_blok: int,
    baris: list,
) -> None:
    """Tulis satu entri: `.raw`, `.f32`, dan satu baris manifest."""
    blok_elemen, blok_byte = UKURAN[tipe]
    blok = np.ascontiguousarray(blok, dtype=np.uint8)
    f32 = dequant(blok, tipe)
    elemen = min(n_blok * blok_elemen, f32.size)
    blok = blok[: n_blok * blok_byte]

    (dir_keluar / f"{dasar}.raw").write_bytes(blok.tobytes())
    f32[:elemen].tofile(dir_keluar / f"{dasar}.f32")
    baris.append([tipe, nama, str(blok_elemen), str(blok_byte), str(n_blok), str(elemen), dasar])
    print(f" {tipe:>5} {nama:<44} blok={n_blok:<4} elemen={elemen}", file=sys.stderr)


def prefix_tensor(tensor, n_byte: int) -> np.ndarray:
    """Ambil prefix kontigu dari tensor tanpa menyalin seluruh isinya."""
    data = tensor.data
    byte_per_baris = data.shape[1] if data.ndim == 2 else data.dtype.itemsize
    baris = min(data.shape[0] if data.ndim == 2 else 1, (n_byte + byte_per_baris - 1) // byte_per_baris)
    potongan = data[:baris] if data.ndim == 2 else data
    return np.ascontiguousarray(potongan).reshape(-1).view(np.uint8)[:n_byte]


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="dump acuan dequantisasi gguf-py")
    p.add_argument("model", type=pathlib.Path, help="berkas GGUF sumber")
    p.add_argument("keluaran", type=pathlib.Path, help="direktori dump")
    p.add_argument("--blok", type=int, default=8, help="jumlah blok per entri (default 8)")
    args = p.parse_args(argv)

    if not args.model.is_file():
        print(f"model tidak ditemukan: {args.model}", file=sys.stderr)
        return 2
    args.keluaran.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20251221)
    baris: list = []

    print("blok sintetis:", file=sys.stderr)
    for tipe in TIPE_SINTETIS:
        tulis_dump(
            args.keluaran,
            tipe,
            f"sintetis_{tipe}",
            f"sintetis_{tipe}",
            blok_sintetis(tipe, args.blok, rng),
            args.blok,
            baris,
        )

    print("tensor nyata:", file=sys.stderr)
    reader = GGUFReader(str(args.model))
    terpilih: dict = {}
    for tensor in reader.tensors:
        nama_tipe = tensor.tensor_type.name
        if nama_tipe in PRIORITAS and nama_tipe not in terpilih:
            terpilih[nama_tipe] = tensor

    for nama_tipe in PRIORITAS:
        tensor = terpilih.get(nama_tipe)
        if tensor is None:
            continue
        blok_elemen, blok_byte = UKURAN[nama_tipe]
        n_byte = args.blok * blok_byte
        if tensor.n_bytes < n_byte:
            continue
        tulis_dump(
            args.keluaran,
            nama_tipe,
            tensor.name,
            tensor.name.replace("/", "_"),
            prefix_tensor(tensor, n_byte),
            args.blok,
            baris,
        )

    with (args.keluaran / "manifest.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join(HEADER) + "\n")
        for b in baris:
            f.write("\t".join(b) + "\n")

    print(f"selesai: {len(baris)} entri di {args.keluaran}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

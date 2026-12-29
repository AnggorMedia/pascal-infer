#!/usr/bin/env python3
"""Paritas logits pascal-models vs llama.cpp (T3.1).

Membandingkan dua berkas `.f32` mentah berisi logits token terakhir setelah
prefill, lalu mencetak cosine similarity, max_abs_err, dan argmax keduanya.

Contoh:
    python3 scripts/paritas_logits.py bench/out/logits_pascal_1.5b.f32 \
                                    bench/out/logits_ref_1.5b.f32
"""

import sys

import numpy as np


def load(path: str) -> np.ndarray:
    v = np.fromfile(path, dtype=np.float32)
    if v.size == 0:
        raise SystemExit(f"berkas kosong: {path}")
    return v


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    a = load(argv[1])  # pascal
    b = load(argv[2])  # llama.cpp
    if a.size != b.size:
        raise SystemExit(f"ukuran beda: pascal={a.size} ref={b.size}")

    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    cos = float(np.dot(a64, b64) / denom) if denom > 0 else 0.0
    diff = np.abs(a64 - b64)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    # korelasi Pearson pada nilai logits (skala bebas).
    corr = float(np.corrcoef(a64, b64)[0, 1])
    argmax_a = int(np.argmax(a))
    argmax_b = int(np.argmax(b))

    print(f"pascal   : {argv[1]}  n={a.size}")
    print(f"referensi: {argv[2]}  n={b.size}")
    print(f"cosine   : {cos:.9f}")
    print(f"pearson  : {corr:.9f}")
    print(f"max_abs  : {max_abs:.6f}")
    print(f"mean_abs : {mean_abs:.6f}")
    print(f"argmax   : pascal={argmax_a} ref={argmax_b} {'SAMA' if argmax_a == argmax_b else 'BEDA'}")
    print(f"DoD      : cosine > 0.999 -> {'LULUS' if cos > 0.999 else 'GAGAL'}")
    return 0 if cos > 0.999 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

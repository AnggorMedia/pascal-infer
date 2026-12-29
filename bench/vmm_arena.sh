#!/usr/bin/env bash
# Bench `VmmArena` (T3.2) di GPU CT 102 — Quadro P4000, sm_61, driver CUDA 12.4.
#
# Pemakaian:
#   ./bench/vmm_arena.sh            # default 128 chunk (256 MiB)
#   CHUNKS=512 ./bench/vmm_arena.sh # 512 chunk (1 GiB)
#
# Keluaran:
#   * tabel markdown (reserve/commit/unmap per chunk 2 MiB + throughput tulis-baca)
#     yang siap ditempel ke bench/RESULTS.md
#   * salinan mentah di /tmp/vmm_arena_bench.log
#
# Catatan: jalankan saat GPU idle (cek `nvidia-smi`), karena angka throughput
# dipengaruhi beban Open WebUI/llama-swap di CT 102 yang sama.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHUNKS="${CHUNKS:-128}"
LOG="${LOG:-/tmp/vmm_arena_bench.log}"

export PATH=/root/.cargo/bin:$PATH

echo "== VmmArena bench: ${CHUNKS} chunk =="
echo "-- GPU sebelum bench --"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free \
  --format=csv,noheader

cd "$REPO"
cargo run --release -p pascal-mem --example vmm_bench -- --chunks "$CHUNKS" 2>&1 | tee "$LOG"

echo
echo "-- GPU sesudah bench (VRAM harus kembali) --"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
echo "Log mentah: $LOG"

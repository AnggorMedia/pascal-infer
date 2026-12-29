#!/usr/bin/env bash
# scripts/gate1.sh — GATE-1 (Fase 1): kernel library + FFI terbukti benar dan bersih.
#
# Kriteria (docs/06 §3):
#   1. parity --all semua PASS, exit 0
#   2. jumlah simbol `pascal_*` yang diekspor >= jumlah deklarasi di header (tidak ada yang lupa diimplementasi)
#   3. tidak ada instruksi tensor core di SASS (sm_61 tidak punya; kalau muncul berarti PTX salah target)
#   4. tidak ada warning sm_61 deprecated saat kompilasi
#   5. throughput quantize aktivasi Q8_1 >= 30 GB/s
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

BUILD_LOG=$(mktemp)
PARITY_LOG=$(mktemp)
fail=0

echo "== GATE-1 =="
cmake -S kernels -B kernels/build -GNinja -DCMAKE_BUILD_TYPE=Release >/dev/null || { echo "cmake gagal"; exit 1; }
if ! ninja -C kernels/build >"$BUILD_LOG" 2>&1; then
    echo "BUILD   FAIL"; tail -20 "$BUILD_LOG"; exit 1
fi
echo "BUILD   PASS"

decl=$(grep -cE '^PascalStatus pascal_' kernels/include/pascal_sm61.h)
syms=$(nm -D kernels/build/libpascal_sm61.so | grep -c ' T pascal_')
if [ "$syms" -ge "$decl" ]; then
    echo "SIMBOL  PASS  ($syms diekspor / $decl dideklarasikan)"
else
    echo "SIMBOL  FAIL  ($syms diekspor / $decl dideklarasikan)"; fail=1
fi

tc=$(cuobjdump -sass kernels/build/libpascal_sm61.so 2>/dev/null | grep -cE '\b(HMMA|IMMA|BMMA)\b|mma\.sync')
if [ "$tc" -eq 0 ]; then echo "SASS    PASS  (tidak ada tensor core)"; else echo "SASS    FAIL  ($tc instruksi tensor core)"; fail=1; fi

dep=$(grep -ci 'deprecated' "$BUILD_LOG")
if [ "$dep" -eq 0 ]; then echo "WARNING PASS  (tidak ada sm_61 deprecated)"; else echo "WARNING FAIL  ($dep baris deprecated)"; fail=1; fi

if ./kernels/build/parity --all >"$PARITY_LOG" 2>&1; then
    passed=$(grep -c 'PASS' "$PARITY_LOG")
    echo "PARITY  PASS  ($passed uji)"
else
    echo "PARITY  FAIL"; grep 'FAIL' "$PARITY_LOG" | head -10; fail=1
fi

qps=$(./kernels/build/bench_qact | awk '/quantize_act_q8_1/ {print $4}')
if awk "BEGIN{exit !($qps >= 30)}"; then
    echo "QACT    PASS  ($qps GB/s >= 30)"
else
    echo "QACT    FAIL  ($qps GB/s < 30)"; fail=1
fi

echo "== $([ $fail -eq 0 ] && echo 'GATE-1 LULUS' || echo 'GATE-1 GAGAL') =="
rm -f "$BUILD_LOG" "$PARITY_LOG"
exit $fail

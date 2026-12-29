# AGENTS.md — Builder Guide & Guardrails for `pascal-infer`

This guide is for AI coding agents / engineers implementing
**`pascal-infer`** on the reference host (a Quadro P4000 `sm_61` machine
running production AI services in LXC containers). Read all rules before
writing code, compiling CUDA kernels, or touching the GPU.

---

## 1. Production Safety Rules (Hard Constraints)

The reference host is a **live production machine** serving real users
(gateway in front, multiple inference backends). Treat it that way:

1. **Do Not Disturb Running Production Services**
   - Do not stop, reconfigure, or delete unrelated production containers
     or services. Inventory them with `docker ps` / `systemctl list-units`
     before touching anything.
   - Do not edit the production gateway/router configuration until the
     relevant rollout phase gate has passed and the owner has approved.
     Always take a timestamped backup first and keep a tested rollback.
2. **Borrowing the GPU for Benchmarks / Tests**
   - Always check `nvidia-smi` before any GPU test.
   - If VRAM is held by an idle model on the incumbent stack, free it
     politely through its API (e.g. model unload endpoint), then confirm
     `Memory-Usage` is back to ~0 MiB.
   - If production requests are in flight, wait for them to finish.
     After your test, stop your staging process so VRAM returns to 0 MiB.
3. **Staging Port**
   - Use a dedicated staging bind (reference: `127.0.0.1:18100`) for all
     development, HTTP tests, and benchmarks. Enumerate already-used
     ports on your host first; never squat on production ports.
4. **Model Files Are Read-Only**
   - Treat all GGUF model files as read-only (`O_RDONLY` + `mmap`
     `MAP_PRIVATE`). Never modify or move production model files.

---

## 2. Thirteen Verified Environment Traps (Pascal `sm_61` Host)

These are measured on the reference machine. Ignoring any of them causes
build failures, `SIGILL`, CUDA driver errors, or OOM:

### Trap 1 — Dual `libcuda.so` & Bad `RUNPATH` (Debian)
The host may carry two `libcuda.so` builds: the real one matching the
host kernel module, and an old Debian stub (e.g. 550.x) that causes the
fatal `system has unsupported display driver / cuda driver combination`.
- Never link `rpath` to the stub directory. Force
  `-Wl,-rpath,/usr/lib/x86_64-linux-gnu` (or `patchelf --set-rpath ...`).
- Always set `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` (your distro's
  real driver path first) in test runners, unit files, and Dockerfiles.

### Trap 2 — CUDA 13 Dropped `sm_61` (Need CUDA 12.x)
`nvidia-smi` may report a newer CUDA *driver* capability, but toolkit
13.x no longer compiles `compute_61`/`sm_61`.
- Build all `.cu` code with **CUDA 12.4 or 12.9** and
  `-gencode arch=compute_61,code=sm_61`.

### Trap 3 — VMM on Pascal `sm_61`: AVAILABLE, but Probe at Runtime
Re-probing on the reference P4000 (driver 580, CUDA 12.4, `cuInit` first)
contradicts older notes that claimed VMM unsupported:
`cuDeviceGetAttribute(VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) -> 1`,
2 MiB minimum granularity, reserve/create/map/set-access all succeed,
**including aliasing one handle at two VAs** (used for prefix sharing).
- Tier 0 therefore uses a **VMM Elastic Arena** (2 MiB chunks,
  `cuMemAddressReserve` one large VA window): grow/shrink KV per 2 MiB,
  COW-share prefix pages between sessions, truly release physical pages.
- `pascal-inferd` **always probes at startup** and falls back to a
  `cudaMalloc` slab allocator (128 MiB slabs + indirection table) with no
  kernel changes (kernels always receive `uint64_t` device VA).
- Only `CU_MEM_ALLOCATION_TYPE_PINNED` + `CU_MEM_LOCATION_TYPE_DEVICE`
  is verified on GP104. Do not assume NUMA/compression/fabric handles.

### Trap 4 — GP104 (`sm_61`) Compute: No Tensor Cores, No BF16, FP16 1:64
Unlike Tesla P100 (`sm_60`), the P4000 has FP16 throughput of 1/64× FP32,
no `mma.sync`/`wmma`, no hardware BF16.
- **Never** use `cublasHgemm`, `mma.sync`, `ldmatrix`, `__grid_constant__`.
- Use the two fast paths: (1) **`__dp4a`** INT8 dot-product (~21 TOPS)
  for decode/micro-batch reading quantized weights against `Q8_1`
  activations; (2) **wide dequantize + `cublasSgemm`** FP32 for prefill.

### Trap 5 — Host CPU: AVX2 + FMA Only (No AVX-512 / AVX-VNNI)
Compiling CPU expert-tail kernels with `-mavx512f`/`-mavxvnni` dies with
`SIGILL`. Use exactly `-O3 -march=skylake` or `-O3 -mavx2 -mfma -mf16c -mbmi2`.
Read effective cores via `sched_getaffinity`, not just
`sysconf(_SC_NPROCESSORS_CONF)` (container CPU allocations vary).

### Trap 6 — Unprivileged LXC Constraints
Inside an unprivileged container the host kernel knobs are read-only:
`memlock` may be unlimited (verify), but `/proc/sys/vm/swappiness`,
zram and THP sysctls cannot be written. Engine startup must **never
panic** on failed writes to `/proc/sys` or `/sys`; Tier 2/3 offload
work purely in userspace inside the container.

### Trap 7 — MTP / Speculative Drafting Hurts on P4000
Measured: drafting dropped decode from 37.3 → 26.3 tok/s on a 35B-A3B MoE
(low acceptance, verification traffic burns GDDR5 bandwidth on a
non-Tensor-Core GPU). Default `speculative_draft = false` on `sm_61`.

### Trap 8 — `cudaDeviceSetLimit(cudaLimitStackSize, 64 KiB)` Costs 1872 MiB
Measured on P4000: free VRAM 8024 MiB → 6152 MiB after the call (per-SM
stack allocation). **Never call it.** Also pin cuBLAS workspace
explicitly (64 MiB); `cublasCreate` alone measured 12 MiB on driver 580,
but default workspace can balloon on large SGEMMs. Budget from the
measured post-init overhead (~159 MiB).

### Trap 9 — `--use_fast_math` Breaks `sincosf` for Large Angles (RoPE)
`-O3 --use_fast_math` maps `sincosf` to `__sincosf` with weak range
reduction (RoPE error 2.8e-4 at pos 0..32, 7.4e-3 at pos 500).
- Compute angles in `float` (`pos * inv_freq`) but evaluate
  `sincos((double)ang)` and multiply in `double`. Cost (~3 ms per
  2000-token prefill) is negligible; if profiling ever matters, use a
  llama.cpp-style cos/sin cache table — never `__sincosf`.

### Trap 10 — Legacy Default Stream ≠ Context Streams (Benchmarking)
If kernels launch on the legacy default stream while
`pascal_stream_sync(id)` waits on a context stream, timings lie
(measured absurd 50 GB/s from launch overhead alone).
- Measure with `pascal_device_sync(ctx)` (`cudaDeviceSynchronize`).
- Correctness paths must device-sync before reading results.
- Debt: thread `cudaStream_t` from the context through every kernel
  when the execution-graph stage lands; remove default-stream reliance.

### Trap 11 — GGUF Metadata Enum Order ≠ "Corrupt File"
GGUF *metadata* type order (llama.cpp `gguf_type`):
`0 UINT8, 1 INT8, 2 UINT16, 3 INT16, 4 UINT32, 5 INT32, 6 FLOAT32,
7 BOOL, 8 STRING, 9 ARRAY, 10 UINT64, 11 INT64, 12 FLOAT64`.
Array = `u32 elem_type` + `u64 count` + values. This differs from the
*tensor* type enum (`ggml_type`: 0 F32, 1 F16, 2 Q4_0, …) — don't mix
them. Every new metadata type needs a synthetic write→parse round-trip
test covering all types.

### Trap 12 — Real GGUFs Deviate From "One Tensor Per Weight"
Four proven deviations the loader must handle:
1. **Experts packed 3D**: `blk.N.ffn_{gate,up,down}_exps.weight` is
   `[n_embd, n_ff_exp, n_expert]`; expert *e* offset =
   `e * n_ff_exp * n_embd` inside the tensor.
2. **`attention.head_count_kv` may be a per-layer ARRAY** (0 = not an
   attention layer). Accept scalar or array.
3. **Last shard may hold one giant tensor** without
   `general.architecture`; take the metadata set from shard 0 and only
   compare architectures when both sides have one.
4. **Some architectures are not llama.cpp architectures** (e.g. fused
   QKV+gate, shared-expert gating, hyper-connections) → parity for
   those must come from your own Python/reference reconstruction,
   not from assuming llama.cpp can serve as the comparator.

### Trap 13 — Tokenizer Details That Cause 200/200 Mismatch
1. `\p{N}{1,3}` in llama3-style pre-tokenizers is **greedy from the
   left** (`rep(N,1,3)`): `"1234567890"` → `123|456|789|0`. Applying
   3-from-right digit grouping shifts IDs on long numbers.
2. `\s*[\r\n]+` is leftmost-longest **and must end at CR/LF**:
   `"a   \n"` → `"a"` + `"   \n"`. Taking the whole space run loses
   the space before following text.
3. `tokenizer.ggml.add_bos_token` is often **absent**; the default
   depends on the pre-tokenizer name (llama3/lfm2 → true, else false).
   A wrong BOS shifts every ID (symptom: 0/40 parity despite a correct
   pre-tokenizer). GGUF `Bool` metadata may be stored as `UINT32 0/1` —
   always read booleans through a helper. `ignore_merges` is a property
   of the *pre-tokenizer name*, not the regex shape.
4. When comparing against `llama-tokenize`, use `--no-escape`, or
   backslash-containing prompts are transformed before tokenization
   (false mismatches).

---

## 3. Execution Order

Follow `docs/06-IMPLEMENTATION-WORKPLAN.md` (per-task workplan with
numeric gates) and `docs/05-IMPLEMENTATION-ROADMAP.md` (Phase 0 → 6).
Do not skip gates: a phase closes only when its definition-of-done
passes with numbers recorded in `bench/RESULTS.md`. In particular, do
not jump to complex MoE integration before the FFI/VMM/kernel parity
gates pass, and do not integrate with a production gateway before the
dense-model and offload gates pass.

## 4. Local References

Local reference implementations (check their licenses before adapting):
`atomic-engine` (MIT) for proven `sm_61` kernels and MoE dispatch
optimizations, `ghost-infer` (MIT/Apache-2.0) for a clean Rust+CUDA
`__dp4a` integration example, and llama.cpp/ggml (MIT) as the semantic
reference for GGUF formats and graph construction.

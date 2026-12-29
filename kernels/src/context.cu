// kernels/src/context.cu — konteks, kapabilitas, VMM arena, memcpy, utilitas stream.
#include "pascal_sm61.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>

struct PascalContext {
    CUcontext cu;
    CUdevice  dev;
    cudaStream_t streams[3];
    cublasHandle_t cublas;
    void* cublas_ws;      // workspace eksplisit: default cuBLAS 12 memakan ~1,9 GiB VRAM di P4000
    size_t cublas_ws_bytes;
    char err[512];
};

static PascalStatus fail(PascalContext* c, PascalStatus st, const char* what, CUresult r) {
    const char* s = "?";
    cuGetErrorString(r, &s);
    snprintf(c->err, sizeof(c->err), "%s -> %s (CUresult=%d)", what, s, (int)r);
    return st;
}
static PascalStatus fail_rt(PascalContext* c, const char* what, cudaError_t e) {
    snprintf(c->err, sizeof(c->err), "%s -> %s", what, cudaGetErrorString(e));
    return e == cudaErrorMemoryAllocation ? PASCAL_ERR_OOM : PASCAL_ERR_CUDA;
}
#define CKC(expr) do { CUresult _r = (expr); if (_r != CUDA_SUCCESS) return c->err[0] ? PASCAL_ERR_CUDA : fail(c, PASCAL_ERR_CUDA, #expr, _r); } while (0)
#define CKR(expr) do { cudaError_t _e = (expr); if (_e != cudaSuccess) return fail_rt(c, #expr, _e); } while (0)

static CUmemAllocationProp dev_prop() {
    CUmemAllocationProp p;
    memset(&p, 0, sizeof(p));
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = 0;
    return p;
}

static void dbgmem(const char* tag) {
    if (!getenv("PASCAL_DEBUG_MEM")) return;
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    fprintf(stderr, "[mem] %-24s free=%zu MiB\n", tag, f >> 20);
}

extern "C" void* pascal_internal_cublas(PascalContext* c) { return c ? (void*)c->cublas : nullptr; }
extern "C" void* pascal_internal_stream(PascalContext* c, int id) {
    if (!c) return nullptr;
    if (id < 0 || id > 2) id = 0;
    return (void*)c->streams[id];
}

const char* pascal_version_string(void) { return "pascal-inferd/kernels 0.1.0 (sm_61)"; }
const char* pascal_last_error(PascalContext* c) { return c ? c->err : "no context"; }

extern "C" PascalStatus pascal_ctx_create(PascalContext** out) {
    if (!out) return PASCAL_ERR_INVALID;
    auto* c = new PascalContext();
    memset(c, 0, sizeof(*c));
    *out = c;
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) { fail(c, PASCAL_ERR_CUDA, "cuInit", r); return PASCAL_ERR_CUDA; }
    if ((r = cuDeviceGet(&c->dev, 0)) != CUDA_SUCCESS) { fail(c, PASCAL_ERR_CUDA, "cuDeviceGet", r); return PASCAL_ERR_CUDA; }
    if ((r = cuCtxCreate(&c->cu, 0, c->dev)) != CUDA_SUCCESS) { fail(c, PASCAL_ERR_CUDA, "cuCtxCreate", r); return PASCAL_ERR_CUDA; }
    dbgmem("after cuCtxCreate");
    for (int i = 0; i < 3; ++i) CKR(cudaStreamCreateWithFlags(&c->streams[i], cudaStreamNonBlocking));
    // JANGAN panggil cudaDeviceSetLimit(cudaLimitStackSize, 64 KiB): terukur memakan
    // 1.872 MiB VRAM di P4000 (stack dialokasikan per-thread di seluruh SM).
    dbgmem("after streams");
    if (cublasCreate(&c->cublas) != CUBLAS_STATUS_SUCCESS) {
        snprintf(c->err, sizeof(c->err), "cublasCreate gagal");
        return PASCAL_ERR_CUDA;
    }
    cublasSetStream(c->cublas, c->streams[0]);
    // PENTING: tanpa ini cuBLAS memesan workspace raksasa (~1.884 MiB terukur di P4000).
    // Kita butuh VRAM untuk expert cache & KV; batasi workspace ke 64 MiB.
    dbgmem("after cublasCreate");
    c->cublas_ws_bytes = 64ull << 20;
    if (cudaMalloc(&c->cublas_ws, c->cublas_ws_bytes) != cudaSuccess ||
        cublasSetWorkspace(c->cublas, c->cublas_ws, c->cublas_ws_bytes) != CUBLAS_STATUS_SUCCESS) {
        c->cublas_ws = nullptr;
        snprintf(c->err, sizeof(c->err), "cublasSetWorkspace gagal; lanjut dengan workspace default (boros VRAM)");
    }
    dbgmem("after cublas ws");
    return PASCAL_OK;
}

extern "C" PascalStatus pascal_ctx_destroy(PascalContext* c) {
    if (!c) return PASCAL_OK;
    if (c->cublas) cublasDestroy(c->cublas);
    if (c->cublas_ws) cudaFree(c->cublas_ws);
    for (int i = 0; i < 3; ++i) if (c->streams[i]) cudaStreamDestroy(c->streams[i]);
    if (c->cu) cuCtxDestroy(c->cu);
    delete c;
    return PASCAL_OK;
}

extern "C" PascalStatus pascal_query_device_caps(PascalContext* c, PascalDeviceCaps* o) {
    if (!c || !o) return PASCAL_ERR_INVALID;
    memset(o, 0, sizeof(*o));
    CKC(cuDeviceGetAttribute(&o->vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, c->dev));
    CKC(cuDeviceGetAttribute(&o->sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, c->dev));
    CKC(cuDeviceGetAttribute(&o->sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, c->dev));
    CKC(cuDeviceGetAttribute(&o->max_shared_mem_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, c->dev));
    CKC(cuDeviceGetAttribute(&o->concurrent_kernels, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, c->dev));
    size_t f = 0, t = 0;
    CKR(cudaMemGetInfo(&f, &t));
    o->vram_free_bytes = f;
    o->vram_total_bytes = t;
    CUmemAllocationProp p = dev_prop();
    CKC(cuMemGetAllocationGranularity(&o->granularity_bytes, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    return PASCAL_OK;
}

/* ---------------- VMM ---------------- */
extern "C" PascalStatus pascal_vmm_reserve_va(PascalContext* c, uint64_t bytes, uint64_t* out_va) {
    if (!c || !out_va || !bytes) return PASCAL_ERR_INVALID;
    CUdeviceptr va = 0;
    CKC(cuMemAddressReserve(&va, (size_t)bytes, 0, 0, 0));
    *out_va = (uint64_t)va;
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_vmm_create_and_map(PascalContext* c, uint64_t va, uint64_t bytes, uint64_t* out_handle) {
    if (!c || !va || !bytes) return PASCAL_ERR_INVALID;
    CUmemAllocationProp p = dev_prop();
    CUmemGenericAllocationHandle h = 0;
    CKC(cuMemCreate(&h, (size_t)bytes, &p, 0));
    CUresult r = cuMemMap((CUdeviceptr)va, (size_t)bytes, 0, h, 0);
    if (r != CUDA_SUCCESS) { cuMemRelease(h); return fail(c, PASCAL_ERR_CUDA, "cuMemMap", r); }
    CUmemAccessDesc d;
    memset(&d, 0, sizeof(d));
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = 0;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess((CUdeviceptr)va, (size_t)bytes, &d, 1);
    if (r != CUDA_SUCCESS) return fail(c, PASCAL_ERR_CUDA, "cuMemSetAccess", r);
    if (out_handle) *out_handle = (uint64_t)h;
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_vmm_map_existing(PascalContext* c, uint64_t va, uint64_t bytes, uint64_t handle) {
    if (!c || !va || !bytes || !handle) return PASCAL_ERR_INVALID;
    CKC(cuMemMap((CUdeviceptr)va, (size_t)bytes, 0, (CUmemGenericAllocationHandle)handle, 0));
    CUmemAccessDesc d;
    memset(&d, 0, sizeof(d));
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = 0;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CKC(cuMemSetAccess((CUdeviceptr)va, (size_t)bytes, &d, 1));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_vmm_unmap(PascalContext* c, uint64_t va, uint64_t bytes) {
    if (!c || !va || !bytes) return PASCAL_ERR_INVALID;
    CKC(cuMemUnmap((CUdeviceptr)va, (size_t)bytes));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_vmm_release(PascalContext* c, uint64_t handle) {
    if (!c || !handle) return PASCAL_ERR_INVALID;
    CKC(cuMemRelease((CUmemGenericAllocationHandle)handle));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_vmm_free_va(PascalContext* c, uint64_t va, uint64_t bytes) {
    if (!c || !va || !bytes) return PASCAL_ERR_INVALID;
    CKC(cuMemAddressFree((CUdeviceptr)va, (size_t)bytes));
    return PASCAL_OK;
}

/* ---------------- malloc/free ---------------- */
extern "C" PascalStatus pascal_malloc(PascalContext* c, uint64_t bytes, uint64_t* out_va) {
    if (!c || !out_va || !bytes) return PASCAL_ERR_INVALID;
    void* p = nullptr;
    CKR(cudaMalloc(&p, (size_t)bytes));
    *out_va = (uint64_t)p;
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_free(PascalContext* c, uint64_t va) {
    if (!c || !va) return PASCAL_ERR_INVALID;
    CKR(cudaFree((void*)va));
    return PASCAL_OK;
}

/* ---------------- pinned host ---------------- */
extern "C" PascalStatus pascal_host_alloc(PascalContext* c, uint64_t bytes, void** out) {
    if (!c || !out || !bytes) return PASCAL_ERR_INVALID;
    cudaError_t e = cudaHostAlloc(out, (size_t)bytes, cudaHostAllocPortable);
    if (e != cudaSuccess) return fail_rt(c, "cudaHostAlloc", e);
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_host_free(PascalContext* c, void* p) {
    if (!c || !p) return PASCAL_OK;
    cudaError_t e = cudaFreeHost(p);
    if (e != cudaSuccess) return fail_rt(c, "cudaFreeHost", e);
    return PASCAL_OK;
}

/* ---------------- memcpy ---------------- */
static cudaStream_t sid(PascalContext* c, int s) { return c->streams[(s >= 0 && s < 3) ? s : 0]; }

extern "C" PascalStatus pascal_memcpy_h2d_async(PascalContext* c, int stream_id, uint64_t dst, const void* src, uint64_t n) {
    if (!c || !dst || !src || !n) return PASCAL_ERR_INVALID;
    CKR(cudaMemcpyAsync((void*)dst, src, (size_t)n, cudaMemcpyHostToDevice, sid(c, stream_id)));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_memcpy_d2h_async(PascalContext* c, int stream_id, void* dst, uint64_t src, uint64_t n) {
    if (!c || !dst || !src || !n) return PASCAL_ERR_INVALID;
    CKR(cudaMemcpyAsync(dst, (const void*)src, (size_t)n, cudaMemcpyDeviceToHost, sid(c, stream_id)));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_stream_sync(PascalContext* c, int stream_id) {
    if (!c) return PASCAL_ERR_INVALID;
    CKR(cudaStreamSynchronize(sid(c, stream_id)));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_stream_sync_all(PascalContext* c) {
    if (!c) return PASCAL_ERR_INVALID;
    for (int i = 0; i < 3; ++i) CKR(cudaStreamSynchronize(c->streams[i]));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_device_sync(PascalContext* c) {
    if (!c) return PASCAL_ERR_INVALID;
    CKR(cudaDeviceSynchronize());
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_copy_h2d_sync(PascalContext* c, uint64_t dst, const void* src, uint64_t n) {
    if (!c || !dst || !src || !n) return PASCAL_ERR_INVALID;
    // Salin lewat compute stream agar terurut dengan kernel dan host menunggu selesai.
    CKR(cudaMemcpyAsync((void*)dst, src, (size_t)n, cudaMemcpyHostToDevice, c->streams[0]));
    CKR(cudaStreamSynchronize(c->streams[0]));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_copy_d2h_sync(PascalContext* c, void* dst, uint64_t src, uint64_t n) {
    if (!c || !dst || !src || !n) return PASCAL_ERR_INVALID;
    CKR(cudaMemcpyAsync(dst, (const void*)src, (size_t)n, cudaMemcpyDeviceToHost, c->streams[0]));
    CKR(cudaStreamSynchronize(c->streams[0]));
    return PASCAL_OK;
}

/* ---------------- VMM tambahan (T3.2 pascal-mem) ---------------- */
extern "C" PascalStatus pascal_vmm_set_access(PascalContext* c, uint64_t va, uint64_t bytes) {
    if (!c || !va || !bytes) return PASCAL_ERR_INVALID;
    CUmemAccessDesc d;
    memset(&d, 0, sizeof(d));
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = 0;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CKC(cuMemSetAccess((CUdeviceptr)va, (size_t)bytes, &d, 1));
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_mem_get_info(PascalContext* c, uint64_t* out_free, uint64_t* out_total) {
    if (!c) return PASCAL_ERR_INVALID;
    size_t f = 0, t = 0;
    CUresult r = cuMemGetInfo(&f, &t);
    if (r != CUDA_SUCCESS) {
        return fail(c, PASCAL_ERR_CUDA, "cuMemGetInfo", r);
    }
    if (out_free) *out_free = (uint64_t)f;
    if (out_total) *out_total = (uint64_t)t;
    return PASCAL_OK;
}
extern "C" PascalStatus pascal_memset_d8(PascalContext* c, uint64_t va, uint32_t value, uint64_t bytes) {
    if (!c || !va || !bytes) return PASCAL_ERR_INVALID;
    // Async di streams[0] (stream yang sama dgn semua kernel decode):
    // cuMemsetD8 polos berjalan di legacy stream yang TIDAK terurut thd
    // stream non-blocking -> race reset state SSM sesi terpakai-ulang.
    CKC(cuMemsetD8Async((CUdeviceptr)va, (unsigned char)value, (size_t)bytes, c->streams[0]));
    return PASCAL_OK;
}

// kernels/tests/vmm_probe.cu
// T0.2 — Probe kapabilitas runtime Quadro P4000 (Pascal sm_61).
// Wajib dijalankan saat startup pascal-inferd; hasilnya menentukan jalur allocator
// (VmmArena vs SlabArena fallback).
//
// Build: nvcc -O2 -arch=sm_61 vmm_probe.cu -o vmm_probe -lcuda
// Pakai DRIVER API (cuda.h) karena header runtime Debian tidak mengekspos
// cudaDevAttrVirtualMemoryManagement.
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#define CK(x) do { CUresult r = (x); if (r != CUDA_SUCCESS) { const char* s = "?"; cuGetErrorString(r, &s); \
  std::printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, s); return false; } } while (0)

struct Caps {
    int vmm_supported;
    size_t granularity;
    size_t vram_free;
    size_t vram_total;
    int sm_major, sm_minor;
    int shared_optin;
    int concurrent_kernels;
};

static bool query(Caps* c) {
    int dev_count = 0;
    CUdevice dev;
    CK(cuInit(0));
    CK(cuDeviceGetCount(&dev_count));
    if (dev_count < 1) { std::printf("FAIL no CUDA device\n"); return false; }
    CK(cuDeviceGet(&dev, 0));
    CK(cuDeviceGetAttribute(&c->vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev));
    CK(cuDeviceGetAttribute(&c->sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CK(cuDeviceGetAttribute(&c->sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CK(cuDeviceGetAttribute(&c->shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
    CK(cuDeviceGetAttribute(&c->concurrent_kernels, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, dev));

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    CK(cuMemGetAllocationGranularity(&c->granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    return true;
}

__global__ void touch(int* p) { p[threadIdx.x] = threadIdx.x * 3 + 1; }

static CUmemAllocationProp prop() {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = 0;
    return p;
}

static CUresult set_access(CUdeviceptr va, size_t bytes) {
    CUmemAccessDesc d = {};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = 0;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return cuMemSetAccess(va, bytes, &d, 1);
}

int main() {
    Caps c;
    if (!query(&c)) return 1;
    std::printf("device      : sm_%d%d\n", c.sm_major, c.sm_minor);
    std::printf("vmm         : %d\n", c.vmm_supported);
    std::printf("granule     : %zu\n", c.granularity);
    std::printf("shared optin: %d B\n", c.shared_optin);
    std::printf("concurrent  : %d\n", c.concurrent_kernels);

    if (!c.vmm_supported) { std::printf("RESULT: VMM tidak tersedia -> engine WAJIB memakai SlabArena fallback\n"); return 2; }
    if (c.sm_major != 6 || c.sm_minor != 1) std::printf("WARN: bukan sm_61\n");

    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CK(cuCtxCreate(&ctx, 0, dev));   // cuMemGetInfo butuh konteks aktif
    CK(cuMemGetInfo_v2(&c.vram_free, &c.vram_total));
    std::printf("vram free   : %zu MiB / %zu MiB\n", c.vram_free >> 20, c.vram_total >> 20);
    const size_t gran = c.granularity;
    const size_t bytes = 32ull << 20;                    // 32 MiB
    const size_t nchunks = bytes / gran;

    // --- uji 1: reserve + create + map + setaccess
    CUdeviceptr va = 0;
    CK(cuMemAddressReserve(&va, bytes, gran, 0, 0));
    CUmemGenericAllocationHandle last_h = 0;
    for (size_t i = 0; i < nchunks; ++i) {
        CUmemGenericAllocationHandle h;
        { CUmemAllocationProp pr = prop(); CK(cuMemCreate(&h, gran, &pr, 0)); }
        CK(cuMemMap(va + i * gran, gran, 0, h, 0));
        if (i + 1 == nchunks) last_h = h; else CK(cuMemRelease(h));
    }
    CK(set_access(va, bytes));
    touch<<<1, 16>>>((int*)va);
    CK(cuCtxSynchronize());
    int host[16];
    CK(cuMemcpyDtoH(host, va, sizeof(host)));
    bool ok1 = true;
    for (int i = 0; i < 16; ++i) if (host[i] != i * 3 + 1) ok1 = false;
    std::printf("map+write   : %s\n", ok1 ? "OK" : "FAIL");

    // --- uji 2: aliasing — HANDLE YANG SAMA dipetakan ke VA kedua
    CUmemGenericAllocationHandle h2 = last_h;
    CUdeviceptr va_alias = 0;
    CK(cuMemAddressReserve(&va_alias, gran, gran, 0, 0));
    CK(cuMemMap(va_alias, gran, 0, h2, 0));
    CK(set_access(va_alias, gran));
    // tulis via alias, baca via VA asli (slot terakhir ditimpa dulu)
    CUdeviceptr slot = va + (nchunks - 1) * gran;
    CUdeviceptr slot_alias = va_alias;
    int sentinel[16];
    for (int i = 0; i < 16; ++i) sentinel[i] = 100 + i;
    CK(cuMemcpyHtoD(slot_alias, sentinel, sizeof(sentinel)));
    int back[16];
    CK(cuMemcpyDtoH(back, slot, sizeof(back)));
    bool ok2 = true;
    for (int i = 0; i < 16; ++i) if (back[i] != sentinel[i]) ok2 = false;
    std::printf("aliasing    : %s (alias_read=%d %d %d)\n", ok2 ? "OK" : "FAIL", back[0], back[1], back[2]);

    // --- uji 3: unmap + release, lalu create ulang & map ke celah VA yang sama
    CK(cuMemUnmap(va_alias, gran));
    CK(cuMemRelease(h2));   // refcount: masih dipetakan di `slot`
    CK(cuMemAddressFree(va_alias, gran));
    CK(cuMemUnmap(slot, gran));
    CUmemGenericAllocationHandle h3;
    { CUmemAllocationProp pr = prop(); CK(cuMemCreate(&h3, gran, &pr, 0)); }
    CK(cuMemMap(slot, gran, 0, h3, 0));
    CK(set_access(slot, gran));
    CK(cuMemRelease(h3));
    int fresh[16];
    for (int i = 0; i < 16; ++i) fresh[i] = -7;
    CK(cuMemcpyHtoD(slot, fresh, sizeof(fresh)));
    int fresh_back[16];
    CK(cuMemcpyDtoH(fresh_back, slot, sizeof(fresh_back)));
    std::printf("remap       : %s\n", fresh_back[0] == -7 ? "OK" : "FAIL");

    return (ok1 && ok2) ? 0 : 3;
}

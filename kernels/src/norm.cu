// kernels/src/norm.cu — T1.5 (subset): RMSNorm fp32 + add inplace.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_runtime.h>

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int n_dim, float eps) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* src = x + (size_t)row * n_dim;
    float ss = 0.f;
    for (int i = lane; i < n_dim; i += blockDim.x) ss += src[i] * src[i];
    __shared__ float red[256];
    red[lane] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)n_dim + eps);
    float* dst = y + (size_t)row * n_dim;
    for (int i = lane; i < n_dim; i += blockDim.x) dst[i] = src[i] * scale * w[i];
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

extern "C" PascalStatus pascal_rmsnorm(PascalContext* c, uint64_t x, uint64_t w, uint64_t y,
                                       int32_t n_rows, int32_t n_dim, float eps, int stream_id) {
    if (!c || !x || !w || !y || n_rows <= 0 || n_dim <= 0 || n_dim > 8192) return PASCAL_ERR_INVALID;
    int threads = n_dim <= 256 ? 256 : 256;
    rmsnorm_kernel<<<n_rows, threads, 0, pstream(c, stream_id)>>>((const float*)x, (const float*)w, (float*)y, n_dim, eps);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

extern "C" PascalStatus pascal_add_inplace(PascalContext* c, uint64_t a, uint64_t b, int32_t n, int stream_id) {
    if (!c || !a || !b || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256, blocks = (n + threads - 1) / threads;
    add_inplace_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>((float*)a, (const float*)b, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void scale_inplace_kernel(float* __restrict__ a, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= scale;
}

extern "C" PascalStatus pascal_scale_inplace(PascalContext* c, uint64_t a, float scale, int32_t n, int stream_id) {
    if (!c || !a || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256, blocks = (n + threads - 1) / threads;
    scale_inplace_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>((float*)a, scale, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void mul_vec_inplace_kernel(float* __restrict__ a, const float* __restrict__ w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= w[i];
}

extern "C" PascalStatus pascal_mul_vec_inplace(PascalContext* c, uint64_t a, uint64_t w, int32_t n, int stream_id) {
    if (!c || !a || !w || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256, blocks = (n + threads - 1) / threads;
    mul_vec_inplace_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>((float*)a, (const float*)w, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

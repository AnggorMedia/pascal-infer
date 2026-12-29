#pragma once
#include <cuda_runtime.h>
struct PascalContext;
extern "C" void* pascal_internal_stream(PascalContext* c, int id);
static inline cudaStream_t pstream(PascalContext* c, int id) {
    return (cudaStream_t)pascal_internal_stream(c, id);
}

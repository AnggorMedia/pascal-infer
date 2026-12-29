// Micro-bench matvec_quant_q8_1: bandwidth matvec Q4K/Q6K pada P4000.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int PascalStatus;
typedef void PascalContext;
extern PascalStatus pascal_ctx_create(PascalContext*** out); // dummy tidak dipakai

// Pakai FFI dari libpascal_sm61 langsung
extern int pascal_init_ctx(PascalContext** out);

#define K_DIM 2048
#define N_OUT 4096
#define ROWB_Q4K 1152   // (2048/256)*144
#define ROWB_Q6K 1680   // (2048/256)*210

static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }

typedef struct { void* ctx; } Unused;

int main(int argc, char** argv){
    (void)argc; (void)argv;
    // panggil wrapper ctx dari ffi
    extern int pascal_ffm_dummy(void);
    return 0;
}

// Uji: bandwidth ffn_tail dipanggil dari (a) main thread vs (b) worker thread.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

typedef void (*tail_fn)(int, int, int, const unsigned char* const*, const unsigned char* const*, const unsigned char* const*, const float*, const float*, float*);
extern void pascal_cpu_q3k_ffn_tail(int, int, int, const unsigned char* const*, const unsigned char* const*, const unsigned char* const*, const float*, const float*, float*);

#define H 2048
#define NFF 768
#define ROWB_H ((H/256)*110)      // 880
#define ROWB_F ((NFF/256)*110)    // 330
#define SLICE (768*ROWB_H + 2048*ROWB_F) // per expert

static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }

static void run_round(int nex, unsigned char** g, unsigned char** u, unsigned char** d, float* x, float* w, float* out){
    pascal_cpu_q3k_ffn_tail(nex,H,NFF,(const unsigned char* const*)g,(const unsigned char* const*)u,(const unsigned char* const*)d,x,w,out);
}

typedef struct { int nex; unsigned char** g; unsigned char** u; unsigned char** d; float* x; float* w; float* out; int rounds; double bw; } Job;

static void* worker(void* p){
    Job* j=(Job*)p;
    double t0=now_s();
    for (int r=0;r<j->rounds;++r) run_round(j->nex,j->g,j->u,j->d,j->x,j->w,j->out);
    double dt=now_s()-t0;
    j->bw=(double)j->nex*SLICE*j->rounds/dt/1e9;
    return 0;
}

int main(int argc, char** argv){
    int nex = argc>1?atoi(argv[1]):512;
    int rounds = argc>2?atoi(argv[2]):8;
    int use_thread = argc>3?atoi(argv[3]):1;
    size_t tot=(size_t)nex*SLICE;
    unsigned char* buf=aligned_alloc(4096,tot);
    for (size_t i=0;i<tot;++i) buf[i]=(unsigned char)(i*7+3);
    unsigned char** g=malloc(nex*sizeof(void*)); unsigned char** u=malloc(nex*sizeof(void*)); unsigned char** d=malloc(nex*sizeof(void*));
    for (int e=0;e<nex;++e){ g[e]=buf+(size_t)e*SLICE; u[e]=g[e]+768*ROWB_H; d[e]=u[e]+768*ROWB_H; }
    float* x=malloc(H*4); float* w=malloc(nex*4); float* out=calloc(H,4);
    for (int i=0;i<H;++i) x[i]=0.01f*(i%13-6);
    for (int e=0;e<nex;++e) w[e]=0.002f;
    if (!use_thread){
        double t0=now_s();
        for (int r=0;r<rounds;++r) run_round(nex,g,u,d,x,w,out);
        double dt=now_s()-t0;
        printf("main-thread: %.1f GB/s (%.0f us/expert)\n",(double)nex*SLICE*rounds/dt/1e9, dt*1e6/(double)(nex*rounds));
    } else {
        Job j={nex,g,u,d,x,w,out,rounds,0};
        pthread_t th; pthread_create(&th,0,worker,&j); pthread_join(th,0);
        printf("worker-thread: %.1f GB/s (%.0f us/expert)\n",j.bw, j.rounds>0?(1e9/j.bw/SLICE):0);
    }
    return 0;
}

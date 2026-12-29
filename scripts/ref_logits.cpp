// Driver referensi llama.cpp: baca id token dari berkas .u32, jalankan satu
// batch prefill, tulis logits token terakhir ke berkas .f32.
//
// Dibangun di CT 102 terhadap /root/extended-strata-moe/llama.cpp:
//   g++ -O2 -std=c++17 ref_logits.cpp -I<src>/include -L<src>/build/bin \
//       -lllama -lggml -lggml-base -Wl,-rpath,<src>/build/bin -o ref_logits
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "llama.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "pakai: %s <model.gguf> <ids.u32> <out.f32> [ngl]\n", argv[0]);
        return 2;
    }
    const char* model_path = argv[1];
    const char* ids_path = argv[2];
    const char* out_path = argv[3];
    int ngl = argc > 4 ? std::atoi(argv[4]) : 0;

    std::vector<uint32_t> ids;
    {
        FILE* f = std::fopen(ids_path, "rb");
        if (!f) { std::perror("ids"); return 1; }
        uint32_t v;
        while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
        std::fclose(f);
    }
    std::printf("ids     : %zu token\n", ids.size());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) { std::fprintf(stderr, "gagal muat model\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.no_perf = true;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "gagal buat context\n"); return 1; }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int n = (int)ids.size();
    std::vector<llama_token> tok(ids.begin(), ids.end());
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> nseq(n, 1);
    std::vector<llama_seq_id*> seq(n);
    std::vector<llama_seq_id> seq0(n, 0);
    std::vector<int8_t> logits_flag(n, 0);
    for (int i = 0; i < n; ++i) { pos[i] = i; seq[i] = &seq0[i]; }
    logits_flag[n - 1] = 1;

    llama_batch batch{};
    batch.n_tokens = n;
    batch.token = tok.data();
    batch.embd = nullptr;
    batch.pos = pos.data();
    batch.n_seq_id = nseq.data();
    batch.seq_id = seq.data();
    batch.logits = logits_flag.data();

    if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode gagal\n"); return 1; }

    const float* logits = llama_get_logits_ith(ctx, n - 1);
    if (!logits) { std::fprintf(stderr, "logits null\n"); return 1; }

    FILE* fo = std::fopen(out_path, "wb");
    std::fwrite(logits, sizeof(float), n_vocab, fo);
    std::fclose(fo);
    std::printf("logits  : %d nilai -> %s\n", n_vocab, out_path);
    std::printf("argmax  : %d\n", [&]{
        int best = 0; float bv = logits[0];
        for (int i = 1; i < n_vocab; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

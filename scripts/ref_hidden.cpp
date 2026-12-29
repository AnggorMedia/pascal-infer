#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "llama.h"
#include "ggml.h"

static std::string g_dir;
static int g_ntok = 1;
static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (ask) return true;
    const char * nm = t->name;
    if (!nm) return true;
    if (std::strncmp(nm, "l_out-", 6) == 0 || std::strcmp(nm, "result_norm") == 0 || std::strcmp(nm, "result_output") == 0) {
        if (t->type != GGML_TYPE_F32) return true;
        std::string fn = g_dir + "/" + nm + ".tok" + std::to_string(g_ntok-1) + ".f32";
        FILE* f = std::fopen(fn.c_str(), "wb");
        if (f) {
            int64_t nb = ggml_nbytes(t);
            std::fwrite(t->data, 1, nb, f);
            std::fclose(f);
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    const char* model_path = argv[1];
    const char* ids_path = argv[2];
    g_dir = argv[3];
    int ngl = std::atoi(argv[4]);
    std::vector<uint32_t> ids;
    { FILE* f = std::fopen(ids_path, "rb"); uint32_t v; while (std::fread(&v,4,1,f)==1) ids.push_back(v); std::fclose(f); }
    g_ntok = (int)ids.size();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(model_path, mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 4; cp.no_perf = true;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context* ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> tok(ids.begin(), ids.end());
    std::vector<llama_pos> pos(g_ntok); for (int i=0;i<g_ntok;i++) pos[i]=i;
    std::vector<int32_t> nseq(g_ntok,1);
    std::vector<llama_seq_id*> seq(g_ntok);
    std::vector<llama_seq_id> seq0(g_ntok,0);
    std::vector<int8_t> lf(g_ntok,0); lf[g_ntok-1]=1;
    for (int i=0;i<g_ntok;i++) seq[i]=&seq0[i];
    llama_batch b{}; b.n_tokens=g_ntok; b.token=tok.data(); b.pos=pos.data(); b.n_seq_id=nseq.data(); b.seq_id=seq.data(); b.logits=lf.data();
    if (llama_decode(ctx, b)!=0) return 1;
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}

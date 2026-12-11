// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a quantized model release against an independent runtime on
// the same file for its clients. If your team needs expertise in cross-runtime parity for LLM inference then you can
// procure our services by sending an email to info@swedishembedded.com.

// llama.cpp's CPU run of a GGUF as an oracle: the last prompt position's logits and a greedy continuation, every row
// in full. Built against a llama.cpp build tree by `qwen4exp_llama_oracle.py`, which also writes the prompts.
//
//   qwen4exp_llama_oracle MODEL PROMPT_FILE N_PREDICT OUT_PREFIX [THREADS]
//
// PROMPT_FILE is UTF-8 text tokenized with special tokens parsed and no BOS added. Writes OUT_PREFIX.json (`n_vocab`,
// `prompt_ids`, `greedy`, `top`: the top 20 `[id, logit]` of every row, `text`) and OUT_PREFIX.logits.f32 (little-endian
// f32 rows of `n_vocab`: row 0 the last prompt position, row i the logits after greedy token i - 1 was fed, so row i
// chose greedy token i). Ties go to the lower id.
#include "llama.h"
#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static void set_tokens(llama_batch_ext * b, const llama_token * t, int n, llama_pos p0) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        int idx = llama_batch_ext_add_token(b, 0, t[i]);
        llama_pos p = p0 + i;
        llama_batch_ext_set_pos(b, idx, &p);
    }
    llama_batch_ext_set_output_logits(b, n - 1, true);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL PROMPT_FILE N_PREDICT OUT_PREFIX [THREADS]\n", argv[0]); return 1; }
    std::string model_path = argv[1];
    std::ifstream pf(argv[2], std::ios::binary);
    std::stringstream ss; ss << pf.rdbuf();
    std::string prompt = ss.str();
    int n_predict = atoi(argv[3]);
    std::string out = argv[4];
    int threads = argc > 5 ? atoi(argv[5]) : 16;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, false, true);
    std::vector<llama_token> ids(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), ids.data(), ids.size(), false, true) < 0) return 1;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prompt + n_predict + 8;
    cp.n_batch = n_prompt;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    FILE * lf = fopen((out + ".logits.f32").c_str(), "wb");
    std::vector<int> greedy;
    std::vector<std::vector<std::pair<int, float>>> tops;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    set_tokens(batch, ids.data(), n_prompt, 0);
    int pos = n_prompt;
    for (int step = 0; step < n_predict; ++step) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        fwrite(lg, sizeof(float), n_vocab, lf);
        std::vector<int> order(n_vocab);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        std::vector<std::pair<int, float>> top;
        for (int k = 0; k < 20; ++k) top.push_back({order[k], lg[order[k]]});
        tops.push_back(top);
        llama_token next = order[0];
        greedy.push_back(next);
        set_tokens(batch, &next, 1, pos);
        pos += 1;
        fprintf(stderr, "step %d -> %d\n", step, next);
    }
    fclose(lf);

    FILE * jf = fopen((out + ".json").c_str(), "w");
    fprintf(jf, "{\"n_vocab\": %d, \"prompt_ids\": [", n_vocab);
    for (int i = 0; i < n_prompt; ++i) fprintf(jf, "%s%d", i ? "," : "", ids[i]);
    fprintf(jf, "], \"greedy\": [");
    for (size_t i = 0; i < greedy.size(); ++i) fprintf(jf, "%s%d", i ? "," : "", greedy[i]);
    fprintf(jf, "], \"top\": [");
    for (size_t s = 0; s < tops.size(); ++s) {
        fprintf(jf, "%s[", s ? "," : "");
        for (size_t k = 0; k < tops[s].size(); ++k) fprintf(jf, "%s[%d,%.6f]", k ? "," : "", tops[s][k].first, tops[s][k].second);
        fprintf(jf, "]");
    }
    fprintf(jf, "], \"text\": \"");
    for (int g : greedy) {
        char buf[256]; int n = llama_token_to_piece(vocab, g, buf, sizeof(buf), 0, true);
        for (int i = 0; i < n; ++i) { unsigned char c = buf[i]; if (c == '"' || c == '\\') fprintf(jf, "\\%c", c); else if (c < 0x20) fprintf(jf, "\\u%04x", c); else fputc(c, jf); }
    }
    fprintf(jf, "\"}\n");
    fclose(jf);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

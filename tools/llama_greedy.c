/*
 * llama_greedy — deterministic end-to-end probe for llama.cpp's CUDA backend (Bare CUDA Arc E2E gate).
 * Loads a GGUF with every layer offloaded (n_gpu_layers = 999), evaluates the prompt, then decodes N tokens greedily
 * (argmax). For the prompt's last position and every generated position it prints:
 *   step <i> token <id> top5 <id:logit ...> max <logit> l2 <||logits||> fnv <hash of the logit bytes>
 * The SAME binary runs on the RTX 8000 (NVIDIA libcudart/libcublas) and on Intel (Bare CUDA Arc libraries first on the
 * loader path); tools compare token ids (exact) and logits (max |diff|, top-5 agreement).
 * Build: cc -O2 tools/llama_greedy.c -I<llama.cpp>/include -I<llama.cpp>/ggml/include -L<lib dir> -lllama -o llama_greedy
 * Usage: llama_greedy MODEL.gguf "PROMPT" N_TOKENS
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

static void report(const struct llama_vocab *vocab, const float *lg, int nv, int step, int *out_tok) {
  int top[5] = {0, 0, 0, 0, 0};
  for (int k = 0; k < 5; k++) {
    int best = -1;
    for (int t = 0; t < nv; t++) {
      int taken = 0;
      for (int j = 0; j < k; j++) if (top[j] == t) taken = 1;
      if (!taken && (best < 0 || lg[t] > lg[best])) best = t;
    }
    top[k] = best;
  }
  double l2 = 0; uint64_t h = 1469598103934665603ull;
  for (int t = 0; t < nv; t++) {
    l2 += (double)lg[t] * lg[t];
    const unsigned char *b = (const unsigned char *)&lg[t];
    for (int j = 0; j < 4; j++) { h ^= b[j]; h *= 1099511628211ull; }
  }
  char piece[64] = "";
  int pn = llama_token_to_piece(vocab, top[0], piece, sizeof piece - 1, 0, true);
  piece[pn > 0 ? pn : 0] = 0;
  for (char *p = piece; *p; p++) if (*p == '\n') *p = ' ';
  printf("step %d token %d top5", step, top[0]);
  for (int k = 0; k < 5; k++) printf(" %d:%.6f", top[k], lg[top[k]]);
  printf(" max %.6f l2 %.6f fnv %016llx piece \"%s\"\n", lg[top[0]], sqrt(l2), (unsigned long long)h, piece);
  fflush(stdout);
  *out_tok = top[0];
}

int main(int argc, char **argv) {
  if (argc != 4) { fprintf(stderr, "usage: %s MODEL.gguf PROMPT N\n", argv[0]); return 2; }
  int n = atoi(argv[3]);
  llama_backend_init();
  struct llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  struct llama_model *model = llama_model_load_from_file(argv[1], mp);
  if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
  const struct llama_vocab *vocab = llama_model_get_vocab(model);
  struct llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 512; cp.n_batch = 512; cp.no_perf = true;
  struct llama_context *ctx = llama_init_from_model(model, cp);
  if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
  int32_t toks[512];
  int nt = llama_tokenize(vocab, argv[2], (int32_t)strlen(argv[2]), toks, 512, true, true);
  if (nt <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
  printf("prompt_tokens %d:", nt);
  for (int i = 0; i < nt; i++) printf(" %d", toks[i]);
  printf("\n");
  if (llama_decode(ctx, llama_batch_get_one(toks, nt))) { fprintf(stderr, "decode (prompt) failed\n"); return 1; }
  int nv = llama_vocab_n_tokens(vocab);
  for (int step = 0; step < n; step++) {
    int tok;
    report(vocab, llama_get_logits_ith(ctx, -1), nv, step, &tok);
    if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) { fprintf(stderr, "decode (step %d) failed\n", step); return 1; }
  }
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}

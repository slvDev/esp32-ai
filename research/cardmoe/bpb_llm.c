// Total negative log-likelihood (nats) of documents under a runtime/llm.h model, scored as
// research/cardmoe/bpb.py scores the others: each document from its start token, in windows
// of CTX tokens that overlap by one. bpb.py builds and runs it.
//
//   cc -O3 [-DLLM_INT8_ACT=1] -o bpb_llm research/cardmoe/bpb_llm.c -lm
//   bpb_llm model.bin docs.bin CTX        docs.bin: per document, int32 n, then n int32 ids
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../../runtime/llm.h"

static uint8_t *read_file(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *b = malloc(*n);
  if (fread(b, 1, *n, f) != *n) { fprintf(stderr, "short read\n"); exit(1); }
  fclose(f); return b;
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s model.bin docs.bin ctx\n", argv[0]); return 2; }
  size_t n; uint8_t *buf = read_file(argv[1], &n);
  Model m; if (llm_load(buf, &m)) { fprintf(stderr, "bad model\n"); return 1; }
  int ctx = atoi(argv[3]);
  int D = m.c.dim, L = m.c.n_layers, P = m.c.ple_dim, F = m.c.ffn, V = m.out_vocab, S = m.c.seq_len;
  if (ctx > S) { fprintf(stderr, "ctx %d over the model's %d\n", ctx, S); return 1; }
  Scratch s;
  s.x = malloc(D*4); s.h = malloc((F>D?F:D)*4); s.qkv = malloc(3*D*4); s.att = malloc(D*4);
  s.g1 = malloc(F*4); s.g2 = malloc((P>F?P:F)*4);
  s.ple = malloc(L*P*4); s.tmpP = malloc(L*P*4); s.trow = malloc(L*P*4);
  s.logits = malloc(V*4); s.scores = malloc(S*4);
  s.kcache = malloc((size_t)L*S*D*4); s.vcache = malloc((size_t)L*S*D*4);

  size_t dn; uint8_t *docs = read_file(argv[2], &dn);
  double nll = 0; long count = 0;
  for (size_t off = 0; off < dn;) {
    int len = *(int32_t *)(docs + off);
    const int32_t *ids = (const int32_t *)(docs + off + 4);
    off += 4 + 4 * (size_t)len;
    for (int i = 0; i < len - 1; i += ctx - 1) {
      int w = len - i < ctx ? len - i : ctx;
      for (int pos = 0; pos < w - 1; pos++) {
        llm_forward(&m, ids[i + pos], pos, &s);
        int target = ids[i + pos + 1];
        if (target >= V) { fprintf(stderr, "token %d outside the output vocabulary\n", target); return 1; }
        float mx = -1e30f;
        for (int v = 0; v < V; v++) if (s.logits[v] > mx) mx = s.logits[v];
        double sum = 0;
        for (int v = 0; v < V; v++) sum += exp((double)s.logits[v] - mx);
        nll += log(sum) - ((double)s.logits[target] - mx);
        count++;
      }
    }
  }
  printf("%.6f %ld\n", nll, count);
  return 0;
}

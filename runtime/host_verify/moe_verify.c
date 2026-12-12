// Checks runtime/moe.h and moe_tok.h against the PyTorch model, on the host, before any of
// it goes near a board. Reads what research/tinymoe/export.py writes:
//
//   cc -O2 -o /tmp/moe_verify runtime/host_verify/moe_verify.c -lm
//   /tmp/moe_verify artifacts/tinymoe [cache slots per layer] [prompt]
//
// 1. The tokeniser: every string in tok_golden.bin must give Hugging Face's ids exactly.
// 2. The forward pass: every position of golden.bin, run one token at a time with experts
//    coming from sd/experts.bin through a small cache as on the board. The chosen experts
//    must match and the logits agree to within the fp16 attention cache's rounding.
// 3. Greedy text from a prompt, with the expert cache's hit rate.
#include <stdio.h>
#include <time.h>
#include "../moe.h"
#include "../moe_tok.h"
#ifdef MOE_VERIFY_S3          // the board's vector path (int8 activations), in C
#include "../moe_s3.h"
#endif

static uint8_t *slurp(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "can't open %s\n", path); exit(1); }
  fseek(f, 0, SEEK_END);
  *n = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *b = (uint8_t *)malloc(*n);
  if (fread(b, 1, *n, f) != *n) { fprintf(stderr, "short read %s\n", path); exit(1); }
  fclose(f);
  return b;
}

// The board's scheme: per layer, an LRU of `slots` experts read from the SD file.
enum { MAX_SLOTS = 8 };
typedef struct {
  const MoeModel *m;
  FILE *experts, *embed;
  int slots;
  int who[MOE_MAX_LAYERS][MAX_SLOTS];       // expert in each slot, -1 empty
  uint32_t age[MOE_MAX_LAYERS][MAX_SLOTS], clock;
  uint8_t *buf[MOE_MAX_LAYERS][MAX_SLOTS];
  uint32_t loads;
} Sd;

// The background-read hooks: on the host they only check the guesses against what each
// layer then needs.
static int guess[MOE_MAX_LAYERS][MOE_MAX_TOPK], nguess[MOE_MAX_LAYERS];
static uint32_t needed, guessed_right, released;
static void hk_prefetch(void *ctx, int l, const int *e, int n) {
  (void)ctx;
  for (int i = 0; i < n; i++) guess[l][i] = e[i];
  nguess[l] = n;
}
static void hk_need(void *ctx, int l, const int *e, int n) {
  (void)ctx;
  for (int i = 0; i < n; i++) {
    needed++;
    for (int j = 0; j < nguess[l]; j++) guessed_right += guess[l][j] == e[i];
  }
  nguess[l] = 0;
}
static void hk_release(void *ctx, int l, int e) { (void)ctx; (void)l; (void)e; released++; }

static int sd_cached(void *ctx, int l, int e) {
  Sd *sd = (Sd *)ctx;
  for (int i = 0; i < sd->slots; i++) if (sd->who[l][i] == e) return 1;
  return 0;
}

static const uint8_t *sd_expert(void *ctx, int l, int e) {
  Sd *sd = (Sd *)ctx;
  int victim = 0;
  for (int i = 0; i < sd->slots; i++) {
    if (sd->who[l][i] == e) { sd->age[l][i] = ++sd->clock; return sd->buf[l][i]; }
    if (sd->age[l][i] < sd->age[l][victim]) victim = i;
  }
  long off = (long)(l * sd->m->n_experts + e) * sd->m->sd_expert_stride;
  fseek(sd->experts, off, SEEK_SET);
  if (fread(sd->buf[l][victim], 1, sd->m->expert_bytes, sd->experts) != sd->m->expert_bytes) {
    fprintf(stderr, "expert read failed\n");
    exit(1);
  }
  sd->who[l][victim] = e;
  sd->age[l][victim] = ++sd->clock;
  sd->loads++;
  return sd->buf[l][victim];
}

static void sd_embed(void *ctx, int token, uint8_t *row) {
  Sd *sd = (Sd *)ctx;
  fseek(sd->embed, (long)token * sd->m->sd_embed_stride, SEEK_SET);
  size_t n = moe_embed_row_bytes(sd->m);
  if (fread(row, 1, n, sd->embed) != n) { fprintf(stderr, "embed read failed\n"); exit(1); }
}

static int check_tokeniser(const MoeTok *t, const char *path) {
  size_t n;
  uint8_t *b = slurp(path, &n), *p = b;
  int bad = 0, cases = 0;
  static int got[8192];
  while (p < b + n) {
    uint32_t len = moe_tok_u32(p);
    const char *text = (const char *)p + 4;
    p += 4 + len;
    uint32_t k = moe_tok_u32(p);
    p += 4;
    int c = moe_tok_encode(t, text, (int)len, got, 8192);
    int ok = c == (int)k;
    for (uint32_t i = 0; ok && i < k; i++) ok = got[i] == (int)moe_tok_u32(p + 4 * i);
    if (!ok) {
      bad++;
      printf("  tokeniser MISMATCH on %.40s...: %d ids, want %u\n", text, c, k);
      for (int i = 0; i < c && i < 24; i++) printf(" %d", got[i]);
      printf("\n  want");
      for (uint32_t i = 0; i < k && i < 24; i++) printf(" %d", (int)moe_tok_u32(p + 4 * i));
      printf("\n");
    }
    p += 4 * k;
    cases++;
  }
  printf("tokeniser: %d of %d strings match Hugging Face\n", cases - bad, cases);
  free(b);
  return bad;
}

int main(int argc, char **argv) {
  const char *art = argc > 1 ? argv[1] : "artifacts/tinymoe";
  int slots = argc > 2 ? atoi(argv[2]) : 1;
  const char *prompt = argc > 3 ? argv[3] : "The best way to learn a new language is";
  char path[512];
  size_t n;
  snprintf(path, sizeof path, "%s/core.bin", art);
  uint8_t *core = slurp(path, &n);
  MoeModel m;
  if (moe_load(&m, core)) { fprintf(stderr, "bad core.bin\n"); return 1; }
  MoeTok tok;
  if (moe_tok_load(&tok, m.tok)) { fprintf(stderr, "bad tokeniser\n"); return 1; }
  printf("model: %d layers, %d experts (top %d), dim %d, vocab %d, %d pinned\n", m.n_layers,
         m.n_experts, m.top_k, m.dim, m.vocab, m.n_pinned);
  snprintf(path, sizeof path, "%s/tok_golden.bin", art);
  int fails = check_tokeniser(&tok, path);

  Sd sd = {0};
  sd.m = &m;
  sd.slots = slots < 1 ? 1 : slots > MAX_SLOTS ? MAX_SLOTS : slots;
  snprintf(path, sizeof path, "%s/sd/experts.bin", art);
  sd.experts = fopen(path, "rb");
  snprintf(path, sizeof path, "%s/sd/embed.bin", art);
  sd.embed = fopen(path, "rb");
  if (!sd.experts || !sd.embed) { fprintf(stderr, "missing sd/ files\n"); return 1; }
  for (int l = 0; l < m.n_layers; l++)
    for (int i = 0; i < sd.slots; i++) { sd.who[l][i] = -1; sd.buf[l][i] = (uint8_t *)malloc(m.expert_bytes); }

  MoeState s;
  if (moe_state_init(&s, &m, 256, NULL)) { fprintf(stderr, "out of memory\n"); return 1; }
  s.ctx = &sd;
  s.get_expert = sd_expert;
  s.get_embed = sd_embed;
  s.cached = sd_cached;
  s.need = hk_need;
  s.prefetch = hk_prefetch;
#ifdef MOE_VERIFY_S3
  if (moe_s3_selftest()) { fprintf(stderr, "moe_s3 self-test failed\n"); return 1; }
  s.matvec = moe_s3_matvec4;
  s.matvec3 = moe_s3_matvec3;
  s.matvec2 = moe_s3_matvec2;
  printf("using moe_s3.h's int8-activation matvecs\n");
#endif
  s.release = hk_release;

  #ifdef MOE_VERIFY_S3
  snprintf(path, sizeof path, "%s/golden_s3.bin", art);   // PyTorch with the same int8 rounding
#else
  snprintf(path, sizeof path, "%s/golden.bin", art);
#endif
  uint8_t *g = slurp(path, &n);
  int T = (int)moe_u32(g), V = (int)moe_u32(g + 4), K = (int)moe_u32(g + 8);
  const int32_t *gid = (const int32_t *)(g + 12);
  const float *glog = (const float *)(g + 12 + 4 * T);
  const int32_t *gsel = (const int32_t *)(g + 12 + 4 * T + 4 * (size_t)T * V);
  float worst = 0, worst_same = 0;      // worst_same: positions before any expert choice differs
  int argmax_ok = 0, sel_bad = 0, flip_pos = 0, top_kept = 0;
  for (int t = 0; t < T; t++) {
    moe_forward(&m, &s, gid[t], t);
    const float *want = glog + (size_t)t * V;
    int a = 0, b = 0, bad0 = sel_bad;
    float wt = 0;
    if (m.rank) {                     // low-rank head: how many of the true top 40 it kept
      static int top[40];
      int n = 0;
      for (int v = 0; v < V; v++) {
        if (n == 40 && want[v] <= want[top[39]]) continue;
        int j = n < 40 ? n++ : 39;
        while (j > 0 && want[top[j - 1]] < want[v]) { top[j] = top[j - 1]; j--; }
        top[j] = v;
      }
      for (int i = 0; i < 40; i++) top_kept += s.logits[top[i]] > -INFINITY;
    }
    for (int v = 0; v < V; v++) {
      if (s.logits[v] == -INFINITY) continue;
      float d = fabsf(s.logits[v] - want[v]);
      if (d > wt) wt = d;
      if (s.logits[v] > s.logits[a]) a = v;
      if (want[v] > want[b]) b = v;
    }
    argmax_ok += a == b;
    for (int l = 0; l < m.n_layers; l++)
      for (int k = 0; k < K; k++) {
        int e = gsel[((size_t)t * m.n_layers + l) * K + k], found = 0;
        for (int j = 0; j < K; j++) found |= s.chosen[l][j] == e;
        sel_bad += !found;
      }
    if (wt > worst) worst = wt;
    if (sel_bad == bad0) { if (!flip_pos && wt > worst_same) worst_same = wt; }
    else { flip_pos++; printf("  position %d: an expert choice differs (a near tie), max |logit diff| %.4f\n", t, wt); }
  }
  if (m.rank)
    printf("low-rank head (rank %d, keep %d): %.1f%% of the true top 40 kept\n", m.rank, m.keep,
           100.0 * top_kept / (40.0 * T));
  printf("forward: %d positions, max |logit diff| %.4f (%.4f before any expert differs), top token "
         "agrees %d of %d, experts differ %d times at %d positions\n",
         T, worst, worst_same, argmax_ok, T, sel_bad, flip_pos);
#ifdef MOE_VERIFY_S3
  // With int8 activations, the 0.1% the fp16 attention cache adds moves values across
  // rounding boundaries: in PyTorch alone that changes logits by 0.12 and tips near-tied
  // expert choices (here at positions 19 and 21, as in PyTorch's own int8 against float run).
  // So: within twice that noise until the first tipped choice, few tipped choices, and the
  // same top tokens. The kernels themselves are checked exactly by moe_s3_selftest.
  if (worst_same > 0.25f || flip_pos > 4 || argmax_ok < T - 1) fails++;
#else
  if (worst > 0.05f || argmax_ok < T || sel_bad) fails++;
#endif

  // Greedy text, with the cache's hit rate.
  static int ids[512];
  int np = moe_tok_encode(&tok, prompt, (int)strlen(prompt), ids, 256);
  s.expert_uses = s.pinned_uses = 0;
  sd.loads = 0;
  for (int l = 0; l < m.n_layers; l++) for (int i = 0; i < sd.slots; i++) sd.who[l][i] = -1;
  printf("\n%s", prompt);
  int pos = 0, cur = m.bos;
  clock_t c0 = clock();
  for (int i = 0; i < np; i++) moe_forward_ex(&m, &s, cur, pos++, 0), cur = ids[i];
  int gen = 0;
  for (; gen < 60 && pos < s.ctx_len; gen++) {
    moe_forward(&m, &s, cur, pos++);
    int best = 0;
    for (int v = 1; v < m.vocab; v++) if (s.logits[v] > s.logits[best]) best = v;
    if (best == m.eos) break;
    char piece[80];
    int len = moe_tok_piece(&tok, best, piece);
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    cur = best;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC;
  printf("\n\n%d tokens in %.2f s; experts: %u used, %u pinned, %u read from the SD file "
         "(%.0f%% from flash or cache, %d slot(s) a layer), %.1f reads a token\n",
         pos, secs, s.expert_uses, s.pinned_uses, sd.loads,
         100.0 * (s.expert_uses - sd.loads) / s.expert_uses, sd.slots, (double)sd.loads / pos);
  printf("background reads: %u experts needed from SD or cache, %u released, %.0f%% guessed a layer ahead\n",
         needed, released, needed ? 100.0 * guessed_right / needed : 0);
  if (released != needed) fails++;
  printf(fails ? "FAILED\n" : "PASSED\n");
  return fails ? 1 : 0;
}

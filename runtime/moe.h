// Mixture-of-experts language model runtime: a Mixtral-layout model whose experts need not
// all be in memory. Written for TinyMoE-100m-2x8 on the ESP32-S3, with the experts on a
// microSD card; plain C, so the same code is checked on the host (host_verify/moe_verify.c).
//
// The model file (research/tinymoe/export.py writes it) is memory-mapped and holds what
// every token reads: attention, routers, norms, the output head, the tokeniser, and the most
// used experts ("pinned"). Every other expert, and the input embedding, come through two
// callbacks the app supplies, which on the board read the SD card:
//
//   const uint8_t *get_expert(void *ctx, int layer, int expert);   // expert_bytes, see below
//   void get_embed(void *ctx, int token, uint8_t *row);             // embed_row_bytes
//   int  cached(void *ctx, int layer, int expert);                  // optional: 1 if it is
//                                                                    // already in memory
// A token's two experts are fetched one after the other, the cached one first, so a cache of
// one expert per layer is enough. Pinned experts never reach get_expert.
//
// Three more optional callbacks let an app read experts in the background (on the board, the
// other core reads the SD card while this one computes):
//   void need(void *ctx, int layer, const int *experts, int n);      // this layer's, about to
//                                                                     // be used: start reading
//   void prefetch(void *ctx, int layer, const int *experts, int n);  // a guess at the next
//                                                                     // layer's
//   void release(void *ctx, int layer, int expert);                   // done with it
// The guess applies the next layer's router to the state right after this layer's attention,
// before its experts are added: on TinyMoE its top two name 82% of the next layer's experts.
// Only experts that are not pinned are passed. prefetch_k sets how many guesses (0: top-k);
// on the board 1 is fastest, as each wrong guess costs a whole SD read.
//
// Weights are 4-bit, one fp16 scale per 32 weights along each row, laid out for the
// ESP32-S3's vector unit (moe_s3.h): per matrix, the codes, rows x cols / 2 bytes, where
// every 32 columns of a row take 16 bytes, byte k holding column 32c + k in its low nibble
// and 32c + 16 + k in its high nibble, both two's-complement int4; then the scales,
// rows x cols / 32 fp16. An expert is w1 [ffn x dim], w3 [ffn x dim], w2 [dim x ffn].
// Experts may instead be 3-bit (header offset 96). A 3-bit weight is (d + 0.5) x scale,
// d -4..3, split as d = 2p + q (p = d >> 1, q = d & 1). Every 128 columns of a row take 48
// bytes, three 16-byte vectors P0, P1, Q: column 16i + k (i 0..7) has its p in byte k of P0
// (i < 4) or P1 (i >= 4) at bits 2(i % 4) .. 2(i % 4) + 1, and its q at bit i of byte k of
// Q. Then the same fp16 scales. Or 2-bit: a weight is (p + 0.5) x scale, p -2..1, in P0 and
// P1 as above with no Q, so every 128 columns take 32 bytes. The input embedding's rows (embed.bin) are 4-bit in the
// plain layout: two codes a byte, even column in the low nibble, stored + 8, then scales.
//
// File layout, little endian. Header (offsets from the file's start):
//    0 "TMOE"  4 version (4)  8 dim  12 layers  16 heads  20 kv heads  24 experts  28 top-k
//   32 ffn  36 vocab  40 group (32)  44 rope theta (f32)  48 rms eps (f32)  52 pinned count
//   56 layer table  60 final norm  64 output head  68 tokeniser  72 its bytes
//   76 expert bytes  80 SD expert stride  84 SD embedding stride  88 bos  92 eos
//   96 expert bits (2, 3 or 4)  100 skip share (f32): a 2nd expert whose share of the two
//   experts' weight is below this is left out (0: never)  104 head rank R (0: none)
//  108 keep K  112 head A [vocab x R] (4-bit)  116 head B [R x dim] (float): A B is a rank-R
//   copy of the output head; every token's scores come from it, then only the K best are
//   scored with the full head and every other token gets -inf
//  120 the always-run experts (0: none): their width, then each layer's offset
//  124 the token router (0: none): shift, window, dim, then the offsets of its embedding
//   [vocab + 1 x dim], mix [window x dim], norm [dim] and output [layers x experts, dim] (float)
//  128 pinned: (layer x experts + expert, offset) pairs of uint32
// Layer table: per layer, 7 uint32 offsets: attention norm, FFN norm, q, k, v, o (4-bit), router
// (float [experts x dim]).
//
//   MoeModel m; MoeState s;
//   moe_load(&m, mapped_file);
//   moe_state_init(&s, &m, ctx_len, alloc);      // NULL alloc: malloc
//   s.get_expert = ...; s.get_embed = ...; s.ctx = ...;
//   moe_forward(&m, &s, token, pos);             // s.logits: next-token scores
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MOE_MAX_LAYERS 16
#define MOE_MAX_PINNED 64
#define MOE_MAX_EXPERTS 16
#define MOE_MAX_TOPK 4
#define MOE_RECENT 16
#define MOE_MAX_ROUTE_DIM 128

// Define MOE_PROFILE, with moe_now() in microseconds and these two totals, to time the work
// between the matvecs: attention over the cache, and the low-rank head's selection.
#ifdef MOE_PROFILE
int64_t moe_now(void);
extern int64_t moe_attn_core_us, moe_head_extra_us;
#define MOE_TIC(t) int64_t t = moe_now()
#define MOE_TOC(t, acc) (acc += moe_now() - t)
#else
#define MOE_TIC(t)
#define MOE_TOC(t, acc)
#endif

typedef struct {
  int dim, n_layers, n_heads, n_kv, n_experts, top_k, ffn, vocab, group, n_pinned, bos, eos, expert_bits;
  int rank, keep;
  float theta, eps, skip_share;
  uint32_t expert_bytes, sd_expert_stride, sd_embed_stride, tok_bytes;
  const uint8_t *base, *tok, *head, *head_a;
  const float *head_b;
  // Optional: an expert every token runs, and a router that picks every layer's experts from
  // the last route_window tokens alone (route_shift 1: those before the token itself).
  int shared_ffn, route_shift, route_window, route_dim;
  const uint8_t *shared[MOE_MAX_LAYERS];
  const float *route_emb, *route_mix, *route_norm, *route_out;
  const float *final_norm;
  const float *attn_norm[MOE_MAX_LAYERS], *ffn_norm[MOE_MAX_LAYERS], *router[MOE_MAX_LAYERS];
  const uint8_t *wq[MOE_MAX_LAYERS], *wk[MOE_MAX_LAYERS], *wv[MOE_MAX_LAYERS], *wo[MOE_MAX_LAYERS];
  const uint8_t *pinned[MOE_MAX_LAYERS * MOE_MAX_EXPERTS];   // NULL: not pinned
} MoeModel;

// y[rows] = W x. Replace on the board with a faster or two-core version; it must give the
// same result as moe_matvec_q4.
typedef void (*MoeMatvec)(const uint8_t *w, int rows, int cols, const float *x, float *y);

typedef struct {
  int ctx_len;
  float *x, *h, *q, *k, *v, *att, *score, *a, *b, *y, *logits;
  int8_t *kcache, *vcache;              // int8, [layer][pos][kv heads x head dim]
  float *kscale, *vscale;               // one per [layer][pos][kv head]: max |value| / 127
  float *z, *exact;                     // the low-rank head's: B h, and the kept tokens' scores
  int *cand;                            // the kept tokens
  uint8_t *rows;                        // their full-head rows, gathered
  int kept_only;                        // low-rank head: leave logits unset, use cand and exact
  float rope_cos[64], rope_sin[64];     // this position's, head dim / 2
  void *ctx;
  const uint8_t *(*get_expert)(void *ctx, int layer, int expert);
  void (*get_embed)(void *ctx, int token, uint8_t *row);
  int (*cached)(void *ctx, int layer, int expert);
  void (*need)(void *ctx, int layer, const int *experts, int n);
  void (*prefetch)(void *ctx, int layer, const int *experts, int n);
  void (*release)(void *ctx, int layer, int expert);
  int prefetch_k;
  MoeMatvec matvec;                     // 4-bit matrices
  MoeMatvec matvec3;                    // 3-bit experts
  MoeMatvec matvec2;                    // 2-bit experts
  int recent[MOE_RECENT];               // the last tokens, by position
  float *route;                         // the token router's scores, [layer][expert]
  int chosen[MOE_MAX_LAYERS][MOE_MAX_TOPK];   // the last token's experts, for tests and stats
  uint32_t expert_uses, pinned_uses;
} MoeState;

static inline uint32_t moe_u32(const uint8_t *p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static inline float moe_f16(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
  if (exp == 0) {
    if (!man) bits = sign;
    else {                                   // subnormal: normalise
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; exp--; }
      bits = sign | exp << 23 | (man & 0x3FF) << 13;
    }
  } else if (exp == 31) bits = sign | 0x7F800000 | man << 13;
  else bits = sign | (exp + 127 - 15) << 23 | man << 13;
  float f;
  memcpy(&f, &bits, 4);
  return f;
}

static inline uint16_t moe_to_f16(float f) {   // round to nearest even; no NaN in practice
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFF;
  if (exp >= 31) return (uint16_t)(sign | 0x7C00);
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    man |= 0x800000;
    int shift = 14 - exp;
    uint32_t h = man >> shift, rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) h++;
    return (uint16_t)(sign | h);
  }
  uint32_t h = (uint32_t)exp << 10 | man >> 13, rem = man & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
  return (uint16_t)(sign | h);
}

// The scalar 4-bit matvec every other version must match (within rounding), for rows
// r0 .. r1 - 1 only, so it can be shared between cores.
static void moe_matvec_q4_rows(const uint8_t *w, int rows, int cols, const float *x, float *y, int r0, int r1) {
  const uint8_t *scales = w + (size_t)rows * cols / 2;
  int groups = cols / 32;
  for (int r = r0; r < r1; r++) {
    const uint8_t *c = w + (size_t)r * cols / 2;
    const uint8_t *s = scales + (size_t)r * groups * 2;
    float sum = 0;
    for (int g = 0; g < groups; g++, c += 16) {
      const float *xg = x + g * 32;
      float acc = 0;
      for (int k = 0; k < 16; k++)
        acc += (float)((int8_t)(c[k] << 4) >> 4) * xg[k] + (float)((int8_t)c[k] >> 4) * xg[16 + k];
      sum += acc * moe_f16((uint16_t)(s[2 * g] | s[2 * g + 1] << 8));
    }
    y[r] = sum;
  }
}

static void moe_matvec_q4(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  moe_matvec_q4_rows(w, rows, cols, x, y, 0, rows);
}

static size_t moe_q4_bytes(int rows, int cols) { return (size_t)rows * cols / 2 + (size_t)rows * cols / 16; }

// A 3-bit code d (-4..3) from the layout above: column 16i + k of a 48-byte block.
static inline int moe_q3_code(const uint8_t *blk, int i, int k) {
  int p = blk[(i >> 2) * 16 + k] >> (2 * (i & 3)) & 3;
  return 2 * (p >= 2 ? p - 4 : p) + (blk[32 + k] >> i & 1);
}

// The scalar 3-bit matvec, for rows r0 .. r1 - 1.
static void moe_matvec_q3_rows(const uint8_t *w, int rows, int cols, const float *x, float *y, int r0, int r1) {
  const uint8_t *scales = w + (size_t)rows * cols * 3 / 8;
  int groups = cols / 32;
  for (int r = r0; r < r1; r++) {
    const uint8_t *blk = w + (size_t)r * cols * 3 / 8;
    const uint8_t *s = scales + (size_t)r * groups * 2;
    float sum = 0;
    for (int b = 0; b < cols / 128; b++, blk += 48)
      for (int gi = 0; gi < 4; gi++) {
        const float *xg = x + b * 128 + gi * 32;
        float acc = 0;
        for (int i = 0; i < 2; i++)
          for (int k = 0; k < 16; k++) acc += ((float)moe_q3_code(blk, 2 * gi + i, k) + 0.5f) * xg[16 * i + k];
        int g = b * 4 + gi;
        sum += acc * moe_f16((uint16_t)(s[2 * g] | s[2 * g + 1] << 8));
      }
    y[r] = sum;
  }
}

static void moe_matvec_q3(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  moe_matvec_q3_rows(w, rows, cols, x, y, 0, rows);
}

static size_t moe_q3_bytes(int rows, int cols) { return (size_t)rows * cols * 3 / 8 + (size_t)rows * cols / 16; }

// A 2-bit code p (-2..1): column 16i + k of a 32-byte block.
static inline int moe_q2_code(const uint8_t *blk, int i, int k) {
  int p = blk[(i >> 2) * 16 + k] >> (2 * (i & 3)) & 3;
  return p >= 2 ? p - 4 : p;
}

// The scalar 2-bit matvec, for rows r0 .. r1 - 1.
static void moe_matvec_q2_rows(const uint8_t *w, int rows, int cols, const float *x, float *y, int r0, int r1) {
  const uint8_t *scales = w + (size_t)rows * cols / 4;
  int groups = cols / 32;
  for (int r = r0; r < r1; r++) {
    const uint8_t *blk = w + (size_t)r * cols / 4;
    const uint8_t *s = scales + (size_t)r * groups * 2;
    float sum = 0;
    for (int b = 0; b < cols / 128; b++, blk += 32)
      for (int gi = 0; gi < 4; gi++) {
        const float *xg = x + b * 128 + gi * 32;
        float acc = 0;
        for (int i = 0; i < 2; i++)
          for (int k = 0; k < 16; k++) acc += ((float)moe_q2_code(blk, 2 * gi + i, k) + 0.5f) * xg[16 * i + k];
        int g = b * 4 + gi;
        sum += acc * moe_f16((uint16_t)(s[2 * g] | s[2 * g + 1] << 8));
      }
    y[r] = sum;
  }
}

static void moe_matvec_q2(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  moe_matvec_q2_rows(w, rows, cols, x, y, 0, rows);
}

static size_t moe_q2_bytes(int rows, int cols) { return (size_t)rows * cols / 4 + (size_t)rows * cols / 16; }

static size_t moe_expert_mat_bytes(const MoeModel *m, int rows, int cols) {
  return m->expert_bits == 3 ? moe_q3_bytes(rows, cols) : m->expert_bits == 2 ? moe_q2_bytes(rows, cols)
                                                                              : moe_q4_bytes(rows, cols);
}

// Returns 0, or -1 for a file this runtime does not read.
static int moe_load(MoeModel *m, const uint8_t *base) {
  if (memcmp(base, "TMOE", 4) || moe_u32(base + 4) != 4) return -1;
  memset(m, 0, sizeof *m);
  m->base = base;
  m->dim = moe_u32(base + 8);        m->n_layers = moe_u32(base + 12);
  m->n_heads = moe_u32(base + 16);   m->n_kv = moe_u32(base + 20);
  m->n_experts = moe_u32(base + 24); m->top_k = moe_u32(base + 28);
  m->ffn = moe_u32(base + 32);       m->vocab = moe_u32(base + 36);
  m->group = moe_u32(base + 40);
  memcpy(&m->theta, base + 44, 4);   memcpy(&m->eps, base + 48, 4);
  m->n_pinned = moe_u32(base + 52);
  if (m->n_layers > MOE_MAX_LAYERS || m->n_experts > MOE_MAX_EXPERTS || m->top_k > MOE_MAX_TOPK ||
      m->n_pinned > MOE_MAX_PINNED || m->group != 32 || m->dim / m->n_heads > 128 ||
      m->dim % 128 || m->ffn % 128)
    return -1;
  const uint8_t *lt = base + moe_u32(base + 56);
  for (int l = 0; l < m->n_layers; l++, lt += 28) {
    m->attn_norm[l] = (const float *)(base + moe_u32(lt));
    m->ffn_norm[l] = (const float *)(base + moe_u32(lt + 4));
    m->wq[l] = base + moe_u32(lt + 8);
    m->wk[l] = base + moe_u32(lt + 12);
    m->wv[l] = base + moe_u32(lt + 16);
    m->wo[l] = base + moe_u32(lt + 20);
    m->router[l] = (const float *)(base + moe_u32(lt + 24));
  }
  m->final_norm = (const float *)(base + moe_u32(base + 60));
  m->head = base + moe_u32(base + 64);
  m->tok = base + moe_u32(base + 68);
  m->tok_bytes = moe_u32(base + 72);
  m->expert_bytes = moe_u32(base + 76);
  m->sd_expert_stride = moe_u32(base + 80);
  m->sd_embed_stride = moe_u32(base + 84);
  m->bos = moe_u32(base + 88);
  m->eos = moe_u32(base + 92);
  m->expert_bits = (int)moe_u32(base + 96);
  memcpy(&m->skip_share, base + 100, 4);
  m->rank = (int)moe_u32(base + 104);
  m->keep = (int)moe_u32(base + 108);
  if (m->rank) {
    if (m->rank % 32 || m->rank > m->dim || m->keep < 1 || m->keep > m->vocab) return -1;
    m->head_a = base + moe_u32(base + 112);
    m->head_b = (const float *)(base + moe_u32(base + 116));
  }
  uint32_t sh = moe_u32(base + 120), rt = moe_u32(base + 124);
  if (sh) {
    m->shared_ffn = (int)moe_u32(base + sh);
    if (m->shared_ffn % 128) return -1;
    for (int l = 0; l < m->n_layers; l++) m->shared[l] = base + moe_u32(base + sh + 4 + 4 * l);
  }
  if (rt) {
    m->route_shift = (int)moe_u32(base + rt);
    m->route_window = (int)moe_u32(base + rt + 4);
    m->route_dim = (int)moe_u32(base + rt + 8);
    if (m->route_window + m->route_shift > MOE_RECENT || m->route_dim > MOE_MAX_ROUTE_DIM) return -1;
    m->route_emb = (const float *)(base + moe_u32(base + rt + 12));
    m->route_mix = (const float *)(base + moe_u32(base + rt + 16));
    m->route_norm = (const float *)(base + moe_u32(base + rt + 20));
    m->route_out = (const float *)(base + moe_u32(base + rt + 24));
  }
  if (m->expert_bits < 2 || m->expert_bits > 4) return -1;
  if (m->expert_bytes != 2 * moe_expert_mat_bytes(m, m->ffn, m->dim) + moe_expert_mat_bytes(m, m->dim, m->ffn)) return -1;
  for (int i = 0; i < m->n_pinned; i++) {
    uint32_t idx = moe_u32(base + 128 + 8 * i), off = moe_u32(base + 132 + 8 * i);
    if (idx >= (uint32_t)(m->n_layers * m->n_experts)) return -1;
    m->pinned[idx] = base + off;
  }
  return 0;
}

static size_t moe_embed_row_bytes(const MoeModel *m) { return moe_q4_bytes(1, m->dim); }

// The attention cache: int8 keys and values, and a float scale per position and kv head.
static size_t moe_kv_bytes(const MoeModel *m, int ctx_len) {
  size_t slots = (size_t)m->n_layers * ctx_len;
  return 2 * slots * (m->n_kv * (m->dim / m->n_heads)) + 2 * slots * m->n_kv * sizeof(float);
}

// alloc: for the KV cache and buffers (PSRAM on the board). Returns 0 or -1.
static int moe_state_init(MoeState *s, const MoeModel *m, int ctx_len, void *(*alloc)(size_t)) {
  if (!alloc) alloc = malloc;
  memset(s, 0, sizeof *s);
  int D = m->dim, KVD = m->n_kv * (m->dim / m->n_heads);
  s->ctx_len = ctx_len;
  int FM = m->ffn > m->shared_ffn ? m->ffn : m->shared_ffn;
  size_t floats = 4 * (size_t)D + 2 * (size_t)KVD + D + ctx_len + 2 * (size_t)FM + D + m->vocab;
  float *f = (float *)alloc(floats * sizeof(float));
  uint8_t *kv = (uint8_t *)alloc(moe_kv_bytes(m, ctx_len));
  if (!f || !kv) return -1;
  s->x = f; f += D;  s->h = f; f += D;  s->q = f; f += D;  s->att = f; f += D;
  s->k = f; f += KVD;  s->v = f; f += KVD;  s->y = f; f += D;
  s->score = f; f += ctx_len;  s->a = f; f += FM;  s->b = f; f += FM;
  s->logits = f;
  size_t slots = (size_t)m->n_layers * ctx_len;
  s->kscale = (float *)kv;                  // the floats first, so they stay aligned
  s->vscale = s->kscale + slots * m->n_kv;
  s->kcache = (int8_t *)(s->vscale + slots * m->n_kv);
  s->vcache = s->kcache + slots * KVD;
  if (m->rank) {
    s->z = (float *)alloc((size_t)(m->rank + m->keep) * sizeof(float));
    s->cand = (int *)alloc((size_t)m->keep * sizeof(int));
    uint8_t *r = (uint8_t *)alloc(moe_q4_bytes(m->keep, D) + 16);
    if (!s->z || !s->cand || !r) return -1;
    s->exact = s->z + m->rank;
    s->rows = r + (-(uintptr_t)r & 15);      // the vector kernels want 16-byte rows
  }
  if (m->route_out) {
    s->route = (float *)alloc((size_t)m->n_layers * m->n_experts * sizeof(float));
    if (!s->route) return -1;
  }
  s->matvec = moe_matvec_q4;
  s->matvec3 = moe_matvec_q3;
  s->matvec2 = moe_matvec_q2;
  return 0;
}

static void moe_rms(float *out, const float *x, const float *w, int n, float eps) {
  float ss = 0;
  for (int i = 0; i < n; i++) ss += x[i] * x[i];
  float r = 1.0f / sqrtf(ss / n + eps);
  for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

// Hugging Face's rotate_half: dimension i pairs with i + head dim / 2.
static void moe_rope(float *v, int heads, int dh, const float *cs, const float *sn) {
  int half = dh / 2;
  for (int h = 0; h < heads; h++, v += dh)
    for (int i = 0; i < half; i++) {
      float a = v[i], b = v[i + half];
      v[i] = a * cs[i] - b * sn[i];
      v[i + half] = b * cs[i] + a * sn[i];
    }
}

static const uint8_t *moe_expert(const MoeModel *m, MoeState *s, int l, int e) {
  s->expert_uses++;
  const uint8_t *p = m->pinned[l * m->n_experts + e];
  if (p) { s->pinned_uses++; return p; }
  return s->get_expert(s->ctx, l, e);
}

// The token router's scores for every layer, from the tokens up to position last.
static void moe_route(const MoeModel *m, MoeState *s, int last) {
  float sum[MOE_MAX_ROUTE_DIM] = {0}, h[MOE_MAX_ROUTE_DIM];
  int R = m->route_dim;
  for (int j = 0; j < m->route_window; j++) {
    int t = last - j, id = t < 0 ? m->vocab : s->recent[t % MOE_RECENT];   // row vocab: before the text
    const float *e = m->route_emb + (size_t)id * R, *mix = m->route_mix + j * R;
    for (int i = 0; i < R; i++) sum[i] += e[i] * (1 + mix[i]);
  }
  moe_rms(h, sum, m->route_norm, R, m->eps);
  for (int o = 0; o < m->n_layers * m->n_experts; o++) {
    const float *w = m->route_out + (size_t)o * R;
    float d = 0;
    for (int i = 0; i < R; i++) d += w[i] * h[i];
    s->route[o] = d;
  }
}

// Softmax over a layer's scores, the top k with their shares in wsel, and how many of them to
// run: a weak 2nd expert (its share of the two below the model's skip share) is left out.
static int moe_pick(const MoeModel *m, const float *score, int *sel, float *wsel, float *wsum) {
  int E = m->n_experts;
  float gl[MOE_MAX_EXPERTS], gmax = -1e30f, gsum = 0;
  for (int e = 0; e < E; e++) if (score[e] > gmax) gmax = score[e];
  for (int e = 0; e < E; e++) { gl[e] = expf(score[e] - gmax); gsum += gl[e]; }
  *wsum = 0;
  for (int k = 0; k < m->top_k; k++) {
    int best = -1;
    for (int e = 0; e < E; e++) {
      int taken = 0;
      for (int j = 0; j < k; j++) taken |= sel[j] == e;
      if (!taken && (best < 0 || gl[e] > gl[best])) best = e;
    }
    sel[k] = best;
    wsel[k] = gl[best] / gsum;
    *wsum += wsel[k];
  }
  if (m->top_k == 2 && m->skip_share > 0 && wsel[1] / *wsum < m->skip_share) { *wsum = wsel[0]; return 1; }
  return m->top_k;
}

// Ask for every layer's experts at once, from the token router's scores.
static void moe_route_prefetch(const MoeModel *m, MoeState *s) {
  if (!s->prefetch) return;
  for (int l = 0; l < m->n_layers; l++) {
    int sel[MOE_MAX_TOPK], list[MOE_MAX_TOPK], nl = 0;
    float wsel[MOE_MAX_TOPK], wsum;
    int n = moe_pick(m, s->route + l * m->n_experts, sel, wsel, &wsum);
    for (int k = 0; k < n; k++) if (!m->pinned[l * m->n_experts + sel[k]]) list[nl++] = sel[k];
    if (nl) s->prefetch(s->ctx, l, list, nl);
  }
}

static void moe_heap_down(int *hp, int n, int i, const float *v) {
  for (;;) {
    int c = 2 * i + 1;
    if (c >= n) return;
    if (c + 1 < n && v[hp[c + 1]] < v[hp[c]]) c++;
    if (v[hp[c]] >= v[hp[i]]) return;
    int t = hp[i]; hp[i] = hp[c]; hp[c] = t;
    i = c;
  }
}

// The output head: every token's score, or with a low-rank head the K best exactly and -inf
// for the rest (the sampler only draws from the top few).
static void moe_head(const MoeModel *m, MoeState *s) {
  int D = m->dim, V = m->vocab, R = m->rank, K = m->keep;
  if (!R) { s->matvec(m->head, V, D, s->h, s->logits); return; }
  MOE_TIC(t0);
  for (int i = 0; i < R; i++) {
    const float *b = m->head_b + (size_t)i * D;
    float t = 0;
    for (int j = 0; j < D; j++) t += b[j] * s->h[j];
    s->z[i] = t;
  }
  float *lg = s->logits;
  MOE_TOC(t0, moe_head_extra_us);
  s->matvec(m->head_a, V, R, s->z, lg);       // rough scores
  MOE_TIC(t1);
  int *hp = s->cand;                          // a min-heap of the K best
  for (int v = 0; v < K; v++) hp[v] = v;
  for (int i = K / 2 - 1; i >= 0; i--) moe_heap_down(hp, K, i, lg);
  for (int v = K; v < V; v++)
    if (lg[v] > lg[hp[0]]) { hp[0] = v; moe_heap_down(hp, K, 0, lg); }
  size_t rb = (size_t)D / 2, sb = (size_t)D / 16;
  const uint8_t *scales = m->head + (size_t)V * rb;
  for (int i = 0; i < K; i++) {
    memcpy(s->rows + i * rb, m->head + (size_t)hp[i] * rb, rb);
    memcpy(s->rows + K * rb + i * sb, scales + (size_t)hp[i] * sb, sb);
  }
  MOE_TOC(t1, moe_head_extra_us);
  s->matvec(s->rows, K, D, s->h, s->exact);
  if (s->kept_only) return;
  MOE_TIC(t2);
  for (int v = 0; v < V; v++) lg[v] = -INFINITY;
  for (int i = 0; i < K; i++) lg[hp[i]] = s->exact[i];
  MOE_TOC(t2, moe_head_extra_us);
}

// One token at position pos (0 .. ctx_len - 1). want_logits 0 skips the output head, for
// prompt tokens whose scores nobody reads.
static void moe_forward_ex(const MoeModel *m, MoeState *s, int token, int pos, int want_logits) {
  int D = m->dim, H = m->n_heads, KV = m->n_kv, Dh = D / H, KVD = KV * Dh, F = m->ffn, E = m->n_experts;
  int rep = H / KV;
  {
    uint8_t row[512];
    s->get_embed(s->ctx, token, row);
    const uint8_t *sc = row + D / 2;
    for (int i = 0; i < D; i += 2) {
      float scale = moe_f16((uint16_t)(sc[(i / 32) * 2] | sc[(i / 32) * 2 + 1] << 8));
      s->x[i] = (float)((row[i / 2] & 15) - 8) * scale;
      s->x[i + 1] = (float)((row[i / 2] >> 4) - 8) * scale;
    }
  }
  s->recent[pos % MOE_RECENT] = token;
  if (m->route_out) {
    moe_route(m, s, pos - m->route_shift);
    moe_route_prefetch(m, s);
  }
  for (int i = 0; i < Dh / 2; i++) {
    double inv = pow((double)m->theta, -2.0 * i / Dh);
    float ang = (float)((double)pos * inv);
    s->rope_cos[i] = cosf(ang);
    s->rope_sin[i] = sinf(ang);
  }
  float scale = 1.0f / sqrtf((float)Dh);
  for (int l = 0; l < m->n_layers; l++) {
    moe_rms(s->h, s->x, m->attn_norm[l], D, m->eps);
    s->matvec(m->wq[l], D, D, s->h, s->q);
    s->matvec(m->wk[l], KVD, D, s->h, s->k);
    s->matvec(m->wv[l], KVD, D, s->h, s->v);
    moe_rope(s->q, H, Dh, s->rope_cos, s->rope_sin);
    moe_rope(s->k, KV, Dh, s->rope_cos, s->rope_sin);
    MOE_TIC(ta);
    int8_t *kc = s->kcache + (size_t)l * s->ctx_len * KVD, *vc = s->vcache + (size_t)l * s->ctx_len * KVD;
    float *ks = s->kscale + (size_t)l * s->ctx_len * KV, *vs = s->vscale + (size_t)l * s->ctx_len * KV;
    for (int j = 0; j < KV; j++)              // int8 per head vector, as PyTorch's kv8
      for (int which = 0; which < 2; which++) {
        const float *src = (which ? s->v : s->k) + j * Dh;
        int8_t *dst = (which ? vc : kc) + (size_t)pos * KVD + j * Dh;
        float mx = 0;
        for (int i = 0; i < Dh; i++) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
        float sc = (mx == 0 ? 1.0f : mx) / 127.0f;
        for (int i = 0; i < Dh; i++) dst[i] = (int8_t)lrintf(src[i] / sc);
        (which ? vs : ks)[(size_t)pos * KV + j] = sc;
      }
    for (int h = 0; h < H; h++) {
      const float *q = s->q + h * Dh;
      int kvh = h / rep;
      float mx = -1e30f;
      for (int t = 0; t <= pos; t++) {
        const int8_t *kt = kc + (size_t)t * KVD + kvh * Dh;
        float d = 0;
        for (int i = 0; i < Dh; i++) d += q[i] * (float)kt[i];
        d *= scale * ks[(size_t)t * KV + kvh];
        s->score[t] = d;
        if (d > mx) mx = d;
      }
      float sum = 0;
      for (int t = 0; t <= pos; t++) { s->score[t] = expf(s->score[t] - mx); sum += s->score[t]; }
      float *o = s->att + h * Dh;
      for (int i = 0; i < Dh; i++) o[i] = 0;
      for (int t = 0; t <= pos; t++) {
        const int8_t *vt = vc + (size_t)t * KVD + kvh * Dh;
        float w = s->score[t] / sum * vs[(size_t)t * KV + kvh];
        for (int i = 0; i < Dh; i++) o[i] += w * (float)vt[i];
      }
    }
    MOE_TOC(ta, moe_attn_core_us);
    s->matvec(m->wo[l], D, D, s->att, s->y);
    for (int i = 0; i < D; i++) s->x[i] += s->y[i];

    // Router: softmax over the experts, the top k, their weights renormalised.
    moe_rms(s->h, s->x, m->ffn_norm[l], D, m->eps);
    float own[MOE_MAX_EXPERTS];
    const float *score = own;
    if (m->route_out) score = s->route + l * E;
    else
      for (int e = 0; e < E; e++) {
        const float *r = m->router[l] + (size_t)e * D;
        float d = 0;
        for (int i = 0; i < D; i++) d += r[i] * s->h[i];
        own[e] = d;
      }
    int sel[MOE_MAX_TOPK];
    float wsel[MOE_MAX_TOPK], wsum;
    int use_k = moe_pick(m, score, sel, wsel, &wsum);
    for (int k = 0; k < m->top_k; k++) s->chosen[l][k] = sel[k];
    // Tell the app which experts this layer uses, then guess the next layer's, so both can be
    // read while this layer computes.
    if (s->need) {
      int list[MOE_MAX_TOPK], nl = 0;
      for (int k = 0; k < use_k; k++) if (!m->pinned[l * E + sel[k]]) list[nl++] = sel[k];
      if (nl) s->need(s->ctx, l, list, nl);
    }
    if (m->route_shift && l + 1 == m->n_layers) {   // the next token's experts are already known
      moe_route(m, s, pos);
      moe_route_prefetch(m, s);
    }
    if (s->prefetch && !m->route_out && l + 1 < m->n_layers) {
      float *g = s->b;                       // free until the experts run
      moe_rms(g, s->x, m->ffn_norm[l + 1], D, m->eps);
      float gs[MOE_MAX_EXPERTS];
      for (int e = 0; e < E; e++) {
        const float *r = m->router[l + 1] + (size_t)e * D;
        float d = 0;
        for (int i = 0; i < D; i++) d += r[i] * g[i];
        gs[e] = d;
      }
      int list[MOE_MAX_TOPK], nl = 0, taken = 0;
      int kg = s->prefetch_k > 0 && s->prefetch_k < m->top_k ? s->prefetch_k : m->top_k;
      for (int k = 0; k < kg; k++) {
        int best = -1;
        for (int e = 0; e < E; e++)
          if (!(taken >> e & 1) && (best < 0 || gs[e] > gs[best])) best = e;
        taken |= 1 << best;
        if (!m->pinned[(l + 1) * E + best]) list[nl++] = best;
      }
      if (nl) s->prefetch(s->ctx, l + 1, list, nl);
    }
    for (int i = 0; i < D; i++) s->y[i] = 0;
    float *acc = s->att;                    // free again: an expert's output before weighting
    MoeMatvec mv = m->expert_bits == 3 ? s->matvec3 : m->expert_bits == 2 ? s->matvec2 : s->matvec;
    if (m->shared_ffn) {                     // first: it needs nothing from the card
      int Fs = m->shared_ffn;
      const uint8_t *w1 = m->shared[l], *w3 = w1 + moe_expert_mat_bytes(m, Fs, D), *w2 = w3 + moe_expert_mat_bytes(m, Fs, D);
      mv(w1, Fs, D, s->h, s->a);
      mv(w3, Fs, D, s->h, s->b);
      for (int i = 0; i < Fs; i++) s->a[i] = s->a[i] / (1.0f + expf(-s->a[i])) * s->b[i];
      mv(w2, D, Fs, s->a, s->y);
    }
    // Cached or pinned experts first, so fetching one never evicts the other.
    int order[MOE_MAX_TOPK], n = 0;
    for (int pass = 0; pass < 2; pass++)
      for (int k = 0; k < use_k; k++) {
        int e = sel[k];
        int ready = m->pinned[l * E + e] || (s->cached && s->cached(s->ctx, l, e));
        if (ready == !pass) order[n++] = k;
      }
    for (int j = 0; j < use_k; j++) {
      int k = order[j];
      const uint8_t *w1 = moe_expert(m, s, l, sel[k]);
      const uint8_t *w3 = w1 + moe_expert_mat_bytes(m, F, D), *w2 = w3 + moe_expert_mat_bytes(m, F, D);
      mv(w1, F, D, s->h, s->a);
      mv(w3, F, D, s->h, s->b);
      for (int i = 0; i < F; i++) s->a[i] = s->a[i] / (1.0f + expf(-s->a[i])) * s->b[i];
      mv(w2, D, F, s->a, acc);
      if (s->release && !m->pinned[l * E + sel[k]]) s->release(s->ctx, l, sel[k]);
      float w = wsel[k] / wsum;
      for (int i = 0; i < D; i++) s->y[i] += w * acc[i];
    }
    for (int i = 0; i < D; i++) s->x[i] += s->y[i];
  }
  if (!want_logits) return;
  moe_rms(s->h, s->x, m->final_norm, D, m->eps);
  moe_head(m, s);
}

static void moe_forward(const MoeModel *m, MoeState *s, int token, int pos) {
  moe_forward_ex(m, s, token, pos, 1);
}

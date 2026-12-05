/* MIT License. Original esp32-ai (c) 2026 Viacheslav Sierbov.
 * The PIE kernels in llm_s3_dot.S and the restaging below follow msb-msb/esp32-ai
 * (c) 2026 Mark Bartlett / InsiderLLM, branch int4-core.
 *
 * ESP32-S3 SIMD matvecs for llm.h, as an add-on: llm.h is unchanged, and this plugs into
 * its layer_matvec and head_matvec hooks.
 *
 *   #include "llm.h"
 *   #include "llm_s3.h"         // and put llm_s3_dot.S next to it
 *   ...
 *   llm_load(base, &model);
 *   int n = llm_s3_init(&model, NULL, 1, 96 * 1024);
 *       // NULL: 16-byte aligned PSRAM; 1: both cores; up to 96 KB of weights in internal RAM
 *   if (n < 0) ...                          // hooks untouched, the scalar path still runs
 *
 * An app with several models calls llm_s3_init once for each: the tensors of every model
 * stay packed (up to LLM_S3_MAX_TENSORS in all, enough for five 6-layer models), and
 * sram_bytes is each call's own budget. llm_s3_bytes and llm_s3_sram_used count all of
 * them.
 *
 * At init every tensor (the core ones and the output head) is restaged from the model's
 * 4-bit codes into the kernels' packed int4 layout, and every row of every tensor is run
 * once through the SIMD path and compared, bit for bit, with llm.h's scalar int8 path
 * (matvec_q8_range). Any difference and init leaves the hooks alone and returns
 * LLM_S3_SELFTEST_FAILED.
 *
 * With LLM_KV_QUANT (llm.h's quantised attention cache), the cache's two dot products run
 * on the vector unit too, and with dual_core the heads of each layer are split across
 * both cores. Include this file before llm.h then, so llm.h picks up the kernels.
 *
 * The output equals llm.h built with LLM_INT8_ACT: activations are quantised to int8
 * once per matvec, exactly as quantize_act does. It differs slightly from the default
 * float-activation path (matvec_q).
 *
 * Layout: each 4-bit group (t->group columns, usually 128) is padded with zero weights to
 * a whole number of 32-column chunks. A tensor's groups are stored one after another,
 * each as rows x chunks x 16 bytes, so one kernel call covers a block of rows of one
 * group. The float tail adds the groups in order, the same expression as matvec_q8_range,
 * so results are bit-identical.
 */
#ifndef LLM_S3_H
#define LLM_S3_H

#if defined(LLM_KV_QUANT) && defined(__XTENSA__)
#if defined(LLM_H) && !defined(LLM_DOT_S8V)
#error "with LLM_KV_QUANT, include llm_s3.h before llm.h"
#endif
#include <stdint.h>
static int32_t llm_s3_kv_dot8(const int8_t *a, const int8_t *b, int nvec);
static int64_t llm_s3_kv_dot16(const int16_t *a, const int16_t *b, int nvec);
#define LLM_DOT_S8V llm_s3_kv_dot8
#define LLM_DOT_S16V llm_s3_kv_dot16
#endif

#include "llm.h"

#if defined(__XTENSA__)
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif
void llm_s3_dot96_s4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
void llm_s3_dot128_s4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
void llm_s3_dot_s4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows,
                   uint32_t chunks);
int32_t llm_s3_dot_s8v(const int8_t *a, const int8_t *b, uint32_t nvec);
int64_t llm_s3_dot_s16v(const int16_t *a, const int16_t *b, uint32_t nvec);
#ifdef __cplusplus
}
#endif

#define LLM_S3_BLOCK 64                       /* rows per kernel call */
#ifndef LLM_S3_MAX_TENSORS
#define LLM_S3_MAX_TENSORS (2 + 7 * LLM_MAX_LAYERS)   /* across every model */
#endif
#define LLM_S3_ALLOC_FAILED -1
#define LLM_S3_SELFTEST_FAILED -2

typedef struct {
  const QT *t;
  const uint8_t *w;     /* groups one after another, each rows x chunks x 16 bytes */
  const float *sc;      /* rows x n_groups scales, half2float'd once */
  int cf, cl;           /* chunks in a full group, and in the last group */
} LlmS3Tensor;

static LlmS3Tensor llm_s3_t[LLM_S3_MAX_TENSORS];
static int llm_s3_n;
static size_t llm_s3_bytes;             /* packed weights + scales, every model so far */
static size_t llm_s3_sram_used;         /* of which in internal RAM */
/* Activations for the matvec in flight, 16-byte aligned; the extra 32 bytes keep the
 * kernels' reads of a padded last chunk inside the buffer. Padded columns have zero
 * weights, so whatever those bytes hold adds nothing. */
static int8_t llm_s3_xq[LLM_Q8_MAX_INPUT + 32] __attribute__((aligned(16)));

static inline int llm_s3_code(const QT *t, int r, int j) {   /* file code, 0..15 */
  uint8_t b = t->codes[(size_t)r * t->row_bytes + (j >> 1)];
  return (j & 1) ? (b >> 4) : (b & 0xF);
}

static inline size_t llm_s3_group_bytes(const QT *t, int chunks) {
  return (size_t)t->rows * chunks * 16;
}

/* Packed weights then float scales, in one 16-byte aligned buffer. */
static size_t llm_s3_tensor_bytes(const QT *t, int cf, int cl) {
  size_t w = (size_t)(t->n_groups - 1) * llm_s3_group_bytes(t, cf) + llm_s3_group_bytes(t, cl);
  return w + (size_t)t->rows * t->n_groups * sizeof(float);
}

static void llm_s3_pack(LlmS3Tensor *k, uint8_t *buf) {
  const QT *t = k->t;
  int ng = t->n_groups;
  uint8_t *w = buf;
  for (int gi = 0; gi < ng; gi++) {
    int ch = gi < ng - 1 ? k->cf : k->cl;
    int begin = gi * t->group, end = begin + t->group;
    if (end > t->cols) end = t->cols;
    for (int r = 0; r < t->rows; r++) {
      uint8_t *dst = w + (size_t)r * ch * 16;
      for (int c = 0; c < ch; c++)
        for (int b = 0; b < 16; b++) {
          int jl = begin + 32 * c + b, jh = jl + 16;
          int lo = jl < end ? llm_s3_code(t, r, jl) - 8 : 0;
          int hi = jh < end ? llm_s3_code(t, r, jh) - 8 : 0;
          dst[16 * c + b] = (uint8_t)((lo & 0xF) | ((hi & 0xF) << 4));
        }
    }
    w += llm_s3_group_bytes(t, ch);
  }
  float *sc = (float *)w;
  for (size_t i = 0; i < (size_t)t->rows * ng; i++) sc[i] = half2float(t->scales[i]);
  k->w = buf;
  k->sc = sc;
}

/* Exact int32 dots of n rows of one group. */
static inline void llm_s3_dots(const uint8_t *w, const int8_t *x, int32_t *d, int n, int chunks) {
#if defined(__XTENSA__)
  if (chunks == 3) llm_s3_dot96_s4(w, x, d, (uint32_t)n);
  else if (chunks == 4) llm_s3_dot128_s4(w, x, d, (uint32_t)n);
  else llm_s3_dot_s4(w, x, d, (uint32_t)n, (uint32_t)chunks);
#else
  /* Reference for host tests: the same packed layout, in C. */
  for (int r = 0; r < n; r++) {
    const uint8_t *row = w + (size_t)r * chunks * 16;
    int32_t acc = 0;
    for (int c = 0; c < chunks; c++)
      for (int b = 0; b < 16; b++) {
        int lo = (int8_t)(row[16 * c + b] << 4) >> 4, hi = (int8_t)row[16 * c + b] >> 4;
        acc += lo * x[32 * c + b] + hi * x[32 * c + 16 + b];
      }
    d[r] = acc;
  }
#endif
}

/* Rows [row_begin, row_end) of y = W x, from activations already quantised into xq. */
static void llm_s3_range(const LlmS3Tensor *k, const int8_t *xq, float x_scale, float *y,
                         int row_begin, int row_end) {
  const QT *t = k->t;
  int ng = t->n_groups;
  int32_t d[LLM_S3_BLOCK];
  float acc[LLM_S3_BLOCK];
  for (int r0 = row_begin; r0 < row_end; r0 += LLM_S3_BLOCK) {
    int n = row_end - r0 < LLM_S3_BLOCK ? row_end - r0 : LLM_S3_BLOCK;
    for (int i = 0; i < n; i++) acc[i] = 0.f;
    const uint8_t *gw = k->w;
    for (int gi = 0; gi < ng; gi++) {
      int ch = gi < ng - 1 ? k->cf : k->cl;
      llm_s3_dots(gw + (size_t)r0 * ch * 16, xq + gi * t->group, d, n, ch);
      const float *sc = k->sc + (size_t)r0 * ng + gi;
      for (int i = 0; i < n; i++) acc[i] += (float)d[i] * sc[(size_t)i * ng];
      gw += llm_s3_group_bytes(t, ch);
    }
    for (int i = 0; i < n; i++) y[r0 + i] = acc[i] * x_scale;
  }
}

static const LlmS3Tensor *llm_s3_find(const QT *t) {
  for (int i = 0; i < llm_s3_n; i++) if (llm_s3_t[i].t == t) return &llm_s3_t[i];
  return NULL;
}

/* ---- attention-cache dot products ------------------------------------------------------ */
#if defined(LLM_KV_QUANT) && defined(__XTENSA__)
/* The vector kernels need 16-byte aligned rows, which an odd seq_len breaks for the
 * transposed values, and the s16 sum is exact only up to 64 vectors: anything else takes
 * llm.h's scalar reference. */
static int32_t llm_s3_kv_dot8(const int8_t *a, const int8_t *b, int nvec) {
  if (((uintptr_t)a | (uintptr_t)b) & 15) return llm_dot_s8v_scalar(a, b, nvec);
  return llm_s3_dot_s8v(a, b, (uint32_t)nvec);
}
static int64_t llm_s3_kv_dot16(const int16_t *a, const int16_t *b, int nvec) {
  if ((((uintptr_t)a | (uintptr_t)b) & 15) || nvec > 64) return llm_dot_s16v_scalar(a, b, nvec);
  return llm_s3_dot_s16v(a, b, (uint32_t)nvec);
}

/* Both kernels against the scalar reference on extreme and mixed values. */
static int llm_s3_kv_check(void) {
  static int8_t a8[64] __attribute__((aligned(16))), b8[64] __attribute__((aligned(16)));
  static int16_t a16[512] __attribute__((aligned(16))), b16[512] __attribute__((aligned(16)));
  for (int i = 0; i < 64; i++) {
    a8[i] = (int8_t)((i % 3 == 0) ? 127 : (i % 3 == 1) ? -127 : i * 37 - 90);
    b8[i] = (int8_t)((i % 5 == 0) ? -127 : i * 11 - 60);
  }
  for (int i = 0; i < 512; i++) {
    a16[i] = (int16_t)((i % 4 == 0) ? 32767 : (i % 4 == 1) ? -32767 : i * 251 - 30000);
    b16[i] = (int16_t)((i % 7 == 0) ? 32767 : 32767 - i * 13);
  }
  int bad = 0;
  for (int n = 1; n <= 4; n++) bad += llm_s3_dot_s8v(a8, b8, n) != llm_dot_s8v_scalar(a8, b8, n);
  for (int n = 1; n <= 64; n++) bad += llm_s3_dot_s16v(a16, b16, n) != llm_dot_s16v_scalar(a16, b16, n);
  return bad;
}
#endif

/* ---- the hook, with an optional second core ------------------------------------------ */
#if defined(__XTENSA__)
static TaskHandle_t llm_s3_worker_h, llm_s3_caller_h;
static const LlmS3Tensor *llm_s3_job_k;
static float llm_s3_job_xs;
static float *llm_s3_job_y;
static int llm_s3_job_split;
#if defined(LLM_KV_QUANT)
static Model *llm_s3_job_m;             /* non-NULL: the job is attention, not a matvec */
static Scratch *llm_s3_job_s;
static int llm_s3_job_l, llm_s3_job_pos;
#endif

static void llm_s3_worker(void *arg) {
  (void)arg;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
#if defined(LLM_KV_QUANT)
    if (llm_s3_job_m) {
      Scratch *s = llm_s3_job_s;
      llm_attend_heads(llm_s3_job_m, s, llm_s3_job_l, llm_s3_job_pos, 0, llm_s3_job_split,
                       s->q8b, s->w16b, s->scoresb);
      xTaskNotifyGive(llm_s3_caller_h);
      continue;
    }
#endif
    llm_s3_range(llm_s3_job_k, llm_s3_xq, llm_s3_job_xs, llm_s3_job_y, 0, llm_s3_job_split);
    xTaskNotifyGive(llm_s3_caller_h);
  }
}

#if defined(LLM_KV_QUANT)
/* llm.h's attn_heads hook: the worker takes the first half of the heads with the second
 * set of temporaries, this core the rest. Heads write separate slices of s->att. */
static void llm_s3_attn_par(Model *m, Scratch *s, int l, int pos) {
  int H = m->c.n_heads;
  llm_s3_caller_h = xTaskGetCurrentTaskHandle();
  llm_s3_job_m = m; llm_s3_job_s = s; llm_s3_job_l = l; llm_s3_job_pos = pos;
  llm_s3_job_split = H / 2;
  xTaskNotifyGive(llm_s3_worker_h);
  llm_attend_heads(m, s, l, pos, H / 2, H, s->q8, s->w16, s->scores);
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}
#endif
#endif

static void llm_s3_matvec(const QT *t, const float *x, float *y) {
  const LlmS3Tensor *k = llm_s3_find(t);
  if (!k) { MATVEC(t, x, y); return; }
  float xs;
  quantize_act(x, t->cols, llm_s3_xq, &xs);
#if defined(__XTENSA__)
  if (llm_s3_worker_h && t->rows >= 128) {        /* top half here, bottom half on core 0 */
    llm_s3_caller_h = xTaskGetCurrentTaskHandle();
#if defined(LLM_KV_QUANT)
    llm_s3_job_m = NULL;
#endif
    llm_s3_job_k = k; llm_s3_job_xs = xs; llm_s3_job_y = y; llm_s3_job_split = t->rows / 2;
    xTaskNotifyGive(llm_s3_worker_h);
    llm_s3_range(k, llm_s3_xq, xs, y, llm_s3_job_split, t->rows);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    return;
  }
#endif
  llm_s3_range(k, llm_s3_xq, xs, y, 0, t->rows);
}

/* ---- init ------------------------------------------------------------------------------ */
static void *llm_s3_default_alloc(size_t n) {
#if defined(__XTENSA__)
  return heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
#else
  return aligned_alloc(16, (n + 15) & ~(size_t)15);
#endif
}

/* Every row through the SIMD path against matvec_q8_range, on an activation with both
 * signs, a wide spread of sizes and one exact maximum. Returns mismatching rows. */
static int llm_s3_check(const LlmS3Tensor *k, float *ref, float *got) {
  const QT *t = k->t;
  static float x[LLM_Q8_MAX_INPUT];
  static int8_t xq[LLM_Q8_MAX_INPUT];
  for (int j = 0; j < t->cols; j++) x[j] = (float)((j * 37 + 11) % 255 - 127) / 31.f;
  x[t->cols / 2] = 5.f;
  float xs;
  quantize_act(x, t->cols, xq, &xs);
  matvec_q8_range(t, xq, xs, ref, 0, t->rows);
  quantize_act(x, t->cols, llm_s3_xq, &xs);
  llm_s3_range(k, llm_s3_xq, xs, got, 0, t->rows);
  int bad = 0;
  for (int r = 0; r < t->rows; r++) if (memcmp(&ref[r], &got[r], sizeof(float))) bad++;
  return bad;
}

/* Restage, self-test and hook in every core tensor and the output head. alloc must return
 * 16-byte aligned memory (NULL: PSRAM). dual_core starts a worker task on core 0 that
 * takes half the rows of each matvec of 128 rows or more. sram_bytes lets up to that many
 * bytes of packed weights go in internal RAM instead, which is faster than PSRAM: every
 * weight is read once per token, so any byte moved saves the same, and tensors are placed
 * first come, first served until the budget or the free RAM runs out. Leave the app the
 * internal RAM it needs. Returns the number of tensors now on the SIMD path, or a negative
 * LLM_S3_* code with the hooks untouched. */
static int llm_s3_init(Model *m, void *(*alloc)(size_t), int dual_core, size_t sram_bytes) {
  if (!alloc) alloc = llm_s3_default_alloc;
  const QT *ts[2 + 7 * LLM_MAX_LAYERS];
  int nt = 0, maxrows = 0, first = llm_s3_n;   /* this model's tensors start at first */
  size_t bytes = 0, sram = 0;
  ts[nt++] = &m->ple_model_proj;
  for (int l = 0; l < m->c.n_layers; l++) {
    ts[nt++] = &m->qkv[l];      ts[nt++] = &m->attn_proj[l];
    ts[nt++] = &m->gate[l];     ts[nt++] = &m->up[l];   ts[nt++] = &m->down[l];
    ts[nt++] = &m->ple_gate[l]; ts[nt++] = &m->ple_proj[l];
  }
  ts[nt++] = &m->out_head;
  for (int i = 0; i < nt; i++) {
    const QT *t = ts[i];
    if (t->n_groups > 1 && t->group % 32) continue;   /* groups must start on a chunk */
    if (t->cols > LLM_Q8_MAX_INPUT) continue;
    if (llm_s3_n == LLM_S3_MAX_TENSORS) { llm_s3_n = first; return LLM_S3_ALLOC_FAILED; }
    LlmS3Tensor *k = &llm_s3_t[llm_s3_n];
    int full = t->group < t->cols ? t->group : t->cols;
    int last = t->cols - (t->n_groups - 1) * t->group;
    k->t = t;
    k->cf = (full + 31) / 32;
    k->cl = (last + 31) / 32;
    size_t n = llm_s3_tensor_bytes(t, k->cf, k->cl);
    uint8_t *buf = NULL;
#if defined(__XTENSA__)
    if (sram + n <= sram_bytes) {
      buf = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      if (buf) sram += n;
    }
#else
    (void)sram_bytes;
#endif
    if (!buf) buf = (uint8_t *)alloc(n);
    if (!buf || ((uintptr_t)buf & 15)) { llm_s3_n = first; return LLM_S3_ALLOC_FAILED; }
    llm_s3_pack(k, buf);
    bytes += n;
    llm_s3_n++;
    if (t->rows > maxrows) maxrows = t->rows;
  }
  float *ref = (float *)malloc((size_t)maxrows * sizeof(float));
  float *got = (float *)malloc((size_t)maxrows * sizeof(float));
  if (!ref || !got) { free(ref); free(got); llm_s3_n = first; return LLM_S3_ALLOC_FAILED; }
  int bad = 0;
  for (int i = first; i < llm_s3_n; i++) bad += llm_s3_check(&llm_s3_t[i], ref, got);
  free(ref);
  free(got);
#if defined(LLM_KV_QUANT) && defined(__XTENSA__)
  bad += llm_s3_kv_check();
#endif
  if (bad) { llm_s3_n = first; return LLM_S3_SELFTEST_FAILED; }
  llm_s3_bytes += bytes;
  llm_s3_sram_used += sram;
#if defined(__XTENSA__)
  if (dual_core && !llm_s3_worker_h)
    xTaskCreatePinnedToCore(llm_s3_worker, "llm_s3", 4096, NULL, 2, &llm_s3_worker_h, 0);
#if defined(LLM_KV_QUANT)
  /* Needs the second set of temporaries llm_kv_quant_bind sets up. */
  if (llm_s3_worker_h) m->attn_heads = llm_s3_attn_par;
#endif
#else
  (void)dual_core;
#endif
  m->layer_matvec = llm_s3_matvec;
  m->head_matvec = llm_s3_matvec;
  return llm_s3_n - first;
}

#endif

// ESP32-S3 vector matvecs for moe.h: the 4-bit (moe_matvec_q4), 3-bit (moe_matvec_q3) and
// 2-bit (moe_matvec_q2) layouts, on the chip's PIE unit (moe_s3_dot.S). Plug them into
// moe.h's hooks:
//
//   #include "moe.h"
//   #include "moe_s3.h"            // and build moe_s3_dot.S with the app
//   if (moe_s3_selftest() == 0) {
//     s.matvec = moe_s3_matvec4; s.matvec3 = moe_s3_matvec3; s.matvec2 = moe_s3_matvec2;
//   }
//
// Each matvec rounds its input to int8 once, one scale per 32 values (a single scale for
// the whole vector lets one large activation coarsen all the others: 4% error against 0.5%),
// takes exact int32 dot products of every 32-column group on the vector unit, and applies
// the group's weight and activation scales in float. Off the ESP32-S3 (the host check) the same dot products run in C, so the host
// sees exactly the board's arithmetic, and moe_s3_selftest compares the two on the board.
#pragma once
#include <math.h>
#include <stdint.h>
#include "moe.h"

#ifdef __cplusplus
extern "C" {
#endif
#if defined(__XTENSA__)
void moe_s3_dot4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows, uint32_t chunks);
void moe_s3_dot3(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows, uint32_t blocks);
void moe_s3_dot2(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows, uint32_t blocks);
#endif
#ifdef __cplusplus
}
#endif

#ifndef MOE_S3_MAX_COLS
#define MOE_S3_MAX_COLS 1024                  // the widest matrix input; a dense TinyMoE (1,536)
#endif                                        // builds with -DMOE_S3_MAX_COLS=2048
#define MOE_S3_BLOCK 32                       // rows per kernel call

static int8_t moe_s3_xq[MOE_S3_MAX_COLS] __attribute__((aligned(16)));
static int32_t moe_s3_d[MOE_S3_BLOCK * MOE_S3_MAX_COLS / 32];
static float moe_s3_xs[MOE_S3_MAX_COLS / 32];          // each group's activation scale

// The same dot products in C: the reference the kernels are tested against.
static void moe_s3_dot4_c(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int chunks) {
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < chunks; c++, w += 16) {
      int32_t acc = 0;
      for (int k = 0; k < 16; k++)
        acc += ((int8_t)(w[k] << 4) >> 4) * x[32 * c + k] + ((int8_t)w[k] >> 4) * x[32 * c + 16 + k];
      *out++ = acc;
    }
}

static void moe_s3_dot3_c(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int blocks) {
  for (int r = 0; r < rows; r++)
    for (int b = 0; b < blocks; b++, w += 48)
      for (int g = 0; g < 4; g++) {
        int32_t acc = 0;
        for (int i = 2 * g; i < 2 * g + 2; i++)
          for (int k = 0; k < 16; k++) acc += moe_q3_code(w, i, k) * x[128 * b + 16 * i + k];
        *out++ = acc;
      }
}

static void moe_s3_dot2_c(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int blocks) {
  for (int r = 0; r < rows; r++)
    for (int b = 0; b < blocks; b++, w += 32)
      for (int g = 0; g < 4; g++) {
        int32_t acc = 0;
        for (int i = 2 * g; i < 2 * g + 2; i++)
          for (int k = 0; k < 16; k++) acc += moe_q2_code(w, i, k) * x[128 * b + 16 * i + k];
        *out++ = acc;
      }
}

static inline void moe_s3_dots4(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int chunks) {
#if defined(__XTENSA__)
  moe_s3_dot4(w, x, out, (uint32_t)rows, (uint32_t)chunks);
#else
  moe_s3_dot4_c(w, x, out, rows, chunks);
#endif
}

static inline void moe_s3_dots3(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int blocks) {
#if defined(__XTENSA__)
  moe_s3_dot3(w, x, out, (uint32_t)rows, (uint32_t)blocks);
#else
  moe_s3_dot3_c(w, x, out, rows, blocks);
#endif
}

static inline void moe_s3_dots2(const uint8_t *w, const int8_t *x, int32_t *out, int rows, int blocks) {
#if defined(__XTENSA__)
  moe_s3_dot2(w, x, out, (uint32_t)rows, (uint32_t)blocks);
#else
  moe_s3_dot2_c(w, x, out, rows, blocks);
#endif
}

// fp16 to float; the shift-and-add path covers every normal value, which scales are.
static inline float moe_s3_f16(uint16_t h) {
  if ((h & 0x7C00) == 0 || (h & 0x7C00) == 0x7C00) return moe_f16(h);
  uint32_t b = ((uint32_t)(h & 0x8000) << 16) | (((uint32_t)(h & 0x7FFF) << 13) + 0x38000000u);
  float f;
  memcpy(&f, &b, 4);
  return f;
}

// x into moe_s3_xq, one scale per 32 values into moe_s3_xs (0 for an all-zero group).
static void moe_s3_quant(const float *x, int n) {
  for (int g = 0; g < n / 32; g++) {
    const float *xg = x + 32 * g;
    int8_t *q = moe_s3_xq + 32 * g;
    float mx = 0;
    for (int i = 0; i < 32; i++) { float a = fabsf(xg[i]); if (a > mx) mx = a; }
    if (mx == 0) { memset(q, 0, 32); moe_s3_xs[g] = 0; continue; }
    float inv = 127.0f / mx;
    for (int i = 0; i < 32; i++) q[i] = (int8_t)lrintf(xg[i] * inv);
    moe_s3_xs[g] = mx / 127.0f;
  }
}

static void moe_s3_matvec4(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  int groups = cols / 32;
  moe_s3_quant(x, cols);
  const uint8_t *scales = w + (size_t)rows * cols / 2;
  for (int r0 = 0; r0 < rows; r0 += MOE_S3_BLOCK) {
    int n = rows - r0 < MOE_S3_BLOCK ? rows - r0 : MOE_S3_BLOCK;
    moe_s3_dots4(w + (size_t)r0 * cols / 2, moe_s3_xq, moe_s3_d, n, groups);
    for (int i = 0; i < n; i++) {
      const uint8_t *s = scales + (size_t)(r0 + i) * groups * 2;
      const int32_t *d = moe_s3_d + i * groups;
      float sum = 0;
      for (int g = 0; g < groups; g++)
        sum += (float)d[g] * moe_s3_xs[g] * moe_s3_f16((uint16_t)(s[2 * g] | s[2 * g + 1] << 8));
      y[r0 + i] = sum;
    }
  }
}

// 3-bit and 2-bit weights are (d + 0.5) x scale, so a group's dot is (2 dot_d + sum x) / 2 x
// scale. The 1/2 is folded into the activation scales.
static void moe_s3_matvec_low(const uint8_t *w, int rows, int cols, const float *x, float *y, int bits) {
  int groups = cols / 32;
  moe_s3_quant(x, cols);
  int32_t xsum[MOE_S3_MAX_COLS / 32];
  float xs[MOE_S3_MAX_COLS / 32];
  for (int g = 0; g < groups; g++) {
    int32_t t = 0;
    for (int k = 0; k < 32; k++) t += moe_s3_xq[32 * g + k];
    xsum[g] = t;
    xs[g] = moe_s3_xs[g] * 0.5f;
  }
  size_t row_bytes = (size_t)cols * bits / 8;
  const uint8_t *scales = w + (size_t)rows * row_bytes;
  for (int r0 = 0; r0 < rows; r0 += MOE_S3_BLOCK) {
    int n = rows - r0 < MOE_S3_BLOCK ? rows - r0 : MOE_S3_BLOCK;
    if (bits == 3) moe_s3_dots3(w + r0 * row_bytes, moe_s3_xq, moe_s3_d, n, cols / 128);
    else moe_s3_dots2(w + r0 * row_bytes, moe_s3_xq, moe_s3_d, n, cols / 128);
    for (int i = 0; i < n; i++) {
      const uint8_t *s = scales + (size_t)(r0 + i) * groups * 2;
      const int32_t *d = moe_s3_d + i * groups;
      float sum = 0;
      for (int g = 0; g < groups; g++)
        sum += (float)(2 * d[g] + xsum[g]) * xs[g] * moe_s3_f16((uint16_t)(s[2 * g] | s[2 * g + 1] << 8));
      y[r0 + i] = sum;
    }
  }
}

static void moe_s3_matvec3(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  moe_s3_matvec_low(w, rows, cols, x, y, 3);
}

static void moe_s3_matvec2(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  moe_s3_matvec_low(w, rows, cols, x, y, 2);
}

// The kernels against the C dot products on pseudo-random weights and activations, all
// three layouts, extreme values included. Returns 0, or the number of mismatching dots.
static int moe_s3_selftest(void) {
  enum { ROWS = 8, COLS = 768 };
  static uint8_t w[ROWS * COLS / 2] __attribute__((aligned(16)));
  static int32_t a[2 * ROWS * COLS / 32], b[2 * ROWS * COLS / 32];
  uint32_t seed = 12345;
  for (size_t i = 0; i < sizeof w; i++) { seed = seed * 1664525u + 1013904223u; w[i] = (uint8_t)(seed >> 24); }
  for (int i = 0; i < COLS; i++) {
    seed = seed * 1664525u + 1013904223u;
    moe_s3_xq[i] = i < 32 ? (int8_t)(i & 1 ? 127 : -127) : (int8_t)(seed >> 24);
  }
  int bad = 0;
  moe_s3_dots4(w, moe_s3_xq, a, ROWS, COLS / 32);
  moe_s3_dot4_c(w, moe_s3_xq, b, ROWS, COLS / 32);
  for (int i = 0; i < ROWS * COLS / 32; i++) bad += a[i] != b[i];
  moe_s3_dots3(w, moe_s3_xq, a, ROWS * 4 / 3, COLS / 128);   // 3-bit rows are 3/4 the bytes
  moe_s3_dot3_c(w, moe_s3_xq, b, ROWS * 4 / 3, COLS / 128);
  for (int i = 0; i < (ROWS * 4 / 3) * COLS / 32; i++) bad += a[i] != b[i];
  moe_s3_dots2(w, moe_s3_xq, a, ROWS * 2, COLS / 128);       // 2-bit rows are half the bytes
  moe_s3_dot2_c(w, moe_s3_xq, b, ROWS * 2, COLS / 128);
  for (int i = 0; i < ROWS * 2 * COLS / 32; i++) bad += a[i] != b[i];
  return bad;
}

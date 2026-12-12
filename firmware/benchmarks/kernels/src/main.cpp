// Is each TinyMoE matvec bound by compute or by reading its weights? Times the vector
// kernels of runtime/moe_s3.h on the same weights in internal SRAM, PSRAM and flash
// (memory-mapped, as TinyMoE keeps its head and pinned experts), and the raw read speed of
// each. Prints one line per measurement, then "done".
#include <Arduino.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "moe.h"
#include "moe_s3.h"

struct Shape { const char *name; int bits, rows, cols; };
// TinyMoE's experts (3-bit, D 384, F 768) and a slice of its 4-bit output head (32000 x 384).
static const Shape SHAPES[] = {
  {"q3 expert w1 768x384", 3, 768, 384},
  {"q3 expert w2 384x768", 3, 384, 768},
  {"q4 head 256x384", 4, 256, 384},
};
static const int REPS = 7;

static size_t codeBytes(const Shape &s) { return (size_t)s.rows * s.cols * s.bits / 8; }
static size_t allBytes(const Shape &s) { return codeBytes(s) + (size_t)s.rows * s.cols / 32 * 2; }

static uint8_t *evict;                         // read between runs so nothing starts cached
static void flushCache() {
  volatile uint32_t sink = 0;
  for (int i = 0; i < 131072; i += 32) sink += evict[i];
}

static float x[MOE_S3_MAX_COLS], y[2048];

// Median of REPS runs, in microseconds.
template <typename F> static int64_t timeIt(F f) {
  int64_t t[REPS];
  for (int r = 0; r < REPS; r++) {
    flushCache();
    int64_t t0 = esp_timer_get_time();
    f();
    t[r] = esp_timer_get_time() - t0;
  }
  for (int i = 1; i < REPS; i++)
    for (int j = i; j > 0 && t[j] < t[j - 1]; j--) { int64_t s = t[j]; t[j] = t[j - 1]; t[j - 1] = s; }
  return t[REPS / 2];
}

static int64_t readUs(const uint8_t *p, size_t n) {
  return timeIt([&] {
    volatile uint32_t sink = 0;
    const uint32_t *w = (const uint32_t *)p;
    uint32_t s = 0;
    for (size_t i = 0; i < n / 4; i++) s += w[i];
    sink = s;
  });
}

static int64_t dotUs(const Shape &s, const uint8_t *w) {
  return timeIt([&] {
    if (s.bits == 3) moe_s3_dots3(w, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 128);
    else moe_s3_dots4(w, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 32);
    for (int r0 = MOE_S3_BLOCK; r0 < s.rows; r0 += MOE_S3_BLOCK) {
      const uint8_t *wr = w + (size_t)r0 * s.cols * s.bits / 8;
      if (s.bits == 3) moe_s3_dots3(wr, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 128);
      else moe_s3_dots4(wr, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 32);
    }
  });
}

static int64_t matvecUs(const Shape &s, const uint8_t *w) {
  return timeIt([&] {
    if (s.bits == 3) moe_s3_matvec3(w, s.rows, s.cols, x, y);
    else moe_s3_matvec4(w, s.rows, s.cols, x, y);
  });
}

// Random codes; every scale fp16 1.0, so no scale takes moe_s3_f16's slow path.
static void fill(uint8_t *w, const Shape &s) {
  uint32_t seed = 12345;
  for (size_t i = 0; i < codeBytes(s); i++) { seed = seed * 1664525u + 1013904223u; w[i] = seed >> 24; }
  for (size_t i = codeBytes(s); i < allBytes(s); i += 2) { w[i] = 0x00; w[i + 1] = 0x3C; }
}

static void line(const char *what, const char *where, int64_t us, size_t bytes) {
  Serial.printf("%-22s %-6s %8lld us  %6.2f MB/s of weights\n", what, where, (long long)us,
                bytes / (double)us);
}

static void runShapes(const uint8_t *flash) {
  for (const Shape &s : SHAPES) {
    size_t n = allBytes(s);
    uint8_t *sram = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t *psram = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
    Serial.printf("\n%s: %u bytes (%u of codes)\n", s.name, (unsigned)n, (unsigned)codeBytes(s));
    if (psram) fill(psram, s);
    if (sram) fill(sram, s);
    if (sram) {
      line("read", "sram", readUs(sram, n), n);
      line("dot kernel", "sram", dotUs(s, sram), codeBytes(s));
      line("matvec", "sram", matvecUs(s, sram), n);
    } else Serial.println("no room in internal SRAM");
    if (psram) {
      line("read", "psram", readUs(psram, n), n);
      line("dot kernel", "psram", dotUs(s, psram), codeBytes(s));
      line("matvec", "psram", matvecUs(s, psram), n);
    }
    if (flash) {   // TinyMoE's own core.bin bytes: scales are arbitrary, so codes only
      line("read", "flash", readUs(flash, n), n);
      line("dot kernel", "flash", dotUs(s, flash), codeBytes(s));
    }
    free(sram);
    free(psram);
  }
}

void setup() {
  Serial.begin(115200);
  delay(3000);
  Serial.printf("\nkernels: CPU %d MHz, vector selftest %s\n", getCpuFrequencyMhz(),
                moe_s3_selftest() == 0 ? "ok" : "FAILED");
  evict = (uint8_t *)heap_caps_malloc(131072, MALLOC_CAP_SPIRAM);
  uint32_t seed = 99;
  for (int i = 0; i < MOE_S3_MAX_COLS; i++) { seed = seed * 1664525u + 1013904223u; x[i] = (int32_t)seed / 2147483648.0f; }
  moe_s3_quant(x, MOE_S3_MAX_COLS);

  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  const void *fbase = nullptr;
  esp_partition_mmap_handle_t h;
  if (!part || esp_partition_mmap(part, 0, 1 << 20, ESP_PARTITION_MMAP_DATA, &fbase, &h) != ESP_OK) fbase = nullptr;
  const uint8_t *flash = (const uint8_t *)fbase;

  runShapes(flash);
  Serial.println("\ndone");
}

void loop() { delay(1000); }

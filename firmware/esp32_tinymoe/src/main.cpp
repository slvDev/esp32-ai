// TinyMoE-100m-2x8 on the M5Stack CoreS3: a 100M-parameter mixture-of-experts language
// model (huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained, MIT) whose 80 experts live on
// the microSD card. Each token uses 2 of the 8 experts in each of its 10 layers; the ones it
// needs come off the card, so the model can be far bigger than flash and PSRAM.
//
// Where everything is:
//   flash  (core.bin, memory-mapped)  attention, routers, norms, output head, tokeniser,
//                                     and the 12 most used experts ("pinned")
//   SD     /tinymoe/experts.bin       all 80 experts, 3-bit, about 0.4 MB each
//          /tinymoe/embed.bin         the input embedding, one row read per token
//   PSRAM                             a pool of cached experts (as many as fit, about 18),
//                                     shared by all layers; the attention cache
//
// A reader task on the other core fills the pool while this one computes: first the experts
// the current layer needs, then a guess at the next layer's most likely expert (its router
// applied a layer early). The card shares the SPI bus with the screen, so
// the screen is only drawn while the reader is idle.
//
// Serial (115200): type a prompt and Enter. "stat" lists the SD files; "put" is how
// tools/sd_upload.py copies them onto the card. Tap the screen for the demo prompt.
#include <M5Unified.h>
#include <SPI.h>
#include <SD.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"
#define MOE_PROFILE                           // moe.h times attention and the head's selection
int64_t moe_now(void) { return esp_timer_get_time(); }
int64_t moe_attn_core_us, moe_head_extra_us;
#include "moe.h"
#include "moe_s3.h"
#include "moe_tok.h"

static const char *DEMO = "The best way to learn a new language is";
// Optional, at byte 768 of core.bin (research/cardmoe/board_export.py writes it): "OPTS", a cap
// on the PSRAM expert buffers (0: none), the card folder and the demo prompt.
static const int OPTS = 768;
static int maxBufs = 0;
static char sdDir[40] = "/sd/tinymoe";
static char demo[128];
static const int CTX = 160;                 // attention cache length (tokens): room for one
                                            // more cached expert than 256 would leave
static const int MAX_NEW = 120;
static const float TEMPERATURE = 0.7f;
static const int TOP_K = 40;
static const size_t PSRAM_RESERVE = 256 * 1024;

static MoeModel model;
static MoeTok tok;
static MoeState st;
static bool modelOk, sdOk, filesOk;
static int expertFd = -1, embedFd = -1;

// ---- screen ------------------------------------------------------------------------------
static void drawStatus(const char *s) {
  int x = M5.Display.getCursorX(), y = M5.Display.getCursorY();   // where the answer goes on
  M5.Display.fillRect(0, 0, M5.Display.width(), 20, TFT_NAVY);
  M5.Display.setTextColor(TFT_WHITE, TFT_NAVY);
  M5.Display.setFont(&fonts::Font2);
  M5.Display.setCursor(4, 3);
  M5.Display.print(s);
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
  M5.Display.setCursor(x, y);
}

static void screenStatus(const char *fmt, ...) {
  char s[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  drawStatus(s);
}

static void status(const char *fmt, ...) {
  char s[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  Serial.println(s);
  drawStatus(s);
}

static void textStart(const char *prompt) {
  M5.Display.fillRect(0, 20, M5.Display.width(), M5.Display.height() - 20, TFT_BLACK);
  M5.Display.setFont(&fonts::Font2);
  M5.Display.setTextWrap(true);
  M5.Display.setCursor(0, 24);
  M5.Display.setTextColor(TFT_CYAN, TFT_BLACK);
  M5.Display.print(prompt);
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
}

static void textAdd(const char *s, int n) {
  for (int i = 0; i < n; i++) {
    if (M5.Display.getCursorY() > M5.Display.height() - 16) {   // full: start the page again
      M5.Display.fillRect(0, 20, M5.Display.width(), M5.Display.height() - 20, TFT_BLACK);
      M5.Display.setCursor(0, 24);
    }
    if ((uint8_t)s[i] < 0x80) M5.Display.print(s[i]);   // the screen font is ASCII only
  }
}

// ---- the SD card -------------------------------------------------------------------------
// Experts not pinned in flash are cached in a pool of PSRAM buffers shared by every layer;
// the least recently used one not in use goes. The reader task (core 0) fills buffers marked
// QUEUED: needed ones ("urgent") first, guesses after. A guess still being read is dropped as
// soon as a needed expert is waiting, so a wrong guess costs at most one 64 KB chunk.
enum : uint8_t { EMPTY, QUEUED, LOADING, READY };
struct Buf { int key; uint8_t state, urgent, busy, guessed; uint32_t age; uint8_t *p; };
enum { MAX_BUFS = 28, CHUNK = 65536 };
static Buf bufs[MAX_BUFS];
static int nBufs;
static uint32_t ageClock;
static portMUX_TYPE poolLock = portMUX_INITIALIZER_UNLOCKED;
static SemaphoreHandle_t readDone;           // given after every read, finished or dropped
static TaskHandle_t reader;
static SemaphoreHandle_t cardBus;            // held for each read: the screen shares the bus
static int urgentWaiting;                    // needed reads queued or loading (under poolLock)
static bool dropGuesses, readFailed;         // under poolLock
// For the stats line: reads finished, guesses read / then needed / dropped, time.
static uint32_t sdReads, guessReads, guessUsed, guessDropped;
static int64_t readUs, waitUs, embedUs;

static int findBuf(int key) {                // under poolLock
  for (int i = 0; i < nBufs; i++) if (bufs[i].state != EMPTY && bufs[i].key == key) return i;
  return -1;
}

static int freeBuf() {                       // under poolLock; -1: every buffer busy
  int best = -1;
  for (int i = 0; i < nBufs; i++) {
    Buf &b = bufs[i];
    if (b.state == EMPTY) return i;
    if (b.state == READY && !b.busy && (best < 0 || b.age < bufs[best].age)) best = i;
  }
  return best;
}

static void readerTask(void *) {
  for (;;) {
    int pick = -1;
    portENTER_CRITICAL(&poolLock);
    for (int i = 0; i < nBufs; i++) {
      Buf &b = bufs[i];
      if (b.state != QUEUED) continue;
      if (pick < 0 || b.urgent > bufs[pick].urgent || (b.urgent == bufs[pick].urgent && b.age < bufs[pick].age)) pick = i;
    }
    if (pick >= 0) bufs[pick].state = LOADING;
    portEXIT_CRITICAL(&poolLock);
    if (pick < 0) { ulTaskNotifyTake(pdTRUE, portMAX_DELAY); continue; }
    Buf &b = bufs[pick];
    int64_t t0 = esp_timer_get_time();
    size_t off = (size_t)b.key * model.sd_expert_stride, done = 0;
    bool ok = true, dropped = false;
    while (ok && done < model.expert_bytes) {
      portENTER_CRITICAL(&poolLock);
      dropped = !b.urgent && (urgentWaiting || dropGuesses);
      portEXIT_CRITICAL(&poolLock);
      if (dropped) break;
      size_t n = min((size_t)CHUNK, (size_t)model.expert_bytes - done);
      xSemaphoreTake(cardBus, portMAX_DELAY);
      ssize_t r = done || lseek(expertFd, off, SEEK_SET) == (off_t)off ? read(expertFd, b.p + done, n) : -1;
      xSemaphoreGive(cardBus);
      if (r <= 0) ok = false;
      else done += r;
      vTaskDelay(1);   // the SD driver busy-waits: let core 0's idle task run, or its watchdog fires
    }
    int64_t us = esp_timer_get_time() - t0;
    portENTER_CRITICAL(&poolLock);
    readUs += us;
    if (b.urgent) urgentWaiting--;
    if (!ok && b.urgent) readFailed = true;
    if (dropped || !ok) { b.state = EMPTY; b.key = -1; guessDropped += dropped; }
    else { b.state = READY; sdReads++; if (!b.urgent) guessReads++; }
    portEXIT_CRITICAL(&poolLock);
    xSemaphoreGive(readDone);
  }
}

static void wake() { xTaskNotifyGive(reader); }

// Waits until the reader has nothing left to do, dropping any guesses: the screen and the
// card share a bus, and nothing is read between tokens anyway.
static void waitIdle() {
  for (;;) {
    portENTER_CRITICAL(&poolLock);
    dropGuesses = true;
    bool busy = false;
    for (int i = 0; i < nBufs; i++) {
      if (bufs[i].state == QUEUED && !bufs[i].urgent) { bufs[i].state = EMPTY; bufs[i].key = -1; guessDropped++; }
      busy |= bufs[i].state == QUEUED || bufs[i].state == LOADING;
    }
    if (!busy) dropGuesses = false;
    portEXIT_CRITICAL(&poolLock);
    if (!busy) return;
    xSemaphoreTake(readDone, pdMS_TO_TICKS(50));
  }
}

// Between tokens, before the screen uses the bus. A model whose next token's experts are
// already known keeps reading them: the reader only pauses, between chunks.
static void pauseReads() {
  if (!model.route_shift) waitIdle();
  xSemaphoreTake(cardBus, portMAX_DELAY);
}
static void resumeReads() { xSemaphoreGive(cardBus); }

static void need(void *, int l, const int *experts, int n) {
  for (int j = 0; j < n; j++) {
    int key = l * model.n_experts + experts[j];
    for (;;) {
      portENTER_CRITICAL(&poolLock);
      int i = findBuf(key);
      bool got = true;
      if (i >= 0) {
        Buf &b = bufs[i];
        b.busy = 1;
        if (b.guessed) { guessUsed++; b.guessed = 0; }
        if (b.state != READY && !b.urgent) { b.urgent = 1; urgentWaiting++; }
      } else if ((i = freeBuf()) >= 0) {
        bufs[i] = {key, QUEUED, 1, 1, 0, ++ageClock, bufs[i].p};
        urgentWaiting++;
      } else got = false;
      portEXIT_CRITICAL(&poolLock);
      if (got) break;
      xSemaphoreTake(readDone, pdMS_TO_TICKS(50));   // every buffer busy: wait for one
    }
  }
  // Guesses for this layer (or earlier) not yet started and not needed: drop them.
  portENTER_CRITICAL(&poolLock);
  for (int i = 0; i < nBufs; i++) {
    Buf &b = bufs[i];
    if (b.state == QUEUED && !b.urgent && b.key / model.n_experts <= l) { b.state = EMPTY; b.key = -1; guessDropped++; }
  }
  portEXIT_CRITICAL(&poolLock);
  wake();
}

static void prefetch(void *, int l, const int *experts, int n) {
  portENTER_CRITICAL(&poolLock);
  for (int j = 0; j < n; j++) {
    int key = l * model.n_experts + experts[j];
    int i = findBuf(key);
    if (i >= 0) { bufs[i].age = ++ageClock; continue; }
    if ((i = freeBuf()) < 0) break;
    bufs[i] = {key, QUEUED, 0, 0, 1, ++ageClock, bufs[i].p};
  }
  portEXIT_CRITICAL(&poolLock);
  wake();
}

static void release(void *, int l, int e) {
  portENTER_CRITICAL(&poolLock);
  int i = findBuf(l * model.n_experts + e);
  if (i >= 0) bufs[i].busy = 0;
  portEXIT_CRITICAL(&poolLock);
}

static int cachedExpert(void *, int l, int e) {
  portENTER_CRITICAL(&poolLock);
  int i = findBuf(l * model.n_experts + e);
  bool ready = i >= 0 && bufs[i].state == READY;
  portEXIT_CRITICAL(&poolLock);
  return ready;
}

static const uint8_t *getExpert(void *, int l, int e) {
  int key = l * model.n_experts + e;
  int64_t t0 = esp_timer_get_time();
  for (;;) {
    portENTER_CRITICAL(&poolLock);
    int i = findBuf(key);
    bool ready = i >= 0 && bufs[i].state == READY, failed = readFailed;
    if (ready) bufs[i].age = ++ageClock;
    portEXIT_CRITICAL(&poolLock);
    if (ready) { waitUs += esp_timer_get_time() - t0; return bufs[i].p; }
    if (failed) { status("SD read failed: layer %d expert %d", l, e); while (1) delay(1000); }
    if (i < 0) need(nullptr, l, &e, 1);       // not asked for (shouldn't happen): ask now
    xSemaphoreTake(readDone, pdMS_TO_TICKS(50));
  }
}

static char readErr[48];                     // why the last readAt failed, for the status line

static bool readAt(int fd, size_t off, uint8_t *dst, size_t n) {
  off_t at = lseek(fd, off, SEEK_SET);
  if (at != (off_t)off) { snprintf(readErr, sizeof readErr, "seek %ld errno %d", (long)at, errno); return false; }
  while (n) {
    ssize_t r = read(fd, dst, n);
    if (r <= 0) { snprintf(readErr, sizeof readErr, "read %d of %u errno %d", (int)r, (unsigned)n, errno); return false; }
    dst += r;
    n -= r;
  }
  return true;
}

static void getEmbed(void *, int token, uint8_t *row) {
  int64_t t0 = esp_timer_get_time();
  xSemaphoreTake(cardBus, portMAX_DELAY);
  bool ok = readAt(embedFd, (size_t)token * model.sd_embed_stride, row, moe_embed_row_bytes(&model));
  xSemaphoreGive(cardBus);
  if (!ok) {
    status("SD read failed: embedding row %d, fd %d, %s", token, embedFd, readErr);
    while (1) delay(1000);
  }
  embedUs += esp_timer_get_time() - t0;
}

// The card shares its SPI bus with the screen, and GPIO 35 is both the card's data out and the
// screen's data/command line. Arduino's SD library leaves the screen working. ESP-IDF's SD SPI
// driver read about 10% faster, but once it mounted the card nothing more reached the screen.
static const char *sdDriver = "none";

static bool mountSd() {
  SPI.begin(36, 35, 37, 4);                     // shared with the screen; chip select 4
  if (!SD.begin(4, SPI, 25000000, "/sd", 5, false)) return false;
  sdDriver = "Arduino";
  return true;
}

static bool openSdFiles() {
  waitIdle();
  if (expertFd >= 0) close(expertFd);
  if (embedFd >= 0) close(embedFd);
  char path[64];
  snprintf(path, sizeof path, "%s/experts.bin", sdDir);
  expertFd = open(path, O_RDONLY);
  snprintf(path, sizeof path, "%s/embed.bin", sdDir);
  embedFd = open(path, O_RDONLY);
  struct stat a, b;
  bool ok = expertFd >= 0 && embedFd >= 0 && !fstat(expertFd, &a) && !fstat(embedFd, &b) &&
            (size_t)a.st_size >= (size_t)model.n_layers * model.n_experts * model.sd_expert_stride &&
            (size_t)b.st_size >= (size_t)model.vocab * model.sd_embed_stride;
  for (int i = 0; i < nBufs; i++) { bufs[i].state = EMPTY; bufs[i].key = -1; bufs[i].busy = 0; }
  filesOk = ok;
  return ok;
}

// ---- copying files onto the card over USB --------------------------------------------------
// "put NAME SIZE CRC": "go", then 64 KB at a time, each answered with "ok BYTES"; at the end
// "done CRC" (moved into place) or "bad CRC" (left as NAME.tmp). NAME.crc keeps "SIZE CRC".
static uint32_t crcTable[256];
static uint32_t crc32(uint32_t c, const uint8_t *p, size_t n) {
  if (!crcTable[1])
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t r = i;
      for (int k = 0; k < 8; k++) r = r & 1 ? 0xEDB88320u ^ (r >> 1) : r >> 1;
      crcTable[i] = r;
    }
  c = ~c;
  while (n--) c = crcTable[(c ^ *p++) & 0xFF] ^ (c >> 8);
  return ~c;
}

static bool knownName(const char *n) { return !strcmp(n, "experts.bin") || !strcmp(n, "embed.bin"); }

static void put(const char *args) {
  char name[32];
  unsigned long size, want;
  if (sscanf(args, "%31s %lu %lx", name, &size, &want) != 3 || !knownName(name)) { Serial.println("err usage"); return; }
  waitIdle();
  if (expertFd >= 0) { close(expertFd); expertFd = -1; }
  if (embedFd >= 0) { close(embedFd); embedFd = -1; }
  filesOk = false;
  for (int i = 0; i < nBufs; i++) { bufs[i].state = EMPTY; bufs[i].key = -1; }
  mkdir(sdDir, 0777);
  char path[64], tmp[72], crcPath[72];
  snprintf(path, sizeof path, "%s/%s", sdDir, name);
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  snprintf(crcPath, sizeof crcPath, "%s.crc", path);
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  static uint8_t *buf;
  if (!buf) buf = (uint8_t *)heap_caps_malloc(65536, MALLOC_CAP_SPIRAM);
  if (fd < 0 || !buf) { Serial.println("err open"); return; }
  status("Receiving %s, %lu KB", name, size / 1024);
  Serial.println("go");
  uint32_t crc = 0;
  size_t done = 0;
  while (done < size) {
    size_t want_n = min((size_t)65536, (size_t)size - done), got = 0;
    uint32_t last = millis();
    while (got < want_n && millis() - last < 10000) {
      int a = Serial.available();
      if (a > 0) {
        got += Serial.readBytes(buf + got, min((size_t)a, want_n - got));
        last = millis();
      } else delay(1);
    }
    if (got < want_n) { close(fd); Serial.println("err timeout"); status("Upload timed out"); return; }
    if (write(fd, buf, got) != (ssize_t)got) { close(fd); Serial.println("err write"); status("SD write failed"); return; }
    crc = crc32(crc, buf, got);
    done += got;
    Serial.printf("ok %u\n", (unsigned)done);
    if ((done >> 20) != ((done - got) >> 20)) status("Receiving %s: %u of %lu MB", name, (unsigned)(done >> 20), size >> 20);
  }
  close(fd);
  if (crc != want) { Serial.printf("bad %08lx\n", (unsigned long)crc); status("%s: checksum wrong", name); return; }
  unlink(path);
  rename(tmp, path);
  FILE *f = fopen(crcPath, "w");
  if (f) { fprintf(f, "%lu %08lx\n", size, (unsigned long)crc); fclose(f); }
  Serial.printf("done %08lx\n", (unsigned long)crc);
  status("%s saved", name);
}

static void statFiles() {
  const char *names[] = {"experts.bin", "embed.bin"};
  for (const char *n : names) {
    char path[64], crcPath[72], line[48] = "";
    snprintf(path, sizeof path, "%s/%s", sdDir, n);
    snprintf(crcPath, sizeof crcPath, "%s.crc", path);
    struct stat s;
    long size = stat(path, &s) ? -1 : (long)s.st_size;
    FILE *f = fopen(crcPath, "r");
    if (f) { fgets(line, sizeof line, f); fclose(f); }
    line[strcspn(line, "\n")] = 0;
    Serial.printf("file %s %ld %s\n", n, size, line[0] ? line : "- -");
  }
  Serial.println("end");
}

// ---- generating --------------------------------------------------------------------------
// Draws from the TOP_K highest of n scores. ids, if given, are the tokens the scores belong
// to (the low-rank head's kept tokens); otherwise score v is token v.
static int sample(const float *logits, const int *ids, int n) {
  static int top[TOP_K];
  int k = 0;
  for (int v = 0; v < n; v++) {                 // the TOP_K highest, kept sorted
    if (k == TOP_K && logits[v] <= logits[top[k - 1]]) continue;
    int j = k < TOP_K ? k++ : k - 1;
    while (j > 0 && logits[top[j - 1]] < logits[v]) { top[j] = top[j - 1]; j--; }
    top[j] = v;
  }
  float p[TOP_K], sum = 0;
  for (int i = 0; i < k; i++) sum += p[i] = expf((logits[top[i]] - logits[top[0]]) / TEMPERATURE);
  float r = (esp_random() / 4294967296.0f) * sum;
  int pick = top[k - 1];
  for (int i = 0; i < k; i++) if ((r -= p[i]) <= 0) { pick = top[i]; break; }
  return ids ? ids[pick] : pick;
}

// Compute time by kind, for the stats line: output head, other 4-bit (attention), experts.
static int64_t headUs, attnUs, expUs, fwdUs, sampleUs, showUs;
static bool vectorOk = true;                  // use the PIE kernels (debug builds: if they
                                              // pass moe_s3_selftest)
static void timedQ4(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  int64_t t0 = esp_timer_get_time();
  if (vectorOk) moe_s3_matvec4(w, rows, cols, x, y);
  else moe_matvec_q4(w, rows, cols, x, y);
  int64_t us = esp_timer_get_time() - t0;
  if (rows == model.vocab || (model.rank && rows == model.keep)) headUs += us; else if (model.expert_bits == 4 && (rows == model.ffn || cols == model.ffn)) expUs += us; else attnUs += us;
}
static void timedQ3(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  int64_t t0 = esp_timer_get_time();
  if (vectorOk) moe_s3_matvec3(w, rows, cols, x, y);
  else moe_matvec_q3(w, rows, cols, x, y);
  expUs += esp_timer_get_time() - t0;
}

static void timedQ2(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  int64_t t0 = esp_timer_get_time();
  if (vectorOk) moe_s3_matvec2(w, rows, cols, x, y);
  else moe_matvec_q2(w, rows, cols, x, y);
  expUs += esp_timer_get_time() - t0;
}

static void resetStats() {
  headUs = attnUs = expUs = fwdUs = sampleUs = showUs = 0;
  moe_attn_core_us = moe_head_extra_us = 0;
  portENTER_CRITICAL(&poolLock);
  sdReads = guessReads = guessUsed = guessDropped = 0;
  readUs = 0;
  portEXIT_CRITICAL(&poolLock);
  waitUs = embedUs = 0;
  st.expert_uses = st.pinned_uses = 0;
}

static void generate(const char *prompt) {
  static int ids[CTX];
  int n = moe_tok_encode(&tok, prompt, strlen(prompt), ids, CTX / 2);
  if (n < 0) { status("Prompt too long"); return; }
  textStart(prompt);
  Serial.printf("\n%s", prompt);
  int64_t t0 = esp_timer_get_time();
  int pos = 0, cur = model.bos;
  for (int i = 0; i < n; i++) { moe_forward_ex(&model, &st, cur, pos++, 0); cur = ids[i]; }
  waitIdle();
  int64_t tPrompt = esp_timer_get_time() - t0;
  status("Prompt: %d tokens in %.1f s", n, tPrompt / 1e6);
  resetStats();
  int64_t t1 = esp_timer_get_time();
  int made = 0;
  while (made < MAX_NEW && pos < CTX) {
    int64_t tf = esp_timer_get_time();
    moe_forward(&model, &st, cur, pos++);
    int64_t ts = esp_timer_get_time();
    cur = model.rank ? sample(st.exact, st.cand, model.keep) : sample(st.logits, NULL, model.vocab);
    int64_t tw = esp_timer_get_time();
    fwdUs += ts - tf;
    sampleUs += tw - ts;
    if (cur == model.eos) break;
    pauseReads();
    char piece[80];
    int len = moe_tok_piece(&tok, cur, piece);
    Serial.write((const uint8_t *)piece, len);
    textAdd(piece, len);
    made++;
    double secs = (esp_timer_get_time() - t1) / 1e6;
    screenStatus("%d tokens, %.2f s a token, %.1f SD reads a token", made, secs / made, (double)sdReads / made);
    M5.update();
    resumeReads();
    showUs += esp_timer_get_time() - tw;
    if (Serial.available() || M5.Touch.getDetail().wasPressed()) break;   // stop early
  }
  double gen = (esp_timer_get_time() - t1) / 1e6;
  waitIdle();
  uint32_t uses = st.expert_uses, pinned = st.pinned_uses;
  double per = made ? 1.0 / made : 0;
  Serial.printf("\n\nSTATS prompt_tokens=%d prompt_s=%.1f new_tokens=%d s_per_token=%.2f "
                "reader_busy_s_per_token=%.2f compute_waited_s_per_token=%.2f embed_s_per_token=%.3f "
                "sd_reads_per_token=%.1f guesses_read=%u guesses_used=%u guesses_dropped=%u "
                "expert_uses=%u pinned=%u pool=%d head_s=%.2f attn_matvec_s=%.2f expert_s=%.2f sd=%s vector=%d\n",
                n, tPrompt / 1e6, made, gen * per, readUs / 1e6 * per, waitUs / 1e6 * per, embedUs / 1e6 * per,
                sdReads * per, (unsigned)guessReads, (unsigned)guessUsed, (unsigned)guessDropped,
                (unsigned)uses, (unsigned)pinned, nBufs, headUs / 1e6 * per, attnUs / 1e6 * per, expUs / 1e6 * per, sdDriver, (int)vectorOk);
  Serial.flush();
  Serial.printf("TIMES forward_s=%.3f attn_core_s=%.3f head_extra_s=%.3f sample_s=%.3f screen_s=%.3f\n",
                fwdUs / 1e6 * per, moe_attn_core_us / 1e6 * per, moe_head_extra_us / 1e6 * per,
                sampleUs / 1e6 * per, showUs / 1e6 * per);
  status("%d tokens, %.2f s a token. Tap to run again.", made, gen * per);
}

// ---- start ---------------------------------------------------------------------------------
static void *ps(size_t n) { return heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM); }

void setup() {
  Serial.setRxBufferSize(65536);
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);   // with nothing reading the USB port, each write would wait 100 ms
  M5.begin();
  Serial.println("setup: screen up");
  M5.Display.setRotation(1);
  M5.Display.fillScreen(TFT_BLACK);
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  const void *base = nullptr;
  esp_partition_mmap_handle_t h;
  if (!part || esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK ||
      moe_load(&model, (const uint8_t *)base) || moe_tok_load(&tok, model.tok)) {
    status("No model in flash: pio run -t upload_model");
  } else {
    modelOk = true;
    const uint8_t *o = (const uint8_t *)base + OPTS;
    if (!memcmp(o, "OPTS", 4)) {
      maxBufs = (int)moe_u32(o + 4);
      snprintf(sdDir, sizeof sdDir, "/sd/%.31s", (const char *)o + 8);
      snprintf(demo, sizeof demo, "%.127s", (const char *)o + 40);
    }
  }
  Serial.println("setup: model mapped");
  sdOk = mountSd();
  Serial.printf("setup: SD %s (%s driver)\n", sdOk ? "mounted" : "not found", sdDriver);
  if (!modelOk) return;
  if (model.dim > MOE_S3_MAX_COLS || model.ffn > MOE_S3_MAX_COLS || model.shared_ffn > MOE_S3_MAX_COLS) {
    status("Model too wide for this build: pio run -e wide");
    modelOk = false;
    return;
  }
  if (moe_state_init(&st, &model, CTX, ps)) { status("Out of PSRAM"); modelOk = false; return; }
  st.get_expert = getExpert;
  st.get_embed = getEmbed;
  st.cached = cachedExpert;
  st.need = need;
  st.prefetch = prefetch;
  st.release = release;
  st.prefetch_k = 1;
  st.kept_only = 1;
#ifdef TINYMOE_NO_VECTOR                          // plain C only, to time against the PIE kernels
  vectorOk = false;
  Serial.println("setup: vector kernels off (TINYMOE_NO_VECTOR), using plain C");
#endif
#ifdef TINYMOE_SELFTEST
  // A check on the build, not the chip: the same build always gives the same answer, so this
  // only runs in the debug environment (pio run -e debug).
  int bad = moe_s3_selftest();
  vectorOk = bad == 0;
  Serial.printf("setup: vector kernels %s\n", vectorOk ? "pass their self-test" : "FAILED their self-test, using plain C");
  if (bad) Serial.printf("setup: %d dot products differ\n", bad);
#endif
  st.matvec = timedQ4;
  st.matvec3 = timedQ3;                            // one guess a layer: simulated 4.8 s a token, two 5.2
  st.matvec2 = timedQ2;
  size_t freePs = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  nBufs = (int)((freePs > PSRAM_RESERVE ? freePs - PSRAM_RESERVE : 0) / model.expert_bytes);
  if (nBufs > MAX_BUFS) nBufs = MAX_BUFS;
  if (maxBufs > 0 && nBufs > maxBufs) nBufs = maxBufs;
  for (int i = 0; i < nBufs; i++) {
    bufs[i] = {-1, EMPTY, 0, 0, 0, 0, (uint8_t *)ps(model.expert_bytes)};
    if (!bufs[i].p) { nBufs = i; break; }
  }
  if (nBufs < 4) { status("Not enough PSRAM for the expert cache"); modelOk = false; return; }
  Serial.printf("setup: %d expert buffers\n", nBufs);
  readDone = xSemaphoreCreateBinary();
  cardBus = xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(readerTask, "sdread", 6144, nullptr, 5, &reader, 0);
  Serial.printf("model: %d layers, %d experts (top %d), %d pinned; %d experts cached in PSRAM; PSRAM free %u KB\n",
                model.n_layers, model.n_experts, model.top_k, model.n_pinned, nBufs,
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
  if (!sdOk) status("No SD card");
  else if (!openSdFiles()) status("SD card: no model files. Run tools/sd_upload.py");
  else status("Ready. Tap for the demo, or type a prompt.");
}

void loop() {
  static char line[512];
  static int len;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') { if (len < (int)sizeof line - 1) line[len++] = c; continue; }
    line[len] = 0;
    len = 0;
    if (!strncmp(line, "put ", 4)) { if (sdOk) put(line + 4); else Serial.println("err no card"); }
    else if (!strcmp(line, "stat")) { if (sdOk) statFiles(); else Serial.println("err no card"); }
    else if (line[0] && modelOk) {
      if (!filesOk && !openSdFiles()) status("SD card: no model files");
      else generate(line);
    }
  }
  M5.update();
  if (modelOk && M5.Touch.getDetail().wasClicked()) {
    if (!filesOk && !openSdFiles()) status("SD card: no model files");
    else generate(demo[0] ? demo : DEMO);
  }
  delay(5);
}

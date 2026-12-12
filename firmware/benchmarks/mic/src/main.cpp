// Microphone test for the M5Stack CoreS3 SE.
//
// Send "rec <rate> <ms> <oversampling> <gain>\n" over USB serial. The app records that many
// milliseconds of mono 16-bit audio at that rate into PSRAM, then sends
// "PCM <bytes>\n" followed by the raw little-endian samples and "END\n".
// Oversampling is M5Unified's over_sampling (samples averaged per output sample, a gentle
// low-pass); gain is its magnification.
#include <M5Unified.h>
#include "esp_heap_caps.h"

static void say(const char *fmt, ...) {
  char b[160];
  va_list a;
  va_start(a, fmt);
  vsnprintf(b, sizeof b, fmt, a);
  va_end(a);
  Serial.println(b);
  M5.Display.println(b);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Speaker.end();                 // the speaker and microphone share the I2S bus
  M5.Display.setTextSize(2);
  say("mic test ready");
}

static void record(uint32_t rate, uint32_t ms, int over, int gain) {
  auto mc = M5.Mic.config();
  mc.sample_rate = rate;
  mc.over_sampling = over;
  mc.magnification = gain;
  mc.noise_filter_level = 0;
  M5.Mic.config(mc);
  if (!M5.Mic.begin()) { say("ERR mic begin"); return; }
  size_t n = (size_t)rate * ms / 1000;
  int16_t *buf = (int16_t *)heap_caps_malloc(n * 2, MALLOC_CAP_SPIRAM);
  if (!buf) { say("ERR no memory"); M5.Mic.end(); return; }
  const size_t CH = 1024;           // record in pieces: one call per DMA-sized chunk
  for (size_t i = 0; i < n; i += CH) {
    size_t k = n - i < CH ? n - i : CH;
    M5.Mic.record(buf + i, k, rate);
  }
  while (M5.Mic.isRecording()) delay(1);
  M5.Mic.end();
  Serial.printf("PCM %u\n", (unsigned)(n * 2));
  const uint8_t *p = (const uint8_t *)buf;
  for (size_t i = 0; i < n * 2; i += 4096) Serial.write(p + i, n * 2 - i < 4096 ? n * 2 - i : 4096);
  Serial.flush();
  Serial.print("\nEND\n");
  heap_caps_free(buf);
  M5.Display.printf("%u Hz %u ms ok\n", (unsigned)rate, (unsigned)ms);
}

void loop() {
  M5.update();
  if (!Serial.available()) { delay(5); return; }
  String line = Serial.readStringUntil('\n');
  unsigned rate, ms;
  int over, gain;
  if (sscanf(line.c_str(), "rec %u %u %d %d", &rate, &ms, &over, &gain) == 4) record(rate, ms, over, gain);
  else if (line.length()) say("? rec <rate> <ms> <over> <gain>");
}

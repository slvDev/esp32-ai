// microSD read benchmark for the M5Stack CoreS3
// ---------------------------------------------------------------------------
// Measures how fast model weights can be read off the SD card, for designs that keep most of
// a model on the card and read a sparse part of it per token:
//   - a big lookup table: a few small random rows per token (latency bound)
//   - a mixture of experts: whole experts per token (bandwidth bound). 442 KB is one expert
//     of FlameF0X/TinyMoE-100m-2x8 at 4 bits (3 x 384 x 768 weights).
//
// The card is on SPI, shared with the screen: M5Unified starts the screen first, then the
// card joins with its own chip select (pin 4). The screen is drawn only between tests.
//
// Each clock rate is tested three ways: stdio File reads (Arduino SD, buffered), POSIX
// read() on the same file (no stdio buffer), and raw sector reads (no file system). Then
// the card is mounted again with ESP-IDF's own SD SPI driver instead of Arduino's, on the
// SPI bus (SPI2, with DMA) the screen driver already set up, and read two ways: POSIX read()
// through its file system, and many sectors a command with sdmmc_read_sectors.
// Results are printed as RESULT lines on the serial port at 115200.
//
// The test file /sdbench.bin is written once and reused; the benchmark itself only reads.

#include <M5Unified.h>
#include <SD.h>
#include <SPI.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "driver/sdspi_host.h"
#include "sdmmc_cmd.h"

static const char *FILE_PATH = "/sdbench.bin";
static const char *VFS_PATH = "/sd/sdbench.bin";
static const size_t FILE_BYTES = 40u << 20;       // 40 MB, bigger than PSRAM: no caching
static const size_t CHUNK = 64u << 10;            // sequential read size
static const size_t SEQ_BYTES = 16u << 20;        // how much each sequential test reads
static const size_t EXPERT = 3u * 384 * 768 / 2;  // 442,368 bytes
static const int N_SMALL = 200, N_4K = 100, N_EXPERT = 30;
static const uint32_t CLOCKS[] = {25000000};   // 40 MHz measured the same

static uint8_t *buf;            // 16-byte aligned PSRAM, holds one expert
static uint32_t rng = 0x5D5EED;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static int64_t now() { return esp_timer_get_time(); }

static int line = 0;
static void say(const char *fmt, ...) {
  char s[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  Serial.println(s);
  if (line > 22) { M5.Display.fillScreen(TFT_BLACK); line = 0; }
  M5.Display.setCursor(2, 2 + line++ * 10);
  M5.Display.print(s);
}

static bool mountAt(uint32_t hz) {
  SD.end();
  return SD.begin(4, SPI, hz, "/sd", 5, false);
}

// Latency statistics over n samples in microseconds.
struct Stats { double mean, p50, p99, max; };
static Stats stats(int64_t *us, int n) {
  std::sort(us, us + n);
  double sum = 0;
  for (int i = 0; i < n; i++) sum += us[i];
  return {sum / n, (double)us[n / 2], (double)us[(n * 99) / 100], (double)us[n - 1]};
}

// ---- the three ways of reading ----------------------------------------------------------
// Each reads n bytes at offset into buf and returns false on a short read.
struct Reader {
  const char *name;
  bool (*open)();
  bool (*read)(size_t off, size_t n);
  void (*close)();
};


static int fd = -1;
static bool posixOpen() { fd = open(VFS_PATH, O_RDONLY); return fd >= 0; }
static bool posixRead(size_t off, size_t n) {
  if (lseek(fd, off, SEEK_SET) != (off_t)off) return false;
  size_t got = 0;
  while (got < n) {
    ssize_t r = read(fd, buf + got, n - got);
    if (r <= 0) return false;
    got += r;
  }
  return true;
}
static void posixClose() { close(fd); fd = -1; }

// Raw sectors: whole 512-byte sectors from the start of the card, no file system at all.
static bool rawOpen() { return true; }
static bool rawRead(size_t off, size_t n) {
  uint32_t first = off / 512;
  for (size_t i = 0; i < (n + 511) / 512; i++)
    if (!SD.readRAW(buf + i * 512, first + i)) return false;
  return true;
}
static void rawClose() {}

// Arduino's File and one-sector raw reads were measured before (8.5 ms a small read, and
// 0.93 MB/s); only POSIX is kept as the baseline.
static const Reader READERS[] = {
  {"posix", posixOpen, posixRead, posixClose},
};

// ESP-IDF's driver: the same POSIX reads on its mount, and multi-sector raw reads.
static sdmmc_card_t *card;
static bool idfMount(int khz) {
  sdmmc_host_t host = SDSPI_HOST_DEFAULT();
  host.slot = SPI2_HOST;
  host.max_freq_khz = khz;
  sdspi_device_config_t dev = SDSPI_DEVICE_CONFIG_DEFAULT();
  dev.gpio_cs = GPIO_NUM_4;
  dev.host_id = SPI2_HOST;
  esp_vfs_fat_sdmmc_mount_config_t mc;
  memset(&mc, 0, sizeof mc);
  mc.format_if_mount_failed = false;
  mc.max_files = 4;
  mc.allocation_unit_size = 16 * 1024;
  esp_err_t e = esp_vfs_fat_sdspi_mount("/sdi", &host, &dev, &mc, &card);
  if (e != ESP_OK) { say("IDF mount at %d kHz failed: %s", khz, esp_err_to_name(e)); return false; }
  return true;
}
static bool idfPosixOpen() { fd = open("/sdi/sdbench.bin", O_RDONLY); return fd >= 0; }
static bool idfRawRead(size_t off, size_t n) {
  return sdmmc_read_sectors(card, buf, off / 512, (n + 511) / 512) == ESP_OK;
}
static const Reader IDF_READERS[] = {
  {"idf-posix", idfPosixOpen, posixRead, posixClose},
  {"idf-raw", rawOpen, idfRawRead, rawClose},
};

// ---- tests -------------------------------------------------------------------------------
static void sequential(const Reader &r, uint32_t mhz) {
  int64_t t0 = now();
  for (size_t off = 0; off < SEQ_BYTES; off += CHUNK)
    if (!r.read(off, CHUNK)) { say("%s seq read failed at %u", r.name, (unsigned)off); return; }
  double s = (now() - t0) / 1e6;
  double mbps = SEQ_BYTES / 1048576.0 / s;
  Serial.printf("RESULT,%u,%s,seq64k,MBps,%.3f\n", mhz, r.name, mbps);
  say("%2uMHz %-5s seq 64K  %.2f MB/s", mhz, r.name, mbps);
}

static void randomReads(const Reader &r, uint32_t mhz, size_t n_bytes, int n, const char *label) {
  static int64_t us[N_SMALL];
  uint64_t sectors = r.read == idfRawRead ? (uint64_t)card->csd.capacity : (uint64_t)SD.numSectors();
  uint64_t bytes = sectors * 512;
  if (bytes > 0xF0000000ull) bytes = 0xF0000000ull;   // size_t is 32 bits here
  bool raw = r.read == rawRead || r.read == idfRawRead;
  size_t span = (raw ? (size_t)bytes : FILE_BYTES) - n_bytes;
  for (int i = 0; i < n; i++) {
    size_t off = ((size_t)rnd() % span) & ~(size_t)4095;   // 4 KB aligned
    int64_t t0 = now();
    if (!r.read(off, n_bytes)) { say("%s %s read failed", r.name, label); return; }
    us[i] = now() - t0;
  }
  Stats st = stats(us, n);
  double mbps = n_bytes / st.mean;   // bytes per us = MB/s (decimal)
  Serial.printf("RESULT,%u,%s,%s,mean_us,%.0f,p50_us,%.0f,p99_us,%.0f,max_us,%.0f,MBps,%.3f\n",
                mhz, r.name, label, st.mean, st.p50, st.p99, st.max, mbps);
  if (n_bytes >= EXPERT)
    say("%2uMHz %-5s %s %.1f ms (%.2f MB/s)", mhz, r.name, label, st.mean / 1000, mbps);
  else
    say("%2uMHz %-5s %s %.0f us p99 %.0f", mhz, r.name, label, st.mean, st.p99);
}

// Writes the test file once. Reports the write speed; skips if the file is already there.
static bool makeFile() {
  File f = SD.open(FILE_PATH, FILE_READ);
  if (f && f.size() == FILE_BYTES) { f.close(); say("test file present"); return true; }
  if (f) f.close();
  say("writing %u MB test file...", (unsigned)(FILE_BYTES >> 20));
  f = SD.open(FILE_PATH, FILE_WRITE);
  if (!f) { say("could not create test file"); return false; }
  int64_t t0 = now();
  for (size_t off = 0; off < FILE_BYTES; off += CHUNK) {
    for (size_t i = 0; i < CHUNK; i += 4) *(uint32_t *)(buf + i) = rnd();
    if (f.write(buf, CHUNK) != CHUNK) { f.close(); say("write failed at %u", (unsigned)off); return false; }
  }
  f.close();
  double s = (now() - t0) / 1e6;
  Serial.printf("RESULT,write,MBps,%.3f\n", FILE_BYTES / 1048576.0 / s);
  say("wrote in %.1f s, %.2f MB/s", s, FILE_BYTES / 1048576.0 / s);
  return true;
}

void setup() {
  M5.begin();
  Serial.begin(115200);
  delay(1500);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
  M5.Display.setFont(&fonts::Font0);
  say("SD read benchmark");

  buf = (uint8_t *)heap_caps_aligned_alloc(16, EXPERT + 512, MALLOC_CAP_SPIRAM);
  if (!buf) { say("FATAL: no PSRAM buffer"); return; }

  SPI.begin(36, 35, 37, 4);   // SCK, MISO, MOSI, CS
  if (!mountAt(CLOCKS[0])) {
    say("No SD card: insert a FAT32 card and reset");
    Serial.println("RESULT,error,no_sd_card");
    return;
  }
  say("card %s, %llu MB", SD.cardType() == CARD_SDHC ? "SDHC/SDXC" : "SD", SD.cardSize() >> 20);
  Serial.printf("RESULT,card,type,%d,MB,%llu\n", (int)SD.cardType(), SD.cardSize() >> 20);
  if (!makeFile()) return;

  // Arduino's driver at 25 MHz was measured before (258 ms an expert); skipped now.
  SD.end();
  // Above 20 MHz the driver switches the card to high-speed mode first, and this card stops
  // answering after the switch (send_csd 0x108). So mount at 20 MHz, then raise the clock
  // directly, with the card still in default-speed mode (rated to 25 MHz).
  static const int IDF_KHZ[] = {25000, 40000};
  if (idfMount(20000)) {
    for (int khz : IDF_KHZ) {
      sdspi_host_set_card_clk(card->host.slot, khz);
      int real = 0;
      sdspi_host_get_real_freq(card->host.slot, &real);
      say("IDF clock %d kHz asked, %d kHz real", khz, real);
      uint32_t mhz = khz / 1000;
      const Reader &r = IDF_READERS[0];
      if (!r.open()) { say("%u MHz %s: open failed", mhz, r.name); continue; }
      sequential(r, mhz);
      randomReads(r, mhz, EXPERT, N_EXPERT, "expert");
      r.close();
    }
    esp_vfs_fat_sdcard_unmount("/sdi", card);
  }
  say("done");
  Serial.println("RESULT,done");
}

void loop() { delay(1000); }

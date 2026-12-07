// BETMAN Pocket: grounded NZ/AU/HK racing intelligence on an ESP32-S3.
// The local model uses the full BPE vocabulary for both questions and answers.
// Current facts come only from an authenticated, subscription-gated race pack;
// without one, Pocket answers from its embedded reference or last verified pack.
//
// Questions can arrive over USB serial or Pocket's permanent self-hosted AP.
// An upstream Wi-Fi connection is optional and only enriches the offline app.
//
// Configuration: the per-position core is staged to int8 in PSRAM once at boot,
// and eligible per-layer matvecs are split across both LX7 cores.

#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include <DNSServer.h>
#include <memory>
#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <Preferences.h>
#include <WebServer.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <ctype.h>
#include <mbedtls/sha256.h>
#include <mbedtls/base64.h>
#include <mbedtls/pk.h>
#include <time.h>

#define LLM_INT8_ACT 1
// Set to 1 to print where the time goes, per answer. Costs a few microseconds
// of esp_timer calls per layer; leave off for demos. Measure with USE_DISPLAY 0,
// or the per-piece panel redraw lands in the wall-clock total.
#ifndef POCKET_PROFILE
#define POCKET_PROFILE 0
#endif

// Set to 0 to run every matvec on one core, for measuring what the split buys.
#ifndef POCKET_DUAL_CORE
#define POCKET_DUAL_CORE 1
#endif
#if POCKET_PROFILE
#define LLM_PROFILE 1
#define LLM_PROFILE_NOW() esp_timer_get_time()
#endif
#include "../../runtime/llm.h"
#include "../../runtime/bpe_tokenizer.h"
#include "generated/tokenizer_encoder.h"
#include "generated/vocab.h"
#include "generated/pocket_knowledge.h"
#include "betman_logo.h"
#include "root_ca.h"
#include "feed_signing_key.h"
#include "web_ui.h"

// Bumped when the deployed model changes; shown on the splash screen.
#define POCKET_VERSION "0.7.0"
#define POCKET_FEED_URL "https://betman.co.nz/api/pocket/v1/feed"
#define POCKET_POLL_MS (5UL * 60UL * 1000UL)
#define POCKET_MAX_FEED_BYTES (256UL * 1024UL)

// Set to 0 to run serial-only, with no panel wired. See display.h for wiring.
#ifndef USE_DISPLAY
#define USE_DISPLAY 1
#endif
#if USE_DISPLAY
#include "display.h"
#endif

static Model model;
static Scratch scratch;
static BpeTokenizer tokenizer;
static bool ready = false;
static WebServer web(80);
static std::unique_ptr<DNSServer> dns(new DNSServer);
static Preferences wifi_prefs;
static Preferences auth_prefs;
static Preferences admin_prefs;
static Preferences feed_prefs;
static bool setup_ap = false;
static uint32_t restart_at = 0;
static bool wifi_reconnect_pending = false;
static bool knowledge_fs = false;
static bool feed_live = false;
static uint32_t feed_checked_at = 0;
static uint32_t next_feed_poll = 0;
static String feed_updated_at;
static String feed_error = "not checked";
static String session_token;
static String auth_user;
static String auth_error = "sign in required";
static String pocket_ap_password;
static String pocket_ap_name = "BETMAN-Pocket";
static String pocket_ap_ssid;
static String pocket_id;
static String admin_hash;
static String admin_session;
static uint8_t feed_slot = 0;
static const char *FEED_PATHS[] = { "/race-pack-a.txt", "/race-pack-b.txt" };
static void json_string(String &out, const String &value);

static const char *active_feed_path() { return FEED_PATHS[feed_slot & 1]; }

static String json_field(const String &body, const char *name) {
  String needle = "\""; needle += name; needle += "\":\"";
  int at = body.indexOf(needle);
  if (at < 0) return "";
  at += needle.length();
  String out;
  bool escape = false;
  for (; at < (int)body.length(); at++) {
    char ch = body[at];
    if (escape) { out += ch; escape = false; continue; }
    if (ch == '\\') { escape = true; continue; }
    if (ch == '"') break;
    if ((unsigned char)ch >= 0x20) out += ch;
  }
  return out;
}

// ---- dual-core per-layer matvec --------------------------------------------
#if POCKET_DUAL_CORE
static TaskHandle_t worker_h, main_h;
static const QT *job_t; static const int8_t *job_xq; static float job_xs;
static float *job_y; static int job_split;

static void worker_main(void *) {
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    matvec_i8_range(job_t, job_xq, job_xs, job_y, 0, job_split);
    xTaskNotifyGive(main_h);
  }
}
static void layer_matvec_par(const QT *t, const float *x, float *y) {
  static int8_t xq[LLM_Q8_MAX_INPUT];
  float xs;
  if (t->w8 == NULL || t->rows < 128) { MATVEC(t, x, y); return; }
  quantize_act(x, t->cols, xq, &xs);
  job_t=t; job_xq=xq; job_xs=xs; job_y=y; job_split=t->rows/2;
  xTaskNotifyGive(worker_h);
  matvec_i8_range(t, xq, xs, y, job_split, t->rows);
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}
#endif

static int sram_fallbacks = 0;
static void *ps(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM); }
static void *ps_or_die(size_t n, const char *what) {
  void *p = ps(n);
  if (!p) { Serial.printf("PSRAM alloc failed: %s (%u)\n", what, (unsigned)n); while (1) delay(1000); }
  return p;
}

/* Internal SRAM, for the hot working set. This is the third tier of the memory
 * split, and which tenant belongs here follows from reads per token:
 *
 *   flash   PLE table + tok_emb   read once per token, one row out of 8057
 *   PSRAM   core weights, KV      read once per position
 *   SRAM    activations, norms    touched many times per token
 *
 * The activations earn their place through a narrower path than the tier table
 * suggests. matvec_q8 quantises the float input once into a static int8 buffer
 * already in internal RAM and the row loop walks that, so the dense inner loop
 * does not re-read these buffers per row. The traffic that does move is the
 * float reads during quantisation, the per-row output writes, RMSNorm and the
 * elementwise ops, the attention scores, and the logits array which the argmax
 * loop scans in full every token.
 *
 * The output head is deliberately NOT here despite fitting: it is read once per
 * token, the same frequency as the core weights beside it in PSRAM, and it would
 * cost internal SRAM for data with no reuse.
 *
 * The KV cache stays in PSRAM: it does not fit, and it is read once per position
 * rather than per matvec. */
// Set to 0 to put the hot working set back in PSRAM. Kept as a switch so the
// three-tier split can be A/B'd on one model: comparing across two models
// confounds it, because answer length changes the forwards-per-piece ratio.
#define POCKET_SCRATCH_IN_SRAM 1
static void *sram_or_ps(size_t n, const char *what) {
#if !POCKET_SCRATCH_IN_SRAM
  return ps_or_die(n, what);
#endif
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (p) return p;
  // Falling back is correct but changes what is being measured, so it must be
  // visible: a benchmark labelled "SRAM" could otherwise be partly PSRAM.
  ++sram_fallbacks;
  Serial.printf("SRAM full, %s -> PSRAM (%u B)\n", what, (unsigned)n);
  return ps_or_die(n, what);
}

// Relocate the RMSNorm weight vectors out of mmap'd flash into internal RAM.
// They are separate small vectors rather than one contiguous block, so each is
// copied and repointed individually. Copying also makes them 4-byte aligned,
// which the image does not guarantee: fp32 tensors follow byte-packed quantized
// ones, so rmsnorm reads them through its unaligned path until this runs.
static void copy_norms_to_sram() {
  Cfg *c = &model.c; int D = c->dim, L = c->n_layers, P = c->ple_dim;
  size_t before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  const float **vecs[3 * 32 + 2]; int n_vec = 0, sizes[3 * 32 + 2];
  vecs[n_vec] = &model.ple_proj_norm; sizes[n_vec++] = P;
  for (int l = 0; l < L; l++) {
    vecs[n_vec] = &model.attn_norm[l]; sizes[n_vec++] = D;
    vecs[n_vec] = &model.ffn_norm[l];  sizes[n_vec++] = D;
    vecs[n_vec] = &model.ple_norm[l];  sizes[n_vec++] = D;
  }
  vecs[n_vec] = &model.out_norm; sizes[n_vec++] = D;
  int moved = 0;
  for (int i = 0; i < n_vec; i++) {
    size_t bytes = (size_t)sizes[i] * sizeof(float);
    void *dst = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!dst) { ++sram_fallbacks; continue; }  // still correct, but not what
    memcpy(dst, *vecs[i], bytes);              // the label would claim
    *vecs[i] = (const float *)dst;
    ++moved;
  }
  Serial.printf("norms in SRAM: %d/%d vectors, %u B\n", moved, n_vec,
                (unsigned)(before - heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
}

static void alloc_scratch() {
  Cfg *c=&model.c; int D=c->dim,L=c->n_layers,P=c->ple_dim,F=c->ffn,S=c->seq_len;
  size_t before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  // hot working set -> internal SRAM
  scratch.x=(float*)sram_or_ps(D*4,"x");            scratch.h=(float*)sram_or_ps((F>D?F:D)*4,"h");
  scratch.qkv=(float*)sram_or_ps(3*D*4,"qkv");      scratch.att=(float*)sram_or_ps(D*4,"att");
  scratch.g1=(float*)sram_or_ps(F*4,"g1");          scratch.g2=(float*)sram_or_ps((P>F?P:F)*4,"g2");
  scratch.ple=(float*)sram_or_ps(L*P*4,"ple");      scratch.tmpP=(float*)sram_or_ps(L*P*4,"tmpP");
  scratch.trow=(float*)sram_or_ps(L*P*4,"trow");
  scratch.logits=(float*)sram_or_ps(model.out_vocab*4,"logits");
  scratch.scores=(float*)sram_or_ps(S*4,"scores");
  // KV cache stays in PSRAM: it is large, and read once per position not per matvec
  scratch.kcache=(float*)ps_or_die((size_t)L*S*D*4,"kcache");
  scratch.vcache=(float*)ps_or_die((size_t)L*S*D*4,"vcache");
  Serial.printf("scratch in SRAM: %u B\n",
                (unsigned)(before - heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
#if POCKET_SCRATCH_IN_SRAM
  copy_norms_to_sram();   // after the scratch total is taken, so the two are separable
#endif
  Serial.printf("sram free %.0f KB\n",
                heap_caps_get_free_size(MALLOC_CAP_INTERNAL)/1024.0);
}

// ---- grounding and generation ----------------------------------------------
#define POCKET_ANSWER_ROOM 88
#define POCKET_MAX_TOKENS 80

static String lower_copy(const String &input) {
  String out = input;
  out.toLowerCase();
  return out;
}

static String pipe_field(const String &line, int wanted) {
  int field = 0, begin = 0;
  for (int i = 0; i <= (int)line.length(); i++) {
    if (i == (int)line.length() || line[i] == '|') {
      if (field == wanted) return line.substring(begin, i);
      field++;
      begin = i + 1;
    }
  }
  return "";
}

static int64_t utc_epoch(int year, unsigned month, unsigned day,
                         unsigned hour, unsigned minute, unsigned second) {
  // Howard Hinnant's civil-date conversion. Unlike mktime(), this is
  // independent of the device timezone; timegm() is absent from ESP32's
  // Arduino toolchain.
  year -= month <= 2;
  const int era = (year >= 0 ? year : year - 399) / 400;
  const unsigned yoe = (unsigned)(year - era * 400);
  const unsigned shifted_month = month > 2 ? month - 3 : month + 9;
  const unsigned doy = (153 * shifted_month + 2) / 5 + day - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  const int64_t days = (int64_t)era * 146097 + (int64_t)doe - 719468;
  return days * 86400 + hour * 3600 + minute * 60 + second;
}

static bool timestamp_is_current(const String &timestamp) {
  if (!timestamp.length() || time(nullptr) < 1700000000) return false;
  int year, month, day, hour, minute, second;
  if (sscanf(timestamp.c_str(), "%d-%d-%dT%d:%d:%d",
             &year, &month, &day, &hour, &minute, &second) != 6) return false;
  time_t updated = (time_t)utc_epoch(year, (unsigned)month, (unsigned)day,
                                     (unsigned)hour, (unsigned)minute, (unsigned)second);
  time_t now = time(nullptr);
  return updated > 0 && updated <= now + 300 && now - updated <= 15 * 60;
}

static bool feed_is_current() { return timestamp_is_current(feed_updated_at); }

#include "offline_query.h"

static bool wants_definition(const String &question) {
  return pocket_ai::parse(question.c_str()).definition;
}

// Whole signed feed in external RAM: no repeated flash reads or model work
// on a question. The original file remains the source of truth and fallback.
static char *query_feed_cache = nullptr;
static size_t query_feed_cache_size = 0;
static String query_feed_cache_key;
static uint32_t last_query_ms = 0;
static String last_query_engine = "none";
static String grounded_book_answer(const String &question) {
  if (!knowledge_fs && wants_definition(question)) return "";
  if (!knowledge_fs) return "No saved race book yet. Connect once and refresh BETMAN to make runner questions available offline.";
  File file = LittleFS.open(active_feed_path(), "r");
  if (!file && wants_definition(question)) return "";
  if (!file) return "No saved race book yet. Connect once and refresh BETMAN to make runner questions available offline.";
  String key = String(active_feed_path()) + ":" + feed_updated_at + ":" + String(file.size());
  if (query_feed_cache_key != key) {
    if (query_feed_cache) { heap_caps_free(query_feed_cache); query_feed_cache = nullptr; }
    query_feed_cache_size = 0;
    const size_t bytes = file.size();
    if (bytes && bytes <= POCKET_MAX_FEED_BYTES) {
      query_feed_cache = (char *)heap_caps_malloc(bytes + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (query_feed_cache && file.readBytes(query_feed_cache, bytes) == bytes) {
        query_feed_cache[bytes] = 0; query_feed_cache_size = bytes; query_feed_cache_key = key;
      } else if (query_feed_cache) { heap_caps_free(query_feed_cache); query_feed_cache = nullptr; }
    }
  }
  pocket_ai::Context ctx;
  ctx.now = time(nullptr);
  if (ctx.now > 1700000000) {
    time_t now = (time_t)ctx.now; struct tm local; localtime_r(&now, &local);
    char date[16]; strftime(date, sizeof(date), "%Y-%m-%d", &local); ctx.today = date;
  } else ctx.now = 0;
  ctx.updated = feed_updated_at.c_str(); ctx.fresh = feed_is_current(); ctx.online = WiFi.status() == WL_CONNECTED;
  size_t at = 0;
  auto read = [&](bool reset, std::string &line) -> bool {
    if (reset) { at = 0; if (!query_feed_cache) file.seek(0); return true; }
    if (query_feed_cache) {
      if (at >= query_feed_cache_size) return false;
      const size_t begin = at;
      while (at < query_feed_cache_size && query_feed_cache[at] != '\n') ++at;
      line.assign(query_feed_cache + begin, at - begin); if (at < query_feed_cache_size) ++at;
      return true;
    }
    if (!file.available()) return false;
    String row = file.readStringUntil('\n'); line.assign(row.c_str(), row.length()); return true;
  };
  std::string result = pocket_ai::answer(question.c_str(), ctx, read);
  file.close(); return String(result.c_str());
}

static int keyword_score(const String &question, const char *keywords) {
  int score = 0;
  const char *start = keywords;
  while (*start) {
    const char *end = strchr(start, '|');
    size_t length = end ? (size_t)(end - start) : strlen(start);
    if (length > 1) {
      String term = String(start).substring(0, length);
      if (question.indexOf(term) >= 0) score += 2 + (int)length / 5;
    }
    if (!end) break;
    start = end + 1;
  }
  return score;
}

static int best_reference(const String &question) {
  String q = lower_copy(question);
  int best = -1, best_score = 0;
  for (int i = 0; i < POCKET_KNOWLEDGE_COUNT; i++) {
    int score = keyword_score(q, POCKET_KNOWLEDGE[i].keywords);
    if (score > best_score) { best_score = score; best = i; }
  }
  return best;
}

static void add_feed_context(const String &question, String &context) {
  if (!knowledge_fs || !LittleFS.exists(active_feed_path())) return;
  File file = LittleFS.open(active_feed_path(), "r");
  if (!file) return;
  String q = lower_copy(question);
  String words[8]; int word_count = 0;
  for (int at = 0; at < (int)q.length() && word_count < 8;) {
    while (at < (int)q.length() && !isalnum((unsigned char)q[at])) at++;
    int begin = at;
    while (at < (int)q.length() && isalnum((unsigned char)q[at])) at++;
    if (at - begin >= 4) words[word_count++] = q.substring(begin, at);
  }
  int added = 0;
  while (file.available() && added < 1) {
    String line = file.readStringUntil('\n');
    if (line.length() < 4 || line.startsWith("BMPOCKET1|")) continue;
    String low = lower_copy(line);
    int matches = 0;
    for (int i = 0; i < word_count; i++) if (low.indexOf(words[i]) >= 0) matches++;
    if (matches > 0 || (word_count == 0 && added == 0)) {
      context += "; live_record=";
      context += line.substring(0, 300);
      added++;
    }
  }
  file.close();
}

static String build_context(const String &question) {
  String context;
  int ref = best_reference(question);
  if (ref >= 0) {
    context.reserve(900);
    context = "reference=";
    context += POCKET_KNOWLEDGE[ref].title;
    context += "; jurisdiction=";
    context += POCKET_KNOWLEDGE[ref].jurisdiction;
    context += "; guidance=";
    context += POCKET_KNOWLEDGE[ref].answer;
  } else {
    context = "reference only; no exact local reference matched";
  }
  add_feed_context(question, context);
  if (feed_updated_at.length()) { context += "; feed_updated="; context += feed_updated_at; }
  return context;
}

static bool has_cached_feed_match(const String &question) {
  if (!knowledge_fs || !LittleFS.exists(active_feed_path())) return false;
  File file = LittleFS.open(active_feed_path(), "r");
  if (!file) return false;
  String q = lower_copy(question);
  String words[8]; int word_count = 0;
  for (int at = 0; at < (int)q.length() && word_count < 8;) {
    while (at < (int)q.length() && !isalnum((unsigned char)q[at])) at++;
    int begin = at;
    while (at < (int)q.length() && isalnum((unsigned char)q[at])) at++;
    if (at - begin >= 4) words[word_count++] = q.substring(begin, at);
  }
  bool match = false;
  while (file.available() && !match) {
    String line = lower_copy(file.readStringUntil('\n'));
    if (line.startsWith("bmpocket1|")) continue;
    for (int i = 0; i < word_count; i++) if (line.indexOf(words[i]) >= 0) { match = true; break; }
  }
  file.close();
  return match;
}

static void append_decoded(int token, char *reply, size_t cap, size_t &used) {
  if (!reply || !cap || token < 0 || token >= VOCAB_N) return;
  int begin = VOCAB_OFF[token], end = VOCAB_OFF[token + 1];
  for (int i = begin; i < end && used + 1 < cap; i++) reply[used++] = (char)VOCAB_BLOB[i];
  reply[used] = '\0';
}

static int answer(const char *question, char *reply = NULL, size_t reply_cap = 0) {
  String context = build_context(String(question));
  String full = "BETMAN Pocket\nQuestion: ";
  full += question;
  full += "\nContext: ";
  full += context;
  full += "\nAnswer:";
  uint16_t ids[BTK_MAX_INPUT_BYTES];
  int n = bpe_encode_ascii(&tokenizer, full.c_str(), ids, (int)(sizeof(ids)/sizeof(ids[0])));
  while (n > model.c.seq_len - POCKET_ANSWER_ROOM && context.length() > 96) {
    context.remove(context.length() - min((size_t)48, context.length() - (size_t)96));
    full = "BETMAN Pocket\nQuestion: ";
    full += question;
    full += "\nContext: ";
    full += context;
    full += "\nAnswer:";
    n = bpe_encode_ascii(&tokenizer, full.c_str(), ids, (int)(sizeof(ids)/sizeof(ids[0])));
  }
  if (n == BTK_ERR_NOT_ASCII) {
    Serial.println("(ascii only)");
#if USE_DISPLAY
    display_question(question);
    display_notice("(ascii only)");
#endif
    if (reply && reply_cap) snprintf(reply, reply_cap, "ASCII characters only.");
    return -1;
  }
  if (n <= 0 || n > model.c.seq_len - POCKET_ANSWER_ROOM) {
    Serial.println("(question too long)");
#if USE_DISPLAY
    display_clear();
    display_word("(question too long)", false);
    display_flush();
#endif
    if (reply && reply_cap) snprintf(reply, reply_cap, "Question too long.");
    return -1;
  }

#if USE_DISPLAY
  display_question(question);
#endif

  int64_t t0 = esp_timer_get_time();
#if POCKET_PROFILE
  llm_profile_reset(&scratch);
#endif
  int pos = 0;
  for (int i = 0; i < n; i++) llm_forward(&model, ids[i], pos++, &scratch);
  Serial.print("A: ");
  int tokens_out = 0;
  size_t reply_len = 0;
  if (reply && reply_cap) reply[0] = '\0';
  for (int step = 0; step < POCKET_MAX_TOKENS && pos < model.c.seq_len; step++) {
    int best = 0;
    for (int k = 1; k < model.out_vocab; k++)
      if (scratch.logits[k] > scratch.logits[best]) best = k;
    int begin = VOCAB_OFF[best], end = VOCAB_OFF[best + 1];
    for (int i = begin; i < end; i++) Serial.write(VOCAB_BLOB[i]);
    Serial.flush();
    append_decoded(best, reply, reply_cap, reply_len);
#if USE_DISPLAY
    // Pocket's BPE output is streamed to web/serial. The small optional OLED
    // remains a boot/status display until a BPE-aware renderer is added.
#endif
    tokens_out++;
    if (reply && strstr(reply, "\n###")) {
      char *marker = strstr(reply, "\n###");
      *marker = '\0';
      reply_len = strlen(reply);
      break;
    }
    llm_forward(&model, best, pos++, &scratch);
    if ((step & 7) == 0) delay(0);
  }
  double ms = (esp_timer_get_time() - t0) / 1000.0;
  Serial.printf("\n[%d tokens, %.0f ms, %.1f tokens/s]\n", tokens_out, ms,
                tokens_out * 1000.0 / ms);
#if POCKET_PROFILE
  {
    // input = embedding row + PLE table row + ple_model_proj + RoPE.
    // Sums over every llm_forward in this answer, prompt positions included,
    // so the forward count exceeds the number of pieces emitted.
    uint64_t in = scratch.profile.input_us, at = scratch.profile.attn_us;
    uint64_t ff = scratch.profile.ffn_us, pl = scratch.profile.ple_us;
    uint64_t hd = scratch.profile.head_us;
    uint64_t tot = in + at + ff + pl + hd;
    if (tot == 0) tot = 1;
    Serial.printf("[profile %u fwd | input %.0fms %.0f%% | attn %.0fms %.0f%% | "
                  "ffn %.0fms %.0f%% | ple %.0fms %.0f%% | head %.0fms %.0f%% | "
                  "accounted %.0f%%]\n",
                  (unsigned)scratch.profile.calls,
                  in/1000.0, 100.0*in/tot, at/1000.0, 100.0*at/tot,
                  ff/1000.0, 100.0*ff/tot, pl/1000.0, 100.0*pl/tot,
                  hd/1000.0, 100.0*hd/tot, 100.0*(tot/1000.0)/ms);
  }
#endif
  return tokens_out;
}

static const char *feed_mode() {
  if (WiFi.status() == WL_CONNECTED && feed_live && feed_is_current() &&
      (uint32_t)(millis() - feed_checked_at) < POCKET_POLL_MS * 2) return "LIVE";
  if (knowledge_fs && LittleFS.exists(active_feed_path())) return "OFFLINE";
  return "REFERENCE";
}

static String password_hash(const String &password) {
  String salted = String((uint32_t)(ESP.getEfuseMac() >> 32), HEX) +
                  String((uint32_t)ESP.getEfuseMac(), HEX) + ":" + password;
  unsigned char digest[32];
  mbedtls_sha256((const unsigned char *)salted.c_str(), salted.length(), digest, 0);
  salted = "";
  static const char hex[] = "0123456789abcdef";
  String out; out.reserve(64);
  for (unsigned char byte : digest) { out += hex[byte >> 4]; out += hex[byte & 15]; }
  return out;
}

static void load_admin() {
  if (!admin_prefs.begin("pocketadmin", false)) return;
  admin_hash = admin_prefs.getString("hash", "");
  admin_prefs.end();
}

static bool admin_authorized() {
  return admin_session.length() && web.arg("adminToken") == admin_session;
}

static void send_admin_required() {
  web.send(403, "application/json", "{\"ok\":false,\"error\":\"admin_required\"}");
}

static void load_auth() {
  // Read-write creates the namespace cleanly on first boot. No credential is
  // written here; this only avoids a noisy NOT_FOUND diagnostic.
  if (!auth_prefs.begin("pocketauth", false)) return;
  session_token = auth_prefs.getString("token", "");
  auth_user = auth_prefs.getString("user", "");
  auth_prefs.end();
  auth_error = session_token.length() ? "" : "sign in required";
}

static void clear_auth(const char *reason) {
  session_token = "";
  auth_error = reason;
  if (auth_prefs.begin("pocketauth", false)) {
    auth_prefs.remove("token");
    auth_prefs.end();
  }
}

static bool authenticate_betman(const String &username, const String &password) {
  if (WiFi.status() != WL_CONNECTED || time(nullptr) < 1700000000) {
    auth_error = "secure connection not ready";
    return false;
  }
  WiFiClientSecure secure;
  secure.setCACert(POCKET_ROOT_CA);
  secure.setTimeout(10000);
  HTTPClient http;
  http.setConnectTimeout(6000);
  http.setTimeout(10000);
  http.setUserAgent("BETMAN-Pocket/" POCKET_VERSION);
  if (!http.begin(secure, "https://betman.co.nz/api/login")) {
    auth_error = "HTTPS setup failed";
    return false;
  }
  http.addHeader("Content-Type", "application/json");
  String request = "{\"username\":"; json_string(request, username);
  request += ",\"password\":"; json_string(request, password); request += '}';
  int code = http.POST(request);
  request = "";
  String response = http.getString();
  http.end();
  String token = json_field(response, "sessionToken");
  if (code != HTTP_CODE_OK || !token.length()) {
    String reason = json_field(response, "error");
    auth_error = reason.length() ? reason : String("BETMAN HTTP ") + code;
    return false;
  }
  session_token = token;
  auth_user = username;
  auth_error = "";
  if (!auth_prefs.begin("pocketauth", false)) {
    clear_auth("could not store session");
    return false;
  }
  auth_prefs.putString("token", session_token);
  auth_prefs.putString("user", auth_user);
  auth_prefs.end();
  next_feed_poll = millis() + 250;
  return true;
}

static String feed_field(const String &line, int wanted) {
  int start = 0;
  for (int field = 0; field <= wanted; field++) {
    int end = line.indexOf('|', start);
    if (field == wanted) return end < 0 ? line.substring(start) : line.substring(start, end);
    if (end < 0) return "";
    start = end + 1;
  }
  return "";
}

static int feed_field_count(const String &line) {
  if (!line.length()) return 0;
  int count = 1;
  for (size_t i = 0; i < line.length(); i++) if (line[i] == '|') count++;
  return count;
}

static bool verify_feed_signature(const String &body, size_t signed_length,
                                  const String &signature_b64) {
  unsigned char signature[96];
  size_t signature_length = 0;
  if (mbedtls_base64_decode(signature, sizeof(signature), &signature_length,
                            (const unsigned char *)signature_b64.c_str(),
                            signature_b64.length()) != 0) return false;
  unsigned char digest[32];
  mbedtls_sha256((const unsigned char *)body.c_str(), signed_length, digest, 0);
  mbedtls_pk_context key;
  mbedtls_pk_init(&key);
  int rc = mbedtls_pk_parse_public_key(
      &key, (const unsigned char *)POCKET_FEED_SIGNING_PUBLIC_KEY,
      strlen(POCKET_FEED_SIGNING_PUBLIC_KEY) + 1);
  if (rc == 0) rc = mbedtls_pk_verify(&key, MBEDTLS_MD_SHA256, digest,
                                      sizeof(digest), signature, signature_length);
  mbedtls_pk_free(&key);
  return rc == 0;
}

static bool validate_feed(const String &body, bool require_current) {
  int footer_at = body.lastIndexOf("\nZ|");
  if (footer_at < 0) return false;
  size_t signed_length = (size_t)footer_at + 1;
  String footer = body.substring(footer_at + 1);
  footer.trim();
  if (feed_field_count(footer) != 3 ||
      feed_field(footer, 0) != "Z" ||
      feed_field(footer, 1) != POCKET_FEED_SIGNING_KEY_ID ||
      !verify_feed_signature(body, signed_length, feed_field(footer, 2))) return false;

  int header_end = body.indexOf('\n');
  if (header_end < 0) return false;
  String header = body.substring(0, header_end);
  if (feed_field_count(header) != 3 || feed_field(header, 0) != "BMPOCKET1") return false;
  String updated = feed_field(header, 1);
  int year, month, day, hour, minute, second;
  if (sscanf(updated.c_str(), "%d-%d-%dT%d:%d:%d",
             &year, &month, &day, &hour, &minute, &second) != 6 ||
      year < 2025 || month < 1 || month > 12 || day < 1 || day > 31 ||
      hour < 0 || hour > 23 || minute < 0 || minute > 59 ||
      second < 0 || second > 60 ||
      (require_current && !timestamp_is_current(updated))) return false;
  int declared = feed_field(header, 2).toInt();
  if (declared < 0 || declared > 5000) return false;

  String race_keys = ";", runner_keys = ";";
  int records = 0, at = header_end + 1;
  while (at < (int)signed_length) {
    int end = body.indexOf('\n', at);
    if (end < 0 || end > (int)signed_length) end = signed_length;
    String line = body.substring(at, end);
    at = end + 1;
    if (!line.length()) continue;
    records++;
    String type = feed_field(line, 0);
    int fields = feed_field_count(line);
    if ((type == "R" && fields != 9) || (type == "T" && fields != 13 && fields != 15) ||
        (type == "S" && fields != 11) || (type == "M" && fields != 11) ||
        (type == "X" && fields != 9)) return false;
    if (type != "R" && type != "T" && type != "S" && type != "M" && type != "X") return false;
    if (type == "R") {
      String country = feed_field(line, 1);
      if (country != "NZ" && country != "AU" && country != "HK") return false;
      String key = ";" + feed_field(line, 2) + "|" + feed_field(line, 3) + ";";
      if (feed_field(line, 2).length() == 0 || feed_field(line, 3).length() == 0 ||
          race_keys.indexOf(key) >= 0) return false;
      race_keys += key.substring(1);
    } else {
      String race_key = ";" + feed_field(line, 1) + "|" + feed_field(line, 2) + ";";
      if (race_keys.indexOf(race_key) < 0) return false;
      if (type == "T") {
        String runner_key = ";" + feed_field(line, 1) + "|" + feed_field(line, 2) +
                            "|" + feed_field(line, 3) + ";";
        if (!feed_field(line, 3).length()) return false;
        runner_keys += runner_key.substring(1);
      } else if (type == "S" || type == "M") {
        String runner_key = ";" + feed_field(line, 1) + "|" + feed_field(line, 2) +
                            "|" + feed_field(line, 3) + ";";
        if (runner_keys.indexOf(runner_key) < 0) return false;
      } else if (!feed_field(line, 3).length()) return false;
    }
  }
  return records == declared;
}

static bool feed_file_valid(const char *path) {
  if (!knowledge_fs || !LittleFS.exists(path)) return false;
  File file = LittleFS.open(path, "r");
  if (!file) return false;
  String body = file.readString();
  file.close();
  return validate_feed(body, false);
}

static void load_feed_metadata() {
  feed_updated_at = "";
  if (!knowledge_fs) return;
  if (!feed_prefs.begin("pocketfeed", false)) return;
  feed_slot = feed_prefs.getUChar("active", 0) & 1;
  feed_prefs.end();
  if (!feed_file_valid(active_feed_path())) {
    uint8_t fallback = feed_slot ^ 1;
    if (!feed_file_valid(FEED_PATHS[fallback])) {
      feed_error = "no valid signed race pack";
      return;
    }
    feed_slot = fallback;
    if (feed_prefs.begin("pocketfeed", false)) {
      feed_prefs.putUChar("active", feed_slot);
      feed_prefs.end();
    }
    feed_error = "recovered previous valid race pack";
  }
  File file = LittleFS.open(active_feed_path(), "r");
  if (!file) return;
  String header = file.readStringUntil('\n');
  file.close();
  if (!header.startsWith("BMPOCKET1|")) return;
  int second = header.indexOf('|', 10);
  feed_updated_at = second > 10 ? header.substring(10, second) : header.substring(10);
  feed_updated_at.trim();
}

static bool poll_betman_feed() {
  feed_checked_at = millis();
  feed_live = false;
  if (WiFi.status() != WL_CONNECTED || !knowledge_fs) {
    feed_error = "offline";
    return false;
  }
  if (!session_token.length()) {
    feed_error = auth_error.length() ? auth_error : "sign in required";
    return false;
  }
  if (time(nullptr) < 1700000000) {
    feed_error = "waiting for secure clock";
    return false;
  }
  WiFiClientSecure secure;
  secure.setCACert(POCKET_ROOT_CA);
  secure.setTimeout(8000);
  HTTPClient http;
  http.setConnectTimeout(6000);
  http.setTimeout(8000);
  http.setUserAgent("BETMAN-Pocket/" POCKET_VERSION);
  if (!http.begin(secure, POCKET_FEED_URL)) {
    feed_error = "HTTPS setup failed";
    return false;
  }
  http.addHeader("Authorization", String("Bearer ") + session_token);
  http.addHeader("X-Pocket-Feed-Bytes", String(POCKET_MAX_FEED_BYTES));
  http.addHeader("X-Pocket-Runner-Details", "1");
  int code = http.GET();
  if (code != HTTP_CODE_OK) {
    if (code == 401) clear_auth("session expired; sign in again");
    else if (code == 402 || code == 403) auth_error = "active subscription required";
    feed_error = "BETMAN HTTP "; feed_error += code;
    http.end();
    return false;
  }
  int announced = http.getSize();
  if (announced <= 0 || announced > (int)POCKET_MAX_FEED_BYTES) {
    feed_error = "invalid feed size";
    http.end();
    return false;
  }
  String body = http.getString();
  http.end();
  if (body.length() > POCKET_MAX_FEED_BYTES || !validate_feed(body, true)) {
    feed_error = "invalid signature or feed schema; cached update retained";
    return false;
  }
  int header_end = body.indexOf('\n');
  int timestamp_end = body.indexOf('|', 10);
  String received_at = timestamp_end > 10 && timestamp_end < header_end
      ? body.substring(10, timestamp_end) : "";
  if (!timestamp_is_current(received_at)) {
    feed_error = "BETMAN feed is stale; cached update retained";
    return false;
  }
  uint8_t next_slot = feed_slot ^ 1;
  const char *next_path = FEED_PATHS[next_slot];
  File file = LittleFS.open(next_path, "w");
  if (!file || file.print(body) != body.length()) {
    if (file) file.close();
    feed_error = "cache write failed";
    return false;
  }
  file.flush();
  file.close();
  if (!feed_file_valid(next_path)) {
    feed_error = "cache verification failed; previous update retained";
    return false;
  }
  if (!feed_prefs.begin("pocketfeed", false)) {
    feed_error = "active manifest update failed; previous update retained";
    return false;
  }
  feed_prefs.putUChar("active", next_slot);
  feed_prefs.end();
  feed_slot = next_slot;
  load_feed_metadata();
  feed_error = "";
  auth_error = "";  // A fresh entitled pack supersedes old subscription errors.
  feed_live = true;
  Serial.printf("BETMAN feed: LIVE updated=%s bytes=%u\n",
                feed_updated_at.c_str(), (unsigned)body.length());
  return true;
}

#include "pocket_router.h"
static String saved_upstream_ssid;

// The board RGB LED shows configuration, not proof of internet reachability.
// Blue sharing preference takes priority over green saved Wi-Fi.
static void update_board_led() {
  static int previous = -1;
  int colour = share_internet ? 2 : (saved_upstream_ssid.length() ? 1 : 0);
  if (colour == previous) return;
  rgbLedWrite(RGB_BUILTIN, 0, colour == 1 ? 64 : 0, colour == 2 ? 64 : 0);
  previous = colour;
}



static void start_setup_ap() {
  // Pocket is the product network, not merely an onboarding hotspot. AP+STA
  // keeps the complete offline app reachable while optional upstream Wi-Fi
  // supplies authenticated BETMAN updates.
  // Reserve driver packet buffers before Wi-Fi/model initialization.
  // Avoid per-transmit heap allocation while relaying between AP and STA.
  WiFi.useStaticBuffers(true);
  WiFi.mode(WIFI_AP_STA);
  pocket_id = WiFi.softAPmacAddress(); pocket_id.replace(":", "");
  if (wifi_prefs.begin("wifi", false)) {
    pocket_ap_password = wifi_prefs.getString("ap_password", "");
    pocket_ap_name = wifi_prefs.getString("ap_name", "BETMAN-Pocket");
    share_internet = wifi_prefs.getBool("share", false);
    saved_upstream_ssid = wifi_prefs.getString("ssid", "");
    wifi_prefs.end();
  }
  pocket_ap_ssid = pocket_ap_name + "-" + pocket_id;
  setup_ap = pocket_ap_password.length()
    ? WiFi.softAP(pocket_ap_ssid.c_str(), pocket_ap_password.c_str())
    : WiFi.softAP(pocket_ap_ssid.c_str());
  if (!setup_ap) {
    Serial.println("wifi: failed to start BETMAN-Pocket AP");
    return;
  }
  // Request the library maximum; the radio/PHY and country policy clamp it.
  bool power_set = WiFi.setTxPower(WIFI_POWER_21dBm);
  bool sleep_off = WiFi.setSleep(false);
  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT20);
  Serial.printf("wifi: maximum TX requested=%s, applied=%.2f dBm, power-save off=%s\n",
                power_set ? "yes" : "no", float(WiFi.getTxPower()) / 4.0f,
                sleep_off ? "yes" : "no");
  WiFi.AP.config(IPAddress(192,168,4,1), IPAddress(192,168,4,1),
                 IPAddress(255,255,255,0), IPAddress(192,168,4,2), IPAddress(192,168,4,1));
  dns->setTTL(0);
  dns->start(53, "*", WiFi.softAPIP());
  Serial.printf("wifi: join %s and open http://%s\n",
                pocket_ap_ssid.c_str(), WiFi.softAPIP().toString().c_str());
}

static void json_string(String &out, const String &value) {
  out += '"';
  for (size_t i = 0; i < value.length(); i++) {
    unsigned char c = (unsigned char)value[i];
    if (c == '"' || c == '\\') { out += '\\'; out += (char)c; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c >= 0x20) out += (char)c;
  }
  out += '"';
}

static void start_wifi() {
  start_setup_ap();
  // Read-write mode creates the namespace cleanly on first boot; no values are
  // written here, and it avoids Preferences logging NOT_FOUND for a new board.
  if (!wifi_prefs.begin("wifi", false)) return;
  if (!wifi_prefs.isKey("ssid")) { wifi_prefs.end(); return; }
  String ssid = wifi_prefs.getString("ssid", "");
  String password = wifi_prefs.isKey("password") ? wifi_prefs.getString("password", "") : "";
  wifi_prefs.end();
  if (!ssid.length()) return;
  WiFi.setAutoReconnect(true);
  WiFi.setHostname("betman-pocket");
  WiFi.begin(ssid.c_str(), password.c_str());
  password = "";
  Serial.println("wifi: connecting asynchronously; Pocket AP remains available");
}

static void start_web() {
  web.on("/betman-logo.png", HTTP_GET, []() {
    web.sendHeader("Cache-Control", "public, max-age=86400");
    web.send_P(200, "image/png", (const char *)BETMAN_LOGO_PNG, BETMAN_LOGO_PNG_LEN);
  });
  auto portal_page = []() {
    // Captive DNS can resolve arbitrary hosts to Pocket. Use our stable IP
    // before serving the app so switching DNS to upstream cannot move its API.
    String host = web.hostHeader();
    if (host != WiFi.softAPIP().toString() && host != WiFi.localIP().toString() &&
        host != "betman-pocket.local") {
      web.sendHeader("Cache-Control", "no-store");
      web.sendHeader("Location", "http://192.168.4.1/", true);
      web.send(302, "text/plain", "Open Pocket at http://192.168.4.1/");
      return;
    }
    web.sendHeader("Cache-Control", "no-store");
    web.send_P(200, "text/html", CHAT_PAGE);
  };
  web.on("/", HTTP_GET, portal_page);
  web.on("/setup", HTTP_GET, portal_page);
  // Keep offline captive probes on Pocket; never report internet success.
  auto portal_redirect = []() {
    web.sendHeader("Cache-Control", "no-store");
    web.sendHeader("Location", "http://192.168.4.1/", true);
    web.send(302, "text/plain", "Open Pocket at http://192.168.4.1/");
  };
  web.on("/generate_204", HTTP_GET, portal_redirect);
  web.on("/gen_204", HTTP_GET, portal_redirect);
  web.on("/hotspot-detect.html", HTTP_GET, portal_page);
  web.on("/library/test/success.html", HTTP_GET, portal_page);
  web.on("/connecttest.txt", HTTP_GET, portal_redirect);
  web.on("/ncsi.txt", HTTP_GET, portal_redirect);
  web.on("/api/status", HTTP_GET, []() {
    IPAddress ip = WiFi.softAPIP();
    String body;
    body.reserve(2048);
    body = "{\"ready\":";
    body += ready ? "true" : "false";
    body += ",\"product\":\"BETMAN Pocket\",\"version\":\"" POCKET_VERSION "\",\"ip\":";
    json_string(body, ip.toString());
    body += ",\"answerEngine\":"; json_string(body, last_query_engine);
    body += ",\"answerMs\":" + String(last_query_ms);
    body += ",\"queryCacheBytes\":" + String(query_feed_cache_size);
    body += ",\"mode\":"; json_string(body, feed_mode());
    body += ",\"feedUpdatedAt\":"; json_string(body, feed_updated_at);
    body += ",\"feedError\":"; json_string(body, feed_error);
    body += ",\"authenticated\":"; body += session_token.length() ? "true" : "false";
    body += ",\"wifiTxPowerDbm\":"; body += String(float(WiFi.getTxPower()) / 4.0f, 2);
    body += ",\"wifiConnected\":"; body += WiFi.status() == WL_CONNECTED ? "true" : "false";
    body += ",\"setupAp\":"; body += setup_ap ? "true" : "false";
    body += ",\"setupSsid\":"; json_string(body, pocket_ap_ssid);
    body += ",\"pocketName\":"; json_string(body, pocket_ap_name);
    body += ",\"deviceId\":"; json_string(body, pocket_id);
    body += ",\"setupIp\":\"192.168.4.1\",\"lanIp\":";
    json_string(body, WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : "");
    body += ",\"upstreamSsid\":";
    json_string(body, WiFi.status() == WL_CONNECTED ? WiFi.SSID() : saved_upstream_ssid);
    body += ",\"hasSavedWifi\":"; body += saved_upstream_ssid.length() ? "true" : "false";
    {
      RouterLock router_status_lock;
      body += ",\"shareInternet\":"; body += share_internet ? "true" : "false";
      body += ",\"sharingActive\":"; body += sharing_active ? "true" : "false";
      body += ",\"sharingError\":"; json_string(body, sharing_error);
      body += ",\"pocketClients\":"; body += WiFi.softAPgetStationNum();
      body += ",\"dnsWorker\":"; body += dns_worker_started ? "true" : "false";
      body += ",\"advertisedDns\":"; json_string(body, WiFi.AP.dnsIP().toString());
      body += ",\"dnsResolver\":"; json_string(body, router_resolver.toString());
      body += ",\"dnsQueries\":"; body += dns_queries;
      body += ",\"dnsForwarded\":"; body += dns_forwarded;
      body += ",\"dnsReplies\":"; body += dns_replies;
      body += ",\"dnsRetries\":"; body += dns_retries;
      body += ",\"dnsTimeouts\":"; body += dns_timeouts;
      body += ",\"dnsSendErrors\":"; body += dns_send_errors;
      body += ",\"dnsOversized\":"; body += dns_oversized;
    } // Release DNS lock before HTTP writes, which can wait on a slow client.
    body += ",\"wifiStaticBuffers\":"; body += WiFi.useStaticBuffers() ? "true" : "false";
    body += ",\"upstreamRssiDbm\":"; body += WiFi.RSSI();
    body += ",\"wifiChannel\":"; body += WiFi.channel();
    body += ",\"internalHeapFree\":"; body += heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    body += ",\"internalHeapMinimum\":"; body += heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    body += ",\"internalHeapLargestBlock\":"; body += heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    body += ",\"pocketSecured\":"; body += pocket_ap_password.length() ? "true" : "false";
    body += ",\"adminConfigured\":"; body += admin_hash.length() ? "true" : "false";
    body += ",\"authError\":"; json_string(body, auth_error);
    body += ",\"knowledgeVersion\":\"" POCKET_KNOWLEDGE_VERSION "\",\"referenceEntries\":";
    body += POCKET_KNOWLEDGE_COUNT;
    body += '}';
    web.sendHeader("Cache-Control", "no-store");
    web.send(200, "application/json", body);
  });
  web.on("/api/share-internet", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    String value = web.arg("enabled");
    if (value != "true" && value != "false") { web.send(400, "application/json", "{\"error\":\"invalid_enabled\"}"); return; }
    if (!wifi_prefs.begin("wifi", false)) { web.send(500, "application/json", "{\"error\":\"storage_unavailable\"}"); return; }
    bool saved = wifi_prefs.putBool("share", value == "true") > 0;
    wifi_prefs.end();
    if (!saved) { web.send(500, "application/json", "{\"error\":\"save_failed\"}"); return; }
    share_internet = value == "true";
    update_sharing();
    update_board_led();
    String body = "{\"ok\":true,\"shareInternet\":";
    body += share_internet ? "true" : "false";
    body += ",\"sharingActive\":"; body += sharing_active ? "true" : "false";
    body += ",\"sharingError\":"; json_string(body, sharing_error);
    body += '}';
    web.sendHeader("Cache-Control", "no-store");
    web.send(200, "application/json", body);
  });
  web.on("/api/networks", HTTP_GET, []() {
    int count = WiFi.scanNetworks(false, true);
    String body;
    body.reserve(count > 0 ? (size_t)count * 72 + 2 : 2);
    body = '[';
    bool first = true;
    for (int i = 0; i < count; i++) {
      String name = WiFi.SSID(i);
      if (!name.length()) continue;
      bool duplicate = false;
      for (int j = 0; j < i; j++) if (WiFi.SSID(j) == name) { duplicate = true; break; }
      if (duplicate) continue;
      if (!first) body += ',';
      first = false;
      body += "{\"ssid\":";
      json_string(body, name);
      body += ",\"rssi\":";
      body += WiFi.RSSI(i);
      body += ",\"secure\":";
      body += WiFi.encryptionType(i) == WIFI_AUTH_OPEN ? "false" : "true";
      body += '}';
    }
    body += ']';
    WiFi.scanDelete();
    web.sendHeader("Cache-Control", "no-store");
    web.send(200, "application/json", body);
  });
  web.on("/api/wifi-reconnect", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    if (!wifi_prefs.begin("wifi", true)) {
      web.send(409, "application/json", "{\"error\":\"no_saved_wifi\"}"); return;
    }
    String ssid = wifi_prefs.getString("ssid", "");
    wifi_prefs.end();
    if (!ssid.length()) {
      web.send(409, "application/json", "{\"error\":\"no_saved_wifi\"}"); return;
    }
    saved_upstream_ssid = ssid;
    // Reuse NVS credentials via the existing asynchronous join path. Do not
    // interrupt an already-connected network or overwrite any saved details.
    wifi_reconnect_pending = WiFi.status() != WL_CONNECTED || WiFi.SSID() != ssid;
    web.sendHeader("Cache-Control", "no-store");
    web.send(200, "application/json", "{\"ok\":true}");
  });
  web.on("/api/wifi", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    String ssid = web.arg("ssid"), password = web.arg("password");
    if (!ssid.length() || ssid.length() > 32 || password.length() > 63) {
      web.send(400, "text/plain", "Invalid Wi-Fi details."); return;
    }
    if (!wifi_prefs.begin("wifi", false)) { password = ""; web.send(500, "text/plain", "Could not save Wi-Fi settings."); return; }
    bool saved = wifi_prefs.putString("ssid", ssid) == ssid.length();
    saved = wifi_prefs.putString("password", password) == password.length() && saved;
    wifi_prefs.end(); password = "";
    if (!saved) { web.send(500, "text/plain", "Could not save Wi-Fi settings."); return; }
    saved_upstream_ssid = ssid;
    web.send(200, "application/json", "{\"ok\":true,\"connecting\":true}");
    wifi_reconnect_pending = true;
  });
  web.on("/api/ap-name", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    String name = web.arg("name"); name.trim();
    bool valid = name.length() > 0 && name.length() <= 19;
    for (size_t i = 0; i < name.length(); i++) if ((uint8_t)name[i] < 32 || (uint8_t)name[i] == 127) valid = false;
    if (!valid) { web.send(400, "application/json", "{\"error\":\"Use 1-19 UTF-8 bytes for the network name.\"}"); return; }
    if (!wifi_prefs.begin("wifi", false)) { web.send(500, "application/json", "{\"error\":\"storage_unavailable\"}"); return; }
    bool saved = wifi_prefs.putString("ap_name", name) == name.length();
    wifi_prefs.end();
    if (!saved) { web.send(500, "application/json", "{\"error\":\"save_failed\"}"); return; }
    String body = "{\"ok\":true,\"ssid\":";
    json_string(body, name + "-" + pocket_id); body += "}";
    web.send(200, "application/json", body);
    restart_at = millis() + 3500;
  });
  web.on("/api/ap-security", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    String password = web.arg("password");
    if (password.length() && (password.length() < 8 || password.length() > 63)) {
      password = "";
      web.send(400, "application/json", "{\"ok\":false,\"error\":\"Use 8–63 characters, or leave blank for an open network.\"}");
      return;
    }
    if (!wifi_prefs.begin("wifi", false)) {
      password = "";
      web.send(500, "application/json", "{\"ok\":false,\"error\":\"Could not save Pocket network security.\"}");
      return;
    }
    if (password.length()) wifi_prefs.putString("ap_password", password);
    else wifi_prefs.remove("ap_password");
    wifi_prefs.end();
    password = "";
    web.send(200, "application/json", "{\"ok\":true,\"restarting\":true}");
    restart_at = millis() + 1200;
  });
  web.on("/api/auth", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    if (WiFi.status() != WL_CONNECTED) {
      web.send(409, "application/json", "{\"ok\":false,\"error\":\"wifi_required\"}"); return;
    }
    String username = web.arg("username"), password = web.arg("password");
    username.trim();
    if (!username.length() || username.length() > 254 || !password.length() || password.length() > 128) {
      password = "";
      web.send(400, "application/json", "{\"ok\":false,\"error\":\"invalid_login\"}"); return;
    }
    bool ok = authenticate_betman(username, password);
    password = "";
    String body = "{\"ok\":"; body += ok ? "true" : "false";
    body += ",\"authenticated\":"; body += session_token.length() ? "true" : "false";
    body += ",\"error\":"; json_string(body, auth_error); body += '}';
    web.send(ok ? 200 : 401, "application/json", body);
  });
  web.on("/api/logout", HTTP_POST, []() {
    if (!admin_authorized()) { send_admin_required(); return; }
    clear_auth("sign in required");
    feed_live = false;
    feed_error = "signed out; cached update retained";
    web.send(200, "application/json", "{\"ok\":true}");
  });
  web.on("/api/admin", HTTP_POST, []() {
    String password = web.arg("password");
    if (!password.length() || password.length() > 63) {
      password = "";
      web.send(400, "application/json", "{\"ok\":false,\"error\":\"Enter the device admin password.\"}");
      return;
    }
    String candidate = password_hash(password);
    password = "";
    // An unconfigured factory device accepts only the documented default.
    String expected = admin_hash.length() ? admin_hash : password_hash("admin");
    if (candidate != expected) {
      candidate = "";
      web.send(403, "application/json", "{\"ok\":false,\"error\":\"Incorrect admin password.\"}");
      return;
    }
    candidate = "";
    admin_session = String(esp_random(), HEX) + String(esp_random(), HEX) + String(millis(), HEX);
    String body = "{\"ok\":true,\"adminToken\":"; json_string(body, admin_session); body += '}';
    web.sendHeader("Cache-Control", "no-store");
    web.send(200, "application/json", body);
  });
  web.on("/api/reference", HTTP_GET, []() {
    String q = web.arg("q"); q.trim();
    int index = best_reference(q);
    if (index < 0) { web.send(404, "application/json", "{\"ok\":false,\"error\":\"no_reference\"}"); return; }
    String body = "{\"ok\":true,\"id\":"; json_string(body, POCKET_KNOWLEDGE[index].id);
    body += ",\"title\":"; json_string(body, POCKET_KNOWLEDGE[index].title);
    body += ",\"jurisdiction\":"; json_string(body, POCKET_KNOWLEDGE[index].jurisdiction);
    body += ",\"answer\":"; json_string(body, POCKET_KNOWLEDGE[index].answer); body += '}';
    web.send(200, "application/json", body);
  });
  web.on("/api/feed", HTTP_GET, []() {
    if (!knowledge_fs || !LittleFS.exists(active_feed_path())) {
      web.send(404, "text/plain", "No cached BETMAN race pack."); return;
    }
    File file = LittleFS.open(active_feed_path(), "r");
    web.streamFile(file, "text/plain; charset=utf-8");
    file.close();
  });
  web.on("/api/refresh", HTTP_POST, []() {
    bool ok = poll_betman_feed();
    String body = "{\"ok\":"; body += ok ? "true" : "false";
    body += ",\"mode\":"; json_string(body, feed_mode());
    body += ",\"feedUpdatedAt\":"; json_string(body, feed_updated_at);
    body += ",\"error\":"; json_string(body, feed_error); body += '}';
    web.send(ok ? 200 : 503, "application/json", body);
  });
  web.on("/api/chat", HTTP_POST, []() {
    String question = web.arg("q");
    question.trim();
    if (!question.length()) { web.send(400, "text/plain", "Enter a question."); return; }
    if (question.length() > 180) { web.send(400, "text/plain", "Keep questions under 180 characters."); return; }
    const uint32_t began = millis();
    String reply;
    int index = best_reference(question);
    reply = grounded_book_answer(question); last_query_engine = "offline-racebook";
    if (!reply.length()) {
      if (index >= 0) { reply = POCKET_KNOWLEDGE[index].answer; last_query_engine = "offline-reference"; }
      else { reply = "I could not match that question to the saved book. Try: strongest WIN signal all day; top 3 EW signals; best model chance at a meeting; runners in Hastings race 1; or who rides a named runner. Include the runner or meeting name for a precise answer."; last_query_engine = "clarification"; }
    }
    last_query_ms = millis() - began;
    String body = "{\"ok\":true,\"answer\":"; json_string(body, reply);
    body += ",\"answerEngine\":"; json_string(body, last_query_engine);
    body += ",\"answerMs\":" + String(last_query_ms);
    body += ",\"queryCacheBytes\":" + String(query_feed_cache_size);
    body += ",\"mode\":"; json_string(body, feed_mode());
    body += ",\"feedUpdatedAt\":"; json_string(body, feed_updated_at);
    body += '}';
    web.send(200, "application/json", body);
  });
  web.onNotFound([]() {
    if (web.client().localIP() == WiFi.softAPIP()) { web.sendHeader("Location", "/", true); web.send(302); }
    else web.send(404, "text/plain", "Not found");
  });
  web.begin();
}

// The line buffer below holds BTK_MAX_INPUT_BYTES, but the hardware CDC receive
// queue defaults to 256, so a longer paste overruns the queue before loop() can
// drain it and bytes are lost mid-line. Size the queue above the longest line
// this sketch will accept, with room for the newline and whatever follows it in
// the same burst.
#define POCKET_SERIAL_RX_BYTES (2 * BTK_MAX_INPUT_BYTES)

void setup() {
  setenv("TZ", "NZST-12NZDT,M9.5.0,M4.1.0/3", 1); tzset();
  // Must be requested before begin(), which allocates a 256-byte queue if none
  // exists. A failed allocation returns 0 and begin() then falls back to that
  // default, so the request has to be checked rather than assumed.
  size_t rx_bytes = Serial.setRxBufferSize(POCKET_SERIAL_RX_BYTES);
  Serial.begin(115200); delay(1500);
  if (rx_bytes != POCKET_SERIAL_RX_BYTES) {
    Serial.println("serial RX buffer allocation failed");
    return;
  }
  Serial.println("\n=== BETMAN POCKET ===");
  Serial.println("NZ / AU / HK racing intelligence. Live when connected; useful offline.");

  knowledge_fs = LittleFS.begin(true, "/pocket", 5, "knowledge");
  if (!knowledge_fs) Serial.println("knowledge cache unavailable; embedded reference remains active");
  else load_feed_metadata();
  load_admin();
  load_auth();
  start_wifi();
  start_dns_worker();
  start_web();

  if (bpe_tokenizer_load(TOKENIZER_ENCODER_ASSET, TOKENIZER_ENCODER_ASSET_SIZE,
                         &tokenizer)) {
    Serial.println("tokenizer load failed"); return;
  }
#if USE_DISPLAY
  if (!display_begin())
    Serial.printf("no display answering on i2c 0x%02X; serial only\n", OLED_ADDR);
#endif
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { Serial.println("no model partition"); return; }
  const void *base; esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part,0,part->size,ESP_PARTITION_MMAP_DATA,&base,&h)!=ESP_OK) {
    Serial.println("mmap failed"); return;
  }
  if (llm_load((const uint8_t*)base, &model)) { Serial.println("bad model"); return; }
  Cfg *c=&model.c;
  Serial.printf("model: Vin=%d Vout=%d D=%d L=%d H=%d F=%d P=%d\n",
                c->vocab, model.out_vocab, c->dim, c->n_layers, c->n_heads, c->ffn, c->ple_dim);
  if (model.out_vocab != VOCAB_N || c->vocab != VOCAB_N) {
    Serial.printf("BPE/model mismatch: model reads %d writes %d, table %d\n",
                  c->vocab, model.out_vocab, VOCAB_N);
    return;
  }
  if ((int)tokenizer.active_vocab > c->vocab) {
    Serial.printf("tokenizer/model mismatch: encoder can emit %u ids, model reads %d\n",
                  (unsigned)tokenizer.active_vocab, c->vocab);
    return;
  }
  alloc_scratch();

  int staged = llm_stage_core_int8_alloc(&model, ps);
  // The output head is not part of the "core" the staging helper walks, so it
  // would otherwise stay on the slow path: int4, read from flash, single core.
  // Stage it and route it through the same dual-core matvec.
  {
    void *b = ps(llm_stage_int8_bytes(&model.out_head));
    if (b) { llm_stage_int8(&model.out_head, b); ++staged; }
  }
  Serial.printf("int8-staged %d tensors | psram free %.2f MB\n",
                staged, heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1048576.0);
  // Provenance: identify the exact weights and build, not just the shape.
  // FNV-1a over every byte of the model image.
  {
    const uint8_t *img = (const uint8_t *)base;
    const uint32_t *w = (const uint32_t *)base;
    uint32_t fp = 2166136261u;
    for (size_t i = 0; i < model.image_bytes; i++) { fp ^= img[i]; fp *= 16777619u; }
    Serial.printf("build: magic=%08x bytes=%u fp=%08x scratch_sram=%d fallbacks=%d\n",
                  (unsigned)w[0], (unsigned)model.image_bytes, (unsigned)fp,
                  POCKET_SCRATCH_IN_SRAM, sram_fallbacks);
  }

  int dual_core_active = 0;
#if POCKET_DUAL_CORE
  main_h = xTaskGetCurrentTaskHandle();
  if (xTaskCreatePinnedToCore(worker_main,"mv",4096,NULL,2,&worker_h,0)==pdPASS) {
    model.layer_matvec = layer_matvec_par;
    // Only once the worker exists: layer_matvec_par notifies worker_h, so
    // assigning either hook before this point would signal a null handle.
    if (model.out_head.w8) model.head_matvec = layer_matvec_par;
    dual_core_active = 1;
  }
  else Serial.println("dual-core worker failed; running single core");
#endif

  // Which build is actually running. The weights fingerprint above identifies
  // the model; this identifies the switches, so a benchmark can require the
  // configuration it claims to be measuring rather than trusting a label.
#if USE_DISPLAY
  int display_present_now = display_present ? 1 : 0;
#else
  int display_present_now = 0;
#endif
  Serial.printf("config: profile=%d dual_core_requested=%d dual_core_active=%d "
                "display_enabled=%d display_present=%d\n",
                POCKET_PROFILE, POCKET_DUAL_CORE, dual_core_active,
                USE_DISPLAY, display_present_now);

  ready = true;
#if USE_DISPLAY
  display_splash();
#endif
  Serial.println("READY>");
}

void loop() {
  static char line[BTK_MAX_INPUT_BYTES];
  static int len = 0;
  static bool overflowed = false;
  if (setup_ap) { update_sharing(); if (sharing_active) { if (!dns_worker_started) process_shared_dns(); } else if (dns) dns->processNextRequest(); }
  update_board_led();
  web.handleClient();
  if (wifi_reconnect_pending) {
    wifi_reconnect_pending = false;
    if (wifi_prefs.begin("wifi", true)) {
      String ssid = wifi_prefs.getString("ssid", "");
      String password = wifi_prefs.getString("password", "");
      wifi_prefs.end();
      WiFi.disconnect(false, false);
      WiFi.begin(ssid.c_str(), password.c_str());
      password = "";
    }
  }
  static bool upstream_was_connected = false;
  bool upstream_connected = WiFi.status() == WL_CONNECTED;
  if (upstream_connected && !upstream_was_connected) {
    MDNS.begin("betman-pocket");
    MDNS.addService("http", "tcp", 80);
    configTzTime("NZST-12NZDT,M9.5.0,M4.1.0/3", "pool.ntp.org", "time.cloudflare.com");
    next_feed_poll = millis() + 8000;
  }
  upstream_was_connected = upstream_connected;
  static uint32_t last_wifi_retry = 0;
  if (!upstream_connected && saved_upstream_ssid.length() && millis() - last_wifi_retry >= 30000) {
    last_wifi_retry = millis(); WiFi.reconnect();
  }
  if (restart_at && (int32_t)(millis() - restart_at) >= 0) ESP.restart();
  if (WiFi.status() == WL_CONNECTED && next_feed_poll &&
      (int32_t)(millis() - next_feed_poll) >= 0) {
    poll_betman_feed();
    next_feed_poll = millis() + (feed_live ? POCKET_POLL_MS : 60000UL);
  }
  if (!ready) { delay(5); return; }
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\r') continue;
    if (ch == '\n') {
      line[len] = '\0';
      // Report the rejection once, at the newline, rather than per byte, and
      // clear both pieces of state so the next question starts fresh.
      if (overflowed) Serial.println("(question too long)");
      else if (len) answer(line);
      len = 0; overflowed = false;
      Serial.println("READY>");
    } else if (len < (int)sizeof(line) - 1) {
      line[len++] = ch;
    } else {
      // Past the buffer. Keep consuming to the newline so the tail of an
      // oversized line cannot be read as the beginning of the next one.
      overflowed = true;
    }
  }
  delay(5);
}

#ifndef POCKET_ROUTER_H
#define POCKET_ROUTER_H
#include <WiFiUdp.h>
#ifdef ARDUINO
static SemaphoreHandle_t router_mutex = nullptr;
struct RouterLock {
  RouterLock() { if (router_mutex) xSemaphoreTake(router_mutex, portMAX_DELAY); }
  ~RouterLock() { if (router_mutex) xSemaphoreGive(router_mutex); }
};
#else
struct RouterLock {};
#endif

// Sharing advertises public DNS for new leases; existing AP-DNS leases
// use the relay. Offline mode restores the captive responder.
static WiFiUDP router_dns, router_upstream;
struct PocketDnsRequest {
  bool used = false;
  IPAddress client;
  uint16_t port, original_id, relay_id;
  uint32_t started;
  uint8_t attempts = 0;
};
static PocketDnsRequest dns_requests[32];
static IPAddress router_resolver;
static IPAddress router_fallback_resolver(8,8,8,8);
static uint16_t router_sequence = 0;
static bool share_internet = false, sharing_active = false;
static String sharing_error;
static uint32_t dns_queries=0, dns_forwarded=0, dns_replies=0, dns_retries=0,
                dns_timeouts=0, dns_send_errors=0, dns_oversized=0;

static void stop_sharing() {
  WiFi.AP.enableNAPT(false);
  WiFi.AP.dnsIP(0, WiFi.softAPIP());
  WiFi.AP.dnsIP(1, IPAddress());
  router_dns.stop(); router_upstream.stop();
  for (auto &request : dns_requests) request.used = false;
  sharing_active = false;
  if (!dns) dns.reset(new DNSServer);
  dns->setTTL(0);
  dns->start(53, "*", WiFi.softAPIP());
}

static void update_sharing() {
  RouterLock lock;
  bool connected = WiFi.status() == WL_CONNECTED;
  // Client lookups bypass the upstream router DNS proxy. Direct-IP phone
  // browsing works, while the proxy path showed sustained DNS timeouts.
  IPAddress resolver(1,1,1,1);
  bool overlap = connected && ((uint32_t(WiFi.localIP()) & uint32_t(WiFi.subnetMask())) ==
                              (uint32_t(WiFi.softAPIP()) & uint32_t(WiFi.subnetMask())));
  bool wanted = share_internet && connected && !overlap && uint32_t(resolver) && resolver != WiFi.softAPIP();
  sharing_error = overlap && share_internet ? "Upstream and Pocket subnets overlap" : "";
  if (share_internet && connected && !overlap && (!uint32_t(resolver) || resolver == WiFi.softAPIP()))
    sharing_error = "Upstream Wi-Fi has no usable DNS server";
  if (sharing_active && (!wanted || resolver != router_resolver)) stop_sharing();
  if (!wanted || sharing_active) return;
  // Arduino AsyncUDP::close() only disconnects: DNSServer::stop()
  // leaves its PCB bound to port 53. Destruction removes that PCB,
  // releasing the port before the socket-based relay binds it.
  dns.reset();
  router_resolver = resolver;
  const char *failure = nullptr;
  if (!router_dns.begin(53)) failure = "Internet sharing DNS listener could not start";
  else if (!router_upstream.begin(0)) failure = "Internet sharing upstream DNS socket could not start";
  else if (!WiFi.AP.enableNAPT(true)) failure = "Internet sharing IPv4 routing could not start";
  if (failure) {
    stop_sharing(); sharing_error = failure; return;
  }
  // New DHCP leases use public DNS directly; existing clients using the
  // Pocket DNS address continue through the relay until they rejoin.
  WiFi.AP.dnsIP(0, resolver);
  WiFi.AP.dnsIP(1, router_fallback_resolver);
  sharing_active = true;
}

static bool forward_dns(PocketDnsRequest &request, uint8_t *packet, size_t n,
                        const IPAddress &resolver) {
  packet[0] = request.relay_id >> 8; packet[1] = request.relay_id & 255;
  if (router_upstream.beginPacket(resolver, 53) &&
      router_upstream.write(packet, n) == n && router_upstream.endPacket()) {
    ++dns_forwarded; ++request.attempts; request.started = millis(); return true;
  }
  ++dns_send_errors; return false;
}

static void process_shared_dns() {
  RouterLock lock;
  if (!sharing_active) return;
  uint8_t packet[1232];
  int count = router_upstream.parsePacket();
  if (count > 0) {
    IPAddress sender = router_upstream.remoteIP();
    uint16_t port = router_upstream.remotePort();
    int n = router_upstream.read(packet, sizeof(packet));
    // NetworkUDP retains unread bytes; drain oversized datagrams so the
    // next parsePacket is not permanently blocked by the previous packet.
    router_upstream.clear();
    if (count > int(sizeof(packet))) ++dns_oversized;
    if (count <= int(sizeof(packet)) && n >= 12 &&
        (sender == router_resolver || sender == router_fallback_resolver) &&
        port == 53 && (packet[2] & 0x80)) {
      uint16_t id = (packet[0] << 8) | packet[1];
      for (auto &request : dns_requests) if (request.used && request.relay_id == id) {
        packet[0] = request.original_id >> 8; packet[1] = request.original_id & 255;
        if (router_dns.beginPacket(request.client, request.port) && router_dns.write(packet, n) == size_t(n) && router_dns.endPacket()) ++dns_replies;
        else ++dns_send_errors;
        request.used = false; break;
      }
    }
  }
  for (auto &request : dns_requests) if (request.used) {
    uint32_t age = millis() - request.started;
    if (request.attempts == 1 && age > 1200) {
      // Reconstructing the original packet is unnecessary: DNS clients retry
      // too. Count this request as failed quickly so the next client retry can
      // use the fallback resolver rather than occupying a relay slot for 3 s.
      request.used = false; ++dns_retries;
    } else if (age > 3500) { request.used = false; ++dns_timeouts; }
  }
  count = router_dns.parsePacket();
  if (count <= 0) return;
  IPAddress client = router_dns.remoteIP(); uint16_t port = router_dns.remotePort();
  int n = router_dns.read(packet, sizeof(packet));
  router_dns.clear();
  if (count > int(sizeof(packet))) ++dns_oversized;
  if (count > int(sizeof(packet)) || n < 12 || (packet[2] & 0x80) ||
      (uint32_t(client) & uint32_t(IPAddress(255,255,255,0))) !=
      (uint32_t(WiFi.softAPIP()) & uint32_t(IPAddress(255,255,255,0)))) return;
  ++dns_queries;
  for (auto &request : dns_requests) if (!request.used) {
    request.used = true; request.client = client; request.port = port;
    request.original_id = (packet[0] << 8) | packet[1];
    request.relay_id = ++router_sequence; request.started = millis();
    request.attempts = 0;
    // Alternate primary/fallback across client retries. This avoids pinning a
    // weak link to one unreachable public resolver while keeping each DNS
    // transaction simple and bounded.
    IPAddress resolver = (dns_queries & 1) ? router_resolver : router_fallback_resolver;
    if (!forward_dns(request, packet, n, resolver)) request.used = false;
    return;
  }
}
#ifdef ARDUINO
static bool dns_worker_started = false;
static void start_dns_worker() {
  router_mutex = xSemaphoreCreateMutex();
  if (!router_mutex) return;
  // Separate from blocking feed HTTP and inference in Arduino's loop task.
  dns_worker_started = xTaskCreatePinnedToCore([](void *) {
    for (;;) { process_shared_dns(); vTaskDelay(1); }
  }, "pocket-dns", 4096, nullptr, 3, nullptr, 0) == pdPASS;
}
#endif
#endif

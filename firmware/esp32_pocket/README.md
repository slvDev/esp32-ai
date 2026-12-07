# BETMAN Pocket

BETMAN Pocket is an ESP32-S3 N16R8 racing reference for New Zealand,
Australia and Hong Kong. It combines three layers:

1. **LIVE** — an active BETMAN subscriber's latest authenticated race pack.
2. **OFFLINE** — the last successfully entitled pack, retained atomically when
   the network, BETMAN, session, or subscription is unavailable.
3. **REFERENCE** — 29 embedded racing explanations that need no network.

Ask uses the structured offline race-book query engine for grounded runner,
signal, jockey and trainer answers. Embedded reference matches are returned
directly. The frozen model remains installed but is not used to invent answers.

## Setup and use

Pocket always broadcasts `BETMAN-Pocket`. This is the primary product network,
not a temporary setup hotspot. Join it and open `http://192.168.4.1` to use the
race book, Ask and embedded reference entirely offline. It is open by default;
an administrator can optionally add a WPA2 password from the Admin tab.

The Admin tab shows the current upstream network and the number of devices
connected to Pocket. After the device administrator unlocks configuration, it
can optionally join upstream Wi-Fi. The BETMAN credentials section is visible after admin unlock; sign-in is enabled when upstream Wi-Fi connects.
Network and BETMAN account changes require the separate device admin password,
which is stored only as a device-salted one-way hash. The BETMAN password is
forwarded over certificate-validated HTTPS and never stored; Pocket retains
only the resulting session token.

The web app exposes Ask, Race book, Reference, Admin and Device pages. Its API is:

- `GET /api/status`
- `GET /api/reference?q=...`
- `GET /api/feed`
- `POST /api/refresh`
- `POST /api/chat` with form field `q`
- `POST /api/admin` to unlock device administration
- `POST /api/wifi`, `/api/ap-security`, `/api/auth`, and `/api/logout` with
  the short-lived admin token; BETMAN auth also accepts username/password

Pocket automatically polls `https://betman.co.nz/api/pocket/v1/feed` every five
minutes. The server revalidates the subscription on every poll. A 401 clears an
expired session; a 402/403 moves Pocket to OFFLINE without deleting its cache.

## Build and flash

Export the trained checkpoint, then deploy:

```bash
uv run --no-project --with 'torch==2.2.2' --with 'numpy<2' \
  python -m research.pocket.export --checkpoint runs/pocket-racing.pt
scripts/deploy.sh pocket
```

Deployment regenerates the full BPE encoder/decoder and embedded knowledge,
runs exact-logit, staged-int8 and tokenizer gates, compiles, then flashes:

- application: `0x10000`, 2 MB slot
- model: `0x210000`, 5 MB slot
- durable LittleFS race-pack cache: `0x710000`

Current frozen artifacts:

- checkpoint SHA-256: `43862ce4d94e8cc89909eee786c3b45c7e5ba5063e9b318c583090c514b6c7d8`
- model SHA-256: `d1f4d1c23372c93489431ac242458647c1228f6a3355a6c024cff539dc89c45b`
- model bytes: `4,695,952`

The host attached by USB is only a bridge. BETMAN Voice services and host
configuration are not part of Pocket deployment.

## First-run v0.4.0

Power on, join the open BETMAN-Pocket network and open http://192.168.4.1 in a full browser. Offline reading needs no login. The Admin tab contains upstream Wi-Fi, a connection indicator, BETMAN credentials and the public sign-up link. Upstream joins are asynchronous and do not reboot Pocket. A single-radio AP may briefly change channel when joining an upstream network.

Race packs are signed with P-256 and checked against the embedded public key, schema and timestamp before an inactive-slot write and manifest switch. Invalid downloads retain the previous valid pack.

## Optional shared internet (v0.5.0)

Upstream SSID/password and the sharing preference persist in local NVS. Pocket rejoins the saved network asynchronously at boot, with automatic reconnect and a 30-second retry when disconnected.

Admin → Share internet enables IPv4 NAPT for Pocket clients while upstream Wi-Fi is connected. The checkbox is off by default and uses the admin-protected POST /api/share-internet endpoint. DNS is advertised at the fixed Pocket address and relayed upstream only while sharing is active; offline captive DNS returns when sharing stops. An upstream subnet overlapping Pocket's 192.168.4.0/24 prevents sharing and shows an error. Sharing does not add encryption to the local HTTP interface.

Status fields: shareInternet (saved preference), sharingActive (routing enabled), sharingError (setup failure), upstreamSsid (connected or saved network). A connected upstream is not a guarantee of internet reachability.

## Onboarding clarity (v0.5.2)

Power on and join the broadcast Pocket SSID. Open `http://192.168.4.1/` in
Safari or Chrome; an operating-system Wi-Fi sign-in sheet may close independently
of Pocket. Admin is visible without horizontal scrolling on phones. BETMAN
credentials and sign-up are discoverable before unlocking; only an unlocked
administrator can edit credentials or network settings. The factory admin
default is unchanged; existing configured passwords are preserved.

A header LED-style indicator reports the upstream SSID and LAN IP, or an explicit
offline/retrying state. This reports Wi-Fi association, not verified internet
access. Status refreshes every five seconds and clears the green light if Pocket
cannot be reached. Captive probe routes use non-cached local responses.

Wi-Fi requests the Arduino library maximum TX power (21 dBm request), with
actual power clamped by the ESP32-S3 PHY and country policy. Modem sleep is
disabled for responsiveness. Boot diagnostics and `wifiTxPowerDbm` in status
report the driver-applied setting, not a measured over-the-air signal strength.

## Internet-sharing Save feedback (v0.5.3)

Admin → Internet sharing now has an explicit Save button. Checkbox edits remain
unsaved until submitted and survive background status polling. Saving reports
stored enabled/disabled separately from routing active/waiting/error. A lost
response reports “Save not confirmed”, preserving the draft for retry, rather
than claiming the device did not save. Green sharing status is not an external
internet reachability test or BETMAN authentication indicator.

Captive host requests redirect to Pocket's stable local address before loading
the app so enabling upstream DNS does not move subsequent API requests to the
phone's captive-check host. Unusable upstream DNS is reported explicitly.

Saved Wi-Fi is automatically rejoined at boot. Admin also offers “Use previous
Wi-Fi” to retry stored credentials without entering or exposing the password.
When already connected, “Continue with this Wi-Fi” goes directly to BETMAN
credentials without disconnecting. The admin-protected `/api/wifi-reconnect`
endpoint reads existing settings and never overwrites them.

A retained BETMAN session offers “Use previous BETMAN sign-in”; online this
refreshes the race book, offline it opens the saved book immediately. Account
fields stay out of the way until “Use a different account” is selected or the
server expires the session. Subscription problems are shown separately from
having a saved sign-in. BETMAN passwords are still never persisted.

Every boot broadcasts Pocket's AP and asynchronously tries the saved upstream.
Leaving home retains offline cache and session; returning reconnects and triggers
a feed poll. Internet sharing is independently restored from its saved setting.
No setup or credential re-entry is required for an ordinary power cycle.

## DNS handover repair (v0.5.4)

The installed Arduino AsyncUDP implementation keeps its UDP PCB bound after
`close()`, so `DNSServer::stop()` alone does not free port 53. Pocket now destroys
the captive DNS instance before starting the sharing relay and recreates it
when sharing stops or startup fails. This fixes a saved-ON preference with
`sharingActive=false`. Startup errors distinguish the listener, upstream socket,
and IPv4 routing stages. The router regression harness models port ownership
across stop/destruction and covers repeated toggles and startup recovery.

## Sharing indicator and DNS diagnostics (v0.5.5)

A public header light is green for the saved sharing-enabled preference; the
Admin running/error status remains separate. Unknown device status clears the
light. DNS relay counters in `/api/status` report queries, forwarded requests,
replies, timeouts, send errors, and oversized datagrams without logging names
or client payloads. Oversized datagrams are drained so unread UDP bytes cannot
permanently prevent subsequent packets from being parsed.

## DNS task isolation (v0.5.6)

DNS relay runs in a dedicated FreeRTOS task at priority 3 on core 0, independently
of blocking feed HTTP, Wi-Fi scans, and inference in Arduino's main loop. A
mutex serializes socket handover and status snapshots with relay processing.
The main loop retains a fallback if task creation fails; `dnsWorker` exposes
whether the task started. Pending request capacity is 32 instead of 8.

## Direct client DNS (v0.5.7)

After the phone loaded the direct-IP Cloudflare page but domain browsing failed,
sharing now advertises 1.1.1.1 to new DHCP leases and uses it for the compatibility
relay serving existing leases. This bypasses the upstream-router DNS proxy and,
for newly joined clients, the relay itself. When sharing stops the advertised
resolver returns to Pocket for offline captive setup. Rejoin to acquire the new
DNS lease; `advertisedDns` exposes the configured DHCP DNS address. Domain
browsing still needs phone verification after installation.

### Physical and webpage lights (v0.5.7)

Green indicates a configured upstream network; blue indicates the saved sharing-enabled setting. On the board’s single RGB LED, blue takes priority over green. The firmware uses the selected ESP32-S3 variant’s RGB_BUILTIN (GPIO48); physical colour needs confirmation on the actual board. Webpage indicators show both states separately, with connection/routing errors in text. Neither colour proves internet reachability. Previous versions only controlled webpage indicators, not the board LED.

## Routing performance (v0.5.8)

Wi-Fi now selects static driver packet buffers before initialization (the installed SDK defaults provide 8 static RX and 8 static TX buffers, versus Arduino’s runtime override of 4 static RX plus dynamically allocated TX). This reserves fast RAM before the model is staged and avoids dynamic TX-buffer allocation under relay load. It is a tuning change, not a measured throughput guarantee.

The status handler reserves JSON capacity once and releases the DNS mutex before sending HTTP data, so a slow status client cannot hold up the compatibility DNS relay. Packet forwarding runs in lwIP independently at priority 18; the AI worker remains priority 2, DNS priority 3. Both AP and upstream share one physical radio and airtime.

Status exposes wifiStaticBuffers, upstreamRssiDbm, wifiChannel and internal heap free/minimum/largest-block bytes for field diagnosis. DNS counters measure only the compatibility relay, not clients using public DNS directly.

## Full race fields (v0.5.9)

Pocket requests up to 256 KB of signed feed data using X-Pocket-Feed-Bytes and accepts up to 5000 records. Core reserves 1 KB for signing overhead and retains the 48 KB default for older clients. The generator emits all model runners plus any unrated race runners, without the former top-three limit. A race and its whole field are admitted together, never a partial field at the byte limit. Newer race editions win duplicate meeting/race keys. The race heading displays the included runner count.


## Grounded offline questions (v0.6.1)

The public Ask AI route runs `offline_query.h`, a portable structured-question
engine over the verified saved feed. It does not use the 9M generative model to
invent racing facts; that model remains available for serial research.

Supported examples:

- Strongest WIN signal all day (also tolerates `signall`).
- Top 3 EW signals; best model chance at Hastings; best model edge all day.
- Best odds signal all day; strongest firming mover.
- Runners in Hastings race 1; who rides a named runner; trainer for a named runner.
- Tell me about a named runner; compare two fully named runners; why a named runner.
- Which meetings are saved? Explain an EW signal.

Signal rankings use model win probability, not a fabricated confidence score.
Model rankings and formal WIN/EW/LONG labels remain distinct. Odds movers rank by
absolute percentage movement. All-day includes started races and labels them;
otherwise rankings filter upcoming races on the current NZ calendar date.
Without a valid clock, the latest edition date is used with an explicit warning.
Offline/stale packs remain queryable with cache provenance, not represented as
live odds or results. Verified scratchings and results are not in this compact
feed and must not be inferred. Unknown meetings and ambiguous race/runner names
produce clarification. This is a bounded query engine, not unrestricted chat or
multi-turn conversational memory.

The raw signed feed is cached in PSRAM on first query and invalidated by active
slot, update timestamp and size. Allocation failure falls back to reading the
saved file. Candidate storage is bounded to five ranked results or forty field
rows. The web response exposes `answerEngine`, `answerMs`, and `queryCacheBytes`
for live verification. Query handling makes no network request.

Host behavioural/sanitizer coverage: `tests/test_offline_query.cpp`; pytest also
compiles and executes that same C++ engine. Firmware-only updates preserve NVS,
model and saved editions. Runner-details negotiation adds jockey/trainer fields
without invalidating old firmware packs; the UI preserves simultaneous flags.

### v0.6.1 acceptance

The device's Ask route was exercised with the real signed race pack: exact and
typo WIN questions, EW absence, model rankings, odds movers, ambiguous race
numbers, reference definitions, named jockey/trainer questions and full fields.
JSON string escaping preserves answer line breaks, tabs, quotes and backslashes;
the browser renders multiline answers with `white-space: pre-wrap`.
The answer engine is structured local retrieval/ranking, not an upgraded or
retrained generative model. It does not yet provide conversational follow-ups.

## Race-book clarity (v0.6.2)

Both the feed and UI limit ODDS, LONG and EW to at most one selected runner
per race. Different categories can select the same runner; absent categories
are never fabricated. The UI also enforces this on older cached editions.
Full runner fields remain visible. Raw price movements are retained under
expandable **Price movement** details, separate from selection badges.
An open page checks the device edition timestamp every five seconds and loads
new editions automatically. Failed reads retain the currently displayed book.

For upgrades, flash only the application at `0x10000` after checking the build
and transfer hashes. Preserve NVS, model and LittleFS; the full deployment
script is for provisioning and is not needed for this UI-only upgrade.

## Race Radar (v0.7.0)

The default home is now Race Radar: next-up races, upcoming signal spotlight,
full-book runner/meeting/jockey/trainer search and a browser-local shortlist.
Every card links to the full field; Ask why prepares a grounded query for the
existing on-device engine. The 60-second guide walks through the real features,
not synthetic demonstration data. Mobile race cards now retain model/edge data.

Market movers have independent All / Firmers / Drifters filters, opening and
saved prices, percentage change and full-field/shortlist controls. The largest
12 absolute changes are shown; past scheduled starts are opt-in. All raw M rows
remain available in race details. Movement is explicitly separate from selection
badges. No scratchings, results, live price ticks or fabricated signals are added.

BETMAN Radio links to https://betman.co.nz/radio/live in a separate tab. The
connection hint distinguishes upstream Wi-Fi from internet sharing; neither is
claimed as an external reachability test. Streaming requires client internet.
The race book and grounded questions do not require internet.

Shortlists are local to the browser/origin, capped at 100 and keyed by race date,
country, meeting, race and runner. Storage denial gracefully degrades to the
current page session. Entries missing from a newer edition can be removed.
The overview updates countdowns every 15 seconds and exposes edition age,
expired sessions and lost-device status. Existing admin, signed feed validation,
subscription enforcement, cache storage and router behaviour are unchanged.

Upgrade application only at 0x10000 after build/transfer verification. Do not
rewrite partition table, NVS, model or LittleFS. A full pre-upgrade application
readback is retained on the USB bridge for rollback.

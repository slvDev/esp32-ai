import csv
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKETCH = ROOT / "firmware" / "esp32_pocket"


def test_pocket_knowledge_is_grounded_and_generates(tmp_path):
    source = json.loads((SKETCH / "pocket_knowledge.json").read_text())
    assert len(source["entries"]) >= 25
    jurisdictions = {entry["jurisdiction"] for entry in source["entries"]}
    assert {"NZ", "AU", "HK"}.issubset(jurisdictions)
    out = tmp_path / "knowledge.h"
    subprocess.run([
        "python3", str(SKETCH / "tools" / "generate_knowledge_header.py"),
        "--source", str(SKETCH / "pocket_knowledge.json"), "--out", str(out)
    ], check=True)
    text = out.read_text()
    assert "POCKET_KNOWLEDGE_COUNT" in text
    assert "POCKET_KNOWLEDGE_VERSION" in text


def test_pocket_partitions_do_not_overlap():
    rows = []
    with (SKETCH / "partitions.csv").open() as handle:
        for row in csv.reader(line for line in handle if not line.lstrip().startswith("#")):
            if not row or not row[0].strip():
                continue
            start, size = int(row[3], 0), int(row[4], 0)
            rows.append((row[0].strip(), start, start + size))
    for (_, start, end), (next_name, next_start, _) in zip(rows, rows[1:]):
        assert end <= next_start, f"partition overlaps {next_name}"
    assert dict((name, start) for name, start, _ in rows)["model"] == 0x210000
    assert rows[-1][2] <= 0x1000000


def test_subscription_failure_preserves_offline_cache_contract():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    assert "code == 402 || code == 403" in source
    assert 'auth_error = "active subscription required"' in source
    assert "LittleFS.remove(FEED_PATH)" not in source[source.index("if (code != HTTP_CODE_OK)"):source.index("int announced")]
    assert 'return "OFFLINE"' in source
    assert 'return "REFERENCE"' in source


def test_pocket_ap_is_primary_offline_interface_with_optional_lan():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    ui = (SKETCH / "web_ui.h").read_text()
    assert 'WiFi.softAP(pocket_ap_ssid.c_str())' in source
    assert '? WiFi.softAP(pocket_ap_ssid.c_str(), pocket_ap_password.c_str())' in source
    assert ': WiFi.softAP(pocket_ap_ssid.c_str())' in source
    assert '\\"setupAp\\"' in source
    assert "start_setup_ap();" in source
    assert "WiFi.mode(WIFI_STA)" not in source
    assert 'web.on("/setup"' in source
    assert "WiFi.status() == WL_CONNECTED && next_feed_poll" in source
    assert "BETMAN-Pocket" in ui
    root_handler = source[source.index('web.on("/",'):source.index('web.on("/setup"')]
    assert "portal_page" in root_handler
    portal_handler = source[source.index("auto portal_page"):source.index('web.on("/",')]
    assert "CHAT_PAGE" in portal_handler
    assert "SETUP_PAGE" not in root_handler
    chat_handler = source[source.index('web.on("/api/chat"'):source.index('web.onNotFound')]
    assert "Complete Wi-Fi setup first" not in chat_handler
    assert 'data-tab="network"' in ui
    assert 'id="networkState"' in ui
    assert 'id="pocketState"' in ui
    assert 'WiFi.softAPgetStationNum()' in source
    assert '\\"upstreamSsid\\"' in source


def test_public_racebook_and_admin_only_configuration():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    ui = (SKETCH / "web_ui.h").read_text()
    assert 'web.on("/api/admin"' in source
    assert 'mbedtls_sha256(' in source
    assert 'String expected = admin_hash.length() ? admin_hash' in source
    assert 'admin_prefs.putString("password"' not in source
    assert 'authUser' not in source[source.index('web.on("/api/status"'):source.index('web.on("/api/networks"')]
    for route in ('/api/wifi', '/api/ap-security', '/api/auth', '/api/logout'):
        start = source.index(f'web.on("{route}"')
        end = source.find('web.on("', start + 8)
        handler = source[start:end if end >= 0 else None]
        assert 'admin_authorized()' in handler
    assert 'adminToken' in ui
    assert 'Leave blank for open access' in ui


def test_web_answers_fail_closed_on_stale_or_ungrounded_data():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    assert "feed_is_current()" in source
    assert "BETMAN feed is stale; cached update retained" in source
    assert "grounded_book_answer(question)" in source
    handler = source[source.index('web.on("/api/chat"'):source.index('web.onNotFound')]
    assert "answer(question.c_str()" not in handler


def test_first_run_racebook_and_exotics_ui_contract():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    ui = (SKETCH / "web_ui.h").read_text()
    assert '#define POCKET_VERSION "0.7.0"' in source
    assert 'FIRST RUN' in ui
    assert 'Your offline race book is ready.' in ui
    assert 'MEETING WORKSPACE' in ui
    assert 'data-country="NZ"' in ui
    assert "p[0]==='X'" in ui
    assert '>Exotics<' in ui
    assert 'Unlock device admin' in ui
    assert 'Add optional internet Wi-Fi' in ui
    assert 'BETMAN credentials' in ui


def test_signed_atomic_race_pack_contract():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    assert 'verify_feed_signature' in source
    assert 'validate_feed(body, true)' in source
    assert 'FEED_PATHS[] = { "/race-pack-a.txt", "/race-pack-b.txt" }' in source
    assert 'feed_prefs.putUChar("active", next_slot)' in source
    assert 'feed_file_valid(next_path)' in source
    assert 'previous update retained' in source
    assert (SKETCH / "feed_signing_key.h").exists()


def test_market_mover_schema_matches_feed():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    assert '(type == "M" && fields != 11)' in source


def test_persistent_internet_sharing_contract():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    router = (SKETCH / "pocket_router.h").read_text()
    ui = (SKETCH / "web_ui.h").read_text()
    handler = source.split('web.on("/api/share-internet"')[1].split('web.on(')[0]
    assert 'admin_authorized()' in handler
    assert 'putBool("share"' in handler
    assert 'getBool("share", false)' in source
    assert 'WiFi.setAutoReconnect(true)' in source
    assert 'WiFi.reconnect()' in source
    assert 'enableNAPT(true)' in router and 'enableNAPT(false)' in router
    assert 'router_fallback_resolver(8,8,8,8)' in router
    assert 'WiFi.AP.dnsIP(1, router_fallback_resolver)' in router
    assert 'dnsRetries' in source
    assert 'esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20)' in source
    assert 'sender == router_resolver || sender == router_fallback_resolver' in router
    assert 'stop_sharing()' in router
    assert 'type="checkbox"' in ui and 'shareInternet' in ui


def test_router_lifecycle_and_dns_roundtrip(tmp_path):
    import shutil
    import subprocess
    import pytest
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    harness = Path(__file__).parent / "router_harness"
    binary = tmp_path / "router-test"
    subprocess.run([compiler, "-std=c++17", "-I", str(harness), "-I", str(SKETCH),
                    str(harness / "test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_unique_admin_editable_ssid():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    ui = (SKETCH / "web_ui.h").read_text()
    assert 'WiFi.softAPmacAddress()' in source
    assert 'pocket_ap_name + "-" + pocket_id' in source
    handler = source.split('web.on("/api/ap-name"')[1].split('web.on(')[0]
    assert 'admin_authorized()' in handler
    assert 'name.length() <= 19' in handler
    assert 'putString("ap_name", name)' in handler
    assert 'Reconnect to the new name' in ui


def test_saved_wifi_retry_is_admin_only_and_non_mutating():
    source = (SKETCH / "esp32_pocket.ino").read_text()
    handler = source.split('web.on("/api/wifi-reconnect"')[1].split('web.on(')[0]
    assert 'admin_authorized()' in handler
    assert 'getString("ssid"' in handler
    assert 'putString' not in handler
    assert 'no_saved_wifi' in handler
    assert 'wifi_reconnect_pending' in handler


def test_offline_question_engine(tmp_path):
    binary = tmp_path / "offline_query"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "tests" / "test_offline_query.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_json_answer_preserves_formatting(tmp_path):
    source = (SKETCH / 'esp32_pocket.ino').read_text()
    start = source.index('static void json_string(String &out, const String &value) {')
    function = source[start:source.index('\n}\n', start) + 3]
    harness = '#include <string>\n#include <iostream>\nusing String=std::string;\n' + function
    harness += r'''int main(){String out;json_string(out,"First\nSecond\t\"quoted\"\\end\r");std::cout<<out;}'''
    cpp = tmp_path / 'json.cpp'
    cpp.write_text(harness)
    binary = tmp_path / 'json-test'
    subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(binary)], check=True)
    import json
    encoded = subprocess.check_output([str(binary)], text=True)
    assert json.loads(encoded) == 'First\nSecond\t"quoted"\\end\r'

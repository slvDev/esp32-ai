#pragma once
#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <cstring>
using String=std::string;
struct IPAddress { uint32_t value; IPAddress(uint32_t v=0):value(v){} IPAddress(int a,int b,int c,int d):value(a|(b<<8)|(c<<16)|(d<<24)){} operator uint32_t()const{return value;} };
static uint32_t now_ms=100;
uint32_t millis(){return now_ms;}
static const int WL_CONNECTED=3;
struct FakeAP { IPAddress advertised[2]; bool dnsIP(int slot,IPAddress ip){advertised[slot]=ip;return true;} bool nat=false; bool enableNAPT(bool on){nat=on;return true;} };
struct FakeWiFi { FakeAP AP; IPAddress resolver=IPAddress(8,8,8,8); int connected=0; int status(){return connected;} IPAddress dnsIP(){return resolver;} IPAddress localIP(){return IPAddress(192,168,1,20);} IPAddress subnetMask(){return IPAddress(255,255,255,0);} IPAddress softAPIP(){return IPAddress(192,168,4,1);} } WiFi;
static bool captive_port_bound = false;
struct DNSServer {
 bool active=true;
 DNSServer(){captive_port_bound=true;}
 ~DNSServer(){captive_port_bound=false;}
 void setTTL(int){}
 void start(int,const char*,IPAddress){active=true;captive_port_bound=true;}
 // Match Arduino AsyncUDP: close does not release the bound PCB.
 void stop(){active=false;}
};
static std::unique_ptr<DNSServer> dns(new DNSServer);
struct WiFiUDP {
 bool listening=false; IPAddress sender; uint16_t port=53; std::vector<uint8_t> incoming,outgoing;
 bool fail_begin=false;
 bool begin(int p){if(fail_begin || (p==53 && captive_port_bound)) return false;listening=true;return true;} void stop(){listening=false;incoming.clear();}
 void clear(){incoming.clear();}
 int parsePacket(){return incoming.size();} IPAddress remoteIP(){return sender;} uint16_t remotePort(){return port;}
 int read(uint8_t* data,size_t max){int n=std::min(max,incoming.size());memcpy(data,incoming.data(),n);incoming.erase(incoming.begin(), incoming.begin()+n);return n;}
 int beginPacket(IPAddress,uint16_t){outgoing.clear();return 1;} size_t write(uint8_t* p,int n){outgoing.assign(p,p+n);return n;} int endPacket(){return 1;}
};

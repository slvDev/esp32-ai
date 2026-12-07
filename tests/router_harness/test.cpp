#include "pocket_router.h"
#include <cassert>
#include <iostream>
int main(){
 dns->stop(); assert(captive_port_bound); // stop alone cannot hand over port 53
 dns->start(53,"*",WiFi.softAPIP());
 update_sharing(); assert(!sharing_active);
 WiFi.connected=WL_CONNECTED; update_sharing(); assert(!sharing_active);
 share_internet=true; update_sharing(); assert(sharing_active && WiFi.AP.nat && !dns);
 assert(WiFi.AP.advertised[0]==IPAddress(1,1,1,1));
 assert(WiFi.AP.advertised[1]==IPAddress(8,8,8,8));
 router_dns.sender=IPAddress(192,168,4,2); router_dns.port=45678;
 router_dns.incoming=std::vector<uint8_t>(12,0);router_dns.incoming[0]=0xab;router_dns.incoming[1]=0xcd;
 process_shared_dns(); assert(dns_requests[0].used); assert(router_upstream.outgoing.size()==12);
 auto reply=router_upstream.outgoing;reply[2]=0x80;
 router_upstream.incoming=reply;router_upstream.sender=IPAddress(9,9,9,9);router_upstream.port=53;
 process_shared_dns();assert(dns_requests[0].used); // unsolicited DNS source rejected
 router_upstream.incoming=reply;router_upstream.sender=IPAddress(1,1,1,1);
 process_shared_dns();assert(!dns_requests[0].used);assert(router_dns.outgoing[0]==0xab && router_dns.outgoing[1]==0xcd);
 WiFi.connected=0; update_sharing();assert(!sharing_active && !WiFi.AP.nat && (dns && dns->active) && share_internet);
 assert(WiFi.AP.advertised[0]==WiFi.softAPIP());
 WiFi.connected=WL_CONNECTED; update_sharing();assert(sharing_active);
 WiFi.resolver=IPAddress(0); update_sharing();assert(sharing_active && router_resolver==IPAddress(1,1,1,1));
 WiFi.resolver=WiFi.softAPIP(); update_sharing();assert(sharing_active && sharing_error.empty());
 WiFi.resolver=IPAddress(8,8,8,8); update_sharing();assert(sharing_active && sharing_error.empty());
 share_internet=false; update_sharing();assert(!sharing_active && !WiFi.AP.nat && (dns && dns->active));
 share_internet=true; router_dns.fail_begin=true; update_sharing();
 assert(!sharing_active && dns && captive_port_bound && !WiFi.AP.nat);
 assert(sharing_error=="Internet sharing DNS listener could not start");
 router_dns.fail_begin=false; router_upstream.fail_begin=true; update_sharing();
 assert(!sharing_active && dns && captive_port_bound && !router_dns.listening);
 assert(sharing_error=="Internet sharing upstream DNS socket could not start");
 router_upstream.fail_begin=false; update_sharing(); assert(sharing_active && !captive_port_bound);
 for(int i=0;i<5;++i){share_internet=false;update_sharing();assert(dns && captive_port_bound);share_internet=true;update_sharing();assert(sharing_active && !captive_port_bound);}
 // An oversized upstream datagram must not poison subsequent DNS requests.
 router_upstream.incoming=std::vector<uint8_t>(1400,0);
 process_shared_dns(); assert(router_upstream.incoming.empty() && dns_oversized==1);
 router_dns.incoming=std::vector<uint8_t>(1400,0);
 process_shared_dns(); assert(router_dns.incoming.empty() && dns_oversized==2);
 assert(dns_queries==1 && dns_forwarded==1 && dns_replies==1 && dns_send_errors==0);
 // Phone connection creates bursts of parallel A/AAAA lookups.
 for(int i=0;i<24;++i){router_dns.incoming=std::vector<uint8_t>(12,0);process_shared_dns();}
 int pending=0;for(auto &r:dns_requests)if(r.used)++pending;
 assert(pending==24 && dns_forwarded==25);
 now_ms+=1201;process_shared_dns();assert(dns_retries==24 && dns_timeouts==0);
 std::cout<<"PASS: sharing lifecycle, DNS round-trip/source checks, disconnect/reconnect, disable\n";
}

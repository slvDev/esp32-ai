// Exercise the embedded UI's actual state transitions without a browser.
const {readFileSync}=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const page=readFileSync(require('node:path').join(__dirname,'../firmware/esp32_pocket/web_ui.h'),'utf8');
const nodes=new Map();
function node(id){if(!nodes.has(id)){const classes=new Set();nodes.set(id,{value:'',textContent:'',classList:{toggle(c,on){on?classes.add(c):classes.delete(c)},remove(c){classes.delete(c)},contains:c=>classes.has(c)}})}return nodes.get(id)}
const context=vm.createContext({$:node,$$:()=>[],document:{activeElement:null},adminToken:'',state:{},welcomeDismissed:false,sharingDirty:false,sharingSaving:false,sharingUnknown:false,changingAccount:false,book:null,URLSearchParams,fetch:async()=>{throw Error('Disconnected')}});
vm.runInContext(page.slice(page.indexOf('function renderSharing('),page.indexOf('status();setInterval')),context);
function state(s){context.sample=s;vm.runInContext('setState(sample)',context)}
state({wifiConnected:false});
assert.equal(node('#username').disabled,true);
assert.equal(node('#password').disabled,true);
assert.equal(node('#login').disabled,true);
assert.match(node('#authResult').textContent,/Unlock Admin/);
context.adminToken='test-only';
state({wifiConnected:false,upstreamSsid:'Test network'});
assert.equal(node('#username').disabled,false);
assert.equal(node('#login').disabled,true);
assert.match(node('#upstreamStatus').textContent,/retrying Test network/);
state({wifiConnected:true,upstreamSsid:'Test network',lanIp:'192.0.2.1'});
assert.equal(node('#login').disabled,false);
assert.equal(node('#upstreamStatus').classList.contains('connected'),true);
assert.match(node('#upstreamStatus').textContent,/Connected to Test network · 192.0.2.1/);
vm.runInContext(page.slice(page.indexOf("$('#shareInternet').onchange="),page.indexOf("$('#apForm')")),context);
vm.runInContext(page.slice(page.indexOf("$('#usePreviousWifi').onclick="),page.indexOf("$('#wifiSsid').onchange=")),context);
vm.runInContext(page.slice(page.indexOf("$('#changeAccount').onclick="),page.indexOf("$('#authForm').onsubmit=")),context);
let openedTab='';context.tab=n=>{openedTab=n};context.loadBook=async()=>{};
node('#accountStep').scrollIntoView=()=>{};node('#username').focus=()=>{};
(async()=>{
 await vm.runInContext('status()',context);
 assert.equal(node('#upstreamStatus').classList.contains('connected'),false);
 assert.match(node('#sharingState').textContent,/unknown/);
 context.welcomeDismissed=true;state({});assert.equal(node('#welcome').classList.contains('hidden'),true);
 // A draft must survive status polling; changing the checkbox does not save.
 let calls=0;context.fetch=async()=>{calls++;return {ok:true,json:async()=>({ok:true,shareInternet:true,sharingActive:true})}};
 node('#shareInternet').checked=true;node('#shareInternet').onchange();
 state({shareInternet:false,wifiConnected:true,upstreamSsid:'Test network'});
 assert.equal(node('#shareInternet').checked,true);assert.equal(calls,0);
 assert.equal(node('#sharingSave').disabled,false);
 await node('#sharingForm').onsubmit({preventDefault(){}});
 assert.equal(calls,1);assert.match(node('#sharingResult').textContent,/Saved/);
 assert.equal(node('#sharingState').classList.contains('connected'),true);
 assert.equal(node('#sharingSave').disabled,true);
 assert.equal(node('#sharingIndicator').classList.contains('connected'),true);
 // Rejected save keeps the user's draft and reports an actual failure.
 node('#shareInternet').checked=false;node('#shareInternet').onchange();
 context.fetch=async()=>({ok:false,status:403});
 await node('#sharingForm').onsubmit({preventDefault(){}});
 assert.match(node('#sharingResult').textContent,/Not saved.*unlock Admin/);
 assert.equal(node('#shareInternet').checked,false);assert.equal(node('#sharingSave').disabled,false);
 // A dropped response is ambiguous, not proof that the device failed to save.
 context.fetch=async()=>{throw Error('network lost')};
 await node('#sharingForm').onsubmit({preventDefault(){}});
 assert.match(node('#sharingResult').textContent,/Save not confirmed/);
 assert.equal(node('#sharingState').classList.contains('connected'),false);
 assert.equal(node('#sharingIndicator').classList.contains('connected'),false);
 assert.equal(node('#sharingSave').disabled,false);
 context.fetch=async()=>({ok:true,json:async()=>({ok:true,shareInternet:false,sharingActive:false})});
 await node('#sharingForm').onsubmit({preventDefault(){}});
 assert.match(node('#sharingResult').textContent,/Saved.*disabled/);
 assert.equal(node('#sharingState').classList.contains('connected'),false);
 // Saved Wi-Fi retries contain no password and do not overwrite credentials.
 state({hasSavedWifi:true,upstreamSsid:'Home',wifiConnected:false,authenticated:true});
 assert.equal(node('#savedWifi').classList.contains('hidden'),false);
 assert.equal(node('#authForm').classList.contains('hidden'),true);
 assert.equal(node('#savedAuth').classList.contains('hidden'),false);
 let request;context.fetch=async(url,options)=>{request={url,options};return {ok:true}};
 await node('#usePreviousWifi').onclick();
 assert.equal(request.url,'/api/wifi-reconnect');assert.equal(request.options.body.has('password'),false);
 // Offline reuse opens the book without a network request or account prompt.
 context.fetch=async()=>{throw Error('Must not contact server while offline')};
 await node('#usePreviousAuth').onclick();assert.equal(openedTab,'today');
 node('#changeAccount').onclick();assert.equal(node('#authForm').classList.contains('hidden'),false);
 node('#changeAccount').onclick();assert.equal(node('#authForm').classList.contains('hidden'),true);
 // An expired session reveals sign-in fields, not a misleading connected claim.
 state({wifiConnected:true,authenticated:false,authError:'session expired; sign in again'});
 assert.equal(node('#authForm').classList.contains('hidden'),false);
 assert.match(node('#authResult').textContent,/session expired/);
 state({wifiConnected:true,authenticated:true,authError:'active subscription required'});
 assert.match(node('#authResult').textContent,/active subscription required/);
 console.log('Pocket UI: sharing Save, saved Wi-Fi, offline session reuse and expiry passed');
})().catch(e=>{console.error(e);process.exitCode=1});

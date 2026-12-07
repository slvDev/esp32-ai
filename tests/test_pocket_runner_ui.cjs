const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync(require('node:path').join(__dirname,'../firmware/esp32_pocket/web_ui.h'),'utf8');
const nodes=new Map(),ctx={country:'ALL',meeting:'',race:'',state:{mode:'LIVE'},$:id=>{if(!nodes.has(id))nodes.set(id,{});return nodes.get(id)},$$:()=>[],esc:s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;')};
vm.createContext(ctx);vm.runInContext(page.slice(page.indexOf('function parse('),page.indexOf('async function loadBook(')),ctx);
const raw='BMPOCKET1|2026-09-12T00:00:00Z|5\nR|NZ|Example|1|1789000000|1400|Good|Open|2026-09-12\nT|Example|1|One Horse|1|6|20|3|Pace|2|1789000000|NZ|2026-09-12|J <Rider>|T Trainer\nS|Example|1|One Horse|EW|6|20|Each-way|1789000000|NZ|2026-09-12\nS|Example|1|One Horse|ODDS|6|20|Market|1789000000|NZ|2026-09-12\nM|Example|1|One Horse|7|6|-14.3|backed|1789000000|NZ|2026-09-12\n';
ctx.book=ctx.parse(raw);ctx.render();const html=nodes.get('#raceDetail').innerHTML;
assert(html.includes('>EW</span>'));assert(html.includes('>ODDS</span>'));
assert(html.includes('Jockey: J &lt;Rider>'));assert(html.includes('Trainer: T Trainer'));
assert(html.includes('▲ Firmed'));assert.equal(ctx.book.signals['Example|1|One Horse'].length,2);
ctx.book=ctx.parse(raw.replace('|J <Rider>|T Trainer',''));ctx.render();assert(nodes.get('#raceDetail').innerHTML.includes('Jockey: Not supplied'));
console.log('Pocket runner cards: simultaneous flags, movement, escaped people, legacy rows passed');
// Old cached editions can contain repeated category selections across runners.
let dirty=raw;
for(const name of ['Second','Third']){
 dirty+=`T|Example|1|${name}|2|8|10|1|Pace|3\n`;
 for(const type of ['EW','ODDS','LONG'])dirty+=`S|Example|1|${name}|${type}|8|10|Selection\n`;
 dirty+=`M|Example|1|${name}|9|8|-11|backed\n`;
}
ctx.book=ctx.parse(dirty);ctx.render();
for(const type of ['EW','ODDS','LONG'])assert.equal((nodes.get('#raceDetail').innerHTML.match(new RegExp('>'+type+'</span>','g'))||[]).length,1);
assert.equal(ctx.book.races[0].runners.length,3);
assert.equal(Object.keys(ctx.book.movers).length,3);
assert.equal((nodes.get('#raceDetail').innerHTML.match(/<details>/g)||[]).length,3);
assert(!nodes.get('#raceDetail').innerHTML.includes('<details open'));
const other=dirty+'R|NZ|Example|2|1789000000|1400|Good|Open|2026-09-12\nT|Example|2|Other|1|6|20\nS|Example|2|Other|ODDS|6|20|Market\n';
assert.equal(ctx.parse(other).signals['Example|2|Other'][0].type,'ODDS');
ctx.bookLoading=false;
vm.runInContext(page.slice(page.indexOf('async function loadBook('),page.indexOf('function msg(')),ctx);
(async()=>{
 const saved=ctx.book;
 ctx.fetch=async()=>{throw Error('Disconnected')};await ctx.loadBook();
 assert.equal(ctx.book,saved);assert.match(nodes.get('#bookMeta').textContent,/retained/);
 ctx.fetch=async()=>({ok:true,text:async()=>'<html>Error</html>'});await ctx.loadBook();assert.equal(ctx.book,saved);
 let release;ctx.fetch=()=>new Promise(r=>release=r);
 const pending=ctx.loadBook();await ctx.loadBook();assert.equal(ctx.bookLoading,true);
 release({ok:true,text:async()=>raw});await pending;assert.equal(ctx.bookLoading,false);assert.equal(ctx.book.races[0].runners.length,1);
 let loads=0;ctx.loadBook=async()=>{loads++};ctx.setState=s=>ctx.state=s;
 vm.runInContext(page.slice(page.indexOf('async function status('),page.indexOf('status();setInterval')),ctx);
 ctx.fetch=async()=>({json:async()=>({feedUpdatedAt:ctx.book.updated})});await ctx.status();assert.equal(loads,0);
 ctx.fetch=async()=>({json:async()=>({feedUpdatedAt:'new edition'})});await ctx.status();assert.equal(loads,1);
 console.log('Pocket category caps, collapsed movements, retained edition and automatic refresh passed');
})().catch(e=>{console.error(e);process.exitCode=1});

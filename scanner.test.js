const assert=require('node:assert/strict')
const {parseTransfers,scanTransfers}=require('./scanner')
const sample=parseTransfers(require('fs').readFileSync(__dirname+'/sample.csv','utf8')).slice(1)
const scan=(rows,limit=0)=>scanTransfers({rows,columns:[1,2,0,3,4],limit})
const demo=scan(sample)
assert.deepEqual(demo.cases,[[2,3,4,5]])
assert.equal(demo.events.filter(e=>e.flags.length).length,14)
for(const name of ['Fan-in','Fan-out'])assert.equal(demo.events.filter(e=>e.flags.includes(name)).length,5)
assert.deepEqual(demo.events[9].flags,[])
assert.equal(scan(sample.slice(0,4).reverse()).cases.length,1)
const row=(a,b,h,unit='USD')=>[new Date(Date.UTC(2026,0,1,h)).toISOString(),a,b,'100',unit]
for(let n=2;n<=7;n++){
 const cycle=Array.from({length:n},(_,i)=>row(String(i),String((i+1)%n),i))
 assert.equal(scan(cycle).cases.length,Number(n>=3&&n<=6))
}
const path=[row('a','b',0),row('b','c',1)]
assert.equal(scan(path).events[0].flags[0],'Rapid forwarding')
assert.equal(scan([...path,row('c','a',72)]).cases.length,1)
for(const end of [row('c','a',73),row('c','a',1),row('c','a',2,'INR')])assert.equal(scan([...path,end]).cases.length,0)
assert.equal(scan(Array(6).fill(row('a','b',0))).events[0].flags.length,0)
assert.equal(scan([row('a','a',0)],100).events[0].flags.length,2)
assert.equal(scan([...path,['2026-02-31 10:22','A','B','4','INR']]).bad.length,1)
assert.throws(()=>parseTransfers('a,b\n"missing quote,b'))
assert.deepEqual(parseTransfers('a;b\r\n"00;1";"x""y"')[1],['00;1','x"y'])
assert.throws(()=>parseTransfers('a,b\n'+'a,b\n'.repeat(10001)))
const html=require('fs').readFileSync(__dirname+'/index.html','utf8')
for(const part of html.matchAll(/<script>([\s\S]*?)<\/script>/g))new Function(part[1])
assert.ok(html.includes('Scan your CSV'))
console.log('Scanner checks passed')

// Exercise both input modes, including the fallback for an unknown payment method.
global.scanTransfers=scanTransfers
const infer=require('./inference').inferGraph
const model=require('./results/transfer_model.json')
const score=rows=>infer({rows,model,format:'transfer',columns:[1,2,0,3,4,5]})
const standard=score(sample.map(r=>[...r,'']))
const formatted=score(sample.map(r=>[...r,'ACH']))
assert.equal(standard.usesPaymentFormat,false)
assert.equal(formatted.usesPaymentFormat,true)
assert.equal(formatted.threshold,model.formatThreshold)
assert.equal(standard.threshold,model.threshold)
assert.deepEqual(standard.cases,formatted.cases)
assert.notEqual(standard.events[0].score,formatted.events[0].score)
for(const run of [standard,formatted]){
  for(const e of run.events){
    assert(Number.isFinite(e.score))
    assert.equal(e.gnnAlert,e.score>=run.threshold)
  }
}
assert.equal(score(sample.map((r,i)=>[...r,i?'ACH':'unknown'])).formatFallback,true)
console.log('Both model modes and fallback passed')

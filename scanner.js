// Pure functions shared by the page, its local worker and Node tests.
function parseTransfers(text) {
  text=text.replace(/^\uFEFF/,'')
  const first=text.split(/\r?\n/,1)[0]
  const separator=[',',';','\t'].sort((a,b)=>first.split(b).length-first.split(a).length)[0]
  const rows=[]
  let row=[], value='', quoted=false, closed=false
  for(let i=0;i<=text.length;i++){
    const ch=i===text.length?'\n':text[i]
    if(quoted){
      if(ch==='"'){
        if(text[i+1]==='"'){value+='"';i++}
        else {quoted=false;closed=true}
      }else value+=ch
    }else if(ch===separator||ch==='\r'||ch==='\n'){
      row.push(value.trim());value='';closed=false
      if(row.length>100)throw Error('Use at most 100 columns.')
      if(ch!==separator){
        if(row.some(Boolean))rows.push(row)
        if(rows.length>10001)throw Error('Use at most 10,000 transfers per file.')
        row=[]
      }
    }else if(ch==='"'&&!value&&!closed)quoted=true
    else if(ch==='"'||(closed&&ch.trim()))throw Error('Invalid CSV quoting near record '+(rows.length+1)+'.')
    else value+=ch
  }
  if(quoted)throw Error('Unclosed quotation mark in CSV.')
  if(rows.length<2)throw Error('Include a header row and at least one transfer.')
  if(rows.some(r=>r.length!==rows[0].length))throw Error('Each record needs the same number of fields as the header.')
  return rows
}

function scanTransfers({rows,columns,limit}){
  const [from,to,time,amount,currency]=columns
  const bad=[], events=[]
  function timestamp(v){
    const m=/^(\d{4})[-/](\d\d)[-/](\d\d)[ T](\d\d):(\d\d)(?::(\d\d)(\.\d{1,3})?)?(Z|[+-]\d\d:\d\d)?$/.exec(v)
    if(!m||+m[4]>23||+m[5]>59||+(m[6]||0)>59)return NaN
    const date=m[1]+'-'+m[2]+'-'+m[3]
    if(!Number.isFinite(Date.parse(date))||new Date(date).toISOString().slice(0,10)!==date)return NaN
    return Date.parse(date+'T'+m[4]+':'+m[5]+':'+(m[6]||'00')+(m[7]||'')+(m[8]||'Z'))
  }
  rows.forEach((r,i)=>{
    const a=r[from],b=r[to],raw=r[amount],unit=currency<0?'':r[currency].toUpperCase()
    const t=timestamp(r[time]),v=Number(raw.replace(/,/g,''))
    let why=''
    if(!a||!b||a.length>128||b.length>128)why='missing or long account ID'
    else if(!Number.isFinite(t))why='invalid timestamp'
    else if(!/^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$/.test(raw)||!(v>0&&v<=Number.MAX_SAFE_INTEGER))why='invalid amount'
    else if(currency>=0&&(!unit||unit.length>40))why='missing or long currency'
    if(why)bad.push({record:i+2,why})
    else events.push({record:i+2,a,b,t,v,unit,raw,flags:[]})
  })
  if(!events.length)throw Error('No usable transfers. Check the column mapping and date and amount formats.')
  events.sort((a,b)=>a.t-b.t)
  const inbound=new Map(),outbound=new Map(),cases=[],seen=new Set()
  function add(map,key,e){
    if(!map.has(key))map.set(key,[])
    map.get(key).push(e)
  }
  function flag(e,type){if(!e.flags.includes(type))e.flags.push(type)}
  for(const e of events){
    if(limit>0&&e.v>=limit)flag(e,'Amount threshold')
    if(e.a===e.b){flag(e,'Self-transfer');continue}
    add(inbound,e.b,e);add(outbound,e.a,e)
  }
  // A sliding window flags every participating transfer, including repeated payees.
  for(const [map,field,label] of [[inbound,'a','Fan-in'],[outbound,'b','Fan-out']]){
    for(const list of map.values()){
      const freq=new Map()
      let left=0,marked=-1
      for(let j=0;j<list.length;j++){
        const e=list[j],key=e[field]
        freq.set(key,(freq.get(key)||0)+1)
        while(e.t-list[left].t>3600000){
          const old=list[left++][field]
          if(freq.get(old)===1)freq.delete(old)
          else freq.set(old,freq.get(old)-1)
        }
        if(freq.size>=5){
          for(let k=Math.max(marked+1,left);k<=j;k++)flag(list[k],label)
          marked=j
        }
      }
    }
  }
  const day=86400000
  let steps=0,truncated=false
  function follow(path,accounts){
    const first=path[0],last=path[path.length-1],next=outbound.get(last.b)||[]
    let lo=0,hi=next.length
    while(lo<hi){
      const mid=(lo+hi)>>1
      if(next[mid].t<=last.t)lo=mid+1
      else hi=mid
    }
    for(let j=lo;j<next.length;j++){
      if(++steps>1500000){truncated=true;return}
      const e=next[j]
      if(e.t-first.t>3*day)break
      if(e.unit!==first.unit)continue
      if(path.length===1&&e.t-first.t<=day&&e.b!==first.a&&e.v>=.9*last.v&&e.v<=last.v){
        flag(last,'Rapid forwarding');flag(e,'Rapid forwarding')
      }
      if(e.b===first.a&&path.length>=2){
        const edges=path.concat(e),key=JSON.stringify([first.unit,...Array.from(accounts).sort()])
        edges.forEach(x=>flag(x,'Ring candidate'))
        if(!seen.has(key)){
          seen.add(key);cases.push(edges.map(x=>x.record))
          if(cases.length>=500){truncated=true;return}
        }
      }else if(path.length<5&&!accounts.has(e.b)){
        accounts.add(e.b);path.push(e)
        follow(path,accounts)
        path.pop();accounts.delete(e.b)
        if(truncated)return
      }
    }
  }
  for(const e of events){
    if(e.a!==e.b)follow([e],new Set([e.a,e.b]))
    if(truncated)break
  }
  return {events,bad,cases,truncated}
}
if(typeof module!=='undefined')module.exports={parseTransfers,scanTransfers}


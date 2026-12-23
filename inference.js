// Browser inference in a local Web Worker. No hosted model or network calls.
function inferGraph(job){
  const m=job.model
  const sigmoid=x=>1/(1+Math.exp(-x))
  function dense(vector,layer,relu=false){
    return (m[layer+'.weight']||m[layer+'.lin.weight']).map((weights,i)=>{
      let v=m[layer+'.bias'][i]
      for(let k=0;k<weights.length;k++)v+=weights[k]*vector[k]
      return relu?Math.max(0,v):v
    })
  }
  function attach(event,p,threshold=m.threshold){
    if(!Number.isFinite(p))throw Error('Invalid model output. Check feature ranges.')
    event.score=p
    event.gnnAlert=p>=threshold
    if(event.gnnAlert)event.flags.unshift('GNN alert')
  }
  if(job.format==='elliptic'){
    const rows=job.rows, ids=new Map(),adj=rows.map(()=>new Set())
    const events=rows.map((r,i)=>{
      if(r.length!==167||!r[0]||ids.has(r[0])||!/^\d+$/.test(r[1]))throw Error('Expected unique transaction ID, integer step and 165 features at row '+(i+1))
      ids.set(r[0],i);adj[i].add(i)
      return {record:i+1,id:r[0],step:r[1],flags:[]}
    })
    let outside=0,links=0
    for(const pair of job.edges){
      if(pair.length!==2||!pair[0]||!pair[1])throw Error('Edge rows must contain two transaction IDs.')
      const a=ids.get(pair[0]),b=ids.get(pair[1])
      if(a===undefined||b===undefined){outside++;continue}
      if(events[a].step!==events[b].step)throw Error('Edges must stay within a single time step.')
      if(!adj[a].has(b)){adj[a].add(b);adj[b].add(a);links++}
    }
    if(!links)throw Error('No matching links. Check the transaction IDs in both files.')
    function aggregate(vectors){
      return adj.map((neighbors,i)=>{
        const out=new Float64Array(vectors[i].length)
        for(const j of neighbors){
          const coef=1/Math.sqrt(neighbors.size*adj[j].size)
          for(let k=0;k<out.length;k++)out[k]+=coef*vectors[j][k]
        }
        return out
      })
    }
    const x=rows.map((r,i)=>m.mean.map((u,k)=>{
      const s=r[k+2],v=Number(s)
      if(!s||!Number.isFinite(v)||Math.abs(v)>1e12)throw Error('Invalid feature F'+(k+1)+' at row '+(i+1))
      return Math.max(-5,Math.min(5,(v-u)/m.scale[k]))
    }))
    // Preserve the direct input alongside its normalized one-hop neighborhood.
    aggregate(x).forEach((v,i)=>{
      const h=dense(x[i].concat(Array.from(v)),'0',true)
      const logit=dense(dense(h,'3',true),'6')[0]
      events[i].neighbors=adj[i].size-1
      attach(events[i],sigmoid(logit))
    })
    return {events,bad:[],cases:[],links,outside,truncated:false,model:'Elliptic Residual GCN',threshold:m.threshold}
  }
  const result=scanTransfers(job)
  const formatIndex=job.columns[5]??-1
  const formats=new Set(['ACH','CREDIT CARD','WIRE','CHEQUE','CASH','REINVESTMENT','BITCOIN'])
  const format=e=>job.rows[e.record-2][formatIndex]?.trim().toUpperCase()
  const enriched=formatIndex>=0 && result.events.every(e=>formats.has(format(e)))
  result.model='TransferNet v2'
  result.usesPaymentFormat=enriched
  result.formatFallback=formatIndex>=0&&!enriched
  result.threshold=enriched?m.formatThreshold:m.threshold
  const days=new Map()
  for(const e of result.events){
    const day=Math.floor(e.t/86400000)
    if(!days.has(day))days.set(day,[])
    days.get(day).push(e)
  }
  const log=Math.log1p
  function channel(){
    return {count:0,parties:new Map(),minutes:new Map(),first:Infinity,last:-Infinity,
            sum:0,min:Infinity,max:-Infinity,mean:new Float64Array(m.width)}
  }
  function record(c,id,t,v){
    c.parties.set(id,(c.parties.get(id)||0)+1)
    c.minutes.set(t,(c.minutes.get(t)||0)+1)
    c.first=Math.min(c.first,t);c.last=Math.max(c.last,t)
    c.min=Math.min(c.min,v);c.max=Math.max(c.max,v);c.sum+=v;c.count++
  }
  for(const batch of days.values()){
    const accounts=new Map()
    for(const e of batch){
      for(const id of [e.a,e.b])if(!accounts.has(id))accounts.set(id,[channel(),channel()])
      const t=Math.floor(e.t/60000),v=log(e.v)
      record(accounts.get(e.a)[0],e.b,t,v)
      record(accounts.get(e.b)[1],e.a,t,v)
    }
    const messages=batch.map(e=>{
      const a=accounts.get(e.a),b=accounts.get(e.b),t=Math.floor(e.t/60000),v=log(e.v)
      const x=[v/10,Number(e.a===e.b),Number(Number.isInteger(e.v)),log(a[0].parties.get(e.b)),Number(b[0].parties.has(e.a))]
      for(const j of [0,1]){
        const c=j===0?a[0]:b[1]
        x.push(log(a[j].count),log(b[j].count),log(a[j].parties.size),log(b[j].parties.size),
               log(t-c.first)/5,log(c.last-t)/5,log(c.parties.size/c.count))
        x.push((v-c.min)/5,(c.max-v)/5,(v-c.sum/c.count)/5,log(c.minutes.get(t)),log(c.count-c.minutes.get(t)))
      }
      {
        const phase=t*2*Math.PI/1440
        x.push(Math.sin(phase),Math.cos(phase))
        for(const q of [a,b])x.push(log(t-Math.min(q[0].first,q[1].first))/5,log(Math.max(q[0].last,q[1].last)-t)/5)
      }
      x.push(Number(enriched&&format(e)==='ACH'),Number(enriched))
      for(const c of [a[0],b[1]])x.forEach((v,j)=>c.mean[j]+=v/c.count)
      return x
    })
    batch.forEach((e,i)=>{
      const a=accounts.get(e.a),b=accounts.get(e.b)
      const input=[...messages[i],...a[0].mean,...b[0].mean,...a[1].mean,...b[1].mean]
      const h=dense(dense(input,'message',true),'hidden',true)
      attach(e,sigmoid(dense(h,'head')[0]),result.threshold)
    })
  }
  return result
}

if(typeof module!=='undefined')module.exports={inferGraph}


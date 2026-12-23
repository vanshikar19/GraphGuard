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
  function attach(event,p){
    if(!Number.isFinite(p))throw Error('Invalid model output. Check feature ranges.')
    event.score=p
    event.gnnAlert=p>=m.threshold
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
      return (v-u)/m.scale[k]
    }))
    // D^-1/2 (A+I) D^-1/2, applied separately before each affine layer.
    const h=aggregate(x).map(v=>dense(v,'first',true))
    aggregate(h).forEach((v,i)=>{
      const logits=dense(v,'last',false)
      events[i].neighbors=adj[i].size-1
      attach(events[i],sigmoid(logits[1]-logits[0]))
    })
    return {events,bad:[],cases:[],links,outside,truncated:false,model:'Elliptic GCN',threshold:m.threshold}
  }
  const result=scanTransfers(job)
  result.model='IBM HI-Small TransferNet'
  result.threshold=m.threshold
  const days=new Map()
  for(const e of result.events){
    const day=Math.floor(e.t/86400000)
    if(!days.has(day))days.set(day,[])
    days.get(day).push(e)
  }
  for(const batch of days.values()){
    const accounts=new Map()
    for(const e of batch){
      for(const id of [e.a,e.b])if(!accounts.has(id))accounts.set(id,{din:0,dout:0,incoming:Array(12).fill(0),outgoing:Array(12).fill(0)})
      accounts.get(e.a).dout++;accounts.get(e.b).din++
    }
    const degrees=node=>[Math.log1p(node.din)/3,Math.log1p(node.dout)/3]
    const messages=batch.map(e=>{
      const a=accounts.get(e.a),b=accounts.get(e.b)
      const v=dense([Math.log1p(e.v)/10,Number(e.a===e.b),Number(Number.isInteger(e.v)),...degrees(a),...degrees(b)],'msg',true)
      v.forEach((z,k)=>{a.outgoing[k]+=z/a.dout;b.incoming[k]+=z/b.din})
      return v
    })
    batch.forEach((e,i)=>{
      const a=accounts.get(e.a),b=accounts.get(e.b)
      const h=dense([...messages[i],...a.outgoing,...a.incoming,...b.outgoing,...b.incoming],'edge',true)
      attach(e,sigmoid(dense(h,'head')[0]))
    })
  }
  return result
}
if(typeof module!=='undefined')module.exports={inferGraph}


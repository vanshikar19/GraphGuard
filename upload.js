// File contents stay in this page and its dedicated worker.
;(()=>{
 const el=id=>document.getElementById(id)
 const sample=SAMPLECSV
 const weights=WEIGHT_DATA
 const status=msg=>el('scanStatus').textContent=msg
 let rows=[],task=null,results=null,page=0,generation=0,byRecord=new Map()
 const labels=['Sender','Receiver','Timestamp','Amount','Currency (optional)','Payment format (optional)']
 const aliases=[['sender','from','fromaccount','source','senderid','accountfrom','sourceaccount','origaccount','nameorig','payer','fromaccountid','senderaccount'],['receiver','to','toaccount','target','receiverid','destination','destinationaccount','recipient','namedest','payee','toaccountid','receiveraccount'],['timestamp','time','datetime','date','transactiontime','transactiondate','createdat'],['amount','value','amountpaid','transactionamount','paymentamount'],['currency','currencycode','paymentcurrency'],['paymentformat','paymentmethod','paymenttype','transfermethod']]
 const stamp=e=>new Date(e.t).toISOString().replace('T',' ').slice(0,19)
 const money=e=>e.raw+' '+e.unit
 function download(data,type,name){
   const url=URL.createObjectURL(new Blob([data],{type}))
   const a=document.createElement('a');a.href=url;a.download=name;a.click()
   setTimeout(()=>URL.revokeObjectURL(url),3000)
 }
 function stop(){
   if(task)task.terminate()
   task=null;el('runScan').disabled=el('ellRun').disabled=false
 }
 function invalidate(){
   stop();results=null;byRecord.clear();el('report').hidden=true
   for(const id of ['txRows','ringSteps','ringGraph','ringNote','ringPick','totals','reason','txPage'])el(id).replaceChildren()
   status('')
 }
 function clear(){
   generation++;invalidate();rows=[];el('fields').replaceChildren()
   el('mapping').hidden=true;el('filename').textContent='Drop a CSV here';el('userFile').value='';el('featFile').value='';el('edgeFile').value=''
 }
 function prepare(text,name){
   try{
     const [header,...data]=parseTransfers(text)
     rows=data;el('filename').textContent=name
     labels.forEach((label,j)=>{
       const wrap=document.createElement('label'),select=document.createElement('select')
       wrap.textContent=label;select.id='field'+j
       select.add(new Option(j===4?'Single currency':j===5?'No payment format':'Select column','-1'))
       header.forEach((v,i)=>select.add(new Option((i+1)+' · '+v.slice(0,60),String(i))))
       select.value=String(header.findIndex(h=>aliases[j].includes(h.toLowerCase().replace(/[^a-z0-9]/g,''))))
       select.onchange=invalidate;wrap.append(select);el('fields').append(wrap)
     })
     const l=document.createElement('label')
     l.innerHTML='Flag amount at or above (optional)<input id="amountLimit" type="number" min="0" step="any" placeholder="Off">'
     el('fields').append(l);el('amountLimit').oninput=invalidate
     el('mapping').hidden=false;status(rows.length+' records loaded. Check each column before analysis.')
   }catch(err){status(err.message)}
 }
 async function read(file){
   if(!file)return
   clear();const turn=generation
   if(file.size>5000000)return status('File too large. Choose a CSV under 5 MB.')
   try{
     const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer())
     if(turn===generation)prepare(text,file.name)
   }catch{if(turn===generation)status('Unable to read file. Save it as UTF-8 CSV.')}
 }
 function run(){
   invalidate()
   const columns=labels.map((_,i)=>Number(el('field'+i).value))
   if(columns.slice(0,4).includes(-1)||new Set(columns.filter(i=>i>=0)).size!==columns.filter(i=>i>=0).length)return status('Choose different columns for sender, receiver, timestamp, amount and optional fields.')
   const limit=Number(el('amountLimit').value)
   if(!el('amountLimit').checkValidity()||!Number.isFinite(limit)||limit<0)return status('Enter a valid nonnegative threshold.')
   execute({format:'transfer',rows,columns,limit})
 }
 async function scoreElliptic(){
   invalidate()
   const turn=++generation
   const f=el('featFile').files[0],g=el('edgeFile').files[0]
   if(!f||!g)return status('Choose both feature and edge files.')
   if(f.size>50000000||g.size>12000000)return status('Maximum sizes are 50 MB for features and 12 MB for edges.')
   try{
     el('ellRun').disabled=true
     status('Reading the transaction graph…')
     const [features,edgeText]=await Promise.all([f.text(),g.text()])
     if(turn!==generation)return
     function lines(text,max){
       const data=text.trim().split(/\r?\n/)
       if(data.length>max)throw Error('Too many rows. Choose a smaller snapshot.')
       return data.map(r=>r.split(',').map(v=>v.trim()))
     }
     const nodes=lines(features,10000),edges=lines(edgeText,300001)
     if(edges.shift().join(',').toLowerCase()!=='txid1,txid2')throw Error('Use txId1,txId2 as the edge list header.')
     execute({format:'elliptic',rows:nodes,edges})
   }catch(err){if(turn===generation){stop();status(err.message)}}
 }
 function execute(job){
   status('Running the trained GNN locally…')
   el('runScan').disabled=el('ellRun').disabled=true
   const code=scanTransfers.toString()+'\n'+inferGraph.toString()+'\nonmessage=e=>{try{postMessage(inferGraph(e.data))}catch(err){postMessage({error:err.message})}}'
   const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}))
   try{
     task=new Worker(url)
     task.onmessage=e=>{
       if(e.target!==task)return
       stop()
       if(e.data.error)return status(e.data.error)
       results=e.data;results.settings={format:job.format,limit:job.limit,columns:job.columns?.map(i=>i<0?null:i+1)}
       display()
     }
     task.onerror=()=>{stop();status('Analysis stopped. Try a smaller file in a browser supporting Web Workers.')}
     task.postMessage({...job,model:weights[job.format]})
   }catch{stop();status('This browser blocked the local worker. Try a current browser.')}
   finally{URL.revokeObjectURL(url)}
 }
 function display(){
   const {events,bad,cases,truncated}=results
   byRecord=new Map(events.map(e=>[e.record,e]))
   status([bad.length?'Skipped '+bad.length+' records. '+bad.slice(0,4).map(x=>'#'+x.record+' '+x.why).join(' · '):'All records parsed.',truncated?'Partial results. Ring and forwarding search reached its processing limit.':'', 'Flags are review leads, not proof of fraud.'].join(' '))
   const btc=results.settings.format==='elliptic'
   el('timeCol').textContent=btc?'Time step':'Time (UTC)'
   el('idCol').textContent=btc?'Transaction ID':'Sender → Receiver'
   el('amtCol').textContent=btc?'Neighbors':'Amount'
   el('modelReport').textContent=results.model+' · Alert cutoff '+results.threshold.toFixed(4)+' · Scores are uncalibrated.'+(btc?' '+results.links+' graph links. '+results.outside+' external links ignored.':(results.usesPaymentFormat?' Payment format included.':results.formatFallback?' Unknown or missing payment formats. Using standard mode for the entire file.':' Standard mode without payment format.')+' Rule matches are separate.')
   el('totals').innerHTML=[['Transfers checked',events.length],['GNN alerts',events.filter(e=>e.gnnAlert).length],...(btc?[]:[['Transfers matching rules',events.filter(e=>e.flags.some(f=>f!=='GNN alert')).length],['Candidate rings',cases.length]])].map(([l,n])=>'<div>'+l+'<b>'+n.toLocaleString()+'</b></div>').join('')
   el('report').hidden=false;el('ringPanel').hidden=!cases.length
   cases.forEach((ids,i)=>el('ringPick').add(new Option('Ring '+(i+1)+' · '+ids.length+' accounts',String(i))))
   if(cases.length)ring(0)
   for(const v of ['All transfers','GNN alert','Flagged only',...new Set(events.flatMap(x=>x.flags).filter(f=>f!=='GNN alert'))])el('reason').add(new Option(v,v))
   el('reason').value='All transfers';el('rank').value='score';table(0)
 }
 function ring(active){
   const list=results.cases[+el('ringPick').value].map(i=>byRecord.get(i)),n=list.length
   const pos=list.map((_,i)=>[260+185*Math.sin(2*Math.PI*i/n),150-115*Math.cos(2*Math.PI*i/n)])
   const letter=i=>String.fromCharCode(65+i%n)
   el('ringSteps').replaceChildren()
   let svg='<defs><marker id="arrowScan" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#decfff"/></marker></defs>'
   list.forEach((e,i)=>{
     const [x,y]=pos[i],[u,v]=pos[(i+1)%n],d=Math.hypot(u-x,v-y)
     const path='M'+x+' '+y+'L'+(u-26*(u-x)/d)+' '+(v-26*(v-y)/d)
     svg+='<path d="'+path+'" stroke="'+(active===i?'#ffae87':'#8674b6')+'" stroke-width="'+(active===i?4:2)+'" marker-end="url(#arrowScan)"/>'
     const btn=document.createElement('button')
     btn.textContent=letter(i)+' → '+letter(i+1)+'  ·  '+money(e)+'  ·  '+stamp(e)+' UTC · GNN '+e.score.toFixed(4)
     btn.className=active===i?'active':'';btn.onclick=()=>ring(i);el('ringSteps').append(btn)
   })
   // SVG uses fixed aliases and numeric coordinates only.
   el('ringGraph').innerHTML=svg+pos.map(([x,y],i)=>'<circle cx="'+x+'" cy="'+y+'" r="21" fill="#251b40" stroke="'+(i===active?'#ffae87':'#c8acff')+'"/><text x="'+x+'" y="'+(y+6)+'" fill="white" text-anchor="middle">'+letter(i)+'</text>').join('')
   const e=list[active]
   el('ringNote').textContent='Record '+e.record+' · '+letter(active)+' = '+e.a+' → '+letter(active+1)+' = '+e.b+' · Loop duration '+((list[n-1].t-list[0].t)/3600000).toFixed(2)+' hours · '+list.filter(x=>x.gnnAlert).length+' GNN alerts in this loop'
 }
 function table(index){
   const mode=el('reason').value
   const items=results.events.filter(e=>mode==='All transfers'||(mode==='Flagged only'?e.flags.length:e.flags.includes(mode)))
   if(el('rank').value==='score')items.sort((a,b)=>b.score-a.score)
   else items.sort((a,b)=>a.record-b.record)
   page=index;el('txRows').replaceChildren()
   for(const e of items.slice(page*10,page*10+10)){
     const tr=document.createElement('tr')
     const cols=e.id===undefined?[e.record,stamp(e),e.a+' → '+e.b,money(e)]:[e.record,e.step,e.id,e.neighbors]
     for(const v of [...cols,e.score.toFixed(5),e.flags.join(' · ')||'—']){
       const td=document.createElement('td');td.textContent=v;if(tr.children.length===4&&e.gnnAlert)td.className='alertScore';tr.append(td)
     }
     el('txRows').append(tr)
   }
   el('prevTx').disabled=!page;el('nextTx').disabled=(page+1)*10>=items.length
   el('txPage').textContent=items.length?(page*10+1)+'–'+Math.min((page+1)*10,items.length)+' of '+items.length:'No matches'
 }
 el('rank').onchange=()=>table(0)
 el('modelChoice').onchange=()=>{
   clear()
   const btc=el('modelChoice').value==='elliptic'
   el('transferInputs').hidden=btc;el('ellInputs').hidden=!btc
 }
 el('ellRun').onclick=scoreElliptic;el('ellClear').onclick=clear
 el('featFile').onchange=el('edgeFile').onchange=()=>{generation++;invalidate()}
 el('browse').onclick=()=>el('userFile').click()
 el('userFile').onchange=e=>read(e.target.files[0])
 el('drop').ondragover=e=>{e.preventDefault();el('drop').classList.add('over')}
 el('drop').ondragleave=()=>el('drop').classList.remove('over')
 el('drop').ondrop=e=>{e.preventDefault();el('drop').classList.remove('over');read(e.dataTransfer.files[0])}
 el('template').onclick=()=>download(sample,'text/csv','graphguard-template.csv')
 el('tryDemo').onclick=()=>{clear();prepare(sample,'GraphGuard · synthetic example');run()}
 el('clearScan').onclick=clear;el('runScan').onclick=run
 el('ringPick').onchange=()=>ring(0);el('reason').onchange=()=>table(0)
 el('prevTx').onclick=()=>table(page-1);el('nextTx').onclick=()=>table(page+1)
 el('saveReport').onclick=()=>download(JSON.stringify(results,null,2),'application/json','graphguard-review.json')
})()


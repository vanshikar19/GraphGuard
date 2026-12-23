"""Train TransferNet v2 and evaluate both input modes on the chronological split."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import precision_recall_curve,average_precision_score,confusion_matrix
torch.set_num_threads(4)
torch.manual_seed(42)
rng=np.random.default_rng(42)
out=Path(__file__).parent/'results'
out.mkdir(exist_ok=True)
def features(a,b,v,t,ach):
    ids,inv=np.unique(np.concatenate([a,b]),return_inverse=True)
    s,d=np.split(inv,2)
    n=len(ids)
    pair=s*n+d
    keys,ix,count=np.unique(pair,return_inverse=True,return_counts=True)
    logv=np.log1p(v)
    x=[logv/10,a==b,v==np.floor(v),np.log1p(count[ix]),np.isin(d*n+s,keys)]
    for k,other in [(s,d),(d,s)]:
        deg=np.bincount(k,minlength=n)
        uniq=np.bincount(np.unique(k*n+other)//n,minlength=n)
        mins=np.full(n,np.inf)
        maxs=np.full(n,-np.inf)
        np.minimum.at(mins,k,t)
        np.maximum.at(maxs,k,t)
        x.extend([np.log1p(deg[s]),np.log1p(deg[d]),np.log1p(uniq[s]),np.log1p(uniq[d]),
                  np.log1p(t-mins[k])/5,np.log1p(maxs[k]-t)/5,
                  np.log1p(np.bincount(k,weights=1/count[ix],minlength=n)[k]/deg[k])])
        # Context relative to transfers on the same side of an account.
        sums=np.bincount(k,weights=logv,minlength=n)
        lo=np.full(n,np.inf);hi=np.full(n,-np.inf)
        np.minimum.at(lo,k,logv);np.maximum.at(hi,k,logv)
        x.extend([(logv-lo[k])/5,(hi[k]-logv)/5,(logv-sums[k]/deg[k])/5])
        _,ic,cc=np.unique(k*1440+t%1440,return_inverse=True,return_counts=True)
        x.extend([np.log1p(cc[ic]),np.log1p(deg[k]-cc[ic])])
    # Edge context: repetitions and temporal position of both endpoints.
    x.extend([np.sin(t*2*np.pi/1440),np.cos(t*2*np.pi/1440)])
    for k in [s,d]:
        start=np.full(n,np.inf);end=np.full(n,-np.inf)
        for nodes in [s,d]:
            np.minimum.at(start,nodes,t);np.maximum.at(end,nodes,t)
        x.extend([np.log1p(t-start[k])/5,np.log1p(end[k]-t)/5])
    x.extend([ach,ach>=0])
    x=np.column_stack(x).astype('float32')
    # Directional GraphSAGE means are parameter-free and can be cached before training.
    groups=[x]
    for k in (s,d):
        sums=np.zeros((n,x.shape[1]),dtype=np.float32)
        np.add.at(sums,k,x)
        sums/=np.bincount(k,minlength=n).clip(min=1)[:,None]
        groups.extend([sums[s],sums[d]])
    return np.hstack(groups)

class TransferNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.message=nn.Linear(185,64)
        self.hidden=nn.Linear(64,32)
        self.head=nn.Linear(32,1)
    def forward(self,x):
        return self.head(self.hidden(self.message(x).relu()).relu()).flatten()

def batches(g,size=10000):
    for day,df in g.groupby(g.t//1440):
        for ids in np.array_split(np.arange(len(df)),int(np.ceil(len(df)/size))):
            f=df.iloc[ids]
            yield features(f.a.values,f.b.values,f.v.values,f.t.values,(f.fmt=='ACH').to_numpy(float)),f.y.to_numpy()

def collect(g,train=False):
    xx=[];yy=[]
    for x,y in batches(g):
        if train:
            mask=(y>0)|(rng.random(len(y))<.13)
            x,y=x[mask],y[mask]
        xx.append(x);yy.append(y)
    return torch.from_numpy(np.concatenate(xx)),np.concatenate(yy)

def without(x):
    x=x.clone().view(-1,5,37)
    x[:,:,-2:]=0
    return x.view(-1,185)

@torch.no_grad()
def evaluate(model,X,y,cut=None):
    scores=torch.cat([model(b).sigmoid() for b in X.split(16000)]).numpy()
    if cut is None:
        p,r,t=precision_recall_curve(y,scores)
        cut=float(t[np.argmax((2*p*r/(p+r+1e-12))[:-1])])
    tn,fp,fn,tp=map(int,confusion_matrix(y,scores>=cut).ravel())
    return dict(threshold=cut,precision=tp/max(tp+fp,1),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),average_precision=float(average_precision_score(y,scores)),tn=tn,fp=fp,fn=fn,tp=tp)

def prepare(path):
    pieces=[]
    for d in pd.read_csv(path,dtype=str,chunksize=250000):
        t=pd.to_datetime(d.Timestamp,format='%Y/%m/%d %H:%M')
        a,b=[pd.util.hash_pandas_object(d.iloc[:,i:i+2],index=False).to_numpy() for i in (1,3)]
        fmt=d['Payment Format']
        v=d['Amount Paid'].to_numpy(float)
        y=d['Is Laundering'].to_numpy(int)
        minute=((t-pd.Timestamp('2022-09-01')).dt.total_seconds()/60).to_numpy(int)
        pieces.append(pd.DataFrame(dict(a=a,b=b,t=minute,v=v,fmt=fmt.astype('category'),y=y)))
    g=pd.concat(pieces,ignore_index=True)
    g=g.loc[g.v>0].sort_values('t',kind='stable')
    return g

def choose_standard(model,vx,vy):
    # Preserve a 30% validation precision floor for the format-free path when feasible.
    with torch.no_grad():
        scores=torch.cat([model(without(b)).sigmoid() for b in vx.split(16000)]).numpy()
    p,r,c=precision_recall_curve(vy,scores)
    objective=(2*p*r/(p+r+1e-12))[:-1]
    if np.any(p[:-1]>=.30):
        objective[p[:-1]<.30]=-1
    return evaluate(model,without(vx),vy,float(c[np.argmax(objective)]))

def finalize(g):
    state=torch.load(out/'transfer.pt',map_location='cpu',weights_only=True)
    model=TransferNet()
    model.load_state_dict(state)
    validation=json.loads((out/'transfer_validation.json').read_text())
    thresholds=[r['threshold'] for r in validation]
    test=g[g.t>=10080]
    def bench(size):
        truth=[]
        preds=[[],[]]
        with torch.no_grad():
            for x,y in batches(test,size):
                truth.append(y)
                raw=torch.from_numpy(x)
                for i,z in enumerate((raw,without(raw))):
                    preds[i].append(model(z).sigmoid().numpy())
        y=np.concatenate(truth)
        results={}
        for name,pred,cut in zip(['with_format','standard'],preds,thresholds):
            scores=np.concatenate(pred)
            tn,fp,fn,tp=map(int,confusion_matrix(y,scores>=cut).ravel())
            results[name]=dict(threshold=cut,precision=tp/max(tp+fp,1),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),average_precision=float(average_precision_score(y,scores)),tn=tn,fp=fp,fn=fn,tp=tp)
        print(size,results,flush=True)
        return results
    report=dict(split_counts=[[len(d),int(d.y.sum())] for d in (g[g.t<7200],g[(g.t>=7200)&(g.t<10080)],test)],
                validation=dict(zip(['with_format','standard'],validation)),test=bench(10000),small_file_test=bench(1000))
    (out/'transfer_metrics.json').write_text(json.dumps(report,indent=2))
    (out/'transfer_model.json').write_text(json.dumps(dict(width=state['message.weight'].shape[1]//5,
         threshold=thresholds[1],formatThreshold=thresholds[0],**{k:v.tolist() for k,v in state.items()})))


if __name__=='__main__':
    g=prepare(sys.argv[1])
    x,y=collect(g[g.t<7200],True)
    print('train',x.shape,flush=True)
    vx,vy=collect(g[(g.t>=7200)&(g.t<10080)])
    print('val',vx.shape,flush=True)
    target=torch.tensor(y,dtype=torch.float32)
    model=TransferNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(9.))
    best=-1
    for epoch in range(36):
        for j in torch.randperm(len(x)).split(2048):
            opt.zero_grad()
            z=x[j]
            if torch.rand(1).item()<.5:z=without(z)
            loss=criterion(model(z),target[j])
            loss.backward();opt.step()
        if epoch in [17,26]:
            for group in opt.param_groups:group['lr']*=.35
        if epoch%3==2:
            metrics=[evaluate(model,vx,vy),evaluate(model,without(vx),vy)]
            print(epoch,[(round(m['f1'],4),round(m['average_precision'],4),round(m['precision'],4),round(m['recall'],4)) for m in metrics],flush=True)
            score=sum(m['average_precision']+m['f1'] for m in metrics)
            if score>best:
                best=score
                torch.save(model.state_dict(),out/'transfer.pt')
                (out/'transfer_validation.json').write_text(json.dumps(metrics))


    model.load_state_dict(torch.load(out/'transfer.pt',weights_only=True))
    metrics=json.loads((out/'transfer_validation.json').read_text())
    metrics[1]=choose_standard(model,vx,vy)
    (out/'transfer_validation.json').write_text(json.dumps(metrics))
    del x,vx
    finalize(g)

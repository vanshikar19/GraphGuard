"""Fit an edge classifier for ordinary transfer CSVs on IBM HI-Small."""
import sys, json, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

out=Path(__file__).parent/'results'
torch.manual_seed(42)
torch.set_num_threads(4)

def batch(a,b,v,y):
    ids,inv=np.unique(np.concatenate([a,b]),return_inverse=True)
    src,dst=np.split(inv,2)
    din,dout=[np.bincount(k,minlength=len(ids)) for k in (dst,src)]
    deg=np.log1p(np.stack([din,dout],axis=1))/3
    x=np.column_stack([np.log1p(v)/10,src==dst,v==np.floor(v),deg[src],deg[dst]])
    return (torch.tensor(x,dtype=torch.float32),torch.tensor(src,dtype=torch.long),
            torch.tensor(dst,dtype=torch.long),torch.tensor(np.stack([dout,din],1),dtype=torch.float32),
            torch.tensor(y,dtype=torch.float32))

class TransferNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.msg=nn.Linear(7,12)
        self.edge=nn.Linear(60,24)
        self.head=nn.Linear(24,1)

    def forward(self,x,src,dst,counts):
        m=self.msg(x).relu()
        # Transfer -> account -> transfer, with incoming and outgoing means kept separate.
        agg=[m.new_zeros((len(counts),12)).index_add_(0,index,m)/counts[:,i:i+1].clamp_min(1)
             for i,index in enumerate((src,dst))]
        z=torch.cat([m,agg[0][src],agg[1][src],agg[0][dst],agg[1][dst]],1)
        return self.head(self.edge(z).relu()).flatten()

def data(path):
    # Split by complete dates before building disjoint graphs.
    d=pd.read_csv(path,usecols=[0,1,2,3,4,7,10],dtype=str)
    t,a,b,c,e,v,y=[d[k] for k in d]
    src=pd.util.hash_pandas_object(d.iloc[:,1:3],index=False).to_numpy()
    dst=pd.util.hash_pandas_object(d.iloc[:,3:5],index=False).to_numpy()
    v,y=v.to_numpy(float),y.to_numpy(int)
    times=pd.to_datetime(t,format='%Y/%m/%d %H:%M')
    days=times.dt.normalize().to_numpy()
    dates=np.unique(days)
    print('Dataset',len(y),dates,flush=True)
    sets=[[],[],[]]
    for day in dates:
        ix=np.flatnonzero((days==day)&(v>0))
        ix=ix[np.argsort(times.to_numpy()[ix],kind='stable')]
        for ids in np.array_split(ix,max(1,int(np.ceil(len(ix)/10000)))):
            split=0 if day<np.datetime64('2022-09-06') else 1 if day<np.datetime64('2022-09-08') else 2
            sets[split].append(batch(src[ids],dst[ids],v[ids],y[ids]))
    return sets

@torch.no_grad()
def predict(data):
    y=torch.cat([d[-1] for d in data]).numpy()
    p=torch.cat([model(*d[:-1]).sigmoid() for d in data]).numpy()
    return y,p

if __name__=='__main__':
    train,val,test=data(sys.argv[1])
    deltas=[(sum(len(b[-1]) for b in part),int(sum(b[-1].sum() for b in part))) for part in (train,val,test)]
    print(deltas,flush=True)
    model=TransferNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.006)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(100.))
    best=-1
    for epoch in range(12):
        for j in torch.randperm(len(train)):
            *inputs,y=train[j]
            opt.zero_grad()
            loss(model(*inputs),y).backward()
            opt.step()
        truth,p=predict(val)
        ap=average_precision_score(truth,p)
        print(epoch,ap,flush=True)
        if ap>best:
            best=ap
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    truth,p=predict(val)
    pr,rc,cut=precision_recall_curve(truth,p)
    threshold=float(cut[np.argmax((2*pr*rc/(pr+rc+1e-12))[:-1])])
    y,p=predict(test)
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=threshold).ravel())
    report=dict(split_counts=deltas,threshold=threshold,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),average_precision=float(average_precision_score(y,p)),tn=tn,fp=fp,fn=fn,tp=tp)
    print(report,flush=True)
    (out/'transfer_metrics.json').write_text(json.dumps(report,indent=2))
    torch.save(state,out/'transfer.pt')
    (out/'transfer_model.json').write_text(json.dumps(dict(threshold=threshold,**{k:v.tolist() for k,v in state.items()})))


"""Train a skip-connected graph convolution on Elliptic. Pass the CSV directory."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.sparse import csr_matrix, diags
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix

data = Path(sys.argv[1])
out = Path(__file__).resolve().parent / 'results'
torch.set_num_threads(4)
torch.manual_seed(42)
f = pd.read_csv(data/'elliptic_txs_features.csv', header=None, index_col=0,
                dtype={i:'float32' for i in range(2,167)})
labels = pd.read_csv(data/'elliptic_txs_classes.csv', index_col=0)['class'].reindex(f.index)
known = labels.isin(['1','2']).to_numpy()
step = f[1].to_numpy()
train, val, test = [known & m for m in (step<=30,(step>30)&(step<=34),step>=35)]
scale = StandardScaler().fit(f.loc[train,2:])
x = scale.transform(f.loc[:,2:]).clip(-5,5)
edges = pd.read_csv(data/'elliptic_txs_edgelist.csv')
u,v = [f.index.get_indexer(edges[c]) for c in edges]
assert min(u.min(),v.min())>=0 and np.array_equal(step[u],step[v])
A = csr_matrix((np.ones(len(u),dtype='float32'),(u,v)),shape=(len(x),len(x)))
A = A.maximum(A.T)
A.setdiag(1)
A.data[:] = 1
D = diags(np.asarray(A.sum(1)).ravel()**-.5)
# Cache the fixed adjacency product. First layer learns X U + A_norm X W + b.
features = torch.from_numpy(np.hstack([x,(D @ A @ D) @ x]))
y = torch.tensor((labels=='1').to_numpy(),dtype=torch.float32)
model = nn.Sequential(nn.Linear(330,128),nn.ReLU(),nn.Dropout(.25),
                      nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
opt = torch.optim.AdamW(model.parameters(),lr=.002)
loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.))
xt,yt,xv = features[train],y[train],features[val]
best = -1
for epoch in range(120):
    model.train()
    for idx in torch.randperm(len(xt)).split(512):
        opt.zero_grad()
        loss(model(xt[idx]).flatten(),yt[idx]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p = model(xv).flatten().sigmoid().numpy()
    ap = average_precision_score(y[val],p)
    if ap > best:
        best, saved, stale = ap, p, 0
        checkpoint = {k:v.clone() for k,v in model.state_dict().items()}
        print(epoch,ap,flush=True)
    else:
        stale += 1
        if stale>=18:
            break
pr,re,thresholds = precision_recall_curve(y[val],saved)
cut = thresholds[np.argmax((2*pr*re/(pr+re+1e-12))[:-1])]
model.load_state_dict(checkpoint)
with torch.no_grad():
    scores = model(features).flatten().sigmoid().numpy()
tn,fp,fn,tp = confusion_matrix(y[test],scores[test]>=cut).ravel()
row = dict(model='Residual GCN',threshold=float(cut),precision=tp/(tp+fp),recall=tp/(tp+fn),
           F1=2*tp/(2*tp+fp+fn),TN=tn,FP=fp,FN=fn,TP=tp)
print(row)
torch.save(dict(weights=checkpoint,mean=torch.tensor(scale.mean_),scale=torch.tensor(scale.scale_),
                threshold=float(cut)),out/'residual.pt')
pd.DataFrame([row]).to_csv(out/'residual_metrics.csv',index=False)
pd.DataFrame(dict(txId=f.index[step>=35],score=scores[step>=35])).to_csv(out/'residual_scores.csv',index=False)

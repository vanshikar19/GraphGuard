# %% 01 / Load the original Elliptic tables
from pathlib import Path
import random, json, shutil, zipfile, urllib.request, copy
import pandas as pd
import numpy as np
import torch, joblib
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, confusion_matrix, average_precision_score

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
out = Path('results')
out.mkdir(exist_ok=True)
root = Path('elliptic_bitcoin_dataset')
if not root.exists():
    url = 'https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set'
    if not Path('data.zip').exists():
        urllib.request.urlretrieve(url, 'data.zip')
    with zipfile.ZipFile('data.zip') as z:
        for part in ['classes','features','edgelist']:
            z.extract(f'{root}/elliptic_txs_{part}.csv','.')
f = pd.read_csv(root/'elliptic_txs_features.csv',header=None,index_col=0,dtype={i:'float32' for i in range(2,167)})
labels = pd.read_csv(root/'elliptic_txs_classes.csv',index_col=0)['class'].reindex(f.index)
edges = pd.read_csv(root/'elliptic_txs_edgelist.csv')
assert f.index.is_unique and f.shape == (203769,166)
assert labels.isin(['1','2','unknown']).all() and np.isfinite(f.values).all()
t = f[1].to_numpy()
y = labels.map({'1':1,'2':0,'unknown':-1}).to_numpy()
print(device, len(f), 'transactions,',len(edges),'flows')
print(labels.value_counts().to_string())
# %% 02 / Temporal split and exploratory analysis
train, val, test = [(y>=0)&mask for mask in (t<=30,(t>30)&(t<=34),t>34)]
counts = pd.crosstab(t, labels).rename(columns={'1':'Illicit','2':'Licit'})
counts.to_csv(out/'timeline.csv')
print(pd.DataFrame({k:np.bincount(y[m]) for k,m in zip(['train','validation','test'],[train,val,test])},index=['Licit','Illicit']))
scaler = StandardScaler().fit(f.loc[train,2:])
X = scaler.transform(f.loc[:,2:]).astype('float32')
# %% 03 / Construct the transaction graph
src,dst = [f.index.get_indexer(edges[c]) for c in edges]
assert min(src.min(),dst.min())>=0 and (t[src]==t[dst]).all()
# Each step is disconnected. Restrict optimization to training snapshots for speed.
def snapshot(mask):
    idx = np.full(len(t),-1)
    idx[mask] = np.arange(mask.sum())
    e = idx[np.stack([src,dst])[:,mask[src]]]
    return torch.tensor(X[mask],device=device),to_undirected(torch.tensor(e,dtype=torch.long)).to(device)
xt,et = snapshot(t<=30)
xv,ev = snapshot((t>30)&(t<=34))
known = torch.tensor(train[t<=30],device=device)
target = torch.tensor(y[train],dtype=torch.long,device=device)
# %% 04 / Fit a two-layer graph convolutional network
class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = GCNConv(X.shape[1],64)
        self.drop = torch.nn.Dropout(.35)
        self.last = GCNConv(64,2)
    def forward(self,x,e):
        return self.last(self.drop(self.first(x,e).relu()),e)

net = GCN().to(device)
opt = torch.optim.Adam(net.parameters(),lr=.01,weight_decay=5e-4)
weights = torch.tensor(1/np.bincount(y[train]),device=device,dtype=torch.float32)
criterion = torch.nn.CrossEntropyLoss(weight=weights)
@torch.no_grad()
def predict(x,e):
    net.eval()
    return net(x,e).softmax(1)[:,1].cpu().numpy()

best = -1
history = []
for epoch in range(1,101):
    net.train()
    opt.zero_grad()
    loss = criterion(net(xt,et)[known],target)
    loss.backward()
    opt.step()
    ap = average_precision_score(y[val],predict(xv,ev)[y[(t>30)&(t<=34)]>=0])
    history.append([epoch,loss.item(),ap])
    if ap>best:
        best, chosen, state = ap, epoch, copy.deepcopy(net.state_dict())
    if epoch-chosen>=15:
        break
net.load_state_dict(state)
print('Best epoch',chosen,'validation AP',round(best,4))
pd.DataFrame(history,columns=['epoch','loss','validation_AP']).to_csv(out/'training.csv',index=False)
torch.save(net.cpu().state_dict(),out/'gcn.pt')
net.to(device)
gcn = predict(*snapshot(t>0))
# %% 05 / Fit the Random Forest on identical inputs
rf = RandomForestClassifier(n_estimators=150,class_weight='balanced_subsample',n_jobs=4,random_state=seed)
rf.fit(X[train],y[train])
forest = rf.predict_proba(X)[:,1]
joblib.dump((scaler,rf),out/'preprocessing_rf.joblib',compress=3)
# %% 06 / Select thresholds on validation and score the held-out period
rows = []
for name,scores in [('GCN',gcn),('Random Forest',forest)]:
    p,r,cut = precision_recall_curve(y[val],scores[val])
    threshold = cut[np.argmax((2*p*r/(p+r+1e-12))[:-1])]
    pred = scores[test]>=threshold
    precision,recall,f1,_ = precision_recall_fscore_support(y[test],pred,average='binary',zero_division=0)
    tn,fp,fn,tp = confusion_matrix(y[test],pred).ravel()
    rows.append([name,float(threshold),precision,recall,f1,tn,fp,fn,tp])
metrics = pd.DataFrame(rows,columns='model threshold precision recall F1 TN FP FN TP'.split())
print(metrics.round(4).to_string(index=False))
metrics.to_csv(out/'metrics.csv',index=False)
pd.DataFrame(dict(txId=f.index,step=t,label=y,GCN=gcn,RF=forest)).loc[t>34].to_csv(out/'scores.csv',index=False)

# %% 07 / Explore high-scoring test neighborhoods
import networkx as nx
import plotly.graph_objects as go
def explore():
    G = nx.DiGraph()
    G.add_edges_from(zip(src[t[src]>34],dst[t[src]>34]))
    U = G.to_undirected()
    cases = []
    for step in range(35,50):
        candidates = [i for i in np.flatnonzero(t==step) if i in U and 3<=U.degree(i)<=20]
        if not candidates:
            continue
        focus = max(candidates,key=lambda i:gcn[i])
        ids = [focus]+[j for _,j in itertools.islice(nx.bfs_edges(U,focus,depth_limit=4),79)]
        H = G.subgraph(ids)
        pos = nx.spring_layout(H.to_undirected(),seed=42,iterations=100)
        nodes = [[int(f.index[i]),int(y[i]),float(gcn[i]),float(forest[i]),*map(float,pos[i])] for i in ids]
        cases.append(dict(step=step,nodes=nodes,edges=[[ids.index(i),ids.index(j)] for i,j in H.edges]))
    return sorted(cases,key=lambda c:-len(c['nodes']))
import itertools
cases = explore()
(out/'cases.json').write_text(json.dumps(cases))
case = cases[0]
nodes = case['nodes']
fig = go.Figure()
coords = [[nodes[i][d] if i is not None else None for a,b in case['edges'] for i in (a,b,None)] for d in (4,5)]
fig.add_scatter(x=coords[0],y=coords[1],mode='lines',line=dict(color='#53677b',width=1),hoverinfo='skip')
fig.add_scatter(x=[n[4] for n in nodes],y=[n[5] for n in nodes],text=[f'TX {n[0]} | GCN {n[2]:.3f} | RF {n[3]:.3f}' for n in nodes],hoverinfo='text',mode='markers',marker=dict(color=[n[2] for n in nodes],colorscale='Sunset',size=12,showscale=True,cmin=0,cmax=1))
fig.update_layout(title=f"GCN scores | step {case['step']}",template='plotly_dark',showlegend=False)
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
fig.write_html(out/'network.html')
timeline = go.Figure([go.Bar(name=c,x=counts.index,y=counts[c]) for c in counts])
timeline.update_layout(barmode='stack',title='Transactions by step and label',template='plotly_dark')
timeline.write_html(out/'timeline.html')
if 'get_ipython' in globals():
    timeline.show()
    fig.show()

# %% 08 / IBM synthetic bank transfers | independent ring screen
import csv, itertools
from collections import defaultdict
ibm = Path('HI-Small_Trans.csv')
if not ibm.exists():
    urllib.request.urlretrieve('https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv',ibm)

# Account IDs are bank-specific. Preserve leading zeros and repeated transfers.
def scan(path):
    forward, reverse = defaultdict(dict), defaultdict(set)
    with path.open(encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        next(reader)
        for num,row in enumerate(itertools.islice(reader,1000000),1):
            a,b = tuple(row[1:3]),tuple(row[3:5])
            if a==b:
                continue
            forward[a].setdefault(b,[]).append((row[0],int(row[-1])))
            reverse[b].add(a)
    assert num==1000000
    found = {}
    for a,links in forward.items():
        for b,ab in links.items():
            if b not in forward or a not in reverse:
                continue
            for c in forward[b].keys() & reverse[a]:
                for first,second,last in itertools.product(ab,forward[b][c],forward[c][a]):
                    if first[0]<second[0]<last[0] and pd.Timestamp(last[0])-pd.Timestamp(first[0])<=pd.Timedelta(hours=72):
                        found.setdefault(tuple(sorted((a,b,c))),[first[0],second[0],last[0],first[1]+second[1]+last[1]])
                        break
    return pd.DataFrame(found.values(),columns=['start','middle','end','tagged'])
rings = scan(ibm)
print(len(rings),'distinct account groups,',int((rings.tagged>0).sum()),'with a tagged transfer')
rings.to_csv(out/'rings.csv',index=False)


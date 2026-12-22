"""Recompute GCN scores and exact single-input masking effects on full snapshots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

def explain(data, out):
    f = pd.read_csv(data/'elliptic_txs_features.csv', header=None, index_col=0,
                    dtype={i:'float32' for i in range(2,167)})
    labels = pd.read_csv(data/'elliptic_txs_classes.csv', index_col=0)['class'].reindex(f.index)
    train = (f[1]<=30) & labels.isin(['1','2'])
    scale = StandardScaler().fit(f.loc[train,2:])
    f = f.loc[f[1]>34]
    x = scale.transform(f.loc[:,2:]).astype(float)
    edges = pd.read_csv(data/'elliptic_txs_edgelist.csv')
    u,v = [f.index.get_indexer(edges[c]) for c in edges]
    keep = u>=0
    assert (v[keep]>=0).all()
    A = csr_matrix((np.ones(keep.sum()),(u[keep],v[keep])),shape=(len(x),len(x)))
    A = A.maximum(A.T)
    A.setdiag(1)
    A.data[:] = 1
    D = diags(np.asarray(A.sum(1)).ravel()**-.5)
    A = (D @ A @ D).tocsr()
    weights = torch.load(out/'gcn.pt', map_location='cpu', weights_only=True)
    W,b,V,c = [weights[k].numpy().astype(float) for k in
               ['first.lin.weight','first.bias','last.lin.weight','last.bias']]
    z = x @ W.T
    h = A @ z + b
    margin = V[1]-V[0]
    offset = c[1]-c[0]
    base = expit(A @ (np.maximum(h,0) @ margin) + offset)
    saved = pd.read_csv(out/'scores.csv',index_col=0).loc[f.index,'GCN'].to_numpy()
    err = np.abs(base-saved).max()
    print('Max absolute score error',err,flush=True)
    assert err < 1e-4
    results = {}
    for case in json.loads((out/'cases.json').read_text()):
        for tx,*_ in case['nodes']:
            i = f.index.get_loc(tx)
            ids = A[i].indices
            a = A[i].data
            # Only hidden rows in this receptive field feed the selected output.
            def score(changes):
                return expit((np.maximum(h[ids]-changes,0) @ margin) @ a + offset)
            def top(values, names):
                order = np.argsort(-np.abs(base[i]-values))[:3]
                return [[int(names[j]),float(values[j])] for j in order]
            features = []
            for start in range(0,165,16):
                block = slice(start,start+16)
                delta = x[i,block,None]*W.T[block]
                features.extend(score(a[None,:,None]*delta[:,None,:]))
            neighbors = ids[ids!=i]
            masked = []
            local = A[ids]
            for start in range(0,len(neighbors),16):
                batch = neighbors[start:start+16]
                coeff = local[:,batch].toarray().T
                masked.extend(score(coeff[:,:,None]*z[batch,None,:]))
            results[tx] = dict(features=top(features,range(1,166)),
                               neighbors=top(masked,f.index[neighbors]),degree=len(neighbors))
    (out/'explanations.json').write_text(json.dumps(results))
    print(len(results),'transactions explained')

if __name__=='__main__':
    explain(Path('elliptic_bitcoin_dataset'),Path('results'))


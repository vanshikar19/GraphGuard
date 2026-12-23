"""Recompute GCN scores and exact single-input masking effects on full snapshots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags
from scipy.special import expit
import sys

def explain(data, out):
    f = pd.read_csv(data/'elliptic_txs_features.csv', header=None, index_col=0,
                    dtype={i:'float32' for i in range(2,167)})
    state = torch.load(out/'residual.pt', map_location='cpu', weights_only=True)
    f = f.loc[f[1]>34]
    x = ((f.loc[:,2:].to_numpy()-state['mean'].numpy())/state['scale'].numpy()).clip(-5,5)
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
    w = {k:v.numpy().astype(float) for k,v in state['weights'].items()}
    U,W = np.split(w['0.weight'].T,2)
    z = x @ W
    h = x @ U + A @ z + w['0.bias']
    def classify(hidden):
        second = np.maximum(hidden,0) @ w['3.weight'].T + w['3.bias']
        return expit(np.maximum(second,0) @ w['6.weight'][0] + w['6.bias'][0])
    base = classify(h)
    saved = pd.read_csv(out/'residual_scores.csv',index_col=0).loc[f.index,'score'].to_numpy()
    err = np.abs(base-saved).max()
    print('Max absolute score error',err,flush=True)
    assert err < 1e-4
    results = {}
    for case in json.loads((out/'cases.json').read_text()):
        for tx,*_ in case['nodes']:
            i = f.index.get_loc(tx)
            ids = A[i].indices
            a = A[i].data
            def top(values, names):
                order = np.argsort(-np.abs(base[i]-values))[:3]
                return [[int(names[j]),float(values[j])] for j in order]
            # A feature mask affects the direct path and the self-loop.
            features = classify(h[i] - x[i,:,None]*(U + A[i,i]*W))
            other = ids!=i
            neighbors = ids[other]
            masked = classify(h[i] - a[other,None]*z[neighbors])
            results[tx] = dict(features=top(features,range(1,166)),
                               neighbors=top(masked,f.index[neighbors]),degree=len(neighbors))
    (out/'explanations.json').write_text(json.dumps(results))
    print(len(results),'transactions explained')

if __name__=='__main__':
    explain(Path(sys.argv[1] if len(sys.argv)>1 else 'elliptic_bitcoin_dataset'),Path(__file__).parent/'results')


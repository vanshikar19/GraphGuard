"""Export the exact Colab checkpoint and reconstruct its training-only scaler."""
import json,sys
from pathlib import Path
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
out=Path(__file__).parent/'results'
data=Path(sys.argv[1])
f=pd.read_csv(data/'elliptic_txs_features.csv',header=None,index_col=0,dtype={i:'float32' for i in range(2,167)})
labels=pd.read_csv(data/'elliptic_txs_classes.csv',index_col=0)['class'].reindex(f.index)
scale=StandardScaler().fit(f.loc[(f[1]<=30)&labels.isin(['1','2']),2:])
state=torch.load(out/'gcn.pt',map_location='cpu',weights_only=True)
model=dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
           threshold=float(pd.read_csv(out/'metrics.csv').set_index('model').loc['GCN','threshold']),
           **{k:v.tolist() for k,v in state.items()})
(out/'elliptic_model.json').write_text(json.dumps(model))


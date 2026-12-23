"""Compare browser inference with saved Colab predictions and a PyTorch forward pass."""
import csv,json,subprocess,sys
from train_upload import features, without, TransferNet, torch, np, pd, out
from pathlib import Path
folder=out.parent
native=Path(sys.argv[1])
def check(job,truth):
    js="""global.scanTransfers=require('./scanner').scanTransfers;
    const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
    input.model=require('./results/'+input.format+'_model.json');
    const result=require('./inference').inferGraph(input);
    process.stdout.write(JSON.stringify(result.events.map(e=>e.score)))"""
    pred=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(job).encode(),cwd=folder))
    err=np.abs(np.array(pred)-truth).max()
    print(job['format'],len(pred),'max error',err)
    assert err<1e-4

rows=list(csv.reader((folder/'sample.csv').open()))[1:]
a,b,v=[np.array([r[i] for r in rows]) for i in (1,2,3)]
model=TransferNet()
model.load_state_dict(torch.load(out/'transfer.pt',weights_only=True,map_location='cpu'))
for enriched in [False,True]:
    values=[r+['ACH' if i%2 else 'Wire'] for i,r in enumerate(rows)]
    t=pd.to_datetime([r[0] for r in rows])
    x=torch.tensor(features(a,b,v.astype(float),np.array(t.hour*60+t.minute,dtype=int),
                            np.array([r[5]=='ACH' for r in values],float)))
    with torch.no_grad():
        truth=model(x if enriched else without(x)).sigmoid().numpy()
    check(dict(format='transfer',rows=values,columns=[1,2,0,3,4,5 if enriched else -1],limit=0),truth)
f=pd.read_csv(native/'elliptic_txs_features.csv',header=None,dtype=str)
f=f[f[1]=='49']
edges=pd.read_csv(native/'elliptic_txs_edgelist.csv',dtype=str)
edges=edges[edges.txId1.isin(f[0])]
truth=pd.read_csv(out/'residual_scores.csv',index_col=0).loc[f[0].astype(int),'score'].to_numpy()
check(dict(format='elliptic',rows=f.values.tolist(),edges=edges.values.tolist()),truth)


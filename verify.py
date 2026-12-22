"""Check exported predictions against the benchmark and explorer."""
from pathlib import Path
from datetime import datetime, timedelta
import csv
import math
import json

root = Path(__file__).resolve().parent / 'results'
def read(name):
    with (root / name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

scores = read('scores.csv')
by_id = {int(row['txId']):row for row in scores}
assert len(by_id) == len(scores)
assert all(35 <= int(row['step']) <= 49 for row in scores)
for model in read('metrics.csv'):
    key = {'Random Forest':'RF','GCN':'GCN'}[model['model']]
    counts = dict(TP=0,TN=0,FP=0,FN=0)
    for row in scores:
        if row['label']=='-1':
            continue
        pos = float(row[key]) >= float(model['threshold'])
        correct = pos == bool(int(row['label']))
        counts[('T' if correct else 'F')+('P' if pos else 'N')] += 1
    assert all(v == int(model[k]) for k,v in counts.items()),counts
    tp = counts['TP']
    p = tp/(tp+counts['FP'])
    r = tp/(tp+counts['FN'])
    for k,v in [('precision',p),('recall',r),('F1',2*p*r/(p+r))]:
        assert math.isclose(v,float(model[k]),abs_tol=1e-6)
    print(key,counts)

cases = json.loads((root/'cases.json').read_text())
assert sorted(c['step'] for c in cases) == list(range(35,50))
for case in cases:
    for tx,label,gcn,rf,x,y in case['nodes']:
        row = by_id[tx]
        assert int(row['step'])==case['step'] and int(row['label'])==label
        assert abs(gcn-float(row['GCN']))<1e-6 and abs(rf-float(row['RF']))<1e-6
    assert all(0<=i<len(case['nodes']) for pair in case['edges'] for i in pair)
for ring in read('rings.csv'):
    a,b,c = [datetime.strptime(ring[k],'%Y/%m/%d %H:%M') for k in ['start','middle','end']]
    assert a<b<c and c-a<=timedelta(hours=72)
assert len(read('timeline.csv'))==49
print('Verified all snapshots and cycle windows.')


effects = json.loads((root/'explanations.json').read_text())
assert set(effects)=={str(n[0]) for c in cases for n in c['nodes']}
for item in effects.values():
    assert len(item['features'])==3 and len(item['neighbors'])==min(3,item['degree'])
    assert all(1<=k<=165 for k,_ in item['features'])
    assert all(k in by_id for k,_ in item['neighbors'])
    assert all(0<=score<=1 for _,score in item['features']+item['neighbors'])
patterns = json.loads((root/'patterns.json').read_text())
assert len(patterns)==4
for kind,pattern in enumerate(patterns):
    assert len(pattern['examples'])==min(5,pattern['total'])
    for events in pattern['examples']:
        times = [datetime.fromisoformat(e[0]) for e in events]
        assert times==sorted(times)
        assert times[-1]-times[0]<=timedelta(hours=[72,1,1,24][kind])
        assert all(e[1]!=e[2] and e[5] in (0,1) for e in events)
        if kind in (1,2):
            assert len(set(e[3-kind] for e in events))==1
            assert len(set(e[kind] for e in events))==5
        else:
            assert len(set(times))==len(events)==3
            assert all(a[2]==b[1] for a,b in zip(events,events[1:]))
            assert (events[0][1]==events[-1][2])==(kind==0)
            if kind==3:
                assert len(set(e[4] for e in events))==1
print('Verified',len(effects),'explanations and',sum(len(p['examples']) for p in patterns),'replays.')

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


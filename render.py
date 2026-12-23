"""Build the offline explorer from a completed run."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = root / 'results'
def rows(name):
    with (data / name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

page = (root / 'explorer.template.html').read_text(encoding='utf8')
cases = json.loads((data/'cases.json').read_text())
cases.sort(key=lambda c:c['step'])
# Explorer order is active GCN, forest, original GCN.
metrics = rows('residual_metrics.csv') + rows('metrics.csv')[::-1]
residual = {r['txId']:float(r['score']) for r in rows('residual_scores.csv')}
for case in cases:
    for node in case['nodes']:
        node.append(node[2])
        node[2] = residual[str(node[0])]
for token, obj in [('EXPLANATIONS',json.loads((data/'explanations.json').read_text())),('PATTERNS',json.loads((data/'patterns.json').read_text())),('CASEDATA',cases),('RINGDATA',rows('rings.csv')),('MODELS',metrics),('TIMELINE',rows('timeline.csv'))]:
    page = page.replace(token,json.dumps(obj).replace('<',r'\u003c'))
engine = (root/'scanner.js').read_text(encoding='utf8')+'\n'+(root/'inference.js').read_text(encoding='utf8')
weights={name:json.loads((data/(name+'_model.json')).read_text()) for name in ['transfer','elliptic']}
view = (root/'upload.js').read_text(encoding='utf8')
sample = json.dumps((root/'sample.csv').read_text(encoding='utf8')).replace('<',r'\u003c')
page = page.replace('SCANNER_ENGINE',engine).replace('SCANNER_VIEW',view.replace('SAMPLECSV',sample).replace('WEIGHT_DATA',json.dumps(weights)))
(root / 'index.html').write_text(page,encoding='utf8')


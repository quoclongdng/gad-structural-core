"""T-Social, first split: test AUPRC of the three networks that finish this split but not all ten within six hours,
and training seconds per finished split of every benchmark model on T-Social."""
import json, os
from sklearn.metrics import average_precision_score
import v3_summary as V
from common import load

ds, M = 'tsocial', ('GAT', 'BWGNN', 'GHRN')
z = load(ds)
y = z['y'][z['test'][:, 0].astype(bool)].astype(int)
auprc = {m: float(average_precision_score(y, V.load_score('gad', ds, m, 0))) for m in M}
sec = {}
for line in open(os.path.join(V.SC, 'gad_runs.jsonl'), encoding='utf-8'):
    q = json.loads(line)
    if q['dataset'] == ds and q['status'] == 'ok':
        sec.setdefault(q['model'], []).append(round(q['sec'], 1))
json.dump(dict(auprc=auprc, seconds_per_split=sec), open(os.path.join(V.RES_V3, 'tsocial_first_split.json'), 'w'), indent=1)
print(auprc)

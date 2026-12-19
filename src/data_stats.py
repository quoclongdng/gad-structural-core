"""Descriptive statistics of the 9 datasets for the Datasets table of the manuscript.  python data_stats.py   Output: results/data_stats.json"""
import os, json, numpy as np
from common import load, RES
from features import simple_undirected
SETS9 = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
out = {}
for ds in SETS9:
    d = load(ds); y = d['y']; n = len(y); lab = d['train'][:, 0] | d['val'][:, 0] | d['test'][:, 0]
    A = simple_undirected(d['src'], d['dst'], n); xk = [k for k in d if k.lower() in ('x', 'feat', 'features')]
    out[ds] = dict(nodes=int(n), edges_undirected=int(A.nnz // 2), n_attributes=int(d[xk[0]].shape[1]) if xk else None, keys=sorted(d.keys()),
                   labelled_split0=int(lab.sum()), positive_share_labelled=float(y[lab].mean()), positive_share_all=float((y == 1).mean()),
                   n_train=int(d['train'][:, 0].sum()), n_val=int(d['val'][:, 0].sum()), n_test=int(d['test'][:, 0].sum()),
                   positive_share_test=float(y[d['test'][:, 0]].mean()),
                   distinct_splits=len({d['test'][:, t].tobytes() for t in range(d['test'].shape[1])}))
    print(ds, out[ds], flush=True); del d, A
    json.dump(out, open(os.path.join(RES, 'data_stats.json'), 'w'), indent=1)

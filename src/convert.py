"""Convert GADBench DGL files (and Elliptic from PyG raw) to npz. Run in an environment with DGL."""
import os, sys, numpy as np
os.environ['DGLBACKEND'] = 'pytorch'
import pandas as pd
from dgl.data.utils import load_graphs
D = os.environ.get('GAD_DATA', 'data')
OUT = os.path.join(D, 'npz'); os.makedirs(OUT, exist_ok=True)
NAMES = sys.argv[1:] or ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'tolokers', 'questions']
DO_ELLIPTIC = not sys.argv[1:]

def save(name, **kw):
    np.savez(os.path.join(OUT, name + '.npz'), **kw)
    print(name, {k: (v.shape, str(v.dtype)) for k, v in kw.items()}, flush=True)

for name in NAMES:
    g = load_graphs(os.path.join(D, 'gadbench', 'files', 'datasets', name))[0][0]
    s, d = g.edges()
    kw = dict(x=g.ndata['feature'].numpy().astype(np.float32), y=g.ndata['label'].numpy().astype(np.int8),
              src=s.numpy().astype(np.int32), dst=d.numpy().astype(np.int32),
              train=g.ndata['train_masks'][:, :10].numpy().astype(bool),
              val=g.ndata['val_masks'][:, :10].numpy().astype(bool),
              test=g.ndata['test_masks'][:, :10].numpy().astype(bool))
    if 'count' in g.edata: kw['count'] = g.edata['count'].numpy().astype(np.float32)
    if name in ('amazon', 'yelp'):
        h = load_graphs(os.path.join(D, 'gadbench', 'files', 'datasets', 'hetero', name))[0][0]
        for et in h.canonical_etypes:
            hs, hd = h.edges(etype=et)
            kw['rel_%s_src' % et[1]] = hs.numpy().astype(np.int32); kw['rel_%s_dst' % et[1]] = hd.numpy().astype(np.int32)
        assert np.array_equal(h.ndata['label'].numpy(), g.ndata['label'].numpy())
    save(name, **kw)

# Elliptic: following GADBench datasets/preprocess.ipynb (cell 2) + Dataset(add_self_loop=True, to_simple=True)
if DO_ELLIPTIC:
    R = os.path.join(D, 'elliptic_pyg', 'raw')
    labels = pd.read_csv(os.path.join(R, 'elliptic_txs_classes.csv')).to_numpy()
    feats = pd.read_csv(os.path.join(R, 'elliptic_txs_features.csv'), header=None).to_numpy()
    assert np.array_equal(labels[:, 0].astype(np.int64), feats[:, 0].astype(np.int64))
    idx = {int(t): i for i, t in enumerate(labels[:, 0])}
    cls = labels[:, 1].astype(str)
    marks = cls != 'unknown'
    x = feats[:, 1:]
    y = (cls == '1').astype(np.int8)
    tr = (x[:, 0] <= 25) & marks; va = (x[:, 0] > 25) & (x[:, 0] <= 34) & marks; te = (x[:, 0] > 34) & marks
    e = pd.read_csv(os.path.join(R, 'elliptic_txs_edgelist.csv')).to_numpy()
    s = np.array([idx[int(a)] for a in e[:, 0]], dtype=np.int32); d = np.array([idx[int(a)] for a in e[:, 1]], dtype=np.int32)
    n = len(y); loop = np.arange(n, dtype=np.int32)
    pairs = np.unique(np.stack([np.concatenate([s, loop]), np.concatenate([d, loop])], 1), axis=0)
    rep = lambda m: np.repeat(m[:, None], 10, 1)
    save('elliptic', x=x.astype(np.float32), y=y, src=pairs[:, 0], dst=pairs[:, 1], train=rep(tr), val=rep(va), test=rep(te), mark=marks)
    print('elliptic masks', tr.sum(), va.sum(), te.sum(), 'pos rate labelled', y[marks].mean())

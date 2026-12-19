"""Step 2a of direction A: neighbour-aggregated attribute features N, computed with GADBench's own layer
(GIN_noparam, init_eps=-1, as used by XGB-Graph / RF-Graph) on GADBench's DGL graphs. Run in the GADBench environment.
  python a2_nfeat.py reddit weibo ...   -> <GAD_DATA>/feat3/<dataset>_<agg>.npy, shape (n, 4*d): layers 1..4 of agg in (mean, sum, max)"""
import os, sys, numpy as np
D = os.environ.get('GAD_DATA', 'data')
sys.path.insert(0, os.path.join(D, 'gadbench_code')); os.chdir(os.path.join(D, 'gadbench_code'))
import torch, dgl, warnings
warnings.filterwarnings('ignore')
from utils import Dataset
from models.gnn import GIN_noparam
OUT = os.path.join(D, 'feat3'); os.makedirs(OUT, exist_ok=True)


def graph(name):
    z = np.load(os.path.join(D, 'npz', name + '.npz'))
    if name == 'elliptic':
        g = dgl.graph((torch.tensor(z['src'], dtype=torch.int64), torch.tensor(z['dst'], dtype=torch.int64)), num_nodes=len(z['y']))
        g.ndata['feature'] = torch.tensor(z['x']).float()
    else:
        g = Dataset(name, prefix=os.path.join(D, 'gadbench', 'files', 'datasets') + os.sep).graph
    x = g.ndata['feature'].float(); assert x.shape == z['x'].shape and np.allclose(x.numpy(), z['x'], equal_nan=True), 'node order / features differ from npz'
    assert np.array_equal(g.ndata['label'].numpy().ravel(), z['y'].ravel()) if 'label' in g.ndata else True
    return g, x


for name in sys.argv[1:]:
    g, x = graph(name); d = x.shape[1]
    for agg in ('mean', 'sum', 'max'):
        p = os.path.join(OUT, '%s_%s.npy' % (name, agg))
        if os.path.exists(p): continue
        g.ndata['feature'] = x
        with torch.no_grad():
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()): h = GIN_noparam(num_layers=4, agg=agg)(g)
        h = h[:, d:].numpy().astype(np.float32); assert h.shape == (x.shape[0], 4 * d)
        np.save(p, h); print(name, agg, h.shape, 'nan', int(np.isnan(h).sum()), 'inf', int(np.isinf(h).sum()), flush=True)

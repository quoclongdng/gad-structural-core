"""TFM4GAD comparator, step 1 of 2: node features exactly as built by the official code (Cloudy1225/TFM4GAD, commit 5bb1367,
TabPFN variant: dataloader.load_data + augment.augment_node_features with icl.conf.yaml). Features do not depend on the split.
Run in the GADBench environment (DGL).  python a3_tfm_feat.py reddit ...  -> <GAD_DATA>/ext/tfm_feat/<dataset>.npy"""
import os, sys, time, numpy as np, torch, dgl
D = os.environ.get('GAD_DATA', 'data'); REPO = os.path.join(D, 'ext', 'TFM4GAD', 'TabPFN', 'tfm4gad'); sys.path.insert(0, REPO)
from dataloader import load_data
from augment import augment_node_features
from misc import get_training_config, set_seed
OUT = os.path.join(D, 'ext', 'tfm_feat'); CACHE = os.path.join(D, 'ext', 'tfm_cache'); os.makedirs(OUT, exist_ok=True)


def root_for(name):
    if name != 'elliptic': return os.path.join(D, 'gadbench', 'files', 'datasets')
    r = os.path.join(D, 'ext', 'datasets_elliptic'); p = os.path.join(r, 'elliptic')        # GADBench does not ship the Elliptic file; rebuild it from our npz
    if not os.path.exists(p):
        os.makedirs(r, exist_ok=True); z = np.load(os.path.join(D, 'npz', 'elliptic.npz')); n = len(z['y'])
        g = dgl.graph((torch.tensor(z['src'], dtype=torch.int64), torch.tensor(z['dst'], dtype=torch.int64)), num_nodes=n)
        g.ndata['feature'] = torch.tensor(z['x']).float(); g.ndata['label'] = torch.tensor(z['y']).long()
        for k in ('train', 'val', 'test'): g.ndata[k + '_masks'] = torch.cat([torch.tensor(z[k]).bool(), torch.zeros(n, 10).bool()], 1)
        dgl.save_graphs(p, [g])
    return r


for name in sys.argv[1:]:
    out = os.path.join(OUT, name + '.npy')
    if os.path.exists(out): continue
    st = time.time(); set_seed(0); conf = get_training_config(name, config_path=os.path.join(REPO, 'icl.conf.yaml'))
    for key in ('pagerank', 'laplacian_pe'): conf['augmentation'][key]['cache_dir'] = os.path.join(CACHE, conf['augmentation'][key]['cache_dir'])
    g, x, y, trm, vam, tem = load_data(name, root=root_for(name), n_anomalies=0, feat_trans=conf.get('feat_trans', 'no'))
    z = np.load(os.path.join(D, 'npz', name + '.npz')); assert np.array_equal(y.numpy().ravel(), z['y'].ravel()) and np.array_equal(tem.numpy(), z['test'].astype(bool)), 'node order differs from npz'
    f = augment_node_features(g, x, conf['augmentation']).cpu().numpy().astype(np.float32)
    np.save(out, f); print(name, x.shape[1], '->', f.shape, 'nan', int(np.isnan(f).sum()), '%.0fs' % (time.time() - st), conf['augmentation']['neighbor'], flush=True)

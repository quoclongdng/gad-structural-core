"""Step 2b: data preparation and a minimal patch of the official DGA-GNN code
(AtwoodDuan/DGA-GNN @ 0907392; no licence file: used internally only, not redistributed).
Data (as in the repository's data_handle.py: StandardScaler fitted on all nodes, edges col->row, dgl.to_bidirected where the repository
uses it), with the GADBench mask columns attached instead of the repository's own 40/20/40 split:
  amazon, yelpchi : heterographs with the three relations from the original .mat files (node order verified identical to GADBench)
  tfinance        : GADBench graph, to_bidirected (as the repository)      tsocial : GADBench graph (no to_bidirected, as the repository)
  elliptic        : GADBench Elliptic graph (the repository's elliptic_of_amnet file is the same Elliptic data with AMNet's split; the
                    config elliptic_of_amnet is used with the GADBench columns)
Patch of code/train.py: absolute data path; choose GADBench column (+split, +mode overrides); wandb disabled; save test scores of the
checkpoint with the lowest validation loss (the repository's selection) in the test-mask order. Nothing else changes.
  python b2_dga_patch.py   -> ext/dga_data/<dname>.dgldata, ext/DGA-GNN_run, results/b2_dga.diff"""
import os, io, shutil, subprocess, numpy as np, torch, dgl, scipy.io as sio
from sklearn.preprocessing import StandardScaler
P = os.environ.get('GAD_DATA', 'data'); E = os.path.join(P, 'ext'); OUT = os.path.join(E, 'dga_data'); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
GADF = {'amazon': 'gadbench/files/datasets/amazon', 'yelpchi': 'gadbench/files/datasets/yelp', 'tfinance': 'gadbench/files/datasets/tfinance',
        'tsocial': 'gadbench/files/datasets/tsocial', 'elliptic_of_amnet': None}


def masks(gg, g):
    for k, n in (('train_masks', 'gad_trn'), ('val_masks', 'gad_val'), ('test_masks', 'gad_tst')): g.ndata[n] = gg.ndata[k].bool()


def build(dname):
    path = os.path.join(OUT, dname + '.dgldata')
    if os.path.exists(path): print('co', dname); return
    if dname == 'elliptic_of_amnet':
        cand = [f for f in os.listdir(os.path.join(E, 'datasets_elliptic'))]; gg = dgl.load_graphs(os.path.join(E, 'datasets_elliptic', cand[0]))[0][0]
    else:
        gg = dgl.load_graphs(os.path.join(P, GADF[dname]))[0][0]
    if dname in ('amazon', 'yelpchi'):
        f, rels, nt = ('Amazon.mat', ['net_upu', 'net_usu', 'net_uvu'], 'user') if dname == 'amazon' else ('YelpChi.mat', ['net_rur', 'net_rtr', 'net_rsr'], 'review')
        m = sio.loadmat(os.path.join(E, 'fraud_raw', 'x', f)); X = np.asarray(m['features'].todense()); y = m['label'].reshape(-1)
        assert np.array_equal(X.astype(np.float32), gg.ndata['feature'].float().numpy()) and np.array_equal(y, gg.ndata['label'].numpy())
        g = dgl.heterograph({(nt, r, nt): (m[r].tocoo().col, m[r].tocoo().row) for r in rels}); g = dgl.to_bidirected(g)
    else:
        X = gg.ndata['feature'].float().numpy(); y = gg.ndata['label'].long().numpy(); s, d = gg.edges(); g = dgl.graph((s, d), num_nodes=gg.num_nodes())
        if dname in ('tfinance',): g = dgl.to_bidirected(g)
    g.create_formats_(); g.ndata['feat'] = torch.FloatTensor(StandardScaler().fit_transform(X)); g.ndata['label'] = torch.LongTensor(np.asarray(y)); masks(gg, g)
    g.ndata['trn_msk'] = g.ndata['gad_trn'][:, 0]; g.ndata['val_msk'] = g.ndata['gad_val'][:, 0]; g.ndata['tst_msk'] = g.ndata['gad_tst'][:, 0]
    dgl.save_graphs(path, [g], {}); print('xong', dname, g)


PATCH_LOAD = '''    graph = graph[0]
    # ---- added (this study): GADBench split column instead of the repository's own split ----
    col = int(args.split) if args.mode == 'fully' else 10 + int(args.split)
    graph.ndata['trn_msk'] = graph.ndata['gad_trn'][:, col].contiguous(); graph.ndata['val_msk'] = graph.ndata['gad_val'][:, col].contiguous(); graph.ndata['tst_msk'] = graph.ndata['gad_tst'][:, col].contiguous()
    for _k in ('gad_trn', 'gad_val', 'gad_tst'): del graph.ndata[_k]
'''
PATCH_SAVE = '''    dic = cal_metrics(prob, y, trn_idx, val_idx, tst_idx, verbose=True)
    # ---- added (this study): test scores of the selected checkpoint, in test-mask order ----
    _d = os.path.join('C:/gad_data/scores', 'dga_' + args.mode, args.dname); os.makedirs(_d, exist_ok=True)
    np.save(os.path.join(_d, 'DGAGNN_t%d.npy' % int(args.split)), prob[tst_idx.numpy() if hasattr(tst_idx, 'numpy') else tst_idx].astype(np.float32))
'''


def patch():
    src = os.path.join(E, 'DGA-GNN'); dst = os.path.join(E, 'DGA-GNN_run')
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    p = os.path.join(dst, 'code', 'train.py'); s = io.open(p, encoding='utf-8').read()
    new_path = "    DATA_PATH = 'C:/gad_data/ext/dga_data/'  # changed (this study)"
    for old, new in (("    DATA_PATH = '../data/processed/'", new_path),
                     ('    graph = graph[0]\n', PATCH_LOAD),
                     ('    dic = cal_metrics(prob, y, trn_idx, val_idx, tst_idx, verbose=True)\n', PATCH_SAVE),
                     ("    mode = 'offline' if args.nowandb else 'online'", "    mode = 'disabled'  # changed (this study): no logging service")):
        assert s.count(old) == 1, old; s = s.replace(old, new)
    io.open(p, 'w', encoding='utf-8').write(s)
    # compatibility: sklearn >= 1.9 has no private _binary_clf_curve; same algorithm, used only for the F1/G-mean report (not selection)
    q = os.path.join(dst, 'code', 'myutils.py'); s = io.open(q, encoding='utf-8').read()
    old = 'from sklearn.metrics._ranking import _binary_clf_curve\n'; assert s.count(old) == 1
    s = s.replace(old, '''try:
    from sklearn.metrics._ranking import _binary_clf_curve
except ImportError:  # added (this study): sklearn compatibility, same algorithm as scikit-learn's private function
    def _binary_clf_curve(y_true, y_score):
        y_true = np.asarray(y_true) == 1; y_score = np.asarray(y_score); o = np.argsort(y_score, kind="mergesort")[::-1]
        y_score = y_score[o]; y_true = y_true[o]; idx = np.r_[np.where(np.diff(y_score))[0], y_true.size - 1]
        tps = np.cumsum(y_true)[idx].astype(float); fps = 1 + idx - tps
        return fps, tps, y_score[idx]
''')
    io.open(q, 'w', encoding='utf-8').write(s)
    for c in os.listdir(os.path.join(dst, 'code', 'configs')):   # declare the two override keys
        q = os.path.join(dst, 'code', 'configs', c); io.open(q, 'a', encoding='utf-8').write('\nsplit: 0\nmode: fully\n')
    diff = subprocess.run(['git', 'diff', '--no-index', '--patch', src, dst], capture_output=True, text=True, encoding='utf-8').stdout
    io.open(os.path.join(RES, 'b2_dga.diff'), 'w', encoding='utf-8').write(diff); print('patched;', len(diff.splitlines()), 'diff lines')


if __name__ == '__main__':
    import sys
    if not os.path.exists(os.path.join(E, "DGA-GNN_run")) or "--repatch" in sys.argv: patch()
    for d in ([a for a in sys.argv[1:] if not a.startswith("--")] or ['amazon', 'yelpchi', 'tfinance', 'elliptic_of_amnet']): build(d)

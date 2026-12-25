"""Wall time and peak memory of one fit of every surveyed detector on four graphs (first split, default or released settings).
One process per model, strictly one after another. Scores go to a separate folder and never overwrite stored ones.
  timing.py                       driver: runs all missing jobs -> results_v3/timing/<dataset>_<model>.json
  timing.py --only <model>:<ds>   one job
  timing.py --child <model> <ds> <out.json>   (internal)"""
import json, os, runpy, subprocess, sys, time
D = os.environ.get('GAD_DATA', 'data')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results_v3', 'timing')
SCR = os.path.join(D, 'scores', 'timing')
CAP = 6 * 3600
GAD = ['MLP', 'RF', 'XGBoost', 'RFGraph', 'XGBGraph', 'GCN', 'GraphSAGE', 'GIN', 'PCGNN', 'BWGNN', 'GHRN', 'GAT']
TREES = ('RF', 'XGBoost', 'RFGraph', 'XGBGraph')
OURS = ['U_core', 'U_core+N', 'U_core+N_xgb']   # fixed learner; fixed learner; default learner of XGB-Graph
JOBS = [(m, s) for s in ('tolokers', 'yelp', 'tfinance') for m in GAD + OURS] + [(m, 'tsocial') for m in GAD[:-1] + OURS] \
    + [('TFM4GAD', 'tolokers'), ('TFM4GAD', 'tfinance')] + [(m, s) for s in ('tfinance', 'yelp', 'tsocial') for m in ('DGAGNN', 'ConsisGAD')] \
    + [('GAT', 'tsocial')]


def ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def gad(m, ds):
    sys.path.insert(0, os.path.join(D, 'gadbench_code')); os.chdir(os.path.join(D, 'gadbench_code'))
    import random, numpy as np, torch
    from utils import model_detector_dict, Dataset
    dev = 'cpu' if ds == 'tsocial' and m in TREES else 'cuda'
    data = Dataset(ds, prefix=os.path.join(D, 'gadbench', 'files', 'datasets') + os.sep); data.split(False, 0)
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407); torch.cuda.manual_seed_all(3407); torch.backends.cudnn.deterministic = True
    mc = {'model': m, 'lr': 0.01, 'drop_rate': 0}
    if ds == 'tsocial': mc['h_feats'] = 16
    st = time.perf_counter()
    det = model_detector_dict[m]({'device': dev, 'epochs': 200, 'patience': 50, 'metric': 'AUPRC', 'inductive': False, 'seed': 3407}, mc, data)
    t1 = time.perf_counter(); det.train(); t2 = time.perf_counter()
    y = data.graph.ndata['label'][data.graph.ndata['test_mask'].bool()].cpu().numpy()
    return dict(sec=t2 - st, sec_setup=t1 - st, device=dev, auprc=ap(y, np.asarray(det.best_test_probs, dtype=np.float32).ravel()))


def ours(m, ds):
    sys.path[:0] = [HERE, os.path.join(HERE, '..', 'src')]
    import numpy as np
    from common import load, model
    from features import simple_undirected, t0
    from run_v3_experiments import compute_Score_undirected, extract_Score_from_cached
    z = load(ds); y = z['y'].astype(int); X = z['x']; n = len(y); tr, va, te = (z[k][:, 0].astype(bool) for k in ('train', 'val', 'test'))
    ref, names = extract_Score_from_cached(ds)
    st = time.perf_counter()
    A = simple_undirected(z['src'], z['dst'], n); c = t0(z, n); S = compute_Score_undirected(A)
    c.update(zip(('deg_und', 'nb_deg_mean', 'nb_deg_max', 'nb_deg_min', 'nb_deg_std', 'pagerank'), S.T))
    S = np.column_stack([c[k] for k in names]); t1 = time.perf_counter()
    same = bool(np.allclose(S, ref, rtol=1e-4, atol=1e-6, equal_nan=True))
    t2 = time.perf_counter()
    if m == 'U_core':
        M = np.hstack([S, X.astype(np.float64)]); M = M[:, ~np.isnan(M).all(0)]
        p = model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va]).predict_proba(M[te])[:, 1]
    else:
        import xgboost as xgb
        import relation_agg_check as R
        R.LMAX = 2
        M = np.hstack([S.astype(np.float32), X.astype(np.float32)] + R.layers(z['src'], z['dst'], n, X.astype(np.float32), 'mean')); M = M[:, ~np.isnan(M).all(0)]
        if m == 'U_core+N':
            p = model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va]).predict_proba(M[te])[:, 1]
            return dict(sec=t1 - st + time.perf_counter() - t2, sec_setup=t1 - st, device='cpu', features_match=same, auprc=ap(y[te], p))
        w = np.where(y[tr] == 0, 1.0, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        p = xgb.XGBClassifier(tree_method='hist').fit(M[tr], y[tr], sample_weight=w).predict_proba(M[te])[:, 1]
    return dict(sec=t1 - st + time.perf_counter() - t2, sec_setup=t1 - st, device='cpu', features_match=same, auprc=ap(y[te], p))


def tfm_feat(ds):
    import tempfile, numpy as np
    r = os.path.join(D, 'ext', 'TFM4GAD', 'TabPFN', 'tfm4gad'); sys.path.insert(0, r)
    from dataloader import load_data
    from augment import augment_node_features
    from misc import get_training_config, set_seed
    set_seed(0); conf = get_training_config(ds, config_path=os.path.join(r, 'icl.conf.yaml'))
    for k in ('pagerank', 'laplacian_pe'): conf['augmentation'][k]['cache_dir'] = tempfile.mkdtemp(prefix='tfm_', dir=SCR)
    g, x, *_ = load_data(ds, root=os.path.join(D, 'gadbench', 'files', 'datasets'), n_anomalies=0, feat_trans=conf.get('feat_trans', 'no'))
    st = time.perf_counter(); f = augment_node_features(g, x, conf['augmentation']).cpu().numpy(); t = time.perf_counter() - st
    old = np.load(os.path.join(D, 'ext', 'tfm_feat', ds + '.npy'))   # eigenvector signs are arbitrary, so magnitudes are compared
    return dict(sec=t, features_shape=list(f.shape), features_match=bool(f.shape == old.shape and np.allclose(np.abs(f), np.abs(old), rtol=1e-3, atol=1e-4, equal_nan=True)))


def tfm(ds):
    import random, numpy as np, torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    F = np.load(os.path.join(D, 'ext', 'tfm_feat', ds + '.npy')); z = np.load(os.path.join(D, 'npz', ds + '.npz')); y = z['y'].astype(int).ravel()
    tr, te = z['train'][:, 0].astype(bool), z['test'][:, 0].astype(bool)
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0); st = time.perf_counter()
    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5, model_path=os.path.join(D, 'ext', 'ckpts', 'tabpfn-v2.5-classifier-v2.5_default.ckpt'), device='cuda:0')
    clf.fit(F[tr], y[tr]); Xt = F[te]; p = np.concatenate([clf.predict_proba(Xt[i:i + 2048])[:, 1] for i in range(0, len(Xt), 2048)])
    return dict(sec=time.perf_counter() - st, device='cuda', auprc=ap(y[te], p))


def consis(ds):
    r = os.path.join(D, 'ext', 'ConsisGAD_run'); os.chdir(r); sys.path.insert(0, r)
    import torch, run_split as S
    a = S.M.get_config(os.path.join('config', ds + '.yml')); a['device'] = torch.device('cuda:0'); a['store-model'] = False
    st = time.perf_counter(); q = S.run(a, 0, os.path.join(SCR, f'ConsisGAD_{ds}.npy'))
    return dict(sec=time.perf_counter() - st, device='cuda', auprc=q['test_auprc'])


def dga(ds):
    import numpy as np
    s = {'yelp': 'yelpchi'}.get(ds, ds); r = os.path.join(D, 'ext', 'DGA-GNN_run', 'code'); os.chdir(r); sys.path.insert(0, r)
    os.environ.update(P14_SCORES=SCR, WANDB_MODE='disabled')
    sys.argv = ['train.py', '--config-name', s, 'split=0', 'mode=fully', 'hydra.job.chdir=False', f'hydra.run.dir=../../_hydra/timing_{s}']
    st = time.perf_counter()
    try: runpy.run_path('train.py', run_name='__main__')
    except SystemExit as e:
        if e.code: raise
    t = time.perf_counter() - st; z = np.load(os.path.join(D, 'npz', ds + '.npz'))
    return dict(sec=t, device='cuda', auprc=ap(z['y'][z['test'][:, 0].astype(bool)], np.load(os.path.join(SCR, 'dga_fully', s, 'DGAGNN_t0.npy'))))


def child(m, ds, out):
    f = {'TFM_features': tfm_feat, 'TFM4GAD': tfm, 'ConsisGAD': consis, 'DGAGNN': dga}
    r = f[m](ds) if m in f else (ours(m, ds) if m in OURS else gad(m, ds))
    if 'torch' in sys.modules:
        import torch
        if torch.cuda.is_available(): r['gpu_peak_gb'] = torch.cuda.max_memory_allocated() / 2**30
    json.dump(r, open(out, 'w'))


def tree_rss(p):
    import psutil
    s = 0
    try:
        for q in [p] + p.children(recursive=True):
            try: s += q.memory_info().rss
            except psutil.Error: pass
    except psutil.Error: pass
    return s


def launch(m, ds):
    import psutil
    py = os.path.join(D, 'venv_tfm' if m == 'TFM4GAD' else 'venv_gad', 'Scripts', 'python.exe'); tmp = os.path.join(SCR, f'{ds}_{m}.json')
    if os.path.exists(tmp): os.remove(tmp)
    log = open(os.path.join(D, 'logs', f'timing_{ds}_{m}.log'), 'w', encoding='utf-8')
    st = time.time(); h = subprocess.Popen([py, os.path.abspath(__file__), '--child', m, ds, tmp], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    p = psutil.Process(h.pid); peak = 0; other = []
    while h.poll() is None:
        peak = max(peak, tree_rss(p)); time.sleep(0.5)
        if time.time() - st > CAP:
            for q in p.children(recursive=True) + [p]: q.kill()
            h.wait(); return dict(status='OOT', sec=CAP)
    r = json.load(open(tmp)) if os.path.exists(tmp) else dict(status='error', rc=h.returncode)
    r.setdefault('status', 'ok'); r.update(process_sec=time.time() - st, ram_peak_gb=peak / 2**30)
    return r


def main():
    import psutil
    os.makedirs(OUT, exist_ok=True); os.makedirs(SCR, exist_ok=True)
    jobs = [tuple(sys.argv[2].split(':'))] if '--only' in sys.argv else JOBS
    for m, ds in jobs:
        path = os.path.join(OUT, f'{ds}_{m}.json')
        if os.path.exists(path): continue
        r = dict(cpu_before=psutil.cpu_percent(3))
        if m == 'TFM4GAD': r['features'] = launch('TFM_features', ds)
        r.update(launch(m, ds)); r.update(model=m, dataset=ds, started=time.strftime('%Y-%m-%d %H:%M'))
        if r['status'] != 'error': json.dump(r, open(path, 'w'), indent=1)
        print(json.dumps(r), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    child(*sys.argv[2:5]) if '--child' in sys.argv else main()

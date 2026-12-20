"""Test evaluation of the primitive set chosen without the labels of each development dataset (fixed learner)."""
import os, sys, json
import numpy as np
from sklearn.metrics import average_precision_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from common import load, model, DATA
import v3_summary as V


class R:
    FEAT2 = os.path.join(DATA, 'feat2'); FEAT3 = os.path.join(DATA, 'feat3'); SC_V3 = os.path.join(DATA, 'scores', 'v3')
    model = staticmethod(model)

    @staticmethod
    def extract_Score_from_cached(ds):
        f = np.load(os.path.join(R.FEAT2, ds + '.npz'), allow_pickle=True)
        nm = [str(x) for x in f['S_names']]
        ok = lambda n: n in ('deg_in', 'deg_out', 'deg_und', 'wdeg_in', 'wdeg_out', 'nb_deg_mean', 'nb_deg_max', 'nb_deg_min',
                             'nb_deg_std', 'pagerank') or n.startswith('deg_in_') or n.startswith('deg_out_')
        idx = [i for i, n in enumerate(nm) if ok(n)]
        return f['S'][:, idx].astype(np.float64), [nm[i] for i in idx]

OUT = os.path.join(HERE, '..', 'results_v3')
L = json.load(open(os.path.join(OUT, 'lodo_val.json')))['dual_0.5_5']['folds']
res = {}
for ds, fold in L.items():
    chosen = fold['chosen']
    extra = [p for p in chosen.split('+') if p not in ('P1_deg', 'P2_nbdeg', 'P3_pagerank')]
    res[ds] = dict(chosen=chosen)
    if not extra:
        res[ds]['same_as_core'] = True
        continue
    assert extra == ['P4_kcore'], extra
    d = load(ds); y = d['y']
    X = d['x'].astype(np.float64)
    S_core, _ = R.extract_Score_from_cached(ds)
    f = np.load(os.path.join(R.FEAT2, ds + '.npz'), allow_pickle=True)
    names = [str(x) for x in f['S_names']]
    kc = f['S'][:, [names.index('kcore')]].astype(np.float64)
    N = np.load(os.path.join(R.FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)
    ds_dir = os.path.join(R.SC_V3, ds)
    inputs = {'hgb_U_lodo': np.hstack([S_core, kc, X]), 'hgb_U_lodo+N': np.hstack([S_core, kc, X, N])}
    for stem, M in inputs.items():
        M = M[:, ~np.isnan(M).all(0)]
        cache = {}
        for t in range(10):
            out = os.path.join(ds_dir, f'{stem}_t{t}.npy')
            tr, va, te = d['train'][:, t], d['val'][:, t], d['test'][:, t]
            key = (tr.tobytes(), va.tobytes(), te.tobytes())
            if key not in cache:
                if os.path.exists(out):
                    cache[key] = np.load(out)
                else:
                    m = R.model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va])
                    cache[key] = m.predict_proba(M[te])[:, 1].astype(np.float32)
            if not os.path.exists(out):
                np.save(out, cache[key])
    specs = {'U_core': ('v3', 'hgb_U_core'), 'U_core+N': ('v3', 'hgb_U_core+N'),
             'U_lodo': ('v3', 'hgb_U_lodo'), 'U_lodo+N': ('v3', 'hgb_U_lodo+N')}
    ev = V.paired_boot_eval(ds, d, V.load_blocks(ds, 'rcm200'), specs,
                            [('U_lodo', 'U_core'), ('U_lodo+N', 'U_core+N')], 10, compute_auroc=False)
    res[ds].update(table={k: v['auprc'] for k, v in ev['table'].items()}, diff=ev['diff'])
    print(ds, {k: round(v['auprc'], 4) for k, v in ev['table'].items()},
          {k: (round(v['d_auprc'], 4), [round(a, 4) for a in v['d_auprc_ci']], v['label']) for k, v in ev['diff'].items()}, flush=True)
json.dump(res, open(os.path.join(OUT, 'lodo_test.json'), 'w'), indent=1)

"""Validation AUPRC of the locked S_core columns (Step 3 without deg_tot) on the 8 development datasets."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
import sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from common import load
from prune_loop import eval_val_test, FEAT2, FEAT3, DEV_SETS, OUT_DIR


def work(ds):
    d = load(ds)
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    X = d['x'].astype(np.float64)
    S = f['S'].astype(np.float64)
    names = [str(x) for x in f['S_names']]
    cols = json.load(open(os.path.join(OUT_DIR, 'hgb_v3_%s.json' % ds)))['score_cols']
    Ss = S[:, [names.index(c) for c in cols]]
    N = np.load(os.path.join(FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)
    vx = eval_val_test(np.hstack([Ss, X]), d)[0]
    vxn = eval_val_test(np.hstack([Ss, X, N]), d)[0]
    vf = eval_val_test(Ss, d)[0]
    return ds, dict(n_cols=len(cols), val_X=vx, val_XN=vxn, val_floor=vf)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=8) as ex:
        per = dict(ex.map(work, DEV_SETS))
    out = dict(per_ds=per, avg_cols=float(np.mean([v['n_cols'] for v in per.values()])),
               **{'mean_' + k: float(np.mean([v[k] for v in per.values()])) for k in ('val_X', 'val_XN', 'val_floor')})
    json.dump(out, open(os.path.join(OUT_DIR, 'score_val_dev8.json'), 'w'), indent=1)
    print({k: v for k, v in out.items() if k != 'per_ds'})

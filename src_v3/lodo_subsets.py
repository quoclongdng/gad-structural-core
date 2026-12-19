"""Validation-only sweep of all 63 primitive subsets on the 8 development datasets (no test numbers stored)."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
import sys, json, itertools, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from common import load
from prune_loop import eval_val_test, partition_S_primitives, FEAT2, FEAT3, DEV_SETS, OUT_DIR, PRIMS_ALL

SUBSETS = [c for k in range(1, 7) for c in itertools.combinations(PRIMS_ALL, k)]


def work(ds):
    d = load(ds)
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    X = d['x'].astype(np.float64); S = f['S'].astype(np.float64)
    names = [str(x) for x in f['S_names']]
    N = np.load(os.path.join(FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)
    prims = partition_S_primitives(names)
    pi = float(np.mean([d['y'][d['val'][:, t]].mean() for t in range(10)]))
    out = {'pi_val': pi}
    for sub in SUBSETS:
        cols = [i for p in sub for (i, _) in prims[p]]
        Ss = S[:, cols]
        out['+'.join(sub)] = dict(n_cols=int((~np.isnan(Ss).all(0)).sum()),
                                  val_X=eval_val_test(np.hstack([Ss, X]), d)[0],
                                  val_XN=eval_val_test(np.hstack([Ss, X, N]), d)[0],
                                  val_floor=eval_val_test(Ss, d)[0])
    print(ds, 'done', flush=True)
    return ds, out


if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = dict(ex.map(work, DEV_SETS))
    json.dump(res, open(os.path.join(OUT_DIR, 'subsets63_val.json'), 'w'), indent=1)
    print('saved', time.time() - t0, flush=True)

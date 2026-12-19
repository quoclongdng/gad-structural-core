"""Fast parallel validation-only iterative feature pruning loop for Paper 14 (v3).
Uses ProcessPoolExecutor across datasets with OMP_NUM_THREADS=2 so all 10 splits run in ~60s.
Never modifies existing files in src or code/results."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, model, DATA

FEAT2 = os.path.join(DATA, 'feat2')
FEAT3 = os.path.join(DATA, 'feat3')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
os.makedirs(OUT_DIR, exist_ok=True)

DEV_SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions']
MONOTONE_COLS = {'log_deg_in', 'log_deg_out', 'log_deg_tot', 'log_hop2_sampled', 'log_pagerank', 'deg_rank_pct'}
MASK_COLS = {'unlabelled', 'nb_frac_unlabelled'}
PRIMS_ALL = ['P1_deg', 'P2_nbdeg', 'P3_pagerank', 'P4_kcore', 'P5_clustering', 'P6_hop2']


def partition_S_primitives(s_names):
    prims = {k: [] for k in PRIMS_ALL}
    for idx, nm in enumerate(s_names):
        if nm in MONOTONE_COLS:
            continue
        if nm in ('deg_in', 'deg_out', 'deg_tot', 'deg_und', 'wdeg_in', 'wdeg_out') or nm.startswith('deg_in_') or nm.startswith('deg_out_'):
            prims['P1_deg'].append((idx, nm))
        elif nm.startswith('nb_deg_'):
            prims['P2_nbdeg'].append((idx, nm))
        elif nm == 'pagerank':
            prims['P3_pagerank'].append((idx, nm))
        elif nm == 'kcore':
            prims['P4_kcore'].append((idx, nm))
        elif nm == 'clustering':
            prims['P5_clustering'].append((idx, nm))
        elif nm == 'hop2_sampled':
            prims['P6_hop2'].append((idx, nm))
        else:
            raise ValueError(f'Unmapped S column: {nm}')
    return prims


def eval_val_test(M, d, T=10):
    y = d['y']
    M = M[:, ~np.isnan(M).all(0)]
    cache = {}
    val_aps, test_aps = [], []
    for t in range(T):
        tr, va, te = d['train'][:, t], d['val'][:, t], d['test'][:, t]
        key = (tr.tobytes(), va.tobytes())
        if key not in cache:
            m = model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va])
            p_va = m.predict_proba(M[va])[:, 1]
            p_te = m.predict_proba(M[te])[:, 1]
            cache[key] = (
                float(average_precision_score(y[va], p_va)),
                float(average_precision_score(y[te], p_te)),
            )
        va_ap, te_ap = cache[key]
        val_aps.append(va_ap)
        test_aps.append(te_ap)
    return float(np.mean(val_aps)), float(np.mean(test_aps)), int(M.shape[1])


def worker_stage_and_fine(ds):
    d = load(ds)
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    X = d['x'].astype(np.float64)
    S = f['S'].astype(np.float64)
    C = f['C'].astype(np.float64)
    s_names = [str(x) for x in f['S_names']]
    c_names = [str(x) for x in f['C_names']]
    N = np.load(os.path.join(FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)

    s_clean_idx = [i for i, nm in enumerate(s_names) if nm not in MONOTONE_COLS]
    c_clean_idx = [i for i, nm in enumerate(c_names) if nm not in MASK_COLS]
    S_clean = S[:, s_clean_idx]
    C_clean = C[:, c_clean_idx]

    st = {}
    for st_name, extra in [
        ('Full_SC', np.hstack([S, C])),
        ('Clean_SC_noMask_noMono', np.hstack([S_clean, C_clean])),
        ('Clean_S_only', S_clean),
        ('Attributes_only', None),
    ]:
        if extra is None:
            va_x, te_x, _ = eval_val_test(X, d)
            va_xn, te_xn, _ = eval_val_test(np.hstack([X, N]), d)
            st[st_name] = dict(n_feat=0, val_X=va_x, test_X=te_x, val_XN=va_xn, test_XN=te_xn, val_floor=None, test_floor=None)
        else:
            n_eff = int((~np.isnan(extra).all(0)).sum())
            va_x, te_x, _ = eval_val_test(np.hstack([extra, X]), d)
            va_xn, te_xn, _ = eval_val_test(np.hstack([extra, X, N]), d)
            va_fl, te_fl, _ = eval_val_test(extra, d)
            st[st_name] = dict(n_feat=n_eff, val_X=va_x, test_X=te_x, val_XN=va_xn, test_XN=te_xn, val_floor=va_fl, test_floor=te_fl)

    # Also evaluate fine compact structural subsets
    fine_defs = {
        'S_P1toP5_noHop2': lambda nm: (nm not in MONOTONE_COLS) and (nm != 'hop2_sampled'),
        'S_P1toP4_fast_OE': lambda nm: (nm in ('deg_in', 'deg_out', 'deg_tot', 'deg_und', 'wdeg_in', 'wdeg_out', 'nb_deg_mean', 'nb_deg_max', 'nb_deg_min', 'nb_deg_std', 'pagerank', 'kcore')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
        'S_core6_minimal': lambda nm: (nm in ('deg_in', 'deg_out', 'nb_deg_mean', 'nb_deg_max', 'pagerank', 'kcore')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
        'S_core7_with_clust': lambda nm: (nm in ('deg_in', 'deg_out', 'nb_deg_mean', 'nb_deg_max', 'pagerank', 'kcore', 'clustering')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
        'S_core5_no_kcore': lambda nm: (nm in ('deg_in', 'deg_out', 'nb_deg_mean', 'nb_deg_max', 'pagerank')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
        'S_core5_und_kcore': lambda nm: (nm in ('deg_und', 'nb_deg_mean', 'nb_deg_max', 'pagerank', 'kcore')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
        'S_deg_pagerank_2col': lambda nm: (nm in ('deg_und', 'pagerank')) or nm.startswith('deg_in_') or nm.startswith('deg_out_'),
    }
    fine = {}
    for vname, fn in fine_defs.items():
        cols = [i for i, nm in enumerate(s_names) if fn(nm)]
        S_sub = S[:, cols]
        n_eff = int((~np.isnan(S_sub).all(0)).sum())
        va_x, te_x, _ = eval_val_test(np.hstack([S_sub, X]), d)
        va_xn, te_xn, _ = eval_val_test(np.hstack([S_sub, X, N]), d)
        va_fl, te_fl, _ = eval_val_test(S_sub, d)
        fine[vname] = dict(n_cols=n_eff, col_names=[s_names[i] for i in cols], val_X=va_x, test_X=te_x, val_XN=va_xn, test_XN=te_xn, val_floor=va_fl, test_floor=te_fl)

    return ds, st, fine


def worker_subset(args):
    ds, sub_prims, T_search = args
    d = load(ds)
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    X = d['x'].astype(np.float64)
    S = f['S'].astype(np.float64)
    s_names = [str(x) for x in f['S_names']]
    N = np.load(os.path.join(FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)
    prims = partition_S_primitives(s_names)
    cols = [idx for p in sub_prims for (idx, _) in prims[p]]
    S_sub = S[:, cols]
    n_eff = int((~np.isnan(S_sub).all(0)).sum())
    va_x, te_x, _ = eval_val_test(np.hstack([S_sub, X]), d, T=T_search)
    va_xn, te_xn, _ = eval_val_test(np.hstack([S_sub, X, N]), d, T=T_search)
    va_fl, te_fl, _ = eval_val_test(S_sub, d, T=T_search)
    return ds, dict(n_cols=n_eff, val_X=va_x, test_X=te_x, val_XN=va_xn, test_XN=te_xn, val_floor=va_fl, test_floor=te_fl)


def score_subset_parallel(ex, sub_prims, T_search=10):
    futs = [ex.submit(worker_subset, (ds, sub_prims, T_search)) for ds in DEV_SETS]
    per_ds = dict(f.result() for f in futs)
    mean_val_X = float(np.mean([per_ds[ds]['val_X'] for ds in DEV_SETS]))
    mean_val_XN = float(np.mean([per_ds[ds]['val_XN'] for ds in DEV_SETS]))
    mean_val_floor = float(np.mean([per_ds[ds]['val_floor'] for ds in DEV_SETS]))
    return dict(
        primitives=list(sub_prims),
        avg_cols=float(np.mean([per_ds[ds]['n_cols'] for ds in DEV_SETS])),
        mean_val_X=mean_val_X,
        mean_val_XN=mean_val_XN,
        mean_val_floor=mean_val_floor,
        mean_val_joint=0.5 * (mean_val_X + mean_val_XN),
        per_ds=per_ds,
    )


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        print('Running stage & fine-variant validation sweep across 8 datasets in parallel...', flush=True)
        res_list = list(ex.map(worker_stage_and_fine, DEV_SETS))

        stages = {}
        fine_variants = {}
        for ds, st, fine in res_list:
            for k, v in st.items():
                stages.setdefault(k, {})[ds] = v
            for k, v in fine.items():
                fine_variants.setdefault(k, {})[ds] = v

        print(f'\n=== STAGE SUMMARY (10 SPLITS, 8 DATASETS, {time.time() - t0:.1f}s) ===')
        for k, dmap in stages.items():
            mx = np.mean([dmap[ds]['val_X'] for ds in DEV_SETS])
            mxn = np.mean([dmap[ds]['val_XN'] for ds in DEV_SETS])
            mf = np.mean([dmap[ds]['val_floor'] for ds in DEV_SETS]) if dmap['reddit']['val_floor'] is not None else 0.0
            nf = np.mean([dmap[ds]['n_feat'] for ds in DEV_SETS])
            print(f'{k:26s} | avg_cols={nf:5.1f} | val_X={mx:.5f} | val_XN={mxn:.5f} | val_floor={mf:.5f}', flush=True)

        print('\n=== FINE STRUCTURAL VARIANTS (10 SPLITS, 8 DATASETS) ===')
        fine_summary = {}
        for k, dmap in fine_variants.items():
            mx = float(np.mean([dmap[ds]['val_X'] for ds in DEV_SETS]))
            mxn = float(np.mean([dmap[ds]['val_XN'] for ds in DEV_SETS]))
            mf = float(np.mean([dmap[ds]['val_floor'] for ds in DEV_SETS]))
            nf = float(np.mean([dmap[ds]['n_cols'] for ds in DEV_SETS]))
            fine_summary[k] = dict(avg_cols=nf, mean_val_X=mx, mean_val_XN=mxn, mean_val_floor=mf, mean_val_joint=0.5 * (mx + mxn), per_ds=dmap)
            print(f'{k:26s} | avg_cols={nf:5.1f} | val_X={mx:.5f} | val_XN={mxn:.5f} | val_floor={mf:.5f} | joint={0.5*(mx+mxn):.5f}', flush=True)

        print('\n=== ITERATIVE BACKWARD ELIMINATION OVER 6 PRIMITIVES ===', flush=True)
        # Use T_search=3 for inner candidate ranking, then T=10 for the winning step at each k!
        active = list(PRIMS_ALL)
        history = []
        ev0 = score_subset_parallel(ex, active, T_search=10)
        history.append(dict(step=0, dropped=None, **ev0))
        print(f"Step 0 (6 prims, avg {ev0['avg_cols']:.1f} cols): val_X={ev0['mean_val_X']:.5f}, val_XN={ev0['mean_val_XN']:.5f}, val_floor={ev0['mean_val_floor']:.5f}", flush=True)

        step = 0
        while len(active) > 1:
            step += 1
            cands = []
            for p in active:
                rem = [q for q in active if q != p]
                ev3 = score_subset_parallel(ex, rem, T_search=3)
                cands.append((p, ev3))
                print(f"  [Trial drop {p:14s}] (3-split val) joint={ev3['mean_val_joint']:.5f} (val_X={ev3['mean_val_X']:.5f}, val_XN={ev3['mean_val_XN']:.5f}, floor={ev3['mean_val_floor']:.5f})", flush=True)
            best_drop, _ = max(cands, key=lambda x: x[1]['mean_val_joint'])
            active = [q for q in active if q != best_drop]
            ev10 = score_subset_parallel(ex, active, T_search=10)
            history.append(dict(step=step, dropped=best_drop, **ev10))
            print(f"==> Step {step}: DROPPED {best_drop:14s} | Rem={active} | 10-split val_X={ev10['mean_val_X']:.5f}, val_XN={ev10['mean_val_XN']:.5f}, val_floor={ev10['mean_val_floor']:.5f}", flush=True)

    out_path = os.path.join(OUT_DIR, 'prune_loop_dev8.json')
    json.dump(dict(stages=stages, fine_variants=fine_summary, backward_history=history), open(out_path, 'w'), indent=1)
    print(f'\nAll done! Saved {out_path} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()

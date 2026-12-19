"""Parallel multi-process CPU XGBoost tuning across all 10 splits simultaneously for compact datasets (e.g. Tolokers).
Runs all 4 modes (xgb_AN, xgb_UcoreN, xgb_nw_AN, xgb_nw_UcoreN) on identical CPU hist device per dataset,
using 10 parallel worker processes x 2 threads each (utilizing 20 CPU cores while GPU runs early datasets)."""
import os, sys, json, time, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, DATA
from a2_tune import configs
from run_v3_experiments import extract_Score_from_cached, FEAT3, SC_V3, OUT_DIR


def tune_one_split(args):
    ds, t, nthread = args
    tune_dir = os.path.join(OUT_DIR, 'tune_v3')
    os.makedirs(tune_dir, exist_ok=True)
    ds_dir = os.path.join(SC_V3, ds)
    os.makedirs(ds_dir, exist_ok=True)
    jpath = os.path.join(tune_dir, f'{ds}_t{t}.json')
    if os.path.exists(jpath):
        return f'{ds} s={t} already exists'

    z = load(ds)
    y = z['y'].astype(int)
    X = z['x'].astype(np.float32)
    d_attr = X.shape[1]
    S_core, _ = extract_Score_from_cached(ds)
    S_core = S_core[:, ~np.isnan(S_core).all(0)].astype(np.float32)
    N = {a: np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'), mmap_mode='r') for a in ('mean', 'sum', 'max')}

    K = 30 if ds in ('tsocial', 'weibo', 'questions') else 100
    modes = [
        ('xgb_AN', 'AN', True),
        ('xgb_UcoreN', 'UcoreN', True),
        ('xgb_nw_AN', 'AN', False),
        ('xgb_nw_UcoreN', 'UcoreN', False),
    ]

    tr, va, te = z['train'][:, t].astype(bool), z['val'][:, t].astype(bool), z['test'][:, t].astype(bool)
    idx = np.flatnonzero(tr | va | te)
    ytr = y[tr].astype(np.float32)
    yva = y[va]
    yte = y[te]
    w_bal = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)).astype(np.float32)

    cf = configs(t, K)
    base_Ucore = np.hstack([S_core[idx], X[idx]])
    base_A = X[idx]
    loc = {m: mk[idx] for m, mk in (('tr', tr), ('va', va), ('te', te))}
    rec = dict(dataset=ds, split=t, K=K, device='cpu', threads=nthread)

    by_aggL = defaultdict(list)
    for i, c_raw in enumerate(cf):
        by_aggL[(c_raw['agg'], c_raw['num_layers'])].append((i, c_raw))

    val_scores = {stem: np.empty(K, dtype=np.float64) for stem, _, _ in modes}
    sec_tot = {stem: 0.0 for stem, _, _ in modes}

    for (agg, L), trial_list in by_aggL.items():
        N_slice = np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]
        for inp_kind, base_mat in (('AN', base_A), ('UcoreN', base_Ucore)):
            M_all = np.hstack([base_mat, N_slice])
            for stem, mk, use_weight in modes:
                if mk != inp_kind:
                    continue
                t_g0 = time.perf_counter()
                dtr = xgb.QuantileDMatrix(M_all[loc['tr']], label=ytr, weight=(w_bal if use_weight else None), nthread=nthread)
                dva = xgb.QuantileDMatrix(M_all[loc['va']], ref=dtr, nthread=nthread)
                for i, c_raw in trial_list:
                    c = dict(c_raw)
                    c.pop('num_layers'); c.pop('agg')
                    n_rounds = c.pop('n_estimators', 100)
                    params = {'tree_method': 'hist', 'device': 'cpu', 'nthread': nthread, 'objective': 'binary:logistic', 'seed': 0}
                    params.update(c)
                    bst = xgb.train(params, dtr, num_boost_round=n_rounds)
                    val_scores[stem][i] = float(average_precision_score(yva, bst.predict(dva)))
                sec_tot[stem] += time.perf_counter() - t_g0
                del dva, dtr
            del M_all
        del N_slice

    for stem, inp_kind, use_weight in modes:
        vs = val_scores[stem]
        bi = int(np.argmax(vs))
        c = dict(cf[bi])
        L = c.pop('num_layers'); agg = c.pop('agg'); n_rounds = c.pop('n_estimators', 100)
        N_slice = np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]
        base_mat = base_A if inp_kind == 'AN' else base_Ucore
        M_all = np.hstack([base_mat, N_slice])
        dtr = xgb.QuantileDMatrix(M_all[loc['tr']], label=ytr, weight=(w_bal if use_weight else None), nthread=nthread)
        dte = xgb.QuantileDMatrix(M_all[loc['te']], ref=dtr, nthread=nthread)
        params = {'tree_method': 'hist', 'device': 'cpu', 'nthread': nthread, 'objective': 'binary:logistic', 'seed': 0}
        params.update(c)
        bst = xgb.train(params, dtr, num_boost_round=n_rounds)
        ptest = bst.predict(dte).astype(np.float32)
        del dte, dtr, M_all, N_slice

        np.save(os.path.join(ds_dir, f'{stem}_t{t}.npy'), ptest)
        rec[stem] = dict(
            trials_done=K,
            seconds=round(sec_tot[stem], 2),
            best_trial=bi,
            best_config=cf[bi],
            val_auprc=float(vs[bi]),
            val_auprc_default=float(vs[0]),
            test_auprc=float(average_precision_score(yte, ptest)),
            test_auroc=float(roc_auc_score(yte, ptest)),
        )
    json.dump(rec, open(jpath, 'w'), indent=1)
    return f"[CPU Parallel] {ds} s={t} done | AN={rec['xgb_AN']['test_auprc']:.4f} | UcoreN={rec['xgb_UcoreN']['test_auprc']:.4f}"


def main():
    datasets = sys.argv[1:] or ['tolokers']
    for ds in datasets:
        t0 = time.perf_counter()
        print(f'Launching 10-way parallel CPU tuning for {ds}...', flush=True)
        with ProcessPoolExecutor(max_workers=10) as ex:
            for msg in ex.map(tune_one_split, [(ds, t, 2) for t in range(10)]):
                print(msg, flush=True)
        print(f'Completed {ds} in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()

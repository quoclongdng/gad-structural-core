"""Tuned XGBoost on the primitive set chosen without the labels of each development dataset (S_core + k-core) plus x and N.
Same search space, configurations, budget and device as the stored tuned runs of U_core+N."""
import os, sys, json, time, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from common import load
from a2_tune import configs
from run_v3_experiments import extract_Score_from_cached, FEAT2, FEAT3, SC_V3, OUT_DIR

SETS = ['weibo', 'yelp', 'elliptic', 'tfinance', 'tolokers']
MODES = [('xgb_UlodoN', True), ('xgb_nw_UlodoN', False)]
TUNE = os.path.join(OUT_DIR, 'tune_v3_lodo')


def one_split(args):
    ds, t, device, nthread = args
    os.makedirs(TUNE, exist_ok=True)
    jpath = os.path.join(TUNE, f'{ds}_t{t}.json')
    if os.path.exists(jpath):
        return f'{ds} s={t} exists'
    z = load(ds); y = z['y'].astype(int); X = z['x'].astype(np.float32); d_attr = X.shape[1]
    S_core, _ = extract_Score_from_cached(ds)
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    names = [str(x) for x in f['S_names']]
    S = np.hstack([S_core, f['S'][:, [names.index('kcore')]]])
    S = S[:, ~np.isnan(S).all(0)].astype(np.float32)
    N = {a: np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'), mmap_mode='r') for a in ('mean', 'sum', 'max')}
    K = 30 if ds in ('tsocial', 'weibo', 'questions') else 100
    tr, va, te = z['train'][:, t].astype(bool), z['val'][:, t].astype(bool), z['test'][:, t].astype(bool)
    idx = np.flatnonzero(tr | va | te)
    ytr = y[tr].astype(np.float32); yva = y[va]; yte = y[te]
    w_bal = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)).astype(np.float32)
    cf = configs(t, K)
    base = np.hstack([S[idx], X[idx]])
    loc = {m: mk[idx] for m, mk in (('tr', tr), ('va', va), ('te', te))}
    base_params = {'tree_method': 'hist', 'device': device, 'objective': 'binary:logistic', 'seed': 0}
    kw = {}
    if device != 'cuda':
        base_params['nthread'] = nthread
        kw = {'nthread': nthread}
    by = defaultdict(list)
    for i, c in enumerate(cf):
        by[(c['agg'], c['num_layers'])].append((i, c))
    vs = {s: np.empty(K) for s, _ in MODES}; sec = {s: 0.0 for s, _ in MODES}
    for (agg, L), trials in by.items():
        M = np.hstack([base, np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]])
        for stem, uw in MODES:
            t0 = time.perf_counter()
            dtr = xgb.QuantileDMatrix(M[loc['tr']], label=ytr, weight=(w_bal if uw else None), **kw)
            dva = xgb.QuantileDMatrix(M[loc['va']], ref=dtr, **kw)
            for i, c_raw in trials:
                c = dict(c_raw); c.pop('num_layers'); c.pop('agg'); nr = c.pop('n_estimators', 100)
                p = dict(base_params); p.update(c)
                vs[stem][i] = float(average_precision_score(yva, xgb.train(p, dtr, num_boost_round=nr).predict(dva)))
            sec[stem] += time.perf_counter() - t0
            del dva, dtr
        del M
    rec = dict(dataset=ds, split=t, K=K, device=device)
    for stem, uw in MODES:
        bi = int(np.argmax(vs[stem])); c = dict(cf[bi]); L = c.pop('num_layers'); agg = c.pop('agg'); nr = c.pop('n_estimators', 100)
        M = np.hstack([base, np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]])
        dtr = xgb.QuantileDMatrix(M[loc['tr']], label=ytr, weight=(w_bal if uw else None), **kw)
        dte = xgb.QuantileDMatrix(M[loc['te']], ref=dtr, **kw)
        p = dict(base_params); p.update(c)
        pt = xgb.train(p, dtr, num_boost_round=nr).predict(dte).astype(np.float32)
        np.save(os.path.join(SC_V3, ds, f'{stem}_t{t}.npy'), pt)
        rec[stem] = dict(seconds=round(sec[stem], 2), best_trial=bi, best_config=cf[bi], val_auprc=float(vs[stem][bi]),
                         test_auprc=float(average_precision_score(yte, pt)))
    json.dump(rec, open(jpath, 'w'), indent=1)
    return f"{ds} s={t} {device} | w={rec['xgb_UlodoN']['test_auprc']:.4f} | w1={rec['xgb_nw_UlodoN']['test_auprc']:.4f}"


def main():
    for ds in (sys.argv[1:] or SETS):
        dev = json.load(open(os.path.join(OUT_DIR, 'tune_v3', f'{ds}_t0.json')))['device']
        t0 = time.perf_counter()
        if dev == 'cuda':
            for t in range(10):
                print(one_split((ds, t, 'cuda', 0)), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=10) as ex:
                for msg in ex.map(one_split, [(ds, t, 'cpu', 2) for t in range(10)]):
                    print(msg, flush=True)
        print(f'{ds} done in {time.perf_counter() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

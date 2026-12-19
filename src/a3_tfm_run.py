"""TFM4GAD comparator, step 2 of 2: in-context inference as in the official main.py (fit TabPFN on all training nodes of the split,
predict test nodes in batches of 2048, seed 0), on features from a3_tfm_feat.py. Stores the score of every test node.
Run in the TabPFN environment.  python a3_tfm_run.py --mode semi|full --version v2.5|v2 --datasets reddit,weibo
  -> <GAD_DATA>/scores/tfm_<mode>_<version>/<dataset>/TFM4GAD_t<t>.npy and scores/tfm_runs.jsonl"""
import os, sys, json, time, argparse, random, traceback, numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
D = os.environ.get('GAD_DATA', 'data')
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='semi'); ap.add_argument('--version', default='v2.5'); ap.add_argument('--datasets'); ap.add_argument('--device', default='cuda:0')
ap.add_argument('--trials', type=int, default=10); args = ap.parse_args()
CK = os.path.join(D, 'ext', 'ckpts', 'tabpfn-v2.5-classifier-v2.5_default.ckpt' if args.version == 'v2.5' else 'tabpfn-v2-classifier.ckpt')
MV = ModelVersion.V2_5 if args.version == 'v2.5' else ModelVersion.V2; LOG = os.path.join(D, 'scores', 'tfm_runs.jsonl')
for ds in args.datasets.split(','):
    odir = os.path.join(D, 'scores', 'tfm_%s_%s' % (args.mode, args.version), ds); os.makedirs(odir, exist_ok=True)
    if os.path.exists(os.path.join(odir, 'TFM4GAD.FAILED')): continue
    F = np.load(os.path.join(D, 'ext', 'tfm_feat', ds + '.npy')); y = np.load(os.path.join(D, 'npz', ds + '.npz'))['y'].astype(int).ravel()
    m = np.load(os.path.join(D, 'npz_semi' if args.mode == 'semi' else 'npz', ds + '.npz')); done = {}
    for t in range(args.trials):
        out = os.path.join(odir, 'TFM4GAD_t%d.npy' % t)
        if os.path.exists(out): continue
        tr, te = m['train'][:, t].astype(bool), m['test'][:, t].astype(bool); key = (tr.tobytes(), te.tobytes()); rec = dict(model='TFM4GAD', version=args.version, mode=args.mode, dataset=ds, trial=t, n_train=int(tr.sum()))
        if key in done: np.save(out, np.load(done[key])); continue
        try:
            random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); st = time.time()
            clf = TabPFNClassifier.create_default_for_version(MV, model_path=CK, device=args.device); clf.fit(F[tr], y[tr]); Xt = F[te]; p = np.zeros(len(Xt), np.float32)
            for i in range(0, len(Xt), 2048): p[i:i + 2048] = clf.predict_proba(Xt[i:i + 2048])[:, 1]
            np.save(out, p); done[key] = out
            rec.update(status='ok', auroc=float(roc_auc_score(y[te], p)), auprc=float(average_precision_score(y[te], p)), sec=time.time() - st, peak_gb=torch.cuda.max_memory_allocated() / 2**30); del clf
        except Exception as e:
            msg = str(e)[:400]; rec.update(status='OOM' if 'out of memory' in msg.lower() else 'ERROR', error=msg, tb=traceback.format_exc()[-800:])
            open(os.path.join(odir, 'TFM4GAD.FAILED'), 'w').write(rec['status'] + ' ' + msg)
        open(LOG, 'a').write(json.dumps(rec) + '\n'); print(ds, t, rec['status'], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k in ('auroc', 'auprc', 'sec', 'peak_gb', 'error', 'n_train')}, flush=True)
        if rec['status'] != 'ok': break

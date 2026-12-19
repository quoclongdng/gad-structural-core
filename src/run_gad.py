"""Re-run GADBench models (repository code and default hyperparameters, minimally patched) and STORE the score of every test node.
Run in the GADBench environment; any working directory. The loop reproduces benchmark.py: seed 3407+10t, split column t (fully-supervised).
  python run_gad.py --models MLP,GCN --datasets reddit,weibo [--device cuda] [--cap_h 6] [--semi 1]"""
import os, sys, json, time, argparse, traceback
import numpy as np
D = os.environ.get('GAD_DATA', 'data')
sys.path.insert(0, os.path.join(D, 'gadbench_code')); os.chdir(os.path.join(D, 'gadbench_code'))
import torch, dgl
import random, warnings
warnings.filterwarnings('ignore')
from utils import model_detector_dict, Dataset

def set_seed(seed=3407):  # copied verbatim from benchmark.py
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

from sklearn.metrics import roc_auc_score, average_precision_score
ap = argparse.ArgumentParser(); ap.add_argument('--models'); ap.add_argument('--datasets'); ap.add_argument('--trials', type=int, default=10)
ap.add_argument('--semi', type=int, default=0); ap.add_argument('--device', default='cuda'); ap.add_argument('--cap_h', type=float, default=6.0); args = ap.parse_args()
TAG = 'gad_semi' if args.semi else 'gad'   # --semi 1: GADBench semi-supervised mask columns 10-19
OUT = os.path.join(D, 'scores', TAG); LOG = os.path.join(D, 'scores', TAG + '_runs.jsonl'); os.makedirs(OUT, exist_ok=True)

class NpzDataset:
    """Elliptic: rebuilt from npz following GADBench datasets/preprocess.ipynb (the repository does not ship the file)."""
    def __init__(self, name):
        z = np.load(os.path.join(D, 'npz', name + '.npz')); n = len(z['y'])
        g = dgl.graph((torch.tensor(z['src'], dtype=torch.int64), torch.tensor(z['dst'], dtype=torch.int64)), num_nodes=n)
        g.ndata['feature'] = torch.tensor(z['x']).float(); g.ndata['label'] = torch.tensor(z['y']).long()
        pad = lambda m: torch.cat([torch.tensor(m).bool(), torch.zeros(n, 10).bool()], 1)
        g.ndata['train_masks'] = pad(z['train']); g.ndata['val_masks'] = pad(z['val']); g.ndata['test_masks'] = pad(z['test'])
        self.name = name; self.graph = g
    split = Dataset.split

def load_data(name):
    return NpzDataset(name) if name == 'elliptic' else Dataset(name, prefix=os.path.join(D, 'gadbench', 'files', 'datasets') + os.sep)

seed_list = list(range(3407, 10000, 10))
for model in args.models.split(','):
    for ds in args.datasets.split(','):
        odir = os.path.join(OUT, ds); os.makedirs(odir, exist_ok=True)
        todo = [t for t in range(args.trials) if not os.path.exists(os.path.join(odir, '%s_t%d.npy' % (model, t)))]
        if not todo: continue
        if os.path.exists(os.path.join(odir, model + '.FAILED')): continue
        data = load_data(ds); t_start = time.time()
        train_config = {'device': args.device, 'epochs': 200, 'patience': 50, 'metric': 'AUPRC', 'inductive': False}
        model_config = {'model': model, 'lr': 0.01, 'drop_rate': 0}
        if ds == 'tsocial': model_config['h_feats'] = 16
        for t in todo:
            rec = dict(model=model, dataset=ds, trial=t, device=args.device)
            try:
                if args.device == 'cuda': torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                data.split(bool(args.semi), t); set_seed(seed_list[t]); train_config['seed'] = seed_list[t]
                det = model_detector_dict[model](train_config, dict(model_config), data); st = time.time()
                ts = det.train(); p = np.asarray(det.best_test_probs, dtype=np.float32).ravel()
                y = data.graph.ndata['label'][data.graph.ndata['test_mask'].bool()].cpu().numpy()
                assert len(p) == len(y), (len(p), len(y))
                np.save(os.path.join(odir, '%s_t%d.npy' % (model, t)), p)
                rec.update(status='ok', auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                           auroc_repo=float(ts['AUROC']), auprc_repo=float(ts['AUPRC']), sec=time.time() - st,
                           peak_gb=(torch.cuda.max_memory_allocated() / 2**30 if args.device == 'cuda' else None))
                del det
            except Exception as e:
                msg = str(e)[:300]; oom = 'out of memory' in msg.lower() or isinstance(e, MemoryError)
                rec.update(status='OOM' if oom else 'ERROR', error=msg, tb=traceback.format_exc()[-600:])
                open(os.path.join(odir, model + '.FAILED'), 'w').write(rec['status'] + ' ' + args.device + ' ' + msg)
            if rec['status'] == 'ok' and time.time() - t_start > args.cap_h * 3600 and t != todo[-1]:
                rec['note'] = 'OOT sau lan nay'; open(os.path.join(odir, model + '.FAILED'), 'w').write('OOT ' + args.device)
            open(LOG, 'a').write(json.dumps(rec) + '\n')
            print(model, ds, t, rec['status'], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k in ('auroc', 'auprc', 'sec', 'peak_gb', 'error')}, flush=True)
            if rec['status'] != 'ok' or 'note' in rec: break
        del data

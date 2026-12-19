"""Step 2b: minimal patch of the official ConsisGAD code (Xtra-Computing/ConsisGAD @ 36811c5)
so that it reads the GADBench splits and saves per-node test scores. The original clone stays untouched in ext/ConsisGAD; the patched copy
goes to ext/ConsisGAD_run and `git diff --no-index` of the two is written to results/b2_consisgad.diff.
Changes (nothing else is touched: model, losses, augmentation, epoch selection on validation AUROC, hyperparameters):
  1. data: amazon/yelp = the multi-relation graphs from the original .mat files (node order, labels and features verified identical to
     GADBench); tfinance/tsocial = the GADBench graph files. Masks = GADBench column t (fully: t = 0..9, semi: 10 + t).
  2. the test loader keeps the test-mask order; the test scores at the epoch with the best validation AUROC are saved to
     <GAD_DATA>/scores/consisgad_<mode>/<set>/ConsisGAD_t<t>.npy.
  3. Windows: DataLoader num_workers 4 -> 0 (no effect on results); device index from the config replaced by cuda:0; store-model off.
  python b2_consisgad_patch.py   (then: cd ext/ConsisGAD_run && python run_split.py --set amazon --mode fully --split 0)"""
import os, shutil, subprocess, io
E = r'C:\gad_data\ext'; SRC = os.path.join(E, 'ConsisGAD'); DST = os.path.join(E, 'ConsisGAD_run')
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
if os.path.exists(DST): shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('.git', 'model-weights'))

LOADER = r'''

# ---- added for the GADBench protocol (this study) ----
GAD = r'C:\gad_data\gadbench\files\datasets'; MAT = r'C:\gad_data\ext\fraud_raw\x'
RELS = {'amazon': ('Amazon.mat', ['net_upu', 'net_usu', 'net_uvu']), 'yelp': ('YelpChi.mat', ['net_rur', 'net_rtr', 'net_rsr'])}


def get_dataset_gad(name):
    gg = load_graphs(os.path.join(GAD, name))[0][0]
    if name in RELS:
        import scipy.io as sio
        f, rels = RELS[name]; m = sio.loadmat(os.path.join(MAT, f)); data = {}
        for r in rels:
            a = m[r].tocoo(); data[('review' if name == 'yelp' else 'user', r, 'review' if name == 'yelp' else 'user')] = (torch.tensor(a.row).long(), torch.tensor(a.col).long())
        graph = dgl.heterograph(data, num_nodes_dict={('review' if name == 'yelp' else 'user'): gg.num_nodes()})
        x = torch.tensor(np.asarray(m['features'].todense()), dtype=torch.float32)
        assert torch.equal(x, gg.ndata['feature'].float()) and torch.equal(torch.tensor(m['label'].ravel()).long(), gg.ndata['label'].long())
        graph.ndata['feature'] = x
    else:
        graph = gg; graph.ndata['feature'] = graph.ndata['feature'].float()
    graph.ndata['label'] = gg.ndata['label'].long()
    for k in ('train_masks', 'val_masks', 'test_masks'): graph.ndata[k] = gg.ndata[k].bool()
    return graph


def get_index_loader_gad(name, batch_size, col, unlabel_ratio=1, shuffle_train=True):
    graph = get_dataset_gad(name)
    tr, va, te = (graph.ndata[k][:, col] for k in ('train_masks', 'val_masks', 'test_masks'))
    train_nids, valid_nids, test_nids = (torch.nonzero(m, as_tuple=True)[0].numpy() for m in (tr, va, te))
    for k in ('train_masks', 'val_masks', 'test_masks'): del graph.ndata[k]
    graph.ndata['train_mask'] = tr; graph.ndata['val_mask'] = va; graph.ndata['test_mask'] = te
    labeled_nids = train_nids; unlabeled_nids = np.concatenate([valid_nids, test_nids, train_nids])
    power = 10 if name == 'tfinance' else 16
    valid_loader = torch_dataloader(valid_nids, batch_size=2**power, shuffle=False, drop_last=False, num_workers=0)
    test_loader = torch_dataloader(test_nids, batch_size=2**power, shuffle=False, drop_last=False, num_workers=0)
    labeled_loader = torch_dataloader(labeled_nids, batch_size=batch_size, shuffle=shuffle_train, drop_last=True, num_workers=0)
    unlabeled_loader = torch_dataloader(unlabeled_nids, batch_size=batch_size * unlabel_ratio, shuffle=shuffle_train, drop_last=True, num_workers=0)
    return graph, labeled_loader, valid_loader, test_loader, unlabeled_loader
'''
p = os.path.join(DST, 'modules', 'data_loader.py'); io.open(p, 'a', encoding='utf-8').write(LOADER)
# 4. compatibility: scikit-plot 0.3.7 imports scipy.interp, removed in current SciPy; it is numpy.interp (only the KS metric uses it)
p = os.path.join(DST, 'modules', 'evaluation.py'); s = io.open(p, encoding='utf-8').read()
io.open(p, 'w', encoding='utf-8').write('import scipy as _sp, numpy as _np\nif not hasattr(_sp, "interp"): _sp.interp = _np.interp  # added (this study): SciPy compatibility\n' + s)

RUN = r'''"""Runner added for this study: one GADBench split of ConsisGAD; selection on validation AUROC exactly as main.run_model."""
import sys, os, time, json, argparse, numpy as np, torch, dgl
import torch.optim as optim
import main as M
from modules.data_loader import get_index_loader_gad
from modules.evaluation import eval_pred
from sklearn.metrics import average_precision_score, roc_auc_score
OUT = r'C:\gad_data\scores'

def run(args, col, path):
    M.args = args   # main.py reads a module-level `args` (set only under __main__ in the original)
    graph, label_loader, valid_loader, test_loader, unlabel_loader = get_index_loader_gad(args['data-set'], args['batch-size'], col, args['unlabel-ratio'], args['shuffle-train'])
    graph = graph.to(args['device']); args['node-in-dim'] = graph.ndata['feature'].shape[1]; args['node-out-dim'] = 2
    my_model = M.create_model(args, graph.etypes)
    optimizer = optim.Adam(my_model.parameters(), lr=args['lr'], weight_decay=0.0) if args['optim'] == 'adam' else optim.RMSprop(my_model.parameters(), lr=args['lr'], weight_decay=0.0)
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(args['num-layers'])
    attn_drop = M.SoftAttentionDrop(args).to(args['device'])
    ad_optim = optim.RMSprop(attn_drop.parameters(), lr=args['trainable-lr'], weight_decay=0.0) if args['trainable-optim'] == 'rmsprop' else optim.Adam(attn_drop.parameters(), lr=args['trainable-lr'], weight_decay=0.0)
    augmentor = (sampler, attn_drop, ad_optim); best_val = sys.float_info.min; best = None; be = -1
    for epoch in range(args['epochs']):
        M.UDA_train_epoch(epoch, my_model, M.nll_loss, graph, label_loader, unlabel_loader, optimizer, augmentor, args)
        vp, vt = M.get_model_pred(my_model, graph, valid_loader, sampler, args); v_roc = eval_pred(vp, vt)[0]
        if v_roc > best_val:
            best_val = v_roc; be = epoch; tp, tt = M.get_model_pred(my_model, graph, test_loader, sampler, args); best = (tp.cpu().numpy().astype(np.float32), tt.cpu().numpy())
    np.save(path, best[0]); return dict(best_epoch=be, val_auroc=float(best_val), test_auprc=float(average_precision_score(best[1], best[0])), test_auroc=float(roc_auc_score(best[1], best[0])))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--set'); ap.add_argument('--mode'); ap.add_argument('--split', type=int); a = ap.parse_args()
    args = M.get_config(os.path.join('config', a.set + '.yml')); args['device'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); args['store-model'] = False
    col = a.split if a.mode == 'fully' else 10 + a.split; d = os.path.join(OUT, 'consisgad_' + a.mode, a.set); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, 'ConsisGAD_t%d.npy' % a.split)
    if os.path.exists(path): sys.exit(0)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None; st = time.time()
    try: r = run(args, col, path); r['status'] = 'ok'
    except Exception as e: r = dict(status='error', error=repr(e)[:400])
    r.update(model='ConsisGAD', set=a.set, mode=a.mode, split=a.split, sec=time.time() - st, peak_gb=(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0)
    print(json.dumps(r), flush=True); open(os.path.join(OUT, 'b2_runs.jsonl'), 'a').write(json.dumps(r) + '\n')
'''
io.open(os.path.join(DST, 'run_split.py'), 'w', encoding='utf-8').write(RUN)
diff = subprocess.run(['git', 'diff', '--no-index', '--stat', '--patch', SRC, DST], capture_output=True, text=True, encoding='utf-8').stdout
io.open(os.path.join(RES, 'b2_consisgad.diff'), 'w', encoding='utf-8').write(diff); print('patched;', len(diff.splitlines()), 'diff lines')

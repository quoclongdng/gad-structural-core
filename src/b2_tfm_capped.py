"""TFM4GAD in the fully supervised protocol with the 2b cap of 6 hours per (model, dataset). Each dataset runs a3_tfm_run.py in its own process (it skips splits already saved); when the cap is reached the process is
stopped and the dataset is recorded as OOT with the number of splits saved.
  python b2_tfm_capped.py reddit weibo ...   (any Python; it calls the TFM environment)"""
import os, sys, json, time, subprocess
P = os.environ.get('GAD_DATA', 'data'); PY = os.path.join(P, 'venv_tfm', 'Scripts', 'python.exe'); HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(P, 'scores', 'b2_night.jsonl'); CAP = float(os.environ.get('B2_CAP_H', '6')) * 3600


def saved(ds): d = os.path.join(P, 'scores', 'tfm_full_v2.5', ds); return len([f for f in os.listdir(d) if f.endswith('.npy')]) if os.path.isdir(d) else 0


for ds in sys.argv[1:]:
    st = time.time(); lf = open(os.path.join(P, 'logs', 'a3_tfm_full_v25.log'), 'a')
    try:
        subprocess.run([PY, 'a3_tfm_run.py', '--mode', 'full', '--version', 'v2.5', '--datasets', ds], cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, timeout=CAP,
                       env=dict(os.environ, PYTHONIOENCODING='utf-8')); status = 'ok' if saved(ds) == 10 else 'incomplete'
    except subprocess.TimeoutExpired:
        status = 'OOT'
    r = dict(model='TFM4GAD-v2.5', set=ds, mode='fully', status=status, splits_saved=saved(ds), sec=round(time.time() - st, 1), cap_h=CAP / 3600)
    print(json.dumps(r), flush=True); open(LOG, 'a').write(json.dumps(r) + '\n')

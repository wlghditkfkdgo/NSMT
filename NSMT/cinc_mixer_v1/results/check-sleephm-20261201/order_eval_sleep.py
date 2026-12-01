"""Context-order evaluation on the Sleep-EDF SpkMixer suite (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Sleep-EDF
SpkMixer order test (가)"; no training). For every RESULT row of --suite with tag --tag (want folds 0-4, seed 42): the best-validation
checkpoint (model_state/checkpoint.pth) on the full test split of its fold,
  none     unshuffled; the recomputed test macro-F1 must equal the logged one (|d| <= 1e-6), else the script stops (exit 2)
  shuffle  the 15 context epochs of every test sample in a random order (rhythm_data.SleepPsdSet perm_seed: a fixed permutation per
           (perm_seed, sample)), the target epoch stays last; perm_seed 0, 1, 2, averaged.
The embedding and MLP act per token and the head reads only the last (target) token, so shuffling the input context = shuffling
what the token mixer (SpkMixer mixer / SF-de SSA) sees. d = macro-F1(shuffled) - macro-F1(unshuffled) in %p (negative = the model
relies on the context order). --out writes a JSON for summarize_sleepspk.py.
usage (from cinc_mixer_v1/): CUDA_VISIBLE_DEVICES=<g> python -B results/check-sleephm-20261201/order_eval_sleep.py --suite <suite> --tag <tag> --out <json>
"""
import argparse
import json
import math
import os
import sys

import torch

C = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, C)
os.chdir(C)
from spikingjelly.clock_driven import functional                 # noqa: E402
from load_model import LOAD_MODEL                               # noqa: E402
import rhythm_data as rd                                        # noqa: E402
import rhythm_eval as re_                                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--res_root', default=os.path.join(C, 'results'))
ap.add_argument('--out', required=True)
a = ap.parse_args()
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(a.res_root, a.suite, 'raw.txt')) if l.startswith('RESULT')]
rows = [r for r in rows if r['tag'] == a.tag]
folds = sorted(r['fold'] for r in rows)
if folds != ['0', '1', '2', '3', '4'] or any(r['seed'] != '42' for r in rows):
    sys.exit(f'STOP: folds {folds} / seeds {sorted(set(r["seed"] for r in rows))} for tag {a.tag} (want folds 0-4, seed 42)')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
res = []
for r in sorted(rows, key=lambda r: int(r['fold'])):
    cfg = torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu')
    args = argparse.Namespace(**cfg); args.device = dev
    if getattr(args, 'ctx_shuffle', False):
        sys.exit(f'STOP: {a.tag} fold {r["fold"]} was trained with ctx_shuffle (its test context is already shuffled)')
    model = LOAD_MODEL[args.model](args, True)
    model.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))
    model = model.to(dev).eval(); model.train_mode = 'testing'
    functional.reset_net(model)
    D = rd.build(args, int(args.seed))
    te = D['test']
    P, Y, _ = re_.predict(model, te, dev, bs=256)
    m0 = re_.metrics(P, Y, 'SLEEPEDF')[0]['macro_f1']
    if not (math.isfinite(m0) and abs(m0 - float(r['macro_f1'])) <= 1e-6):
        sys.exit(f'STOP: {a.tag} fold {r["fold"]}: recomputed macro-F1 {m0} != logged {r["macro_f1"]}')
    by = []
    for ps in (0, 1, 2):
        ds = rd.SleepPsdSet(te.z, te.ctx, te.y, te.idx, True, False, int(args.seed), perm_seed=ps)
        P, Y, _ = re_.predict(model, ds, dev, bs=256)
        by.append(re_.metrics(P, Y, 'SLEEPEDF')[0]['macro_f1'])
    d = 100 * (sum(by) / 3 - m0)
    out = dict(fold=r['fold'], seed=r['seed'], tag=r['tag'], macro_f1=m0, shuffled=by, d_pp=d)
    res.append(out)
    print(f'{a.tag} fold {r["fold"]}: macro-F1 {100 * m0:.2f} (logged {100 * float(r["macro_f1"]):.2f}) | context shuffled '
          + ' / '.join(f'{100 * x:.2f}' for x in by) + f' -> d {d:+.2f} %p', flush=True)
    del model
json.dump(dict(suite=a.suite, tag=a.tag, runs=res), open(a.out, 'w'), indent=1)
print('done', len(res))

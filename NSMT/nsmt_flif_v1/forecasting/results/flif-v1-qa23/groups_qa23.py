"""Per-run, per-parameter-group AdamW report of qa23 / E25 (registered report item; Codex AT P2-4), from each run's swa_result.json.

Usage: python -I -B groups_qa23.py <run worktree nsmt_flif_v1>  -> prints one tab-separated line per (run, group) and summaries.
No accuracy or test values are printed (only lr, weight decay, steps, never-updated tensors, decay factors, the ETT A0
batch-mean L1 recomputation check).
"""
import glob, json, os, sys
from fractions import Fraction as Fr

root = sys.argv[1]
fs = sorted(glob.glob(os.path.join(root, 'classification/log/flif-v1-mitbih-qa23swa/**/swa_result.json'), recursive=True)
            + glob.glob(os.path.join(root, 'forecasting/log/flif-v1-ett-qa23swa/**/swa_result.json'), recursive=True))
assert len(fs) == 30, len(fs)
print('task\tcond\tds\tpl\tseed\tK\tgroup\tn_params\tbase_lr\tlr\tweight_decay\tsteps\tstep_min\tstep_max\ttensors\tnever_updated\tnever_updated_names\tdecay_nominal\tdecay_real_min\tdecay_real_max')
wd10 = {}
l1 = []
for f in fs:
    j = json.load(open(f))
    for gi, g in enumerate(j['groups']):
        print('\t'.join(str(x) for x in (j['task'], j['cond'], j['ds'], j['pl'], j['seed'], j['K'], gi, g['n_params'], g['base_lr'], g['lr'], g['weight_decay'],
                                          g['steps'], g['step_min'], g['step_max'], g['tensors'], g['tensors_never_updated'],
                                          ','.join(g.get('never_updated_names', [])) or '-', g['decay_factor_nominal'], g['decay_factor_real_min'], g['decay_factor_real_max'])))
        if g['weight_decay'] == 10.0:
            wd10.setdefault(j['ds'], []).append((g['decay_factor_real_min'], j['cond'], j['pl'], j['seed'], g['steps']))
    if j['task'] == 'ett':
        a, b = j['A0_val_l1_recomputed_vs_stored']
        l1.append(abs(Fr(a) - Fr(b)))
print('# weight decay 10 groups (ETT head), decay factor (1 - lr x wd)^steps without the gradient term:')
for ds, v in sorted(wd10.items()):
    print(f'#   {ds}: min {min(v)[0]:.6f} ({min(v)[1:]}) max {max(v)[0]:.6f}, groups {len(v)}')
print(f'# ETT A0 batch-mean validation L1 recomputed vs stored: differ in {sum(x > 0 for x in l1)} / {len(l1)}, max |diff| {float(max(l1)):.6f} (report only; the gate uses the element-wise MAE)')

"""fcwhy_curves.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 forecasting analysis; ANALYSIS ONLY, no training): learning curves
of the same 48 'first chain' final runs as fcwhy_linear.py, read from their stdout lines
  'epoch E (lr=...) train L1 a val L1 b (best c @ e) ...'
Per run: epochs run, best epoch (0-based), validation L1 at epoch 0 and at the best epoch (gain of all later epochs over the first one),
train L1 at epoch 0 / best / last, validation L1 at the last epoch. Fails (exit 2) if a stdout is missing, duplicated or the parsed best
validation L1 differs from the RESULT row's val_loss_best (relative 1e-4).
usage (from cinc_mixer_v1/): python -B results/check-fcwhy-20261202/fcwhy_curves.py > results/check-fcwhy-20261202/fcwhy_curves.txt
"""
import glob
import json
import os
import re
import statistics as st
import sys

C = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(C, 'results')
J = json.load(open(os.path.join(R, 'flif-v1-ett-spkmux-retune', 'judge.json')))
FINAL = {'ETTh1': J['final_tags']['a']['ETTh1'], 'ETTm1': J['final_tags']['a']['ETTm1'],
         'ETTh2': 'spkmx_lif_muxlin_iand_lr0.0005_L1_pt16_wd0.1', 'ETTm2': 'spkmx_lif_muxlin_iand_lr0.0001_L1_pt16_mlp2_wd0.1'}
SUITES = ['flif-v1-ett-spkmux-retune', 'flif-v1-ett-spkmux-full16', 'flif-v1-ett-spkmux-ettune']
PAT = re.compile(r'^epoch (\d+) \(lr=([0-9.e+-]+)\) train L1 ([0-9.]+) val L1 ([0-9.]+)')
rows = {}
for s in SUITES:
    for l in open(os.path.join(R, s, 'raw.txt')):
        if l.startswith('RESULT'):
            r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
            if r.get('ds') in FINAL and r.get('tag') == FINAL[r['ds']]:
                k = (r['ds'], r['pl'], r['seed'])
                if k in rows:
                    sys.exit(f'STOP: duplicate row {k}')
                rows[k] = (s, r)
if len(rows) != 48:
    sys.exit(f'STOP: {len(rows)} rows (want 48)')
out = []
print('| dataset | H | seed | epochs run | best epoch | val L1 epoch 0 | best val L1 | later-epoch gain % | last val L1 | train L1 epoch 0 / best / last |')
print('|---|---|---|--:|--:|--:|--:|--:|--:|---|')
for (ds, pl, seed), (s, r) in sorted(rows.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), kv[0][2])):
    f = glob.glob(os.path.join(C, 'log', s, f'ett_{ds}_p{pl}_{r["tag"]}_seed{seed}_*.stdout'))
    if len(f) != 1:
        sys.exit(f'STOP: {ds} H{pl} seed {seed}: {len(f)} stdout files')
    ep = [m.groups() for m in (PAT.match(l) for l in open(f[0], errors='replace')) if m]
    tr = [float(e[2]) for e in ep]; va = [float(e[3]) for e in ep]
    b = min(range(len(va)), key=lambda i: va[i])
    if abs(va[b] - float(r['val_loss_best'])) > 1e-4 * float(r['val_loss_best']):
        sys.exit(f'STOP: {ds} H{pl} seed {seed}: parsed best val {va[b]} != logged {r["val_loss_best"]}')
    o = dict(ds=ds, pl=pl, seed=seed, epochs=len(ep), best=b, val0=va[0], val_best=va[b], gain=100 * (va[0] - va[b]) / va[0],
             val_last=va[-1], tr0=tr[0], tr_best=tr[b], tr_last=tr[-1])
    out.append(o)
    print(f'| {ds} | {pl} | {seed} | {o["epochs"]} | {b} | {va[0]:.4f} | {va[b]:.4f} | {o["gain"]:.2f} | {va[-1]:.4f} | '
          f'{tr[0]:.4f} / {tr[b]:.4f} / {tr[-1]:.4f} |')
print()
for ds in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'):
    o = [x for x in out if x['ds'] == ds]
    print(f'{ds}: best epoch median {st.median(x["best"] for x in o)} (range {min(x["best"] for x in o)}-{max(x["best"] for x in o)}), '
          f'later-epoch validation gain median {st.median(x["gain"] for x in o):.2f} % (range {min(x["gain"] for x in o):.2f}-{max(x["gain"] for x in o):.2f}), '
          f'train L1 drop best -> last median {st.median(100 * (x["tr_best"] - x["tr_last"]) / x["tr_best"] for x in o):.2f} %, '
          f'val L1 best -> last median {st.median(100 * (x["val_last"] - x["val_best"]) / x["val_best"] for x in o):+.2f} %, '
          f'train / val L1 at best median {st.median(x["tr_best"] for x in o):.4f} / {st.median(x["val_best"] for x in o):.4f}')
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fcwhy_curves.json'), 'w'), indent=1)

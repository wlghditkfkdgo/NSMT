# Independent recomputation of the qa35 time + memory ratios and labels (coordinator; written 2026-12-24 ~17:48 KST after the official
# attempt 1 had finished and after I had read its summary table). Reads only measurements.jsonl and the 24 worker files of the attempt;
# does not import qa35_efficiency.py. Rule (registered): S2 / B per repeat; 'lower' if every repeat <= 0.95, 'higher' if every repeat
# >= 1.05, else 'similar'. E1 S2 / S2q (primary), E2 S2 / F, E3 S2 / Q1.
# Also: the measurement order per repeat, idle checks, protocol values, worker file = jsonl result, batch hash / params constant.
# usage: python -I -B recompute_qa35_eff.py <attempt folder>
import json
import os
import sys

A = sys.argv[1]
MET = ['train_step_s', 'train_peak_bytes', 'infer_s', 'infer_peak_bytes']
REG = {'mitbih': dict(batch=512, x='03874bbf', y='934295dc', params={'F': 1083264, 'Q1': 1673088, 'S2': 1673088, 'S2q': 1673088}, lr=[0.01, 0.01]),
       'shd': dict(batch=32, x='21bd6273', y='efc129af', params={'F': 390144, 'Q1': 455680, 'S2': 455680, 'S2q': 455680}, lr=[0.001, 0.001])}
rows = [json.loads(ln) for ln in open(os.path.join(A, 'measurements.jsonl'))]
if len(rows) != 24:
    raise SystemExit(f'STOP: {len(rows)} rows')
V, order, probs = {}, [], []
for r in rows:
    t, m, i = r['task'], r['model'], r['repeat']
    if (t, m, i) in V:
        probs.append(f'duplicate {t} {m} {i}')
    w = json.load(open(os.path.join(A, 'workers', f'{t}_{m}_{i}.json')))
    res = r['result']
    for k in MET:
        if w[k] != res[k]:
            probs.append(f'{t} {m} {i}: worker {k} {w[k]} != jsonl {res[k]}')
    if not (r['before'] is True and r['after'] is True and r['rc'] == 0 and r['run'] is True and r['training_before'] == [] and r['training_after'] == []):
        probs.append(f'{t} {m} {i}: idle / rc / training check')
    g = REG[t]
    if (res['batch'], res['steps'], res['warmup'], res['params'], res['lr'], res['torch'], res['gpu']) != (
            g['batch'], 50, 10, g['params'][m], g['lr'], '1.12.0+cu113', 'NVIDIA RTX A6000'):
        probs.append(f'{t} {m} {i}: protocol {res["batch"], res["steps"], res["warmup"], res["params"], res["lr"]}')
    if not (res['x_sha256'].startswith(g['x']) and res['y_sha256'].startswith(g['y'])):
        probs.append(f'{t} {m} {i}: batch hash')
    if r['uuid_before'] != r['uuid_after'] or res['cuda_visible'] != r['uuid_before']:
        probs.append(f'{t} {m} {i}: uuid')
    V[(t, m, i)] = {k: res[k] for k in MET}
    order.append((t, m, i))
print('order per repeat:')
for i in range(3):
    print(f'  repeat {i}: ' + ' > '.join(f'{t}:{m}' for t, m, j in order if j == i))
print('problems:', probs if probs else 'none')
print()
print('| comparison | task | metric | S2 / B per repeat | label | S2 mean | B mean |')
print('|---|---|---|---|---|---|---|')
LAB = {}
for e, b in (('E1', 'S2q'), ('E2', 'F'), ('E3', 'Q1')):
    for t in ('mitbih', 'shd'):
        for k in MET:
            rs = [V[(t, 'S2', i)][k] / V[(t, b, i)][k] for i in range(3)]
            lab = 'lower' if all(x <= 0.95 for x in rs) else 'higher' if all(x >= 1.05 for x in rs) else 'similar'
            LAB[(e, t, k)] = lab
            ma = sum(V[(t, 'S2', i)][k] for i in range(3)) / 3
            mb = sum(V[(t, b, i)][k] for i in range(3)) / 3
            fmt = (lambda x: f'{x / 2**20:.1f} MiB') if 'bytes' in k else (lambda x: f'{1000 * x:.2f} ms')
            print(f'| {e} S2 / {b} | {t} | {k} | {" / ".join(f"{x:.4f}" for x in rs)} | {lab} | {fmt(ma)} | {fmt(mb)} |')
print()
for e in ('E1', 'E2', 'E3'):
    for t in ('mitbih', 'shd'):
        both = [kind for kind, a, b in (('training', 'train_step_s', 'train_peak_bytes'), ('inference', 'infer_s', 'infer_peak_bytes'))
                if LAB[(e, t, a)] == 'lower' and LAB[(e, t, b)] == 'lower']
        print(f'{e} {t}: time and memory both lower in: {", ".join(both) if both else "-"}')
print()
print('absolute values per model (mean of 3 repeats):')
for t in ('mitbih', 'shd'):
    for m in ('F', 'Q1', 'S2', 'S2q'):
        mm = {k: sum(V[(t, m, i)][k] for i in range(3)) / 3 for k in MET}
        print(f'  {t} {m}: train step {1000 * mm["train_step_s"]:.2f} ms, train peak {mm["train_peak_bytes"] / 2**20:.1f} MiB, '
              f'infer {1000 * mm["infer_s"]:.2f} ms, infer peak {mm["infer_peak_bytes"] / 2**20:.1f} MiB')

# Independent recomputation of the qa35 time + memory ratios and labels (coordinator), v2. v1 (recompute_qa35_eff_v1.py, kept) was written
# 2026-12-24 ~17:48 KST after the official attempt 1 had finished and after I had read its summary table. v2 (after Codex CB-14, 18:1x)
# makes the checks strict and fail-closed: worker file = jsonl result as a whole (canonical JSON, types included), the full registered
# batch sha256 (copied from the registered qa35_efficiency.py REG_BATCH text, not imported), shapes / dtypes, the registered
# measurement order of each repeat (registered, reversed, rotated by half), and STOP (exit 1) on any problem. v2 after Codex CB2 (CB2-03):
# also the fixed GPU (index 0, UUID GPU-ff4b2f8e-8d5e-9a52-e96f-58dad0cbf5e2 = the attempt's) in every row: uuid_before = uuid_after =
# cuda_visible = the fixed UUID and device_uuids = [it]; gpu (jsonl row) and gpu_index (result) = 0 as int (not bool); rc = 0 as int;
# steps / warmup / params / batch / threads / peak bytes and every shape element are int (not bool / float); the four metrics finite > 0. Reads only measurements.jsonl and the 24 worker files of the attempt;
# does not import qa35_efficiency.py. Rule (registered): S2 / B per repeat; 'lower' if every repeat <= 0.95, 'higher' if every repeat
# >= 1.05, else 'similar'. E1 S2 / S2q (primary), E2 S2 / F, E3 S2 / Q1.
# Also: the measurement order per repeat, idle checks, protocol values, worker file = jsonl result, batch hash / params constant.
# usage: python -I -B recompute_qa35_eff.py <attempt folder>
import json
import math
import os
import sys

UUID = 'GPU-ff4b2f8e-8d5e-9a52-e96f-58dad0cbf5e2'


def is_int(x):
    return type(x) is int

A = sys.argv[1]
MET = ['train_step_s', 'train_peak_bytes', 'infer_s', 'infer_peak_bytes']
REG = {'mitbih': dict(batch=512, x='03874bbf5ddca6b39e444907060245ed16954dca3615ddef7d0be3dc9e4cfb62', y='934295dc73a2cfe73b60c80580648803f482673586b7fb167b96eaecbce10a9d', xs=[512, 1, 187], ys=[512], params={'F': 1083264, 'Q1': 1673088, 'S2': 1673088, 'S2q': 1673088}, lr=[0.01, 0.01]),
       'shd': dict(batch=32, x='21bd62736efdc3394212cc64dc24041e7f1f946583c3fa9ec0d7387fc4864d27', y='efc129af201ec75a04987efea14501e891dc6c2f8ff0ac703b09bd1f7f2e4a17', xs=[32, 700, 100], ys=[32], params={'F': 390144, 'Q1': 455680, 'S2': 455680, 'S2q': 455680}, lr=[0.001, 0.001])}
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
    if json.dumps(w, sort_keys=True) != json.dumps(res, sort_keys=True):
        probs.append(f'{t} {m} {i}: worker file != jsonl result')
    if (res['task'], res['model'], res['repeat']) != (t, m, i) or type(res['repeat']) is not int:
        probs.append(f'{t} {m} {i}: result identity')
    if not all(is_int(res[k]) for k in ('train_peak_bytes', 'infer_peak_bytes', 'steps', 'warmup', 'params', 'batch', 'threads', 'gpu_index')) \
            or not all(is_int(x) for x in res['x_shape'] + res['y_shape']):
        probs.append(f'{t} {m} {i}: integer field types')
    if not (is_int(r['rc']) and r['rc'] == 0 and is_int(r['gpu']) and r['gpu'] == 0 and res['gpu_index'] == 0):
        probs.append(f'{t} {m} {i}: rc / gpu index')
    if not (r['uuid_before'] == r['uuid_after'] == res['cuda_visible'] == UUID and res.get('device_uuids') == [UUID]):
        probs.append(f'{t} {m} {i}: fixed UUID')
    if not all(type(res[k]) in (int, float) and not isinstance(res[k], bool) and math.isfinite(res[k]) and res[k] > 0 for k in MET):
        probs.append(f'{t} {m} {i}: metric not finite > 0')
    if not (r['before'] is True and r['after'] is True and r['rc'] == 0 and r['run'] is True and r['training_before'] == [] and r['training_after'] == []):
        probs.append(f'{t} {m} {i}: idle / rc / training check')
    g = REG[t]
    if (res['batch'], res['steps'], res['warmup'], res['params'], res['lr'], res['torch'], res['gpu']) != (
            g['batch'], 50, 10, g['params'][m], g['lr'], '1.12.0+cu113', 'NVIDIA RTX A6000'):
        probs.append(f'{t} {m} {i}: protocol {res["batch"], res["steps"], res["warmup"], res["params"], res["lr"]}')
    if (res['x_sha256'], res['y_sha256'], res['x_shape'], res['y_shape'], res['x_dtype'], res['y_dtype']) != (
            g['x'], g['y'], g['xs'], g['ys'], 'torch.float32', 'torch.int64'):
        probs.append(f'{t} {m} {i}: batch hash / shape / dtype')
    if r['uuid_before'] != r['uuid_after'] or res['cuda_visible'] != r['uuid_before']:
        probs.append(f'{t} {m} {i}: uuid')
    V[(t, m, i)] = {k: res[k] for k in MET}
    order.append((t, m, i))
o = [(t, m) for t in ('mitbih', 'shd') for m in ('F', 'Q1', 'S2', 'S2q')]
want = [o, o[::-1], o[4:] + o[:4]]
for i in range(3):
    if [(t, m) for t, m, j in order if j == i] != want[i]:
        probs.append(f'repeat {i}: order is not the registered one')
if [j for _, _, j in order] != [0] * 8 + [1] * 8 + [2] * 8:
    probs.append('repeats not in order 0, 1, 2')
if probs:
    raise SystemExit('STOP: ' + '; '.join(probs))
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

"""recheck_fcrest.py (2026-12-04, exp/f-lif-pop-v3; written after the driver ended, after summarize_fcrest.py ran). Independent recount
of K1 / K2 / K4 / energy from the 48 refit JSONs, refs_rest.json and the two raw.txt files (no code shared with summarize_fcrest.py);
also checks keep test MSE / MAE and syn_energy_uJ against the RESULT lines. usage (from cinc_mixer_v1/results/): python -B -I
check-fcrest-20261202/recheck_fcrest.py <path of cinc_mixer_v1/results>
"""
# independent recount of K1 / K2 / K4 / energy from the refit JSONs + refs (no shared code with summarize_fcrest.py)
import json, glob, re, sys, os, math
B = sys.argv[1]
refs = json.load(open(os.path.join(B, 'check-fcrest-20261202/refs_rest.json')))['models']
rows = {}
for f in glob.glob(os.path.join(B, 'check-fcrest-20261202/refit/*.json')):
    d = json.load(open(f)); rows[(d['ds'], str(d['pl']), str(d['seed']))] = d
assert len(rows) == 48, len(rows)
raw = {}
for fn in ('flif-v1-fc-rest-nsmt/raw.txt', 'flif-v1-fc-exchange-nsmt/raw.txt'):
    for l in open(os.path.join(B, fn)):
        if not l.startswith('RESULT'): continue
        g = dict(re.findall(r'(\w+)=(\S+)', l))
        raw.setdefault((g['ds'], g['pl'], g['seed'], g['tag']), []).append(g)
bad = 0
for k, d in rows.items():
    m = raw.get((k[0], k[1], k[2], d['tag']), [])
    if len(m) != 1: print('raw match', k, len(m)); bad += 1; continue
    if abs(float(m[0]['mse']) - d['arms']['keep']['test_mse']) > 5e-7 or abs(float(m[0]['mae']) - d['arms']['keep']['test_mae']) > 5e-7:
        print('keep mismatch', k); bad += 1
    if abs(float(m[0]['syn_energy_uJ']) - d['syn_energy_uJ']) > 1e-6: print('energy mismatch', k); bad += 1
S = json.load(open(os.path.join(B, 'check-fcrest-20261202/summary_fcrest.json')))
mean = lambda x: sum(x) / len(x)
out = {}
for ds in ('Weather', 'Electricity', 'Traffic', 'Exchange'):
    cells = {}
    for h in ('96', '192', '336', '720'):
        v = [rows[(ds, h, s)] for s in ('42', '7', '2026')]
        cells[h] = {arm: (mean([x['arms'][arm]['test_mse'] for x in v]), mean([x['arms'][arm]['test_mae'] for x in v])) for arm in ('keep', '3')}
        cells[h]['E'] = mean([x['syn_energy_uJ'] for x in v])
        cells[h]['r'] = [(100 * (x['arms']['3']['test_mse'] - x['arms']['keep']['test_mse']) / x['arms']['keep']['test_mse'],
                          100 * (x['arms']['3']['test_mae'] - x['arms']['keep']['test_mae']) / x['arms']['keep']['test_mae']) for x in v]
    am = mean([cells[h]['3'][0] for h in cells]); aa = mean([cells[h]['3'][1] for h in cells])
    sp = refs['SpikF']['rows'][ds + ' Avg']
    mm, ma = sp[0] - am, sp[1] - aa
    verdict = 'ours better' if mm >= 0.001 and ma >= 0.001 else ('SpikF better' if mm <= -0.001 and ma <= -0.001 else 'within/mixed')
    lowm = sum(cells[h]['3'][0] < refs['SpikF']['rows'][f'{ds} {h}'][0] for h in cells)
    lowa = sum(cells[h]['3'][1] < refs['SpikF']['rows'][f'{ds} {h}'][1] for h in cells)
    beaten = [n for n in ('Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
              if refs[n]['rows'][ds + ' Avg'][0] - am >= 0.001 and refs[n]['rows'][ds + ' Avg'][1] - aa >= 0.001]
    Rm = mean([mean([r[0] for r in cells[h]['r']]) for h in cells]); Ra = mean([mean([r[1] for r in cells[h]['r']]) for h in cells])
    pm = sum(r[0] < 0 for h in cells for r in cells[h]['r']); pa = sum(r[1] < 0 for h in cells for r in cells[h]['r'])
    print(f"{ds}: wd3 {am:.4f}/{aa:.4f} margin {mm:+.4f}/{ma:+.4f} {verdict} low {lowm}/{lowa} | DNN beaten {len(beaten)} {beaten} | K4 R {Rm:+.3f}/{Ra:+.3f} pairs {pm}/{pa} | E720 {cells['720']['E']:.2f} Emean {mean([cells[h]['E'] for h in cells]):.2f}")
print('mismatches', bad)

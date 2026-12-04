"""MODI 2026-12-04 (pre-registration checks of the input-length batch): head_refit_len.fit
  (1) identity: on the stored pop LIF (나) P8/S4 run ETTh2 H96 seed 42 (flif-v1-ett-rd) the wd3 row must equal the b = 3 row of the
      committed flif-v1-ett-hwd3grid JSON (pop_p8_s4) exactly (epoch, train / val / test, weight norm): skipping the other b values and
      the ridge fits does not change it;
  (2) size: on the 1-epoch smoke checkpoint pop LIF (나) ETTm1 H720 input 720 (the largest refit) the trained head reproduces its logged
      test MSE / MAE (inside fit) and the peak GPU memory / time are recorded.
usage (classification folder): python check_lenp8_refit.py <smoke suite of input 720>   -> ../forecasting/results/checks-lenp8/refit_check.txt
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import head_refit_len as HL  # noqa: E402

OUT = os.path.join(HL.HR.FC, 'checks-lenp8', 'refit_check.txt')


def row(suite, cond, ds, pl, seed, seq):
    hit = []
    for ln in open(os.path.join(HL.HR.FC, suite, 'raw.txt')):
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if (d['cond'], d['ds'], d['pl'], d['seed'], d.get('seq_len')) == (cond, ds, str(pl), str(seed), str(seq)) and not any(
                k in d for k in HL.OVERRIDES):
            hit.append(d)
    if len(hit) != 1:
        raise SystemExit(f'STOP: {suite} {cond} {ds} {pl} {seed}: {len(hit)} rows')
    return hit[0]


def main():
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)
    d = row('flif-v1-ett-rd', HL.COND, 'ETTh2', 96, 42, 96)
    r = HL.fit(d, 96, 96)
    ref = [x for x in json.load(open(os.path.join(HL.HR.FC, 'flif-v1-ett-hwd3grid', 'run_pop_p8_s4_ETTh2_96_42.json')))['l1_rows']
           if x['beta'] == 3.0][0]
    keys = ('beta', 'epoch', 'train', 'val', 'test', 'wnorm')
    same = all(json.loads(json.dumps(r['wd3'][k])) == ref[k] for k in keys)
    say(f"(1) identity vs hwd3grid pop_p8_s4 ETTh2 H96 seed 42: {'PASS' if same else 'FAIL'} "
        f"(ours epoch {r['wd3']['epoch']} test {r['wd3']['test']}; stored epoch {ref['epoch']} test {ref['test']}); "
        f"peak {r['peak_gpu_gb']:.2f} GB, {r['time_s']:.0f} s")
    if not same:
        open(OUT, 'w').write('\n'.join(lines) + '\n')
        raise SystemExit('STOP: identity check failed')
    d = row(sys.argv[1], HL.COND, 'ETTm1', 720, 42, 720)
    r = HL.fit(d, 720, 720)
    say(f"(2) smoke checkpoint ETTm1 H720 input 720: trained head reproduces the logged test ({r['head']['test']} vs {r['logged']}); "
        f"feat_dim {r['feat_dim']} (= {r['feat_dim'] // 64} tokens x 64), rows {r['rows']}, wd3 epoch {r['wd3']['epoch']} test {r['wd3']['test']}; "
        f"peak {r['peak_gpu_gb']:.2f} GB, {r['time_s']:.0f} s")
    open(OUT, 'w').write('\n'.join(lines) + '\n')
    print('refit checks PASS')


if __name__ == '__main__':
    main()

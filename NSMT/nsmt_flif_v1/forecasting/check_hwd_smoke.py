"""MODI 2026-12-05 (head weight decay): checks on the 1-epoch smoke runs of scripts/hwd_smoke.sh (suite smoke-hwd-<date>):
pop LIF (나) rd_pop_lif_memd ETTm1 H720 HWD=3, ETTh2 H96 HWD=0.3, ETTh1 H96 default (HWD unset); Spikformer(DE) spkall_lif ETTh1 H96 HWD=1.
  s1  4 RESULT rows, no SKIP; HWD rows carry hwd=v, the default row no hwd key; run folder tag <cond>_hwd<v> (default: <cond>), folder
      suffix _wdx_hwd<v>_vpe4 (default: _wdx_vpe4); exactly one stdout file named with _hwd<v> (default: without)
  s2  logargs: head_wd v (default None), weight_decay 0.06, wd_exclude_1d 1, val_per_epoch 4, patch_size 8; stdout: 24 tokens
  s3  parameters equal to the stored run of the same condition / cell (head weight decay adds no parameter)
  s4  default path unchanged: the default row's epoch-0 row of log/best_log_0.csv is string-identical to the stored flif-v1-ett-nswap run
  s5  metrics / energy finite; peak GPU memory printed by train_forecast.py reported
usage (forecasting folder): python check_hwd_smoke.py --res results/smoke-hwd-<date> --log log/smoke-hwd-<date> --stored results
"""
import argparse
import csv
import glob
import math
import os
import re

N_OK = [0]
RUNS = {('rd_pop_lif_memd', 'ETTm1', '720'): '3', ('rd_pop_lif_memd', 'ETTh2', '96'): '0.3', ('rd_pop_lif_memd', 'ETTh1', '96'): None,
        ('spkall_lif', 'ETTh1', '96'): '1'}
STORED = {'ETTh1': 'flif-v1-ett-nswap', 'ETTm1': 'flif-v1-ett-nswap', 'ETTh2': 'flif-v1-ett-rd', 'ETTm2': 'flif-v1-ett-rd'}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride', 'hwd')


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-{2,}(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def stored_row(res, cond, ds, pl):
    rs = [e for e in (kv(l) for l in open(os.path.join(res, STORED[ds], 'raw.txt')) if l.startswith('RESULT'))
          if e['cond'] == cond and e['ds'] == ds and e['pl'] == pl and e['seed'] == '42' and e.get('seq_len') == '96'
          and not any(k in e for k in OVERRIDES)]
    ok(f'stored {STORED[ds]} {cond} {ds} H{pl} seed 42: one row ({len(rs)})', len(rs) == 1)
    return rs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--stored', required=True)
    a = ap.parse_args()
    raw = open(os.path.join(a.res, 'raw.txt')).read().splitlines()
    ok('s1 no SKIP', not any(l.startswith('SKIP') for l in raw))
    rows = [kv(l) for l in raw if l.startswith('RESULT')]
    ok(f's1 4 rows ({len(rows)})', len(rows) == 4 and {(d['cond'], d['ds'], d['pl']) for d in rows} == set(RUNS))
    for d in rows:
        c, ds, pl = d['cond'], d['ds'], d['pl']
        v = RUNS[(c, ds, pl)]
        k = f'{c} {ds} H{pl} hwd {v}'
        tag = d['dir'].split('/')[-2].split('+')[1]
        folder = os.path.basename(d['dir'])
        sfx = f'_hwd{v}' if v else ''
        ok(f's1 {k}: RESULT hwd {d.get("hwd")}, tag {tag}, folder ...{folder[-22:]}',
           d.get('hwd') == v and tag == c + sfx and folder.endswith(f'_wdx_hwd{float(v):g}_vpe4' if v else '_wdx_vpe4'))
        so = glob.glob(os.path.join(a.log, f'ett_{ds}_p{pl}_{c}{sfx}_seed42_*.stdout'))
        ok(f's1 {k}: one stdout file', len(so) == 1)
        g = logargs(d['dir'])
        hw = g.get('head_wd')
        ok(f"s2 {k}: logargs head_wd {hw} weight_decay {g.get('weight_decay')} wdx {g.get('wd_exclude_1d')} vpe {g.get('val_per_epoch')} "
           f"patch {g.get('patch_size')}",
           (hw == 'None' if v is None else hw is not None and hw != 'None' and float(hw) == float(v)) and float(g.get('weight_decay')) == 0.06
           and g.get('wd_exclude_1d') == '1' and g.get('val_per_epoch') == '4' and g.get('patch_size') == '8')
        txt = open(so[0]).read()
        ok(f's2 {k}: 24 tokens', 'tokens 24 ' in txt)
        sd = stored_row(a.stored, c, ds, pl)
        ok(f"s3 {k}: params {d['params']} = stored {sd['params']}", d['params'] == sd['params'])
        if v is None:
            x = list(csv.reader(open(os.path.join(d['dir'], 'log', 'best_log_0.csv'))))
            y = list(csv.reader(open(os.path.join(sd['dir'], 'log', 'best_log_0.csv'))))
            ok(f's4 {k}: epoch-0 row identical to the stored {STORED[ds]} run ({x[1]})', x[0] == y[0] and x[1] == y[1])
        ok(f"s5 {k}: mse {d['mse']} mae {d['mae']} syn_energy_uJ {d['syn_energy_uJ']} finite",
           all(math.isfinite(float(d[f])) for f in ('mse', 'mae', 'syn_energy_uJ')))
        pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
        ok(f's5 {k}: peak GPU memory {pm[-1] if pm else None} GB', bool(pm))
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()

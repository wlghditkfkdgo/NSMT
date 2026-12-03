"""MODI 2026-12-03 (AD, Spikformer(DE) PE off): checks on the 1-epoch smoke runs (SMD seed 42, EPOCHS=1) of the modified train_ad.py /
run_ad_dual.sh: spkall_lif (Spikformer(DE)) and rd_pop_lif_memd (pop LIF (나), the unchanged path).
  s1  2 RESULT rows, no SKIP; epochs 1, patience 3, tokens 25, ar 0.5, check ok
  s2  Spikformer(DE): reliance 0 and no Neocortex variant fields; logargs model myModel, hippo_ssa True, hippo_xattn False, neuron_all lif,
      hippo_T 4, ssa_pe 0, wd_exclude_1d 1; stdout says 'tokens 25'
  s3  pop LIF (나): reliance 1 with the three variants; the epoch-0 row of log/best_log_0.csv is string-identical to the stored
      flif-v1-ad run (SMD seed 42), so the modified code leaves this path unchanged up to the first validation
  s4  metrics and energy finite; peak GPU memory reported
usage (anomaly_detection folder): python check_adsf_smoke.py --res <smoke results folder> --log <smoke stdout folder> --stored <results folder>
"""
import argparse
import csv
import glob
import math
import os
import re

N_OK = [0]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--stored', required=True)
    a = ap.parse_args()
    raw = open(os.path.join(a.res, 'raw.txt')).read().splitlines()
    ok('s1 no SKIP', not any(l.startswith('SKIP') for l in raw))
    rows = {d['cond']: d for d in (kv(l) for l in raw if l.startswith('RESULT'))}
    ok(f's1 2 rows ({sorted(rows)})', sorted(rows) == ['rd_pop_lif_memd', 'spkall_lif'] and sum(l.startswith('RESULT') for l in raw) == 2)
    for c, d in rows.items():
        ok(f"s1 {c}: epochs {d['epochs']} patience {d['patience']} tokens {d['tokens']} ar {d['ar']} check {d['check']} ds {d['ds']} seed {d['seed']}",
           (d['epochs'], d['patience'], d['tokens'], d['ar'], d['check'], d['ds'], d['seed']) == ('1', '3', '25', '0.5', 'ok', 'SMD', '42'))
        so = glob.glob(os.path.join(a.log, f'ad_SMD_{c}_ep1_pt3_seed42_*.stdout'))
        ok(f's1 {c}: one stdout file', len(so) == 1)
        txt = open(so[0]).read()
        ok(f's1 {c}: tokens 25 in the stdout', 'tokens 25 ' in txt)
        ok(f"s4 {c}: aucpr {d['aucpr']} pa_f1 {d['pa_f1']} syn_energy_uJ {d['syn_energy_uJ']} params {d['params']} finite",
           all(math.isfinite(float(d[f])) for f in ('aucpr', 'aucroc', 'pa_f1', 'raw_f1', 'syn_energy_uJ')) and float(d['syn_energy_uJ']) > 0)
        pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
        ok(f's4 {c}: peak GPU memory {pm[-1] if pm else None} GB', bool(pm))
    sf, pop = rows['spkall_lif'], rows['rd_pop_lif_memd']
    g = logargs(sf['dir'])
    ok(f"s2 spkall_lif logargs: model {g.get('model')} hippo_ssa {g.get('hippo_ssa')} hippo_xattn {g.get('hippo_xattn')} neuron_all "
       f"{g.get('neuron_all')} hippo_T {g.get('hippo_T')} ssa_pe {g.get('ssa_pe')} wdx {g.get('wd_exclude_1d')}",
       (g.get('model'), g.get('hippo_ssa'), g.get('hippo_xattn'), g.get('neuron_all'), g.get('hippo_T'), g.get('ssa_pe'), g.get('wd_exclude_1d'))
       == ('myModel', 'True', 'False', 'lif', '4', '0', '1'))
    ok('s2 spkall_lif: reliance 0, no Neocortex variant fields', sf['reliance'] == '0' and not any(k.split('_')[0] in ('neozero', 'memoff', 'neoshuf') for k in sf))
    ok('s3 pop LIF (나): reliance 1 with neozero / memoff / neoshuf', pop['reliance'] == '1' and all(f'{v}_aucpr' in pop for v in ('neozero', 'memoff', 'neoshuf')))
    st = [e for e in (kv(l) for l in open(os.path.join(a.stored, 'flif-v1-ad', 'raw.txt')) if l.startswith('RESULT'))
          if (e['ds'], e['cond'], e['seed']) == ('SMD', 'rd_pop_lif_memd', '42')]
    ok('s3 one stored row (flif-v1-ad SMD rd_pop_lif_memd 42)', len(st) == 1)
    x = list(csv.reader(open(os.path.join(pop['dir'], 'log', 'best_log_0.csv'))))
    y = list(csv.reader(open(os.path.join(st[0]['dir'], 'log', 'best_log_0.csv'))))
    ok(f's3 pop LIF (나): epoch-0 row identical to the stored run ({x[1]})', x[0] == y[0] and x[1] == y[1])
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()

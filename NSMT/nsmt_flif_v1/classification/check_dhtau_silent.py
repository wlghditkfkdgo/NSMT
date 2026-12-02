"""MODI 2026-12-02 (dhtau, report only; no training): check_dh_silent.one (12-02, unchanged) on the 12 runs of suite flif-v1-ett-dhtau
(DH-SNN Neocortex, tau init 'taum'): per run, spike counts of the three DH layers on the whole test set, the largest difference of the
Neocortex readout between test samples (input dependence) and between token positions; the normal test MSE must reproduce the logged
one (2e-6) and every run must have been built with dh_tau_init 'taum'. Writes forecasting/results/flif-v1-dhtau-dhsilent.{md,json}.
usage (classification folder): python check_dhtau_silent.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_dh_silent as CS   # noqa: E402
import order_eval_p32 as OE    # noqa: E402

SUITE = 'flif-v1-ett-dhtau'
OUT = os.path.join(OE.FC, 'flif-v1-dhtau-dhsilent')
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
SEEDS = ('42', '7', '2026')


def main():
    rows = {}
    for ln in open(os.path.join(OE.FC, SUITE, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise RuntimeError(f'{SUITE}: SKIP line')
        if ln.startswith('RESULT'):
            d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            k = (d['ds'], d['pl'], d['seed'])
            if d['cond'] != 'rd_dh_memd' or d.get('dhtau') != 'taum' or k in rows:
                raise RuntimeError(f'{SUITE}: unexpected or duplicate row {d["cond"]} {k} dhtau {d.get("dhtau")}')
            rows[k] = d
    keys = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
    if sorted(rows) != sorted(keys):
        raise RuntimeError(f'{SUITE}: {len(rows)} rows')
    out = []
    build0 = OE.build

    def build(dd):                                   # check the init preset of every run (the config the weights were trained with)
        m, body, a = build0(dd)
        if getattr(a, 'dh_tau_init', None) != 'taum':
            raise RuntimeError(f'{dd}: dh_tau_init {getattr(a, "dh_tau_init", None)}')
        return m, body, a
    OE.build = build
    try:
        for k in keys:
            out.append(CS.one('ett', k, rows[k]))
    finally:
        OE.build = build0
    L = ['# DH-SNN Neocortex with tau init matched to the token count (taum): does the readout depend on the input? (test set; report only)',
         '', 'Same definitions as flif-v1-nswap-dhsilent.md (check_dh_silent.one).', '',
         '| run | spikes input / layer 0 / layer 1 | input diff | position diff | layer 0 silent |', '|---|---|---|---|---|']
    for r in out:
        s = r['spikes']
        L.append(f"| {' '.join(map(str, r['key']))} | {s['encoding_neo.layer']:.0f} / {s['time_block.Mem.0']:.0f} / {s['time_block.Mem.1']:.0f} | "
                 f"{r['readout_input_diff']:.3g} | {r['readout_position_diff']:.3g} | {'yes' if r['layer0_silent'] else 'no'} |")
    n_ind = sum(r['readout_input_diff'] == 0 for r in out)
    L += ['', f'runs whose readout is identical for every test sample: {n_ind} / 12 (checked: every run with a silent layer 0 is one).']
    json.dump(out, open(OUT + '.json', 'w'), indent=1)
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    main()

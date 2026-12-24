"""MODI 2026-12-24 (qa35 / E37, dendrite proposal stage 2): write the full-config manifests of the new qa35 runs (read by
summarize_qa35_mitbih.py / summarize_qa35_shd.py) from the config.pt of 1-epoch smoke runs written by the real runners and training
parsers at the registering code (S2 seed 42; epoch set to 30 / 50), and cross-check each against the reviewed qa31 manifest of the same
task (base = the Q1 config at a35181d8b): every shared key must have the same value and type apart from the declared difference
  neo_linrec SHD 1 (Q1) -> 0 (S2 / S2q: no population neuron; the sequential loop)
and the keys the qa31 manifest base lacks must be at their declared value: neo_qform 'none' (a qa31 delta key, Q1 'branch_proj'; S2 /
S2q set the attention's q_form through neo_dend), neo_key_mem 'none' (added by qa32), anything given with --extra (e.g. the options
qa33 adds, each at its declared off value). The delta keys (seed, neo_dend; SHD also cond) and the
run-specific keys are not in the base.
usage (classification folder):
  python make_qa35_manifest.py --task mitbih --smoke <MIT-BIH smoke rd_pop_lif_memd_dend seed 42 run dir> [--extra X.json]
  python make_qa35_manifest.py --task shd --smoke <SHD smoke S2 seed 42 run dir> [--extra X.json]
"""
import argparse
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNSPEC = dict(mitbih=('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params'),
               shd=('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
                    'best_val_acc'))
DELTA = dict(mitbih=('seed', 'neo_dend'), shd=('seed', 'cond', 'neo_dend'))
QA31 = dict(mitbih=os.path.join(HERE, 'qa31_config_manifest.json'), shd=os.path.join(HERE, 'qa31_shd_config_manifest.json'))
OUT = dict(mitbih=os.path.join(HERE, 'qa35_config_manifest.json'), shd=os.path.join(HERE, 'qa35_shd_config_manifest.json'))
EPOCHS = dict(mitbih=30, shd=50)
DECLARED = dict(mitbih={}, shd={'neo_linrec': (1, 0)})
ADDED_OFF = {'neo_qform': 'none', 'neo_key_mem': 'none'}            # qa31 delta key (Q1 'branch_proj'); added by qa32 (E34)


def enc(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, tuple):
        return list(v)
    return v


def same(a, b):
    return type(a) is type(b) and a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('mitbih', 'shd'), required=True)
    ap.add_argument('--smoke', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--extra', default=None, help='json file {key: off value} of parser keys added after qa32 (e.g. by qa33)')
    a = ap.parse_args()
    t = a.task
    out = a.out or OUT[t]
    extra = json.load(open(a.extra)) if a.extra else {}
    c = torch.load(os.path.join(a.smoke, 'model_state', 'config.pt'), map_location='cpu')
    want = dict(epoch=1, seed=42, neo_dend='graded', neo_readout='memd', model='myModel')
    if t == 'shd':
        want.update(cond='S2', data='SHD')
    bad = {k: (c.get(k), v) for k, v in want.items() if not same(c.get(k), v)}
    if bad:
        raise SystemExit(f'the smoke config is not {t} S2 seed 42, 1 epoch: {bad}')
    base = {k: enc(v) for k, v in c.items() if k not in RUNSPEC[t] and k not in DELTA[t]}
    base['epoch'] = EPOCHS[t]
    q = json.load(open(QA31[t]))['base']
    diff = {k: (q[k], base[k]) for k in base if k in q and not same(q[k], base[k])}
    undeclared = {k: v for k, v in diff.items() if DECLARED[t].get(k) != v}
    missing = {k: v for k, v in DECLARED[t].items() if diff.get(k) != v}
    only_new = sorted(k for k in base if k not in q)
    only_old = sorted(k for k in q if k not in base)
    off = dict(ADDED_OFF, **extra)
    bad_new = {k: base[k] for k in only_new if k not in off or not same(base[k], off[k])}
    print(f'{t}: base keys {len(base)}; differ from the qa31 manifest base: {diff}; only in the new config: {only_new}; only in qa31: '
          f'{only_old}')
    if undeclared or missing or only_old or bad_new or set(off) - set(only_new):
        raise SystemExit(f'STOP: undeclared differences {undeclared}, declared but absent {missing}, only in qa31 {only_old}, new keys not '
                         f'at their declared off value {bad_new}, declared keys not new {sorted(set(off) - set(only_new))}')
    m = dict(note=(f'MODI 2026-12-24 qa35 ({t}): full config.pt of a new run = base + delta ({", ".join(DELTA[t])}) + run-specific keys '
                   f'(runspec, checked against the row / folder). base = config.pt of the 1-epoch smoke run S2 seed 42 (the real runner and '
                   f'training parser at the registering code), epoch set to {EPOCHS[t]}; equal on every shared key to the qa31 manifest '
                   f'base (Q1, a35181d8b) apart from {sorted(DECLARED[t])} = {DECLARED[t]}; keys added since qa31 at their off value: '
                   f'{ {k: off[k] for k in only_new} }. Regenerate at the registering commit.'),
             runspec=list(RUNSPEC[t]), delta=list(DELTA[t]), base=base)
    json.dump(m, open(out, 'w'), indent=1, sort_keys=True)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

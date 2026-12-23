"""MODI 2026-12-24 (qa32 / E34): write qa32_shd_config_manifest.json (the full config.pt a new qa32 SHD run must hold; read by
summarize_qa32_shd.py) from the config.pt of a 1-epoch smoke run SHD Km seed 42 written by the real runner (run_shd_qa30.sh) and
training parser (train_shd_qa30.py) at the registering code, epoch set to 50, and cross-check it two ways:
  1. against the registered qa31 SHD manifest (qa31_shd_config_manifest.json, the qa31 pre-registration): the qa32 base = the qa31 base
     + neo_qform = 'none' (a qa31 delta key, fixed here), every qa31 base key with the same value;
  2. against the stored 50-epoch qa30 F seed 42 config (72a795f44): every shared key equal apart from the run-specific keys and the
     delta (seed, cond, neo_key_mem); neo_qform and neo_key_mem are the only keys the stored config lacks.
usage (classification folder): python make_qa32_manifest.py --smoke <SHD smoke Km seed 42 run dir> --stored <stored qa30 F seed 42 run dir>
  [--out qa32_shd_config_manifest.json]
"""
import argparse
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
           'best_val_acc')
DELTA = ('seed', 'cond', 'neo_key_mem')
QA31 = os.path.join(HERE, 'qa31_shd_config_manifest.json')


def enc(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, tuple):
        return list(v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', required=True)
    ap.add_argument('--stored', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'qa32_shd_config_manifest.json'))
    a = ap.parse_args()
    c = torch.load(os.path.join(a.smoke, 'model_state', 'config.pt'), map_location='cpu')
    if not (c.get('epoch') == 1 and c.get('neo_key_mem') == 'graded' and c.get('neo_qform') == 'none' and c.get('seed') == 42
            and c.get('cond') == 'Km' and c.get('data') == 'SHD'):
        raise SystemExit('the smoke config is not SHD Km seed 42, 1 epoch')
    base = {k: enc(v) for k, v in c.items() if k not in RUNSPEC and k not in DELTA}
    base['epoch'] = 50
    q = json.load(open(QA31))
    qb = q['base']
    d31 = {k: (base.get(k, '<missing>'), v) for k, v in qb.items() if k not in base or base[k] != v or type(base[k]) is not type(v)}
    extra31 = sorted(set(base) - set(qb))
    print(f'qa31 manifest base keys {len(qb)}; qa32 base keys {len(base)}; differ: {d31}; only in qa32: {extra31}')
    if d31 or extra31 != ['neo_qform'] or base['neo_qform'] != 'none' or 'neo_key_mem' in qb or set(q['delta']) != {'seed', 'cond', 'neo_qform'}:
        raise SystemExit('STOP: the qa32 base is not the qa31 base + neo_qform none')
    s = torch.load(os.path.join(a.stored, 'model_state', 'config.pt'), map_location='cpu')
    if not (s.get('cond') == 'F' and s.get('seed') == 42 and s.get('epoch') == 50 and s.get('data') == 'SHD'):
        raise SystemExit('the stored config is not qa30 SHD F seed 42, 50 epochs')
    diff = {k: (base[k], enc(s[k])) for k in base if k in s and base[k] != enc(s[k])}
    only_new = sorted(k for k in base if k not in s)
    only_old = sorted(k for k in s if k not in base and k not in RUNSPEC and k not in DELTA)
    print(f'differ from the stored F config: {diff}; only in the new config: {only_new}; only in the stored: {only_old}; stored lacks '
          f'neo_key_mem: {"neo_key_mem" not in s}')
    if diff or only_new != ['neo_qform'] or only_old or 'neo_key_mem' in s:
        raise SystemExit('STOP: unexplained differences')
    m = dict(note=('MODI 2026-12-24 qa32 / E34: full config.pt of a new SHD run = base + delta (seed, cond, neo_key_mem) + run-specific '
                   'keys (runspec, checked against the row / folder). base = config.pt of the 1-epoch smoke run SHD Km seed 42 '
                   '(run_shd_qa30.sh / train_shd_qa30.py at the registering code), epoch set to 50; = the qa31 SHD manifest base + '
                   "neo_qform 'none'; equal on every shared key to the stored qa30 F seed 42 config (72a795f44) apart from runspec / delta; "
                   'the stored config lacks only neo_qform and neo_key_mem.'),
             runspec=list(RUNSPEC), delta=list(DELTA), base=base)
    json.dump(m, open(a.out, 'w'), indent=1, sort_keys=True)
    print(f'wrote {a.out} ({len(base)} base keys)')


if __name__ == '__main__':
    main()

"""MODI 2026-12-23 (qa31 / E33): write qa31_config_manifest.json (the full config.pt a new qa31 MIT-BIH run must hold; read by
summarize_qa31_mitbih.py) from the config.pt of a 1-epoch smoke run of rd_pop_lif_memd_q1 seed 42 written by the real runner and
training parser at the registering code (epoch set to 30), and cross-check it against the stored 30-epoch F run (the qa29 reproduction
gate run flif-v1-mitbih-qa29-repro rd_pop_lif_memd seed 42, f3b081f37, whose row equals the stored F row): every shared key must have
the same value apart from the run-specific keys, the delta (seed, neo_qform) and the switches added since then.
usage (classification folder): python make_qa31_manifest.py --smoke <smoke run dir> --stored <stored run dir> [--out qa31_config_manifest.json]
SHD (Codex BN P2-2): python make_qa31_manifest.py --task shd --smoke <SHD smoke Q1 seed 42 run dir> --stored <stored qa30 F seed 42 run dir>
  writes qa31_shd_config_manifest.json: base = the smoke Q1 config.pt (written by run_shd_qa30.sh / train_shd_qa30.py at the registering
  code) with epoch 50, cross-checked against the stored 50-epoch qa30 F seed 42 config (72a795f44): every shared key equal apart from the
  run-specific keys and the delta (seed, cond, neo_qform); neo_qform is the only key the stored config lacks.
"""
import argparse
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params')
DELTA = ('seed', 'neo_qform')
# keys the stored F config (f3b081f37) may lack (parser options added since: qa27 neo_mcal, qa30 neo_linrec, qa31 neo_qform)
NEWER_OK = ('neo_mcal', 'neo_linrec', 'neo_qform', 'neo_key_neo', 'neo_mtq', 'neo_late_fuse', 'neo_qpos', 'prefix_tokens', 'prefix_attn', 'neo_tau_eps', 'neo_trep',
            'token_lpad', 'attn_scale_mult', 'neo_kd_w', 'neo_kd_rank', 'neo_kd_drop', 'neo_kd_wd', 'neo_init', 'neo_from_hippo',
            'neo_query_u0', 'cls_head_dropout', 'head_wd', 'dh_lr', 'dh_tau_init', 'neo_dh', 'tau_lr', 'neo_learn_tau', 'crop_tokens',
            'eval_bs', 'loss_kind', 'neo_bidir_merge', 'aux_past', 'neo_readout', 'neo_sel_q', 'neo_sel_stat', 'neo_sel_axis',
            'token_pad', 'token_step', 'val_per_epoch', 'lr_warmup', 'win_s', 'hop_s', 'fs_target', 'ctx_shuffle', 'ctx_epochs',
            'fold', 'val_frac', 'mitbih_val', 'grad_clip', 'fc_head', 'fc_head_dim', 'head_pool', 'hippo_attn', 'neo_current',
            'neo_current_init')


def enc(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, tuple):
        return list(v)
    return v


RUNSPEC_SHD = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
               'best_val_acc')
DELTA_SHD = ('seed', 'cond', 'neo_qform')


def main_shd(a):
    c = torch.load(os.path.join(a.smoke, 'model_state', 'config.pt'), map_location='cpu')
    if not (c.get('epoch') == 1 and c.get('neo_qform') == 'branch_proj' and c.get('seed') == 42 and c.get('cond') == 'Q1'
            and c.get('data') == 'SHD'):
        raise SystemExit('the smoke config is not SHD Q1 seed 42, 1 epoch')
    base = {k: enc(v) for k, v in c.items() if k not in RUNSPEC_SHD and k not in DELTA_SHD}
    base['epoch'] = 50
    s = torch.load(os.path.join(a.stored, 'model_state', 'config.pt'), map_location='cpu')
    if not (s.get('cond') == 'F' and s.get('seed') == 42 and s.get('epoch') == 50 and s.get('data') == 'SHD'):
        raise SystemExit('the stored config is not qa30 SHD F seed 42, 50 epochs')
    diff = {k: (base[k], enc(s[k])) for k in base if k in s and base[k] != enc(s[k])}
    only_new = sorted(k for k in base if k not in s)
    only_old = sorted(k for k in s if k not in base and k not in RUNSPEC_SHD and k not in DELTA_SHD)
    print(f'SHD base keys {len(base)}; differ from the stored F config: {diff}; only in the new config: {only_new}; only in the stored: '
          f'{only_old}; stored lacks neo_qform: {"neo_qform" not in s}')
    if diff or only_new or only_old or 'neo_qform' in s:
        raise SystemExit('STOP: unexplained differences')
    m = dict(note=('MODI 2026-12-24 qa31 (Codex BN P2-2): full config.pt of a new SHD run = base + delta (seed, cond, neo_qform) + '
                   'run-specific keys (runspec, checked against the row / folder). base = config.pt of the 1-epoch smoke run SHD Q1 seed 42 '
                   '(run_shd_qa30.sh / train_shd_qa30.py at the registering code), epoch set to 50; equal on every shared key to the stored '
                   'qa30 F seed 42 config (72a795f44) apart from runspec / delta; the stored config lacks only neo_qform.'),
             runspec=list(RUNSPEC_SHD), delta=list(DELTA_SHD), base=base)
    json.dump(m, open(a.out, 'w'), indent=1, sort_keys=True)
    print(f'wrote {a.out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('mitbih', 'shd'), default='mitbih')
    ap.add_argument('--smoke', required=True)
    ap.add_argument('--stored', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'qa31_config_manifest.json'))
    ap.add_argument('--extra', default=None, help='json file {key: default} of parser keys added by integrated streams (off in qa29)')
    a = ap.parse_args()
    if a.task == 'shd':
        if a.out == os.path.join(HERE, 'qa31_config_manifest.json'):
            a.out = os.path.join(HERE, 'qa31_shd_config_manifest.json')
        return main_shd(a)
    extra = json.load(open(a.extra)) if a.extra else {}
    c = torch.load(os.path.join(a.smoke, 'model_state', 'config.pt'), map_location='cpu')
    if not (c.get('epoch') == 1 and c.get('neo_qform') == 'branch_proj' and c.get('seed') == 42 and c.get('neo_readout') == 'memd'):
        raise SystemExit('the smoke config is not rd_pop_lif_memd_q1 seed 42, 1 epoch')
    base = {k: enc(v) for k, v in c.items() if k not in RUNSPEC and k not in DELTA}
    base['epoch'] = 30
    s = torch.load(os.path.join(a.stored, 'model_state', 'config.pt'), map_location='cpu')
    diff = {k: (base[k], enc(s[k])) for k in base if k in s and base[k] != enc(s[k])}
    only_new = sorted(k for k in base if k not in s)
    only_old = sorted(k for k in s if k not in base and k not in RUNSPEC and k not in DELTA)
    bad = {k: v for k, v in diff.items() if k not in ('root_path',)}
    unexplained = [k for k in only_new if k not in NEWER_OK and k not in extra]
    off = {k: (base.get(k, '<absent>'), v) for k, v in extra.items()
           if k not in base or type(base[k]) is not type(v) or base[k] != v or (k in s and enc(s[k]) != v)}
    if off:
        raise SystemExit(f'STOP: declared extra keys not at their declared (off) value / type in the smoke config, or differing in the '
                         f'stored config: {off}')
    print(f'base keys {len(base)}; differ from the stored F config: {diff}; only in the new config: {only_new}; only in the stored: {only_old}')
    if bad or only_old or unexplained:
        raise SystemExit(f'STOP: unexplained differences: {bad} / {only_old} / {unexplained}')
    m = dict(note=('MODI 2026-12-23 qa31: full config.pt of a new MIT-BIH run = base + the registered switches (delta: seed, '
                   'neo_qform) + run-specific keys (runspec, checked against the row / folder). base = config.pt of the 1-epoch smoke '
                   'run rd_pop_lif_memd_q1 seed 42 (written by the real runner and training parser at the code that wrote it), with '
                   'epoch set to 30; cross-checked against the stored 30-epoch F run flif-v1-mitbih-qa29-repro rd_pop_lif_memd seed 42 '
                   f'(f3b081f37): same values on every shared key but {sorted(diff) or "none"}; keys added since: {only_new}. '
                   'Regenerate at the registering commit.'),
             runspec=list(RUNSPEC), delta=list(DELTA), base=base)
    json.dump(m, open(a.out, 'w'), indent=1, sort_keys=True)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()

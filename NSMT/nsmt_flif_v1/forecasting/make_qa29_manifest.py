"""MODI 2026-12-23 (qa29 X1): write qa29_config_manifest.json (the full config.pt a new qa29 run must hold; read by summarize_qa29.py)
from the config.pt of a 1-epoch smoke run of rd_pop_lif_spk_nqk seed 42 written by the real runner and training parser at the
registering code (epoch set to 30), and cross-check it against the stored 30-epoch Qs run (flif-v1-mitbih-r1 nsmt4q_pop_lif_msn_sde
seed 42, 546d16ba5): every shared key must have the same value apart from the run-specific keys and the switches added since then.
Re-run it at the integrated commit (other streams add parser options, hence config keys) before the pre-registration commit.
Codex BB P1-3: parser keys added by the integrated streams are declared with --extra <json> = {"key": default value, ...}; each must be
in the smoke config with exactly that value and type (the other stream's feature off in qa29) and absent from the stored config (or
equal there); any other new key stops. The declared keys and their values are written into the note.
usage (forecasting folder): python make_qa29_manifest.py --smoke <smoke run dir> --stored <stored run dir> [--extra <json>]
       [--out qa29_config_manifest.json]
  e.g. --smoke ../classification/log/scratch-qa29-smoke-e1/MITBIH/<date>/<date>+rd_pop_lif_spk_nqk_lr0.01_v0_wdx_e1+seed42+...+gating+attn/seed42_..._nkey_..._wdx
       --stored <main checkout>/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-r1/MITBIH/261121/261121+nsmt4q_pop_lif_msn_sde_lr0.01_v0_wdx+seed42+...+gating+attn/seed42_..._psi0.5_wdx
"""
import argparse
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params')
DELTA = ('seed', 'neo_key_neo')
# keys the stored Qs config (546d16ba5) may lack (parser options added after 11-21) or differ in for a known reason
NEWER_OK = ('neo_key_neo', 'neo_mtq', 'neo_late_fuse', 'neo_qpos', 'prefix_tokens', 'prefix_attn', 'neo_tau_eps', 'neo_trep',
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', required=True)
    ap.add_argument('--stored', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'qa29_config_manifest.json'))
    ap.add_argument('--extra', default=None, help='json file {key: default} of parser keys added by integrated streams (off in qa29)')
    a = ap.parse_args()
    extra = json.load(open(a.extra)) if a.extra else {}
    c = torch.load(os.path.join(a.smoke, 'model_state', 'config.pt'), map_location='cpu')
    if not (c.get('epoch') == 1 and c.get('neo_key_neo') == 1 and c.get('seed') == 42 and c.get('neo_readout') == 'spike'):
        raise SystemExit('the smoke config is not rd_pop_lif_spk_nqk seed 42, 1 epoch')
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
    print(f'base keys {len(base)}; differ from the stored Qs config: {diff}; only in the new config: {only_new}; only in the stored: {only_old}')
    if bad or only_old or unexplained:
        raise SystemExit(f'STOP: unexplained differences: {bad} / {only_old} / {unexplained}')
    m = dict(note=('MODI 2026-12-23 qa29: full config.pt of a new run = base + the registered switches (delta) + run-specific keys (runspec, '
                   'checked against the row / folder). base = config.pt of the 1-epoch smoke run rd_pop_lif_spk_nqk seed 42 (written by '
                   'the real runner and training parser at the code that wrote it), with epoch set to 30; cross-checked against the '
                   f'stored 30-epoch Qs run flif-v1-mitbih-r1 nsmt4q_pop_lif_msn_sde seed 42 (546d16ba5): same values on every shared '
                   f'key but {sorted(diff) or "none"}; keys added since: {only_new}; declared extra keys of integrated streams (off): '
                   f'{json.dumps(extra, sort_keys=True) if extra else "none"}. Regenerate at the registering commit.'),
             runspec=list(RUNSPEC), delta=list(DELTA), base=base)
    json.dump(m, open(a.out, 'w'), indent=1, sort_keys=True)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()

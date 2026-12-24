"""MODI 2026-12-24 (qa33 / E35): write qa33_shd_config_manifest.json and qa33_mitbih_config_manifest.json (the full config.pt every qa33
run must hold; read by summarize_qa33_shd.py, summarize_qa33_mitbih.py and scripts/check_qa33_cmd.sh k1) from the config.pt files of
the 1-epoch smoke runs written by the real runners and training parsers at the registering code, and cross-check them; any
unexplained difference stops (exit 1, nothing written).

Layout (the coordinator's k1 format): {"note", "runspec": [run-specific keys, checked by the judges against the row / folder],
"base": {"F": {...}, "D": {...}} (every other key but seed and the delta keys), "cond": {<key>: {"family": "F" | "D", <every delta
key with its value>}}}. The expected config.pt of a run = dict(base[family]) updated with cond[key] minus "family", plus seed (int),
plus the runspec keys. Delta keys: SHD cond, hippo_T, ssa_pe, attn_causal, epoch; MIT-BIH hippo_T, neo_key_mem, attn_causal, epoch.
cond keys: SHD = qa33_reg.SHD_NEW keys (F1 F2 D1 D2 Fb Db Fc Dc) + gateF / gateD (1 epoch); MIT-BIH = qa33_reg.MIT_NEW keys (F1 F2 D1
D2 Km Kms) + gateF / gateD (30 epochs, T_h 4: the reproduction gates). Values carry the parser types (ints as int; a device as
{"__device__": str}, tuples as lists).
Cross-checks (both tasks):
  1. base F / D = the smoke F / D config (T_h 4, no bias, no mask, default key) minus seed, delta and runspec, epoch set by the delta;
  2. every other smoke config = its family base + its own delta exactly (SHD F_ht1 F_ht2 F_cz F_pe1 D_ht1 D_ht2 D_cz D_pe1; MIT-BIH
     rd_pop_lif_memd _ht1 / _ht2 / _nkm / _nkms and spkall_lif _ht1 / _ht2): the delta keys are the only keys a condition changes;
  3. base F and base D differ exactly in the registered family keys (FAMILY_SHD / FAMILY_MIT, hand-written);
  4. base F = the earlier registered manifest base (SHD qa32_shd_config_manifest.json, MIT-BIH qa31_config_manifest.json) apart from
     the delta keys and the keys added since (attn_causal (qa33), neo_key_mem (qa32), neo_qform (qa31 delta, 'none'));
  5. base F / D = the stored seed-42 config of their family (SHD qa30 F / D, 72a795f44; MIT-BIH flif-v1-mitbih-rd rd_pop_lif_memd
     ebcf18399 / flif-v1-mitbih-r1 spkall_lif 546d16ba5) on every shared key apart from runspec / seed; delta values = the stored ones
     (T_h 4, bias off, epoch 50 / 30); every key the stored config lacks is listed in ADDED (a parser option added after the stored
     run, with the value the new base must hold = its default); nothing else may differ. Stored files may be links into /data
     (read only).
  6. (MIT-BIH, Codex BV P1-3) after checks 1-5: base F / D root_path = the read-only data snapshot qa33_reg.MIT_DATA (the qa33 runs
     read their CSV files from it); the smoke and stored runs (checked above to share one root_path) read the same two CSV files: at
     the old root_path and in the snapshot both have the registered sha256 (qa33_reg.MIT_CSV_SHA); no other key changes. (SHD has no
     root_path key: its npz path is resolved through classification/dataset, checked by the SHD judge.)
usage (classification folder):
  python make_qa33_manifest.py --task shd --smoke log/scratch-qa33-smoke --stored_F <qa30 F seed 42 run dir> --stored_D <qa30 D seed 42 run dir>
  python make_qa33_manifest.py --task mitbih --smoke log/scratch-qa33-smoke-m --stored_F <rd seed 42 run dir> --stored_D <r1 seed 42 run dir>
  [--out <file>] [--check]   (--check: compare with the existing manifest file instead of writing it)
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa33_reg as REG  # noqa: E402

RUNSPEC = dict(shd=('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used',
                    'best_epoch', 'best_val_acc'),
               mitbih=('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params'))
DELTA = dict(shd=('cond', 'hippo_T', 'ssa_pe', 'attn_causal', 'epoch'), mitbih=('hippo_T', 'neo_key_mem', 'attn_causal', 'epoch'))
OUT = dict(shd='qa33_shd_config_manifest.json', mitbih='qa33_mitbih_config_manifest.json')
# the keys in which the D family (Spikformer(DE)) differs from F (the runners' condition flags; hand-written: F value, D value)
FAMILY_SHD = dict(hippo_ssa=(False, True), hippo_xattn=(True, False), hippo_xattn_mode=('query', 'replace'), neo_grad=(1.0, 0.5),
                  neo_linrec=(1, 0), neo_neuron=('pop_lif', 'sj_lif'), neo_readout=('memd', 'spike'), neo_res=('ms', 'none'),
                  pop_soma_init=(0.5, None))
FAMILY_MIT = dict(alpha=(0.0, 0.1), hippo_ssa=(False, True), hippo_xattn=(True, False), hippo_xattn_mode=('query', 'replace'),
                  neo_grad=(1.0, 0.5), neo_neuron=('pop_lif', 'sj_lif'), neo_readout=('memd', 'spike'), neo_res=('ms', 'none'),
                  pop_soma_init=(0.5, None))
# smoke run folders: (family, parent tag) -> the delta of that smoke run relative to its family base (epoch 1)
SMOKE_SHD = {'F_pe0': ('F', {}), 'F_pe0_ht1': ('F', dict(hippo_T=1)), 'F_pe0_ht2': ('F', dict(hippo_T=2)),
             'F_pe0_cz': ('F', dict(attn_causal=1)), 'F_pe1': ('F', dict(ssa_pe=1)),
             'D_pe0': ('D', {}), 'D_pe0_ht1': ('D', dict(hippo_T=1)), 'D_pe0_ht2': ('D', dict(hippo_T=2)),
             'D_pe0_cz': ('D', dict(attn_causal=1)), 'D_pe1': ('D', dict(ssa_pe=1))}
SMOKE_MIT = {'rd_pop_lif_memd_lr0.01_v0_wdx_e1': ('F', {}), 'rd_pop_lif_memd_lr0.01_v0_wdx_ht1_e1': ('F', dict(hippo_T=1)),
             'rd_pop_lif_memd_lr0.01_v0_wdx_ht2_e1': ('F', dict(hippo_T=2)),
             'rd_pop_lif_memd_nkm_lr0.01_v0_wdx_e1': ('F', dict(neo_key_mem='graded')),
             'rd_pop_lif_memd_nkms_lr0.01_v0_wdx_e1': ('F', dict(neo_key_mem='lif')),
             'spkall_lif_lr0.01_v0_wdx_e1': ('D', {}), 'spkall_lif_lr0.01_v0_wdx_ht1_e1': ('D', dict(hippo_T=1)),
             'spkall_lif_lr0.01_v0_wdx_ht2_e1': ('D', dict(hippo_T=2))}
DEF_SHD = dict(hippo_T=4, ssa_pe=0, attn_causal=0)
DEF_MIT = dict(hippo_T=4, neo_key_mem='none', attn_causal=0)
# keys the earlier registered F manifest lacks (added since; value in the new base)
NEWER_THAN_MANIFEST = dict(shd={'attn_causal': None, 'neo_key_mem': 'none'},          # attn_causal is a delta key (not in base)
                           mitbih={'attn_causal': None, 'neo_key_mem': None, 'neo_qform': 'none'})
# keys a stored config lacks: parser options added after the stored run; the value the new base holds (= the option default, off)
ADDED = dict(
    shd={'neo_qform': ('none', 'qa31 --neo_qform (default none)'), 'neo_key_mem': ('none', 'qa32 --neo_key_mem (default none)'),
         'attn_causal': (0, 'qa33 --attn_causal (default 0)')},
    mitbih={k: (v, 'parser option added after the stored run (default)') for k, v in dict(
        attn_causal=0, attn_scale_mult=1.0, aux_past='none', cls_head_dropout=0.0, ctx_epochs=16, ctx_shuffle=False, dh_lr=0.0,
        dh_tau_init='official', head_wd=None, hippo_attn=1, lr_warmup=-1.0, neo_bidir_merge='none', neo_current=0,
        neo_current_init=1.0, neo_dh=0, neo_from_hippo=0, neo_init='zero', neo_kd_drop=0.1, neo_kd_rank=0, neo_kd_w=0.0, neo_kd_wd=1.0,
        neo_key_mem='none', neo_key_neo=0, neo_late_fuse=0, neo_learn_tau=0, neo_linrec=0, neo_mcal=0, neo_mtq='none', neo_qform='none',
        neo_qpos=0, neo_query_u0=0, neo_readout=None, neo_sel_axis='shared', neo_sel_q=0.5, neo_sel_stat='pearson', neo_tau_eps='none',
        neo_trep=0, tau_lr=0.0, token_lpad=0, token_pad=0, token_step=0).items()})
# neo_readout: added after r1 (546d16ba5); the D base holds 'spike' (the spkall_lif default readout), F's stored rd config has it
ADDED_VALUE_BY_FAMILY = dict(mitbih={'neo_readout': {'D': 'spike'}})
STORED_WANT = dict(shd=dict(F=dict(cond='F', seed=42, epoch=50, data='SHD', hippo_T=4, ssa_pe=0),
                            D=dict(cond='D', seed=42, epoch=50, data='SHD', hippo_T=4, ssa_pe=0)),
                   mitbih=dict(F=dict(seed=42, epoch=30, hippo_T=4, ssa_pe=0, neo_neuron='pop_lif'),
                               D=dict(seed=42, epoch=30, hippo_T=4, ssa_pe=0, neo_neuron='sj_lif')))
EPOCHS = dict(shd=50, mitbih=30)
SNAPSHOT = dict(mitbih=REG.MIT_DATA)                     # check 6: root_path of the qa33 runs (Codex BV P1-3)


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def snapshot_root(base, log):
    """check 6: the smoke / stored root_path and the snapshot hold the same two registered CSV files; base root_path -> the snapshot"""
    old = {base[f].get('root_path') for f in ('F', 'D')}
    if len(old) != 1 or not isinstance(next(iter(old)), str):
        raise SystemExit(f'STOP: base F / D root_path {old} (want one path)')
    old = next(iter(old))
    for root in (old, SNAPSHOT['mitbih']):
        for name, want in sorted(REG.MIT_CSV_SHA.items()):
            q = os.path.join(root, name)
            if not os.path.isfile(q) or file_sha(q) != want:
                raise SystemExit(f'STOP: {q} is missing or its sha256 is not the registered {want}')
    for f in ('F', 'D'):
        base[f]['root_path'] = SNAPSHOT['mitbih']
    log(f'mitbih: root_path {old} -> the read-only snapshot {SNAPSHOT["mitbih"]} (both CSV sha256 equal at the two roots)')
    return old


def enc(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, tuple):
        return list(v)
    return v


def same(a, b):
    """value and type (1.0 is not 1, True is not 1); lists element by element"""
    if isinstance(a, list) or isinstance(b, list):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        return type(a) is type(b) and set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def diff(a, b):
    return {k: (a.get(k, '<missing>'), b.get(k, '<missing>')) for k in sorted(set(a) | set(b))
            if k not in a or k not in b or not same(a[k], b[k])}


def load_cfg(d):
    p = os.path.join(d, 'model_state', 'config.pt')
    if not os.path.isfile(p):
        raise SystemExit(f'STOP: no config.pt in {d}')
    c = torch.load(p, map_location='cpu')
    if not isinstance(c, dict):
        raise SystemExit(f'STOP: {p} is not a dict')
    return {k: enc(v) for k, v in c.items()}


def smoke_dirs(task, root):
    """{parent tag: run dir} of the smoke root (exactly the registered smoke runs, seed 42, 1 epoch)"""
    pat = os.path.join(root, 'SHD', '*', '*', '*') if task == 'shd' else os.path.join(root, 'MITBIH', '*', '*', '*')
    out = {}
    for d in sorted(glob.glob(pat)):
        tag = os.path.basename(os.path.dirname(d)).split('+')[1]
        if tag in out:
            raise SystemExit(f'STOP: two smoke runs for {tag}')
        out[tag] = d
    want = SMOKE_SHD if task == 'shd' else SMOKE_MIT
    if set(out) != set(want):
        raise SystemExit(f'STOP: smoke runs {sorted(out)} (want {sorted(want)})')
    return out


def build(task, smoke_root, stored_f, stored_d, log=print):
    rs, dk = RUNSPEC[task], DELTA[task]
    sm = smoke_dirs(task, smoke_root)
    cfgs = {t: load_cfg(d) for t, d in sm.items()}
    spec = SMOKE_SHD if task == 'shd' else SMOKE_MIT
    dflt = DEF_SHD if task == 'shd' else DEF_MIT
    first = {'F': 'F_pe0', 'D': 'D_pe0'} if task == 'shd' else {'F': 'rd_pop_lif_memd_lr0.01_v0_wdx_e1', 'D': 'spkall_lif_lr0.01_v0_wdx_e1'}
    base = {}
    for fam, t in first.items():
        c = cfgs[t]
        want = dict(dflt, seed=42, epoch=1, **(dict(cond=fam, data='SHD') if task == 'shd' else {}))
        bad = {k: (c.get(k), v) for k, v in want.items() if not same(c.get(k), v)}
        if bad:
            raise SystemExit(f'STOP: smoke {t} is not the {fam} T_h 4 default seed 42 1-epoch run: {bad}')
        base[fam] = {k: v for k, v in c.items() if k not in rs and k not in dk and k != 'seed'}
    log(f'{task}: base keys F {len(base["F"])}, D {len(base["D"])}; runspec {len(rs)}; delta {list(dk)} + seed')
    # 2. every smoke config = its family base + its own delta
    for t, (fam, dl) in spec.items():
        c = cfgs[t]
        exp = dict(base[fam], seed=42, epoch=1, **dflt)
        if task == 'shd':
            exp['cond'] = fam
        exp.update(dl)
        got = {k: v for k, v in c.items() if k not in rs}
        d_ = diff(exp, got)
        if d_:
            raise SystemExit(f'STOP: smoke {t} differs from base {fam} + its delta {dl}: {d_}')
    log(f'{task}: {len(spec)} smoke configs = family base + their own delta (no other key changes)')
    # 3. F vs D = the registered family keys
    fk = FAMILY_SHD if task == 'shd' else FAMILY_MIT
    d_ = diff(base['F'], base['D'])
    want = {k: v for k, v in fk.items()}
    if set(d_) != set(want) or any(not (same(d_[k][0], want[k][0]) and same(d_[k][1], want[k][1])) for k in want):
        raise SystemExit(f'STOP: base F vs D differ in {d_} (want the family keys {want})')
    log(f'{task}: base F vs D differ exactly in the registered family keys {sorted(want)}')
    # 4. the earlier registered F manifest
    prev = json.load(open(os.path.join(HERE, 'qa32_shd_config_manifest.json' if task == 'shd' else 'qa31_config_manifest.json')))['base']
    nm = NEWER_THAN_MANIFEST[task]
    pb = {k: v for k, v in prev.items() if k not in dk}
    d_ = diff(pb, base['F'])
    ok = all(k in nm and d_[k][0] == '<missing>' and (nm[k] is None or same(d_[k][1], nm[k])) for k in d_)
    gone = sorted(k for k in nm if nm[k] is None and k in base['F'])
    if not ok or gone:
        raise SystemExit(f'STOP: base F vs the earlier manifest: {d_} (explained: {nm}); delta keys found in base: {gone}')
    dv = {k: prev[k] for k in dk if k in prev}
    log(f'{task}: base F = earlier manifest base minus the delta keys {sorted(dv)} plus {sorted(d_)} (keys added since); earlier delta '
        f'values {dv}')
    # 5. the stored seed-42 configs
    explained = {}
    for fam, sd in (('F', stored_f), ('D', stored_d)):
        s = load_cfg(sd)
        w = STORED_WANT[task][fam]
        bad = {k: (s.get(k), v) for k, v in w.items() if not same(s.get(k), v)}
        if bad:
            raise SystemExit(f'STOP: stored {fam} config {sd} is not the seed-42 T_h 4 run: {bad}')
        exp = dict(base[fam], **dflt, epoch=EPOCHS[task], **(dict(cond=fam) if task == 'shd' else {}))
        got = {k: v for k, v in s.items() if k not in rs and k != 'seed'}
        d_ = diff(exp, got)
        ad = ADDED[task]
        for k, (vn, vs) in d_.items():
            if vs != '<missing>' or k not in ad:
                raise SystemExit(f'STOP: stored {fam}: unexplained difference {k}: new {vn!r} vs stored {vs!r}')
            want_v = ADDED_VALUE_BY_FAMILY.get(task, {}).get(k, {}).get(fam, ad[k][0])
            if not same(vn, want_v):
                raise SystemExit(f'STOP: stored {fam}: added key {k} has {vn!r} in the new base (want the default {want_v!r})')
        extra = sorted(k for k in s if k not in exp and k not in rs and k != 'seed')
        if extra:
            raise SystemExit(f'STOP: stored {fam} has keys the new config lacks: {extra}')
        explained[fam] = {k: ad[k][1] for k in d_}
        log(f'{task}: stored {fam} ({sd}): shared keys equal; lacks {len(d_)} keys, all added since: {sorted(d_)}')
    cond = {}
    E = EPOCHS[task]
    if task == 'shd':
        for k, (c, pe, ht, cz) in REG.SHD_NEW.items():
            cond[k] = dict(family=c, cond=c, hippo_T=int(ht) if ht else 4, ssa_pe=int(pe), attn_causal=int(cz) if cz else 0, epoch=E)
        for k, (c, pe) in REG.SHD_GATES.items():
            cond['gate' + k] = dict(family=k, cond=c, hippo_T=4, ssa_pe=int(pe), attn_causal=0, epoch=1)
    else:
        km = {'rd_pop_lif_memd_nkm': 'graded', 'rd_pop_lif_memd_nkms': 'lif'}
        for k, (c, ht) in REG.MIT_NEW.items():
            fam = 'D' if c == 'spkall_lif' else 'F'
            cond[k] = dict(family=fam, hippo_T=int(ht) if ht else 4, neo_key_mem=km.get(c, 'none'), attn_causal=0, epoch=E)
        for k in REG.MIT_GATES:
            cond['gate' + k] = dict(family=k, hippo_T=4, neo_key_mem='none', attn_causal=0, epoch=E)
    old_root = snapshot_root(base, log) if task == 'mitbih' else None
    note = (f'MODI 2026-12-24 qa33 / E35 ({task}): expected config.pt of a run = dict(base[family]) updated with cond[key] minus '
            f'"family", plus seed (int), plus the runspec keys (checked against the row / folder). base F / D = config.pt of the '
            f'1-epoch smoke runs (seed 42, T_h 4, bias off, no mask) at the registering code without seed / delta / runspec; every '
            f'other smoke config = its base + its own delta; F vs D differ exactly in {sorted(fk)}; base F = the earlier registered '
            f'manifest base apart from the delta keys and the keys added since; base F / D = the stored seed-42 config of the family on '
            f'every shared key; the stored configs lack only parser options added since ({ {f: sorted(v) for f, v in explained.items()} }).')
    if old_root:
        note += (f' root_path = the read-only data snapshot {SNAPSHOT["mitbih"]} (Codex BV P1-3; the smoke and stored runs read the same '
                 f'two CSV files, sha256 registered in qa33_reg.MIT_CSV_SHA, from {old_root}).')
    return dict(note=note, runspec=list(rs), base=base, cond=cond)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('shd', 'mitbih'), required=True)
    ap.add_argument('--smoke', required=True, help='the smoke log root (log/scratch-qa33-smoke or log/scratch-qa33-smoke-m)')
    ap.add_argument('--stored_F', required=True)
    ap.add_argument('--stored_D', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--check', action='store_true', help='compare with the existing manifest instead of writing')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(HERE, OUT[a.task])
    m = build(a.task, a.smoke, a.stored_F, a.stored_D)
    if a.check:
        old = json.load(open(out))
        if json.dumps(old, sort_keys=True) != json.dumps(m, sort_keys=True):
            raise SystemExit(f'STOP: {out} differs from the rebuilt manifest')
        print(f'CHECK PASS: {out} = the rebuilt manifest')
        return m
    if os.path.exists(out):
        raise SystemExit(f'STOP: {out} exists (use --check, or remove it first)')
    with open(out, 'x') as f:
        json.dump(m, f, indent=1, sort_keys=True)
        f.write('\n')
    print(f'wrote {out} (base F {len(m["base"]["F"])} / D {len(m["base"]["D"])} keys, {len(m["cond"])} cond entries)')
    return m


if __name__ == '__main__':
    main()

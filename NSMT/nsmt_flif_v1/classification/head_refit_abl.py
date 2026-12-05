"""MODI 2026-12-05 (Neocortex-removal ablation, user request 12-05 "Neocortex를 제거했을 때 어떻게 변하는지 ablation study ...
pop LIF (나) + wd3 & ETT 데이터셋 전부(720 예측 길이만)"). Analysis only, no network training.
The w/o-Neocortex model of pop LIF (나) (rd_pop_lif_memd) is the stored Spikformer(DE) run spkall_lif: with the Neocortex removed the
hippocampus queries can no longer come from the Neocortex membrane (hippo_xattn_mode query), so they come from the hippocampus itself,
which is SSA_rel_scl with q_from_kv False = --hippo_ssa; same runner HP table, hippo_T 4, neuron_all lif, pe 0, head and data path.
The wd3 head refit (head_refit_len.fit with L = None: body frozen, linear head without bias, data-scale L1, AdamW lr 1e-3, weight decay
3, epoch by validation L1; the same code path as flif-v1-ett-hwd3grid / flif-v1-ett-headrefit / flif-v1-ett-lenp8-refit) exists for
every ablation cell except Spikformer(DE) on ETTh1 / ETTm1, which this script adds:
  p8_s4    flif-v1-ett-nswap  spkall_lif, runner default patch 8 / stride 4 (no patch field), ETTh1 / ETTm1 H720 x seeds 42 / 7 / 2026
  p32_s16  flif-v1-ett-m1     spkall_lif, patch=32 (stride 16),                    ETTh1 / ETTm1 H720 x seeds 42 / 7 / 2026
Missing / duplicate rows, SKIP lines, other overrides, pe != 0, seq_len != 96, wrong patch in the run folder or the token count, or a
trained head that does not reproduce the logged test MSE / MAE (|diff| <= 2e-6, inside fit) stop before any output.
usage (classification folder): python head_refit_abl.py --out <dir> [--shard i/k] [--list]
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
import head_refit_len as HL  # noqa: E402

HR = HL.HR
COND = 'spkall_lif'
SOURCES = {'p8_s4': ('flif-v1-ett-nswap', None, 8, 24), 'p32_s16': ('flif-v1-ett-m1', '32', 32, 6)}   # suite, patch field, patch, tokens
DSS, PL, SEEDS = ('ETTh1', 'ETTm1'), 720, (42, 7, 2026)
EMB = {'ETTh1': 32, 'ETTm1': 64}


def stored(name):
    suite, pf, _, _ = SOURCES[name]
    out = {}
    for ln in open(os.path.join(HR.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise SystemExit(f'STOP: {suite} has a SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] != COND or d['ds'] not in DSS or d['pl'] != str(PL) or d.get('patch') != pf:
            continue
        if any(k in d for k in HL.OVERRIDES if k != 'patch'):
            continue                                   # other variants (mean head, stride, ...) are not the ablation rows
        if d.get('seq_len') != '96' or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('vpe') != '4':
            raise SystemExit(f'STOP: {suite} {d["ds"]} {d["seed"]}: seq_len {d.get("seq_len")} pe {d.get("pe")} wdx {d.get("wdx")} vpe {d.get("vpe")}')
        k = (d['ds'], int(d['seed']))
        if k in out:
            raise SystemExit(f'STOP: duplicate {k} in {suite}')
        out[k] = d
    want = {(ds, s) for ds in DSS for s in SEEDS}
    if set(out) != want:
        raise SystemExit(f'STOP: {suite} rows {sorted(out)} != {sorted(want)}')
    return out


def runs():
    todo = []
    for name, (suite, _, P, _) in SOURCES.items():
        st = stored(name)
        for ds in DSS:
            for s in SEEDS:
                d = st[(ds, s)]
                if f'+patch_size+{P}+' not in d['dir'] or '_ssaT4_nope_nalif_wdx_vpe4' not in d['dir']:
                    raise SystemExit(f'STOP: {d["dir"]}: not patch {P} / spkall_lif')
                todo.append((name, ds, s, d))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    todo = runs()
    todo.sort(key=lambda t: (t[0] != 'p8_s4', t[1] != 'ETTm1', t[2]))   # heaviest first (ETTm1 at 24 tokens)
    if a.list:
        for t in todo:
            print(*t[:3], t[3]['dir'])
        print(f'{len(todo)} runs')
        return
    os.makedirs(a.out, exist_ok=True)
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    i, k = map(int, a.shard.split('/'))
    for j, (name, ds, s, d) in enumerate(todo):
        if j % k != i:
            continue
        fn = os.path.join(a.out, f'run_sf_{name}_{ds}_{PL}_{s}.json')
        if os.path.exists(fn):
            continue
        r = HL.fit(d, PL, None)
        tok = SOURCES[name][3]
        if r['seq_len'] != 96 or r['feat_dim'] != tok * EMB[ds]:
            raise SystemExit(f'STOP: {d["dir"]}: seq_len {r["seq_len"]} feat_dim {r["feat_dim"]} (expected {tok} x {EMB[ds]})')
        r.update(group=f'sf_{name}', cond=COND, suite=SOURCES[name][0], sha=sha)
        json.dump(r, open(fn, 'w'), indent=1)
        w = r['wd3']
        print(f"sf {name} {ds} H{PL} {s}: head {r['head']['test'][0]:.5f}/{r['head']['test'][1]:.5f} wd3 {w['test'][0]:.5f}/{w['test'][1]:.5f} "
              f"(ep {w['epoch']}) feat {r['feat_dim']} peak {r['peak_gpu_gb']:.1f} GB {r['time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()

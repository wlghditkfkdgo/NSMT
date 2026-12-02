"""MODI 2026-12-02 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-02 03:05 as REPORT ONLY; no training, no decision):
(A) Neocortex firing rate per layer (input = encoding_neo, layer i = time_block.Mem.i) of every run of the nswap model set that the
    summary uses (summarize_nswap.load: same picks, same fail-closed checks), read from the tested model's log/neuron_energy.csv; the
    number of runs in which a Neocortex layer never spiked on the whole test set (rho exactly 0). Answers "did the DH Neocortex fire?".
(B) How far the learnable time constants moved (tau_reach style, 12-01): DH tau_n [unit, branch] / tau_m [unit] (official
    parameters; decay sigmoid(p), i.e. tau = 1 + exp(p) in our Euler-LIF terms) and the pop LIF (나) tau lr 0.02 control's rho
    (tau = 1 + exp(rho); branch init log(tau0 - 1), tau0 = 4 / 8 / 16 / 32; soma init log(2 - 1) = 0). |change| in parameter units against
    the reach of AdamW (about lr per step if the gradient kept one sign): ETT lr x steps to the tested (best-validation) checkpoint (upper
    bound: ReduceLROnPlateau ignored); MIT-BIH the warm-up + cosine sum over 30 epochs (as tau_reach_mitbih.py). Share of units whose tau
    moved by more than 10 %.
    The DH initial values are random (U(2, 6), U(0, 4)): they are recovered by rebuilding the model exactly as the training script did
    (set_random_seed(seed), [data loaders], LOAD_MODEL) and accepted only if the rebuilt connection masks of all three DH layers equal the
    checkpoint's (the masks are drawn in the same constructor, right after tau_m / tau_n); otherwise STOP.
    Reference for P2 (pre-registered: "tau lr 0.02 moves rho much more than bdlt, ETT median >= 5x"): the pop LIF (나) learnable-tau runs
    of flif-v1-ett-bdlt (model lr, ETTh2 / ETTm2, patch 32 / 16) and flif-v1-mitbih-bdlt (pop LIF only), same statistics.
Writes forecasting/results/flif-v1-nswap-neo.{md,json}.
usage (classification folder): python report_nswap_neo.py
"""
import csv
import json
import math
import os
import sys
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.append(os.path.join(ROOT, 'forecasting'))            # after classification/: model.py / load_model.py are the classification ones
import summarize_nswap as S  # noqa: E402

OUT = os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-nswap-neo')
MIT_SPE = math.ceil(76612 / 512)
MIT_E = 30


def stop(msg):
    sys.exit(f'STOP: {msg}')


def part(name):
    name = name[len('inner.'):] if name.startswith('inner.') else name
    if name.startswith('encoding_neo.'):
        return 'input'
    if name.startswith('time_block.Mem.'):
        return 'layer ' + name.split('.')[2]
    return None


# ------------------------------------------------------------------------------------------------------------- (A) firing
def neo_rates(d):
    p = os.path.join(d['dir'], 'log', 'neuron_energy.csv')
    if not os.path.isfile(p):
        stop(f'missing {p}')
    out = {}
    for r in csv.DictReader(open(p)):
        if r['path'] != 'neo':
            continue
        pt = part(r['module'])
        if pt is None:
            stop(f'{p}: Neocortex module {r["module"]} outside encoding_neo / time_block')
        x = float(r['rho'])
        if not math.isfinite(x):
            stop(f'{p}: non-finite rho')
        if pt in out:
            stop(f'{p}: two rows for {pt}')
        out[pt] = x
    if sorted(out) != ['input', 'layer 0', 'layer 1']:
        stop(f'{p}: Neocortex parts {sorted(out)}')
    return out


# ------------------------------------------------------------------------------------------------------------- (B) tau
def steps_ett(d):
    be, _, _, st = d['best_epoch_val_epochs'].split(':')
    s, spe = st.split('/')
    return int(be) * int(spe) + int(s)


def reach(task, d, lr):
    if task == 'ett':
        return lr * steps_ett(d)
    return sum(lr * (e + 1) if e < 1 else lr * 0.5 * (1 + math.cos(math.pi * (e - 1) / (MIT_E - 1))) for e in range(MIT_E)) * MIT_SPE


def ckpt(task, d):
    sd = torch.load(os.path.join(d['dir'], 'model_state', 'checkpoint.pth' if task == 'ett' else 'best+model.pt'), map_location='cpu')
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    return {(k[len('inner.'):] if k.startswith('inner.') else k): v for k, v in sd.items() if torch.is_tensor(v)}


def rebuild_dh(task, d, sd):
    """initial DH parameters of run d: rebuild as the training script did; accept only if all DH masks equal the checkpoint's."""
    from config import set_random_seed
    from load_model import LOAD_MODEL
    cfg = torch.load(os.path.join(d['dir'], 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    masks = {k: v for k, v in sd.items() if k.endswith('.mask') and part(k)}
    if len(masks) != 3:
        stop(f'{d["dir"]}: {len(masks)} DH masks in the checkpoint')
    tried = []
    for loaders in (False, True):
        set_random_seed(int(a.seed))
        if loaders:
            if task == 'ett':
                from train_forecast import data_args
                from data_provider.data_factory import data_provider
                da = data_args(a, a)
                for fl in ('train', 'val', 'test'):
                    data_provider(da, fl)
            else:
                from dataloader import create_loader
                create_loader(train=True, batch_size=a.batch_size, num_classes=a.num_classes,
                              data_root=a.root_path + '/5class_mitbih_train_7_187.csv', train_val_ratio=None, data_window_size=187,
                              sampling='None', num_workers=0)
                create_loader(train=False, batch_size=a.batch_size, num_classes=a.num_classes,
                              data_root=a.root_path + '/5class_mitbih_test_3_187.csv', data_window_size=187, num_workers=0)
        body = LOAD_MODEL[a.model](a, True)
        init = {k: v.detach().clone() for k, v in body.state_dict().items()}
        same = all(torch.equal(init[k], masks[k]) for k in masks)
        tried.append(same)
        if same:
            return init, ('with loaders' if loaders else 'plain')
    stop(f'{d["dir"]}: rebuilt DH masks differ from the checkpoint (plain / with loaders: {tried})')


def move_stats(pairs, rch):
    """pairs: list of (init, final) tensors in parameter units p (tau = 1 + exp(p)). Returns stats over all elements."""
    a = torch.cat([i.double().flatten() for i, _ in pairs]); b = torch.cat([f.double().flatten() for _, f in pairs])
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        stop('non-finite tau parameter')
    dp = (b - a).abs()
    t0, t1 = 1 + a.exp(), 1 + b.exp()
    rel = t1 / t0 - 1
    return dict(n=int(dp.numel()), med_dp=float(dp.median()), p90_dp=float(dp.quantile(.9)), max_dp=float(dp.max()),
                med_dp_over_reach=float(dp.median()) / rch, max_dp_over_reach=float(dp.max()) / rch,
                tau0_med=float(t0.median()), tau1_med=float(t1.median()), tau0_q=[float(t0.quantile(q)) for q in (.1, .9)],
                tau1_q=[float(t1.quantile(q)) for q in (.1, .9)], up10=float((rel > .1).double().mean()), down10=float((rel < -.1).double().mean()))


def tau_runs(task, model, runs, kind):
    """kind 'dh' | 'pop': per run -> {(part, which): (init, final)} and reach (lr 0.02 for DH and tl; model lr for bdlt)."""
    out = []
    for d in runs:
        sd = ckpt(task, d)
        pr = {}
        if kind == 'dh':
            init, how = rebuild_dh(task, d, sd)
            for k, v in sd.items():
                if (k.endswith('.tau_n') or k.endswith('.tau_m')) and part(k):
                    pr.setdefault((part(k), 'tau_n (branch)' if k.endswith('tau_n') else 'tau_m (soma)'), []).append((init[k], v))
            if len(pr) != 6:
                stop(f'{d["dir"]}: DH tau tensors {sorted(pr)}')
            lr = 0.02
        else:
            how = 'fixed init'
            for k, v in sd.items():
                if k.endswith('tau_s_rho') and part(k):
                    pr.setdefault((part(k), 'soma'), []).append((torch.zeros_like(v), v))
                elif k.endswith('tau_rho') and part(k):
                    if v.ndim != 2 or v.shape[-1] != 4:
                        stop(f'{d["dir"]}: {k} shape {tuple(v.shape)}')
                    rho0 = torch.log(torch.tensor([4., 8., 16., 32.], dtype=v.dtype) - 1.).reshape(1, -1).expand_as(v)
                    pr.setdefault((part(k), 'branch'), []).append((rho0, v))
            if not pr:
                stop(f'{d["dir"]}: no tau_rho in the Neocortex')
            lr = float(d['taulr']) if 'taulr' in d else (float(d['lr']) if task == 'mit' else lr_ett(d))
        out.append(dict(d=d, pairs=pr, reach=reach(task, d, lr), how=how, lr=lr))
    return out


def lr_ett(d):
    import re
    for ln in open(os.path.join(d['dir'], 'logargs.txt')):
        m = re.match(r'^lr-+(.*)$', ln.rstrip('\n'))
        if m:
            return float(m.group(1))
    stop(f'{d["dir"]}: no lr in logargs.txt')


def pooled(rs):
    """pool all runs: per (part, which) -> stats, reach = median over runs (runs differ in steps)."""
    keys = sorted({k for r in rs for k in r['pairs']})
    rch = sorted(r['reach'] for r in rs)[len(rs) // 2]
    out = {}
    for p, w in keys:                                  # a part may be missing in some runs (bdlt ETTh2: one Neocortex layer)
        xs = [x for r in rs for x in r['pairs'].get((p, w), [])]
        out[f'{p} {w}'] = dict(move_stats(xs, rch), runs=sum((p, w) in r['pairs'] for r in rs))
    return out, rch


def main():
    M, sha = S.load(ROOT)
    L = [f'# nswap Neocortex: firing rate per layer and learned time constants (report only; code {sha})', '']
    out = {'sha': sha, 'firing': {}, 'tau': {}}
    # (A)
    L += ['## (A) Neocortex firing rate per layer (test set, tested model; mean over runs; runs with rho exactly 0 in brackets)', '',
          '| task | model | point | input | layer 0 | layer 1 | runs with a silent layer | runs silent in all 3 |', '|---|---|---|---|---|---|---|---|']
    order = [('dh', 'p32'), ('tl', 'p32'), ('pop', 'p32'), ('sel', '8/4'), ('q1', '8/4'), ('pop', '8/4'), ('sel', '16/8'), ('q1', '16/8'), ('pop', '16/8')]
    for task in ('ett', 'mit'):
        for m, p in order:
            g = M[(task, m, p)]
            rates = {k: neo_rates(d) for k, d in g.items()}
            cells = []
            for pt in ('input', 'layer 0', 'layer 1'):
                xs = [r[pt] for r in rates.values()]
                cells.append(f'{sum(xs) / len(xs):.5f} ({sum(x == 0 for x in xs)}/{len(xs)})')
            sl = sum(any(r[pt] == 0 for pt in r) for r in rates.values()); sa = sum(all(r[pt] == 0 for pt in r) for r in rates.values())
            L.append(f"| {'ETT' if task == 'ett' else 'MIT-BIH'} | {S.NAMES[m]} | {p} | {' | '.join(cells)} | {sl}/{len(rates)} | {sa}/{len(rates)} |")
            out['firing'][f'{task} {m} {p}'] = {' '.join(k): v for k, v in rates.items()}
    dh_rows = []
    for task in ('ett', 'mit'):
        for k, d in sorted(M[(task, 'dh', 'p32')].items()):
            r = neo_rates(d)
            dh_rows.append(f"| {'ETT' if task == 'ett' else 'MIT-BIH'} | {' '.join(k)} | {r['input']:.6f} | {r['layer 0']:.6f} | {r['layer 1']:.6f} | "
                           f"{float(d['mse'] if task == 'ett' else d['f1']):.6f} |")
    L += ['', '### DH-SNN Neocortex per run', '', '| task | run | input | layer 0 | layer 1 | test MSE / macro-F1 |', '|---|---|---|---|---|---|'] + dh_rows
    # (B)
    L += ['', '## (B) learned time constants', '',
          'p = the trained parameter (DH tau_n, tau_m; pop LIF rho); tau = 1 + exp(p) in time steps. |dp| in parameter units; reach = '
          'AdamW lr x steps (ETT, to the tested checkpoint, plateau decay ignored) or the warm-up + cosine sum (MIT-BIH), median over runs. '
          'up / down 10 % = share of elements whose tau grew / shrank by more than 10 %.', '',
          '| task | model | runs (init) | element | n | tau start median (10-90 %) | tau end median (10-90 %) | median abs dp | p90 | max | reach | '
          'median / reach | up 10 % | down 10 % |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    groups = [('dh', 'DH-SNN Neocortex, tau lr 0.02', 'dh'), ('tl', 'pop LIF (나), tau lr 0.02', 'pop')]
    bd = {'ett': [d for d in S.read(ROOT, 'ett', 'flif-v1-ett-bdlt') if d['cond'] == 'rd_pop_lif_memd_ltau'],
          'mit': [d for d in S.read(ROOT, 'mit', 'flif-v1-mitbih-bdlt') if d['cond'].endswith('_ltau') and 'pop_lif' in d['cond']]}
    for task in ('ett', 'mit'):
        if not bd[task] or any(not math.isfinite(float(d['mse' if task == 'ett' else 'f1'])) for d in bd[task]):
            stop(f'bdlt {task}: {len(bd[task])} pop LIF learnable-tau runs')
        sets = [(m, name, tau_runs(task, m, list(M[(task, m, 'p32')].values()), kind)) for m, name, kind in groups]
        sets.append(('bdlt', 'pop LIF (나) learnable tau, model lr (bdlt, reference)', tau_runs(task, 'bdlt', bd[task], 'pop')))
        for m, name, rs in sets:
            st, rch = pooled(rs)
            hows = sorted({r['how'] for r in rs})
            out['tau'][f'{task} {m}'] = dict(stats=st, reach=rch, runs=len(rs), init=hows, lr=sorted({r['lr'] for r in rs}))
            for el, s in st.items():
                L.append(f"| {'ETT' if task == 'ett' else 'MIT-BIH'} | {name} | {s['runs']}/{len(rs)} ({', '.join(hows)}) | {el} | {s['n']} | "
                         f"{s['tau0_med']:.2f} ({s['tau0_q'][0]:.2f}-{s['tau0_q'][1]:.2f}) | {s['tau1_med']:.2f} ({s['tau1_q'][0]:.2f}-{s['tau1_q'][1]:.2f}) | "
                         f"{s['med_dp']:.4f} | {s['p90_dp']:.4f} | {s['max_dp']:.4f} | {rch:.2f} | {s['med_dp_over_reach']:.4f} | "
                         f"{100 * s['up10']:.1f} % | {100 * s['down10']:.1f} % |")
    # P2 ratio: pop LIF tau lr 0.02 vs bdlt, branch elements pooled over the three Neocortex parts
    L += ['', '### P2 check (pop LIF (나) branch rho, median |drho| over all branch elements of all runs)', '']
    for task in ('ett', 'mit'):
        sa, sb = out['tau'][f'{task} tl']['stats'], out['tau'][f'{task} bdlt']['stats']
        ks = [k for k in sa if k.endswith('branch') and k in sb]
        L.append(f"- {'ETT' if task == 'ett' else 'MIT-BIH'}: " + '; '.join(
            f"{k[:-7]}: tau lr 0.02 {sa[k]['med_dp']:.4f} ({sa[k]['runs']} runs) vs bdlt {sb[k]['med_dp']:.4f} ({sb[k]['runs']} runs), "
            f"ratio {sa[k]['med_dp'] / sb[k]['med_dp']:.1f}x" for k in ks))
        out['tau'][f'{task} P2 ratio'] = {k: sa[k]['med_dp'] / sb[k]['med_dp'] for k in ks}
    L += ['', 'bdlt reference: ETT = ETTh2 / ETTm2 at patch 32 / stride 16 (another dataset pair than this batch); MIT-BIH = the same task.']
    json.dump(out, open(OUT + '.json', 'w'), indent=1)
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

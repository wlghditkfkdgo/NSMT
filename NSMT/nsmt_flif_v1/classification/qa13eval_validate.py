"""MODI 2026-12-13 (Codex re-audit G, P1 on fillpos_eval.py / causal_eval.py: the row checks of the registered evaluation (commit
beee79650, pre-registration docs/MODI_PROJECT_LOG.md 2026-12-13 17:00 KST) do not check every nested value's range or the derived
quantities). This validator re-checks the rows that evaluation wrote, WITHOUT re-measuring and without rewriting them (their
eval_sha stays the registered evaluation commit; this script's own commit is recorded separately as validator_sha):
  0. the measurement code is unchanged since the evaluation commit (git diff of every .py under NSMT/nsmt_flif_v1 and NSMT/scripts
     between that commit and HEAD may only add this validator, its test and qa13_diag.py);
  1. the module's own load() + check_row() with the evaluation sha (schema, identity, gates);
  2. deep checks: every number in its range, every position list of length N, counts as integers, and every derived quantity
     recomputed from the stored ones (fillpos: share = V_pos / (V_pos + V_within), a = 1 - 1 / tau, the common part has no
     within-position variance and the deviation part no between-position variance, n_layers = the stored configs' Neocortex layers;
     Codex results audit H (P2): V_within(first) = V_within(zero) + V_within(dev) + cross_within, |cross_within| and
     |V_pos(first) - V_pos(zero) - V_pos(term)| within their Cauchy-Schwarz bounds, V_pos(term) = V_pos(common);
     causal: d_rel = d / spread, carried = mean d_rel after r, at_S = mean d_rel on S, flip = n_flip / n with 0 <= n_flip <= n, a
     non-negative standard error, the logit spread dz / dz_rel equal for every condition of a row, d = 0 before the source, the
     untrained rows the same way);
  3. the readings recomputed by the module's readings() / numbers() equal readings.json bit for bit (after a JSON round trip).
Writes validation.json next to readings.json. usage (classification folder): python qa13eval_validate.py --task mb|ett --what fillpos|causal
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cvp_eval as C  # noqa: E402

REG = 'beee79650'                                                     # the registered evaluation commit (17:00 KST entry)
ALLOWED_NEW = {'NSMT/nsmt_flif_v1/classification/qa13eval_validate.py', 'NSMT/nsmt_flif_v1/classification/test_qa13eval_validate.py',
               'NSMT/nsmt_flif_v1/classification/qa13_diag.py', 'NSMT/nsmt_flif_v1/classification/test_qa13_diag_rows.py',
               'NSMT/nsmt_flif_v1/classification/scripts/qa13diag_run.sh', 'NSMT/nsmt_flif_v1/classification/qa13eval_tables.py'}
TOL_SUM = 1e-6        # Codex results audit H (P2): relative tolerance of the decomposition variance sums (stored MIT-BIH max 2.04e-10)


def fail(msg):
    raise RuntimeError(f'VALIDATION FAIL: {msg}')


def git(*a):
    return subprocess.run(['git', '-C', HERE] + list(a), capture_output=True, text=True, check=True).stdout.strip()


def code_unchanged():
    top = git('rev-parse', '--show-toplevel')
    if subprocess.run(['git', '-C', top, 'merge-base', '--is-ancestor', REG, 'HEAD']).returncode != 0:
        fail(f'{REG} is not an ancestor of HEAD')
    ch = subprocess.run(['git', '-C', top, 'diff', '--name-only', REG, 'HEAD', '--', 'NSMT/nsmt_flif_v1/*.py', 'NSMT/nsmt_flif_v1/*.sh',
                         'NSMT/scripts/*.py', 'NSMT/scripts/*.sh'], capture_output=True, text=True, check=True).stdout.split()
    if set(ch) - ALLOWED_NEW:
        fail(f'measurement code changed since {REG}: {sorted(set(ch) - ALLOWED_NEW)}')
    if subprocess.run(['git', '-C', top, 'diff', '--quiet', 'HEAD', '--', 'NSMT/nsmt_flif_v1/*.py', 'NSMT/scripts/*.py']).returncode != 0:
        fail('tracked code differs from HEAD')
    return git('rev-parse', '--short=9', 'HEAD'), sorted(ch)


class V:
    def __init__(self, where):
        self.where, self.n = where, 0

    def need(self, c, what):
        self.n += 1
        if not c:
            fail(f'{self.where}: {what}')

    def num(self, x, what, lo=-math.inf, hi=math.inf):
        self.need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi,
                  f'{what} = {x} outside [{lo}, {hi}]')

    def close(self, a, b, what, rel=1e-9):
        self.need(abs(a - b) <= rel * (1. + abs(b)), f'{what}: stored {a} vs recomputed {b}')

    def vlist(self, x, n, what, lo=-math.inf, hi=math.inf):
        self.need(isinstance(x, list) and len(x) == n, f'{what}: length {len(x) if isinstance(x, list) else type(x)} (want {n})')
        for i, v in enumerate(x):
            self.num(v, f'{what}[{i}]', lo, hi)


# ---------------------------------------------------------------------------------------------------------------- fillpos
def vd_ok(v, x, what, decode):
    want = {'v_pos', 'v_within', 'share', 'norm'} | ({'pos_acc'} if decode else set())
    v.need(isinstance(x, dict) and set(x) == want, f'{what}: keys {sorted(x) if isinstance(x, dict) else x}')
    v.num(x['v_pos'], f'{what} V_pos', 0.); v.num(x['v_within'], f'{what} V_within', 0.); v.num(x['norm'], f'{what} norm', 0.)
    v.num(x['share'], f'{what} share', 0., 1.)
    v.need(x['v_pos'] + x['v_within'] > 0, f'{what}: zero variance')
    v.close(x['share'], x['v_pos'] / (x['v_pos'] + x['v_within']), f'{what} share')
    if decode:
        v.num(x['pos_acc'], f'{what} position decoding', 0., 1.)


def deep_fillpos(F, task, r, cfg_layers):
    v = V(f'fillpos {task} {r["key"]}')
    N, K = F.NTOK[task], F.K
    nl = r['n_layers']
    v.need(isinstance(nl, int) and set(cfg_layers.values()) == {nl}, f'n_layers {nl} vs stored configs {cfg_layers}')
    for cn, cell in r['cells'].items():
        for s, x in cell.items():
            w = f'{cn} {s}'
            if s == 'token_zero_share':
                v.vlist(x, N, w, 0., 1.)
            elif s in ('residue', 'residue_raw'):
                v.vlist(x, N, w, hi=1.)
            elif s.endswith('.rate'):
                v.num(x, w, 0., 1.)
            elif s == 'replay_rel':
                v.num(x, w, 0., F.TOL_REPLAY)
            else:
                vd_ok(v, x, w, True)
    for w_, g in r['gate'].items():
        v.num(g['share'], f'gate {w_} share', 0., F.TOL_GATE); v.num(g['pos_acc'], f'gate {w_} position', 0., F.TOL_GATE)
    for w_, dw in r['decomp'].items():
        for j, dn in dw.items():
            v.num(dn['identity_rel'], f'{w_} {j} identity', 0., F.TOL_ID)
            br = dn['branches']
            v.need(isinstance(br, list) and len(br) == K, f'{w_} {j}: {len(br)} branches')
            taus = []
            for k, b in enumerate(br):
                wk = f'{w_} {j} b{k}'
                v.need(isinstance(b, dict) and set(b) == {'tau', 'a', 'weight_mean', 'zero', 'first', 'term', 'common', 'dev', 'cross_within'},
                       f'{wk}: keys {sorted(b) if isinstance(b, dict) else b}')
                v.num(b['tau'], f'{wk} tau', 1. + 1e-12); v.close(b['a'], 1. - 1. / b['tau'], f'{wk} decay factor')
                v.num(b['weight_mean'], f'{wk} soma weight mean'); v.num(b['cross_within'], f'{wk} cross term')
                for nm in ('zero', 'first', 'term', 'common', 'dev'):
                    x = b[nm]
                    v.need(isinstance(x, dict) and set(x) == {'v_pos', 'v_within', 'share', 'norm'}, f'{wk} {nm} keys')
                    v.num(x['v_pos'], f'{wk} {nm} V_pos', 0.); v.num(x['v_within'], f'{wk} {nm} V_within', 0.); v.num(x['norm'], f'{wk} {nm} norm', 0.)
                    if x['v_pos'] + x['v_within'] > 0:
                        v.num(x['share'], f'{wk} {nm} share', 0., 1.)
                        v.close(x['share'], x['v_pos'] / (x['v_pos'] + x['v_within']), f'{wk} {nm} share')
                v.need(b['common']['v_within'] <= 1e-9 * (1. + b['common']['v_pos']), f'{wk}: common part has within-position variance')
                v.need(b['dev']['v_pos'] <= 1e-9 * (1. + b['dev']['v_within']), f'{wk}: deviation part has between-position variance')
                v.close(b['term']['v_within'], b['dev']['v_within'], f'{wk}: init-term within variance = deviation within variance', rel=1e-7)
                # Codex results audit H (P2): the variance sums of first = zero + term (term = common + dev)
                z, fi, tm, dv = b['zero'], b['first'], b['term'], b['dev']
                sc_w = 1. + z['v_within'] + dv['v_within'] + fi['v_within']
                v.need(abs(fi['v_within'] - (z['v_within'] + dv['v_within'] + b['cross_within'])) <= TOL_SUM * sc_w,
                       f'{wk}: V_within(first) != V_within(zero) + V_within(dev) + cross ({fi["v_within"]} vs '
                       f'{z["v_within"] + dv["v_within"] + b["cross_within"]})')
                v.need(abs(b['cross_within']) <= 2. * math.sqrt(z['v_within'] * dv['v_within']) * (1. + 1e-6) + TOL_SUM * sc_w,
                       f'{wk}: within cross term beyond the Cauchy-Schwarz bound')
                v.close(tm['v_pos'], b['common']['v_pos'], f'{wk}: init-term between variance = common-part between variance', rel=1e-7)
                sc_p = 1. + z['v_pos'] + tm['v_pos'] + fi['v_pos']
                v.need(abs(fi['v_pos'] - z['v_pos'] - tm['v_pos']) <= 2. * math.sqrt(z['v_pos'] * tm['v_pos']) * (1. + 1e-6) + TOL_SUM * sc_p,
                       f'{wk}: V_pos(first) - V_pos(zero) - V_pos(term) beyond the Cauchy-Schwarz bound')
                taus.append(b['tau'])
            v.need(all(abs(t - u) <= 1e-9 * u for t, u in zip(taus, (4., 8., 16., 32.))), f'{w_} {j}: taus {taus}')
    return v.n


# ---------------------------------------------------------------------------------------------------------------- causal
def pm_ok(v, P, task, n, what):
    v.num(P['dz'], f'{what} dz', 0.); v.num(P['dz_rel'], f'{what} dz_rel', 0.)
    v.need(P['n'] == n, f'{what} n {P["n"]}')
    if task == 'mb':
        v.need(isinstance(P['n_flip'], int) and not isinstance(P['n_flip'], bool) and 0 <= P['n_flip'] <= n, f'{what} n_flip {P["n_flip"]}')
        v.close(P['flip'], P['n_flip'] / n, f'{what} flip share', rel=1e-12)
        v.num(P['dmargin'], f'{what} margin change'); v.num(P['dmargin_se'], f'{what} margin s.e.', 0.)
        v.num(P['dce'], f'{what} CE change'); v.num(P['df1'], f'{what} F1 change', -100., 100.)
    else:
        v.num(P['dmse_pct'], f'{what} MSE change', -100.); v.num(P['dmae_pct'], f'{what} MAE change', -100.)
    return P['dz'] / P['dz_rel'] if P['dz_rel'] > 0 else None


def rel_ok(v, d, dr, spread, S, r, N, what, carried, at_S):
    v.vlist(d, N, f'{what} d', 0.); v.vlist(dr, N, f'{what} d_rel', 0.)
    for t in range(N):
        v.close(dr[t], d[t] / spread[t], f'{what} d_rel[{t}]')
    for t in range(min(S)):
        v.need(d[t] == 0., f'{what}: change {d[t]} before the source at {t}')
    v.close(carried, float(np.mean(dr[r + 1:])), f'{what} carried')
    v.close(at_S, float(np.mean([dr[t] for t in S])), f'{what} at_S')


def deep_causal(CE, task, r):
    v = V(f'causal {task} {r["key"]}')
    N, n = CE.NTOK[task], r['n']
    v.vlist(r['spread'], N, 'spread', 1e-12); v.vlist(r['spread_memoff'], N, 'memory-off spread', 1e-12)
    v.num(r['sigma'], 'sigma', 1e-12)
    zspread = []
    for fk, rows in r['fam'].items():
        for ks, rr in rows.items():
            k, w = int(ks), f'{fk} {ks}'
            S, rpos = rr['S'], rr['r']
            v.need(S == [k - 1, k] and rpos == k, f'{w}: S / r')
            rel_ok(v, rr['d'], rr['d_rel'], r['spread'], S, rpos, N, w, rr['carried'], rr['at_S'])
            v.num(rr['memoff_at_S'], f'{w} memory-off at S', 0.); v.need(rr['memoff_after'] == 0., f'{w} memory-off after r')
            v.num(rr['tok_change'], f'{w} token change', 1e-12); v.num(rr['raw_change'], f'{w} raw change', 1e-12)
            v.num(rr['no_change_share'], f'{w} no-change share', 0., 0. if fk.startswith('bump') else 1.)
            P = rr['P']
            for c in ('src', 'later', 'all', 'other'):
                zs = pm_ok(v, P[c], task, n, f'{w} {c}')
                if zs is not None:
                    zspread.append(zs)
            v.num(P['additivity_rel'], f'{w} additivity', 0.)
            for f_ in ('raw_norm_own', 'raw_norm_other', 'q_norm_own', 'q_norm_other'):
                v.num(P[f_], f'{w} {f_}', 0.)
    v.need(len(zspread) > 0, 'no defined logit spread')
    for zs in zspread:
        v.close(zs, zspread[0], 'logit spread dz / dz_rel (one per row)', rel=1e-7)
    for nm, M in r['infl'].items():
        for s_ in range(N):
            v.vlist(M[s_], N, f'influence {nm} row {s_}', 0.)
    if task == 'mb':
        u = r['untrained']
        v.vlist(u['spread'], N, 'untrained spread', 1e-12)
        for k in CE.SRC[task]:
            x = u[str(k)]
            rel_ok(v, x['d'], x['d_rel'], u['spread'], [k - 1, k], k, N, f'untrained {k}', x['carried'], x['at_S'])
    return v.n


def cfg_layers_of(task, key):
    """Neocortex layer counts of the stored base / fill configs of a key (fillpos rows record n_layers; Codex G P1)."""
    import fillpos_eval as F
    out = {}
    for w, d in dict(F.keys(task))[tuple(key)].items():
        cfg = torch.load(os.path.join(d['dir'], 'model_state', 'config.pt'), map_location='cpu')   # a dict (order_eval_rand.build)
        out[w] = int(cfg['time_num_layers'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('mb', 'ett'), required=True)
    ap.add_argument('--what', choices=('fillpos', 'causal'), required=True)
    a = ap.parse_args()
    vsha, changed = code_unchanged()
    C.EVAL_SHA = REG                                                  # rows keep the registered evaluation sha
    if a.what == 'fillpos':
        import fillpos_eval as M
    else:
        import causal_eval as M
    rows = M.load(a.task)                                             # the module's own schema / identity / gate checks
    nchk = 0
    for r in rows:
        nchk += deep_fillpos(M, a.task, r, cfg_layers_of(a.task, r['key'])) if a.what == 'fillpos' else deep_causal(M, a.task, r)
    if a.what == 'fillpos':
        rec = M.readings(rows) if a.task == 'mb' else M.numbers(rows)
    else:
        rec = M.readings(a.task, rows)
    stored = json.load(open(os.path.join(M.OUTD[a.task], 'readings.json')))
    field = 'readings' if (a.task == 'mb' and a.what == 'fillpos') or (a.what == 'causal' and a.task == 'mb') else 'numbers_report_only'
    same = json.loads(json.dumps(rec)) == stored[field] and stored['eval_sha'] == REG and stored['n'] == len(rows)
    if not same:
        fail('recomputed readings differ from readings.json')
    out = dict(what=a.what, task=a.task, eval_sha=REG, validator_sha=vsha, changed_since_eval=changed, rows=len(rows),
               deep_checks=nchk, readings_equal=True)
    json.dump(out, open(os.path.join(M.OUTD[a.task], 'validation.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print('VALIDATION PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""MODI 2026-12-23 (qa26 / E26; revised after Codex plan audit AZ): tests of the e18br_eval.py judge (check_row / summarize / read_a /
read_b) on planted rows with a planted manifest and registration sha. No model, no data.
usage (classification folder): python -B test_e18br_judge.py"""
import copy
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e18br_eval as E  # noqa: E402

RES = []
REG = 'abc123def'


def ok(name, cond, detail=''):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")


def raises(fn, frag):
    try:
        fn()
    except RuntimeError as e:
        return frag in str(e)
    return False


MAN = {'ckpt': {}}
for k in E.all_keys():
    kind, key = k[0], (k[1:] if k[0] == 'A' else k[1])
    mk = E.mkey(kind, key)
    MAN['ckpt'][mk] = dict(dir=f'/x/{mk}', weight='checkpoint.pth' if kind != 'mb' else 'best+model.pt', weight_sha256='a' * 64,
                           config_sha256='b' * 64, result_sha256='c' * 64, source='test')


def ident(kind, key):
    return {k: v for k, v in MAN['ckpt'][E.mkey(kind, key)].items() if k != 'source'}


def gates(schema):
    val = {'true': True, 'zero': 0.0, 'dev': 1e-7, 'f1': 1e-8, 'zrec': 1e-7, 'nc': 1e-12}
    return {k: val[kind] for k, kind in schema.items()}


def p_ett(mse, frel):
    return dict(mse=mse, mae=0.1, n=10, seg_mse=[mse] * 4, frel=frel, frel_n=10, frel_zero=0, frel_pooled=frel, f_den_min=1.0, fire=[], nb=1)


def s_(q, s, z):
    d = {k: 0.0 for k in E.SKEYS}
    d.update(qrel=q, cen=s, zrel=z, qrel_pos=[q] * 24)
    return d


def row_a(name, seed, spec):
    conds = {'orig': dict(P=p_ett(0.3, 0.), S=None, Snc=None, lf_rel=None, tok=None, fire_sub=None)}
    for c in E.CONDS_A[name][1:]:
        g = 'donor' if c.startswith('donor') else 'shuffle' if c.startswith('shuf') else c
        r_pct, q, s, z, p = spec[g][seed]
        conds[c] = dict(P=p_ett(0.3 * (1 + r_pct / 100.), p), S=s_(q, s, z), Snc=s_(q, s, z), lf_rel=(0.1 if name == 'L' else None),
                        tok=dict(recent_same=True, prefix_ok=True, differ_frac=None), fire_sub=[])
    return dict(part='A', name=name, seed=seed, suite=E.E18_SUITE, ckpt=ident('A', (name, seed)), ckpt_sha=E.E18_SHA, result={},
                eval_sha=REG, backend=E.CE.BACKEND, n_windows=2785, n_sub=256, gates=gates(E.GATES_A), conds=conds, shapes={},
                smoke=False, mode='full', time_s=1.0)


def flat(v):
    return {s: v for s in E.SEEDS3}


R = (.05, .03, .02, .02)                                                  # all stages reached
SPEC = {'Rd': flat((2.,) + R), 'Rs': flat((0.2,) + R),
        'Rds': {42: (2.5, .06, .04, .03, .03), 7: (1.5, .05, .03, .02, .02), 2026: (1.2, .07, .03, .02, .02)},
        'blank': {42: (.5, .05, .02, .02, .02), 7: (.3, .05, .02, .02, .005), 2026: (.1, .05, .02, .02, .02)},   # P mixed
        'donor': flat((0.1, .005, .004, .003, .002)),                     # Q negligible
        'shuffle': flat((0.1, .03, .004, .003, .002)),                    # S negligible, Z negligible
        'Rd_naive': flat((9.,) + R)}


def rows_a(spec=SPEC):
    return [row_a(n, s, spec) for n in ('F', 'L', 'FC') for s in E.SEEDS3]


def row_b(task, key, drops):
    n = 3
    conds = {}
    for c in E.CONDS_B:
        v = drops.get(c, 0.)
        P = dict(df1_main=-v, f1=0.9) if task == 'mb' else p_ett(0.4 * (1 + v / 100.), 0. if c == 'base' else 0.01)
        conds[c] = dict(P=P, S=(None if c == 'base' else s_(.1, .1, .1)), fire_sub=[dict(pre=None, rec=0.1, silent=0.0)] * n,
                        rec=[dict(removed_over_a=0.1)] * n)
    fr = [dict(full_rms_over_a=[0.1] * 4)] * n
    desc = [dict(win_share=[0.25] * 4, h_fit_resid_median=0.05)] * n
    nexp = E.Q.NTEST_ALL if task == 'mb' else E.N_WIN[(key[0], key[1])]
    suite = E.Q.PARTS[('F', key[0], E.Q.part_of(key[1]))][0] if task == 'mb' else E.ETT_SUITES[key[1]][0]
    return dict(part='B', task=task, key=list(key), suite=suite, ckpt=ident(task, key), ckpt_sha='x', result={}, eval_sha=REG,
                backend=E.CE.BACKEND, n=nexp, n_sub=E.NSUB[task], gates=gates(E.GATES_MB if task == 'mb' else E.GATES_ETT), fracs=fr,
                desc=desc, desc_init=desc, soma_init=0.5, conds=conds, shapes={}, smoke=False, mode='full', time_s=1.0)


def rows_b(mb_full32=None, ett=None, mb_m=None):
    mb = []
    for pe in (0, 1):
        for i, s in enumerate(E.Q.SEEDS):
            dr = {'full4': 2.0, 'full32': 1.0, 'mfull4': 0.5, 'mfull32': 0.45, 'carry4': 0.3, 'carry32': 0.2}
            if mb_full32 is not None:
                dr['full32'] = mb_full32[i]
            if mb_m is not None:
                dr['mfull32'] = mb_m[i]
            mb.append(row_b('mb', (pe, s), dr))
    et = []
    vals = ett or [2.5] * 8 + [-0.5] * 4
    k = 0
    for ds, pl in E.ETT_CELLS:
        for s in E.SEEDS3:
            et.append(row_b('ett', (ds, pl, s), {'full32': vals[k], 'full4': 0.}))
            k += 1
    return mb, et


def summ(ra, rb, man=MAN, reg=REG):
    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, 'a.jsonl'), os.path.join(td, 'b.jsonl')
        for p, rs in ((pa, ra), (pb, rb)):
            with open(p, 'w') as fh:
                for r in rs:
                    fh.write((r if isinstance(r, str) else json.dumps(r)) + '\n')
        return E.summarize([pa], [pb], None, man=man, reg=reg, verify_files=False)


def main():
    mb0, et0 = rows_b()
    D = summ(rows_a(), mb0 + et0)
    F = D['A']['F']
    ok('valid planted set passes summarize', set(D['A']) == {'F', 'L', 'FC'} and set(D['B']) == {'mb_off', 'mb_on', 'ett'})
    ok('A Rds worse + every stage reached -> dependence sentence', F['Rds']['mse_verdict'] == 'worse' and F['Rds']['label'] == E.END['worse'], F['Rds']['label'])
    ok('A Rds vs retrained FR (worse) -> audit table sentence', F['Rds']['vs_retrained_FR'] == E.FR_READ['worse'])
    ok('A donor Q negligible -> Q sentence + independent MSE verdict', F['donor']['label'].startswith(E.CHAIN[0][1])
       and 'MSE verdict (independent): no clear difference' in F['donor']['label'], F['donor']['label'])
    ok('A shuffle S negligible -> S sentence', F['shuffle']['label'].startswith(E.CHAIN[1][1]), F['shuffle']['label'])
    ok('A blank P mixed -> the mixed sentence, never a "forecast changed" sentence', F['blank']['label'].startswith(E.CHAIN[3][2])
       and 'forecast changed' not in F['blank']['label'], F['blank']['label'])
    ok('A Rs all reached, R +0.2 % -> access without a clear MSE effect', F['Rs']['label'] == E.END['no clear difference']
       and 'access without a clear MSE effect' in F['Rs']['label'])
    sp = copy.deepcopy(SPEC)
    sp['Rd'] = flat((2., .05, .03, .02, .004))                              # P negligible alone
    sp['Rs'] = flat((0.2, .05, .03, .004, .004))                            # Z negligible
    sp['blank'] = flat((0.1, .05, .004, .02, .02))                          # S negligible, Z reached -> flag
    A2 = E.read_a(rows_a(sp))['F']
    ok('A P negligible alone -> P sentence', A2['Rd']['label'].startswith(E.CHAIN[3][1]) and 'MSE verdict (independent): worse' in A2['Rd']['label'],
       A2['Rd']['label'])
    ok('A Z negligible -> Z sentence', A2['Rs']['label'].startswith(E.CHAIN[2][1]), A2['Rs']['label'])
    ok('A S negligible with Z reached -> flag', 'flag: Z changed' in A2['blank']['label'], A2['blank']['label'])
    sp = copy.deepcopy(SPEC)
    sp['Rds'] = flat((-1.5,) + R)
    A3 = E.read_a(rows_a(sp))['F']
    ok('A Rds better -> interference sentence; FR table "better"', A3['Rds']['label'] == E.END['better'] and A3['Rds']['vs_retrained_FR'] == E.FR_READ['better'])
    sp['Rds'] = flat((1.0,) + R)
    A4 = E.read_a(rows_a(sp))['F']
    ok('A mean at the 1 % threshold -> withheld (label and FR table)', A4['Rds']['mse_verdict'] == 'withheld' and A4['Rds']['label'].startswith('withheld')
       and A4['Rds']['vs_retrained_FR'] == E.FR_READ['withheld'])
    sp['Rds'] = {42: (3.,) + R, 7: (3.,) + R, 2026: (-0.5,) + R}
    A5 = E.read_a(rows_a(sp))['F']
    ok('A 2 / 3 seeds -> no clear difference; FR table "ncd"', A5['Rds']['mse_verdict'] == 'no clear difference'
       and A5['Rds']['vs_retrained_FR'] == E.FR_READ['no clear difference'])
    sp = copy.deepcopy(SPEC)
    sp['donor'] = flat((0.1, .01, .004, .003, .002))
    ok('A stage value at 1 % -> withheld', E.read_a(rows_a(sp))['F']['donor']['label'].startswith('withheld'))
    ok('A L / FC report only (primary False), FC resets only', not D['A']['L']['Rds']['primary'] and not D['A']['FC']['Rds']['primary']
       and set(D['A']['FC']) == {'Rd', 'Rs', 'Rds'} and F['Rds']['primary'])
    sp = copy.deepcopy(SPEC)
    sp['Rd_naive'] = flat((-50., .9, .9, .9, .9))
    A6 = E.read_a(rows_a(sp))['F']
    same_rest = all(A6[g] == F[g] for g in F if g != 'Rd_naive')
    ok('A Rd_naive: numbers only (no verdict / label), and changing it changes no F reading', same_rest and F['Rd_naive']['report_only']
       and 'mse_verdict' not in F['Rd_naive'] and 'label' not in F['Rd_naive'] and 'Rd_naive' not in D['A']['L'])

    B = D['B']
    ok('B MIT off full32 - full4 = -1.0 (5 / 5) -> fast branch larger relative loss', B['mb_off']['B1']['verdict'] == E.DIR['B1'][1])
    ok('B MIT B1 shown, B3 ncd -> "unclear after RMS matching" (no cause)', B['mb_off']['gain_label'].startswith('shown under full suppression, unclear')
       and 'cause not identified' in B['mb_off']['gain_label'])
    mb, et = rows_b(mb_m=[0.5 - 1.0] * 5)
    ok('B gain: B1 and B3 both fast -> maintained', E.read_b(mb, et)['mb_off']['gain_label'] == 'maintained after RMS matching')
    mb, et = rows_b(mb_m=[0.5 + 1.0] * 5)
    ok('B gain: B3 opposite -> direction reversed', E.read_b(mb, et)['mb_off']['gain_label'] == 'direction reversed after RMS matching')
    mb, et = rows_b(mb_full32=[2.0] * 5, mb_m=[1.5] * 5)
    ok('B gain: B1 ncd, B3 shown -> only after matching', E.read_b(mb, et)['mb_off']['gain_label'] == 'only after RMS matching')
    mb, et = rows_b(mb_full32=[2.0] * 5)
    ok('B gain: both ncd -> unclear under both', E.read_b(mb, et)['mb_off']['gain_label'] == 'unclear under full suppression and after RMS matching')
    ok('B ETT 8 / 12 at mean +1.5 -> slow branch larger relative loss', B['ett']['B1']['verdict'] == E.DIR['B1'][0], f"{B['ett']['B1']['mean']:.3f}")
    mb2, et2 = rows_b(ett=[2.5] * 7 + [-0.5] * 5)
    ok('B ETT 7 / 12 -> no clear difference', E.read_b(mb2, et2)['ett']['B1']['verdict'] == 'no clear difference')
    mb3, et3 = rows_b(mb_full32=[2.0 - 0.5] * 5)
    ok('B MIT difference exactly -0.5 -> withheld', E.read_b(mb3, et3)['mb_off']['B1']['verdict'] == 'withheld')
    mb4, et4 = rows_b(mb_full32=[0.5, 0.5, 0.5, 2.5, 2.5])
    ok('B MIT 3 / 5 negative with mean -0.7 -> ncd', E.read_b(mb4, et4)['mb_off']['B1']['verdict'] == 'no clear difference')
    perk = [x['key'] for x in B['ett']['B1']['per']]
    ok('B per values carry keys in registered order', perk == [[ds, pl, s] for ds, pl in E.ETT_CELLS for s in E.SEEDS3]
       and [x['key'] for x in B['mb_on']['B1']['per']] == [[1, s] for s in E.Q.SEEDS])
    ok('B B5 (mcarry) report only', B['mb_off']['B5']['report_only'] and not B['mb_off']['B1']['report_only'])
    ok('B per-condition reliance', B['mb_off']['per_condition']['full4']['verdict'].startswith('relies'))
    ok('B missing MIT row stops', raises(lambda: E.read_b(mb0[:-1], et0), 'part B mb_on'))
    ok('B shuffled row order gives the same reading', E.read_b(mb0[::-1], et0[::-1]) == E.read_b(mb0, et0))

    ra, rb = rows_a(), mb0 + et0

    def mod(rows, i, fn):
        rs = copy.deepcopy(rows)
        fn(rs[i])
        return rs
    ok('stop: duplicate row', raises(lambda: summ(ra + [ra[0]], rb), 'rows'))
    ok('stop: smoke row', raises(lambda: summ(mod(ra, 0, lambda r: r.update(smoke=True)), rb), 'smoke'))
    ok('stop: failed gate', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].update(G4_kv_unchanged=False)), rb), 'gates'))
    ok('stop: missing gate', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].pop('G3_tokens')), rb), 'missing'))
    ok('stop: empty gates', raises(lambda: summ(mod(ra, 0, lambda r: r.update(gates={})), rb), 'gates'))
    ok('stop: stored-metric deviation 6e-7', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].update(G0_mse_dev=6e-7)), rb), 'G0_mse_dev'))
    ok('stop: G2 query-only mismatch (forecast bitwise)', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].update(G2_rds_noprefix_q_bitwise=False)), rb),
                                                                 'G2_rds_noprefix_q_bitwise'))
    ok('stop: G2 query max difference 2e-6 (no float tolerance)', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].update(G2_rds_noprefix_maxabs_q=2e-6)), rb),
                                                                         'G2_rds_noprefix_maxabs_q'))
    ok('stop: G6 query-only mismatch', raises(lambda: summ(ra, mod(rb, 0, lambda r: r['gates'].update(G6_memoff_q_bitwise=False))), 'G6_memoff_q_bitwise'))
    ok('stop: gate of the wrong type (1 for True)', raises(lambda: summ(mod(ra, 0, lambda r: r['gates'].update(G1_identity=1)), rb), 'G1_identity'))
    s0 = json.dumps(ra[0]).replace('"mse": 0.3,', '"mse": NaN,', 1)
    ok('stop: NaN in a metric', raises(lambda: summ([s0] + ra[1:], rb), 'non-finite'))
    ok('stop: NaN gate deviation', raises(lambda: summ([json.dumps(ra[0]).replace('"G0_mse_dev": 1e-07', '"G0_mse_dev": NaN')] + ra[1:], rb), 'non-finite'))
    ok('stop: wrong seed (2026 -> 999)', raises(lambda: summ(mod(ra, 2, lambda r: r.update(seed=999)), rb), 'identity'))
    ok('stop: B key replaced (2026 -> 999)', raises(lambda: summ(ra, mod(rb, 2, lambda r: r.update(key=[0, 999]))), 'unexpected key'))
    ok('stop: extra condition', raises(lambda: summ(mod(ra, 0, lambda r: r['conds'].update(extra=r['conds']['Rd'])), rb), 'conditions'))
    ok('stop: missing condition', raises(lambda: summ(mod(ra, 0, lambda r: r['conds'].pop('shuf2')), rb), 'conditions'))
    s1 = json.dumps(ra[0])[:-1] + ', "part": "A"}'
    ok('stop: duplicate JSON key', raises(lambda: summ([s1] + ra[1:], rb), 'duplicate JSON keys'))
    ok('stop: eval sha differs from the registration tag', raises(lambda: summ(mod(ra, 0, lambda r: r.update(eval_sha='zzz')), rb), 'eval sha'))
    ok('stop: checkpoint hash differs from the manifest', raises(lambda: summ(mod(ra, 0, lambda r: r['ckpt'].update(weight_sha256='d' * 64)), rb),
                                                                 'manifest'))
    ok('stop: an L row missing (not silently skipped)', raises(lambda: summ([r for r in ra if not (r['name'] == 'L' and r['seed'] == 7)], rb), 'rows'))
    ok('stop: unexpected task', raises(lambda: summ(ra, mod(rb, 0, lambda r: r.update(task='xx'))), 'unexpected key'))
    ok('stop: orig with a nonzero forecast change', raises(lambda: summ(mod(ra, 0, lambda r: r['conds']['orig']['P'].update(frel=0.1)), rb), 'orig'))
    ok('stop: a judged value missing (S.cen None)', raises(lambda: summ(mod(ra, 0, lambda r: r['conds']['Rd']['S'].update(cen=None)), rb), 'S.cen'))
    ok('stop: verdict on NaN', raises(lambda: E.verdict([float('nan'), 1., 1.], 1., 3), 'verdict'))
    ok('stop: mode e2e row in the registered set', raises(lambda: summ(mod(ra, 0, lambda r: r.update(mode='e2e')), rb), 'mode'))
    nf = sum(1 for x in RES if not x)
    print(f'{len(RES) - nf} PASS, {nf} FAIL')
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()

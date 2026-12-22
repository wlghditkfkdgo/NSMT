"""MODI 2026-12-23 (qa28 X+; Codex plan audit AY P1-5 / P1-6): fail-closed tests of the X+ judge (xplus_eval.judge / check_row /
check_analytic / parse_raw / loads_strict) and of the exit codes. Replaces out/judge_check.py of the first report, whose first case
(15 copies of one pilot M row with forged F labels -> 'detected in 5/5') was wrongly counted as a PASS; that case is now a negative test.
The registered constants are kept, except DATA_SEED_REG, which is set to the PILOT data seed 9 inside this test so that the analytic
object (XE.analytic(9, 2048)) can stand in; nothing is computed on data seed 1. Synthetic rows reuse analytic protocol readings
(POS as a 'detected' F row, NEG_BLIND as a 'no change' M / L row); they are internally consistent, not model results.
usage (classification folder): python -B test_xplus_judge.py [--pilot_m <pilot M run dir>]   (the pilot M row is evaluated in full,
2048 pairs, gates only printed)
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile

import xplus_data as XD
import xplus_eval as XE

RES = []
SHA = 'abcdef012'


def ok(name, cond, info=''):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)


def stops(fn):
    try:
        out = fn()
    except RuntimeError as e:
        if str(e).startswith('STOP'):
            return True, str(e)[:160]
        raise
    return False, str(out.get('verdict') if isinstance(out, dict) else out)[:160]


def strip(o):
    o = copy.deepcopy(o)
    for k in ('label', 'label_abs', 'label_v1', 'label_v2', 'pair_acc'):
        o.pop(k, None)
    return o


def mkrow(cond, seed, proto, pair_acc, data_sha='0123456789abcdef'):
    gates = {k: True for k in XE.REQ_GATES + (XE.REQ_GATES_FM if cond != 'L' else ()) + (XE.REQ_GATES_ML if cond != 'F' else ())
             + (('m_logits_pair_equal',) if cond == 'M' else ())}
    gates['z_recon_maxabs'] = 1e-6
    acc = proto['acc0']
    h = f'{cond}{seed}'.encode().hex()
    r = dict(version=XE.VERSION, run_dir=f'/fake/{cond}{seed}', cond=cond, seed=seed, data_seed=XE.DATA_SEED_REG, data_sha=data_sha,
             npairs=XE.NPAIRS_REG, emb=XE.EMB_REG, heads=XE.HEADS_REG, epochs=XE.EPOCHS_REG, mask=[XD.MASK_VERSION, 1, 1, 1],
             train_sha=SHA, train_dirty=False, eval_sha=SHA, eval_dirty=False, model_sha256=(h * 64)[:64], config_sha256='c' * 64,
             acc=acc, pair_acc=pair_acc, fr_acc=acc, fr_pair_acc=pair_acc, cue_blind_ceiling=0.62, gates=gates,
             report={'l_late_path_changes': True} if cond == 'L' else {}, proto=copy.deepcopy(proto),
             learned=XE.learned(acc, pair_acc), **XE.all_labels(proto), gates_failed=[], gates_pass=True)
    return r


def raw_line(r):
    return (f"RESULT cond='{r['cond']}' seed={r['seed']} data_seed={r['data_seed']} data_sha='{r['data_sha']}' emb={r['emb']} "
            f"train_sha='{r['train_sha']}' train_dirty={r['train_dirty']} params=1 dir='{r['run_dir']}' acc={r['fr_acc']!r} "
            f"pair_acc={r['fr_pair_acc']!r} epochs={r['epochs']} sha='{r['train_sha']}' out='/fake/{r['cond']}{r['seed']}.stdout'")


def judge_text(an, rows, raw_text, reg=SHA, verify=False):
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, 'raw.txt')
        with open(p, 'w') as f:
            f.write(raw_text)
        raw = XE.parse_raw(p)
    return XE.judge(an, rows, raw, reg=reg, verify_files=verify)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot_m')
    a = ap.parse_args()
    XE.DATA_SEED_REG = 9                                                 # the pilot data seed stands in (see the docstring)
    an = XE.analytic(9, XE.NPAIRS_REG)
    ok('base: analytic (pilot seed 9, 2048 pairs) validates the protocol', an['protocol_valid'])
    POS, BL = strip(an['refs']['POS']), strip(an['refs']['NEG_BLIND'])
    pacc_pos, pacc_bl = an['refs']['POS']['pair_acc'], an['refs']['NEG_BLIND']['pair_acc']

    def base():
        rows = []
        for c in 'FML':
            for sd in XE.SEEDS_REG:
                rows.append(mkrow(c, sd, POS if c == 'F' else BL, pacc_pos if c == 'F' else pacc_bl))
        return rows
    rows = base()
    raw = '\n'.join(raw_line(r) for r in rows) + '\n'
    st, msg = stops(lambda: judge_text(an, rows, raw))
    out = judge_text(an, rows, raw) if not st else {}
    ok('positive: consistent synthetic rows -> detected in 5/5', not st and out.get('verdict', '').startswith('detected in 5/5'), msg)
    ok('positive: F-L / F-M per-seed pair acc differences and the F-L acc reference are reported',
       len(out.get('F-L_pair_acc_by_seed', [])) == 5 and len(out.get('F-M_pair_acc_by_seed', [])) == 5
       and out.get('F-L_acc_pp', {}).get('reference_5seed_rule') in ('better', 'worse', 'no clear difference'))

    # verdict branches (consistent rows)
    def variant(mod_f):
        rs = base()
        for r in rs:
            if r['cond'] == 'F':
                mod_f(r)
                r.update(XE.all_labels(r['proto']))
                r['learned'] = XE.learned(r['acc'], r['pair_acc'])
        return rs, '\n'.join(raw_line(r) for r in rs) + '\n'

    def abs_only(r):
        r['proto']['nc']['fS'] = 0.5
    rs, rw = variant(abs_only)
    st, msg = stops(lambda: judge_text(an, rs, rw))
    ok('verdict: signed fails, abs passes -> only the magnitude readings met the criteria', not st and msg.startswith('only the magnitude'), msg)

    def none_(r):
        r['proto']['nc']['fG'] = 0.5
        r['proto']['nc']['fG_abs'] = 0.5
    rs, rw = variant(none_)
    st, msg = stops(lambda: judge_text(an, rs, rw))
    ok('verdict: learned, both fail -> composite directional criterion not met', not st and 'composite directional criterion was not met' in msg, msg)
    rs = base()
    for r in rs:
        if r['cond'] == 'F' and r['seed'] in (42, 7):
            r['pair_acc'] = r['fr_pair_acc'] = 0.3
            r['learned'] = False
    rw = '\n'.join(raw_line(r) for r in rs) + '\n'
    st, msg = stops(lambda: judge_text(an, rs, rw))
    ok('verdict: F learned 3/5 -> trained-model validation not possible', not st and 'fewer than 4/5' in msg, msg)

    # negative tests: every one must STOP
    def neg(name, mut_rows=None, mut_raw=None, mut_an=None, reg=SHA):
        rs, a_ = base(), copy.deepcopy(an)
        if mut_rows:
            rs = mut_rows(rs)
        rw = '\n'.join(raw_line(r) for r in rs) + '\n'
        if mut_raw:
            rw = mut_raw(rw, rs)
        if mut_an:
            mut_an(a_)
        st, msg = stops(lambda: judge_text(a_, rs, rw, reg=reg))
        ok(f'STOP: {name}', st, msg)

    def set_(cond, seed, **kw):
        def f(rs):
            for r in rs:
                if r['cond'] == cond and r['seed'] == seed:
                    for k, v in kw.items():
                        r[k] = v
            return rs
        return f

    def proto_(cond, seed, fn):
        def f(rs):
            for r in rs:
                if r['cond'] == cond and r['seed'] == seed:
                    fn(r['proto'])
            return rs
        return f
    neg('a row missing (14 rows)', lambda rs: rs[:-1])
    neg('a duplicated row (F 42 twice, F 7 missing)', lambda rs: [rs[0], copy.deepcopy(rs[0])] + rs[2:])
    neg('data_sha None', set_('F', 42, data_sha=None))
    neg('data_sha differs on one row (raw.txt consistent)', set_('M', 7, data_sha='fedcba9876543210'))
    neg('replay_acc None (subset evaluation)', lambda rs: (rs[0]['gates'].update(replay_acc=None), rs)[1])
    neg('a required gate False but gates_pass True', lambda rs: (rs[3]['gates'].update(kv_pair_equal=False), rs)[1])
    neg('gates_failed non-empty', set_('L', 123, gates_failed=['z_recon_ok'], gates_pass=False))
    neg('NaN in an unused reading (proto.raw.mean_dm)', proto_('F', 7, lambda o: o['raw'].update(mean_dm=float('nan'))))
    neg('Infinity in a report field', set_('F', 7, cue_blind_ceiling=float('inf')))
    neg('stored label inconsistent with the stored readings (F label detected, fG 0.5)', proto_('F', 2026, lambda o: o['nc'].update(fG=0.5)))
    neg('stored learned inconsistent (M learned True)', set_('M', 42, learned=True))
    neg('label_v1 forged', set_('F', 42, label_v1='detected'))
    neg('different training commit on one row', set_('F', 123, train_sha='0000000aa'))
    neg('rows not from the registered commit (reg differs)', reg='111111111')
    neg('eval commit differs on one row', set_('L', 7, eval_sha='0000000bb'))
    neg('dirty training code', set_('F', 42, train_dirty=True))
    neg('dirty evaluation code', set_('M', 42, eval_dirty=True))
    neg('wrong width (emb 384)', set_('F', 42, emb=384))
    neg('wrong epochs (1)', set_('F', 7, epochs=1))
    neg('wrong head count (4)', set_('L', 42, heads=4))
    neg('wrong npairs (64)', set_('M', 1024, npairs=64))
    neg('mask record missing (legacy pilot config)', set_('F', 42, mask=[None, None, None, None]))
    neg('E != 4096 in a row protocol', proto_('F', 42, lambda o: o.update(E=128)))
    neg('n_diff differs from the analytic n_diff', proto_('M', 7, lambda o: o.update(n_diff=o['n_diff'] - 2)))
    neg('pooled rand reading does not recompute', proto_('F', 42, lambda o: o['rand'].update(fG=o['rand']['fG'] + 0.01)))
    neg('head array of the wrong length', proto_('F', 42, lambda o: o['nc'].update(fG_head=[1.0, 1.0])))
    neg('row acc differs from final+result.csv', set_('F', 42, fr_acc=0.5))
    neg('two rows share a run folder', set_('F', 7, run_dir='/fake/F42'))
    neg('a RESULT line missing', mut_raw=lambda rw, rs: '\n'.join(rw.splitlines()[1:]) + '\n')
    neg('a RESULT acc differs from the row', mut_raw=lambda rw, rs: rw.replace(f"acc={rs[0]['acc']!r} ", 'acc=0.5 ', 1))
    neg('a RESULT line with train_dirty=True', mut_raw=lambda rw, rs: rw.replace('train_dirty=False', 'train_dirty=True', 1))
    neg('a SKIP line in raw.txt', mut_raw=lambda rw, rs: rw + 'SKIP(rc=1) cond=F seed=42 dseed=1 out=/x\n')
    neg('a duplicated RESULT line', mut_raw=lambda rw, rs: rw + rw.splitlines()[0] + '\n')
    neg('a malformed line', mut_raw=lambda rw, rs: rw + 'garbage\n')
    neg('M query-path reading not zero (M row with the POS readings, consistent labels)',
        lambda rs: [mkrow('M', 42, POS, 0.0) if (r['cond'], r['seed']) == ('M', 42) else r for r in rs])
    neg('analytic: data seed differs from the registered one', mut_an=lambda x: x.update(data_seed=1))
    neg('analytic: 256 pairs (the old judge_check analytic object)', mut_an=lambda x: x.update(npairs=256))
    neg('analytic: a reference missing (NEG_ROTP)', mut_an=lambda x: x['refs'].pop('NEG_ROTP'))
    neg('analytic: stored label inconsistent (POS fG 0.5, label kept)', mut_an=lambda x: x['refs']['POS']['nc'].update(fG=0.5))
    neg('analytic: POS label consistent but the protocol is invalid (POS fG 0.5, labels recomputed)',
        mut_an=lambda x: (x['refs']['POS']['nc'].update(fG=0.5), x['refs']['POS'].update(XE.all_labels(x['refs']['POS']))))
    neg('analytic: POS acc below the gate (0.94)', mut_an=lambda x: x['refs']['POS'].update(acc0=0.94))
    neg('analytic: stored protocol_valid forged', mut_an=lambda x: (x['refs']['NEG_ROT'].update(label='detected'), x.update(protocol_valid=True)))
    neg('analytic: version differs', mut_an=lambda x: x.update(version='qa28-eval-v2'))
    # strict JSON
    st, msg = stops(lambda: XE.loads_strict('{"a": 1, "a": 2}'))
    ok('STOP: duplicate JSON keys', st, msg)
    st, msg = stops(lambda: XE.loads_strict('{"a": NaN}'))
    ok('STOP: NaN JSON constant', st, msg)
    st, msg = stops(lambda: XE.loads_strict('{"a": Infinity}'))
    ok('STOP: Infinity JSON constant', st, msg)
    ok('strict JSON round trip of a row', XE.loads_strict(json.dumps(rows[0], allow_nan=False)) == json.loads(json.dumps(rows[0])))

    # the first case of the old out/judge_check.py: 15 copies of the pilot M row with forged F labels -> must STOP now
    if a.pilot_m:
        m = XE.eval_ckpt(a.pilot_m, dev='cuda', legacy_ok=True)
        ok('pilot M row (full 2048 pairs, legacy config): gates pass', m['gates_pass'], f"failed {m['gates_failed']}")
        ok('pilot M row: replay_acc exact (final+result.csv written with %.17g)', m['gates'].get('replay_acc') is True)
        ok('pilot M row: acc = the sample cue-blind ceiling, pair acc 0', m['acc'] == m['cue_blind_ceiling'] and m['pair_acc'] == 0.,
           f"acc {m['acc']!r} ceiling {m['cue_blind_ceiling']!r}")

        def copies(forge_mask=False, forge_label=True, forge_learned=True):
            rs = []
            for c in 'FML':
                for sd in XE.SEEDS_REG:
                    r = copy.deepcopy(m)
                    r['cond'], r['seed'] = c, sd
                    if forge_mask:
                        r.update(mask=[XD.MASK_VERSION, 1, 1, 1], train_sha=SHA, train_dirty=False, eval_sha=SHA, eval_dirty=False,
                                 data_sha=r['data_sha'] or '0123456789abcdef')
                    if c == 'F':
                        if forge_label:
                            r['label'], r['label_abs'] = 'detected', 'detected (abs)'
                        if forge_learned:
                            r['learned'] = True
                    for k in XE.REQ_GATES_FM + XE.REQ_GATES_ML:
                        r['gates'].setdefault(k, True)
                    rs.append(r)
            return rs, '\n'.join(raw_line(r) for r in rs) + '\n'
        rs, rw = copies()
        st, msg = stops(lambda: judge_text(an, rs, rw))
        ok('STOP: old judge_check case 1 (15 pilot M copies, F labels forged detected)', st, msg)
        rs, rw = copies(forge_mask=True, forge_learned=False)
        st, msg = stops(lambda: judge_text(an, rs, rw))
        ok('STOP: same with the mask record / commits forged, F labels forged (label recompute catches it)', st and 'recomputed' in msg, msg)
        rs, rw = copies(forge_mask=True, forge_label=False)
        st, msg = stops(lambda: judge_text(an, rs, rw))
        ok('STOP: same with labels consistent, F learned forged (learned recompute catches it)', st and 'learned' in msg, msg)
        rs, rw = copies(forge_mask=True, forge_label=False, forge_learned=False)
        st, msg = stops(lambda: judge_text(an, rs, rw, verify=True))
        ok('STOP: same, everything consistent, files verified (config.pt of the pilot M checkpoint disagrees)', st and 'config.pt' in msg, msg)
        st, msg = stops(lambda: judge_text(an, rs, rw, verify=False))
        ok('STOP: same, everything consistent, files not verified (15 rows share one run folder)', st and 'distinct' in msg, msg)

    # exit codes of the command line (this worktree is not the registered commit -> --summarize and --require_registered exit 3)
    py = [sys.executable, '-B', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xplus_eval.py')]
    with tempfile.TemporaryDirectory() as t:
        pa, pr, prow = os.path.join(t, 'an.json'), os.path.join(t, 'raw.txt'), os.path.join(t, 'row.json')
        with open(pa, 'w') as f:
            json.dump(an, f, allow_nan=False)
        with open(pr, 'w') as f:
            f.write(raw)
        with open(prow, 'w') as f:
            json.dump(rows[0], f, allow_nan=False)
        p = subprocess.run(py + ['--summarize', pa, pr, prow], capture_output=True, text=True)
        ok('exit: --summarize outside the registered commit -> exit 3 (STOP)', p.returncode == 3 and 'not the registered commit' in p.stdout,
           f'rc {p.returncode}')
        p = subprocess.run(py + ['--require_registered'], capture_output=True, text=True)
        ok('exit: --require_registered outside the registered commit -> exit 3', p.returncode == 3, f'rc {p.returncode}')
    print('ALL PASS' if all(RES) else f'FAILED {RES.count(False)} / {len(RES)}')
    print(f'{RES.count(True)} PASS, {RES.count(False)} FAIL')
    sys.exit(0 if all(RES) else 1)


if __name__ == '__main__':
    main()

"""MODI 2026-12-28 (qa38 / E40 part 2): tests of the completion checks and of the judge on made-up run folders (no dataset file, no GPU).
usage (classification folder): <env python> -B scripts/test_qa38_ad.py [--out <txt>]"""
import argparse
import copy
import csv
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, '..'))
import ad_split as A                                                   # noqa: E402
import qa38_ad_checks as C                                             # noqa: E402
import qa38_ad_jobs as J                                               # noqa: E402
import summarize_qa38_ad as S                                          # noqa: E402

LOG, BAD = [], []
SIZE = {'SMD': (5030, 3520, 100), 'MSL': (1200, 900, 1), 'SMAP': (1300, 1000, 1), 'PSM': (1400, 800, 1)}   # training rows, test rows, step


def ok(name, cond, note=''):
    LOG.append(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + str(note) if note != '' else ''}")
    print(LOG[-1], flush=True)
    if not cond:
        BAD.append(name)


def dump(p, d):
    json.dump(d, open(p, 'w'))


def manifest():
    jobs = []
    for i, (ds, m, s) in enumerate([(d, m, s) for d, m in J.ORDER for s in J.SEEDS]):
        n, t, step = SIZE[ds]
        d = J.DS[ds]
        jobs.append(dict(id=f'{ds}-{m}-s{s}', part='ad', kind='ad', ds=ds, model=m, cond=J.COND[m], seed=s, split='clean', epochs=d['epochs'], patience=3, n_train=n, cut=A.cut_row(n),
                         n_test=t, step=step, tokens=d['tokens'], params=d['params'][m == 'D'], mem=1, train_file=d['file'], train_file_sha=f'tr{ds}',
                         opts=dict(J.BASE, **J.HP[ds], **J.OPT[m], seed=str(s), epoch=str(d['epochs']), data=ds), gate=None, suite='x', order=i + 1))
    g = dict(jobs[0], id='gate-test-SMD-F-s42', kind='ade', order=0, gate=dict(weights_sha='w', aucpr='0.148918', aucroc='0.741316', n_points='708400', anomaly_frac='0.041564'))
    return dict(exp='qa38-ad', placeholders={'{ADDATA}': '/x'}, jobs=[g] + jobs)


def fake(state, j, rng, signal):
    """a finished job folder whose records agree with each other."""
    base = os.path.join(state, 'jobs', j['id']); att = os.path.join(base, 'a1'); lr = os.path.join(state, 'log', j['id'], 'a1'); run = os.path.join(lr, 'r'); log = os.path.join(run, 'log')
    for p in (os.path.join(att, 'res'), log, os.path.join(run, 'model_state')):
        os.makedirs(p)
    open(os.path.join(att, 'lroot.txt'), 'w').write(lr + '\n'); open(os.path.join(att, 'run_dir.txt'), 'w').write(run + '\n')
    open(os.path.join(run, 'logargs.txt'), 'w').write(''.join(f"{k:-<30s}{v:->70s}\n" for k, v in j['opts'].items()))
    open(os.path.join(run, 'model_state', 'best+model.pt'), 'w').write(j['id'])
    ws = C.sha256(os.path.join(run, 'model_state', 'best+model.pt'))
    dual, reset, N = j['model'] != 'D', j['model'] == 'R', j['tokens']
    steps = [] if not dual else [1] if reset else [N]
    loss = [1., .8, .7, .75, .72, .71]
    h = [dict(epoch=i, lr=.1, train_loss=l + .1, val_loss=l + 1e-9 * j['seed'], rng=f'{j["seed"]}-{i}', neo_steps_train=steps, neo_steps_val=steps, seconds=i) for i, l in enumerate(loss)]
    dump(os.path.join(log, 'val_history.json'), h)
    with open(os.path.join(log, 'best_log_0.csv'), 'w') as f:
        f.write('epoch,train_loss,val_loss\n' + ''.join(f"{r['epoch']},{r['train_loss']:.6f},{r['val_loss']:.6f}\n" for r in h))
    n, cut, t, step = j['n_train'], j['cut'], j['n_test'], j['step']
    lab = np.zeros(t, np.int8); lab[:12] = 1; lab[t // 2:t // 2 + t // 9] = 1
    v, s = rng.random(n - cut), rng.random(t) + signal * lab
    m = A.point_metrics(v, s, lab, A.SPECS[j['ds']]['ar'])
    np.savez(os.path.join(log, 'scores.npz'), val_score=v, val_count=np.ones(n - cut, int), test_score=s, test_count=A.cover_counts(t, A.starts(t, step, True)), label=lab)
    dump(os.path.join(log, 'selection.json'), dict(data=j['ds'], seed=j['seed'], split='clean', kind='dual' if dual else 'ssa', neo_memoryless=reset, best_epoch=2, best_val_mse=h[2]['val_loss'],
         epochs_run=6, cap=j['epochs'], patience=3, stop='patience', params=j['params'], tokens=N, cut=cut, step=step, index=A.index_report(n, cut, step), scaler_sha='sc' + j['ds'],
         train_file_sha=j['train_file_sha'], files_opened=['/d/' + j['train_file']], weights_sha=ws, source='abc', seconds=7200.))
    dump(os.path.join(log, 'threshold.json'), dict(thr_val=m['thr_val'], files_opened=['/d/' + j['train_file']], weights_sha=ws))
    k = A.cover_counts(t, A.starts(t, step, True))
    ev = dict(data=j['ds'], seed=j['seed'], gate=0, kind='dual' if dual else 'ssa', neo_memoryless=reset, val_mse_best=h[2]['val_loss'], val_mse_repeat=h[2]['val_loss'], best_epoch=2, epochs_run=6, **m,
              rows=t, rows_scored=t, count_min=int(k.min()), count_max=int(k.max()), windows=len(A.starts(t, step, True)), neo_steps_val=steps, neo_steps_test=steps, label_time_equal=None,
              label_sha='l' + j['ds'], syn_energy_uJ=30. + N + (2. if m and dual else 0.), rho_neo='0.05' if dual else 'None', test_file_sha='te' + j['ds'], label_file_sha='lf' + j['ds'],
              train_file_sha=j['train_file_sha'], weights_sha=ws, scores_sha=C.sha256(os.path.join(log, 'scores.npz')), check='ok')
    dump(os.path.join(log, 'eval.json'), ev)
    open(os.path.join(att, 'res', 'raw.txt'), 'w').write(f"RESULT exp=x ds={j['ds']} cond={j['cond']} seed={j['seed']} split=clean epochs={j['epochs']} patience=3 ap={ev['ap']:.6f} check=ok pe=0 wdx=1 dir={run}\n")
    dump(os.path.join(base, 'DONE'), dict(attempt='a1'))
    return att, run


def edit(p, **kw):
    d = json.load(open(p)); d.update(kw); dump(p, d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=''); a = ap.parse_args()
    # ---- rules
    V = lambda d: S.verdict(d)['verdict']
    ok('+1 %p in 8 of 12: higher', V([.02] * 8 + [-.01] * 4) == 'higher')
    ok('a mean of exactly 1 %p counts', V([.01] * 12) == 'higher' and V([-.01] * 12) == 'lower')
    ok('+1 %p but 7 of 12: no clear difference', V([.03] * 7 + [-.001] * 5) == 'no clear difference')
    ok('12 of 12 but 0.9 %p: no clear difference', V([.009] * 12) == 'no clear difference')
    ok('mirror image: lower', V([-.02] * 8 + [.01] * 4) == 'lower' and V([-.03] * 7 + [.001] * 5) == 'no clear difference')
    ok('per dataset: 3 of 3 and 1 %p', S.cell([.01, .011, .012])['reading'] == 'up' and S.cell([.04, .04, -.001])['reading'] == 'no clear change' and S.cell([-.02] * 3)['reading'] == 'down')
    n = 0
    for f, d in ((S.verdict, [.1] * 11), (S.cell, [.1] * 4)):
        try:
            f(d)
        except SystemExit as e:
            n += 'STOP' in str(e)
    ok('another group size stops', n == 2)
    H = lambda v: [dict(val_loss=x) for x in v]
    ok('early stopping replay: three epochs without a lower loss', C.replay(H([3, 2, 1, 1, 1.5, 2]), 50, 3) == (2, 6, 'patience'))
    ok('early stopping replay: an equal loss is no improvement; cap; unfinished', C.replay(H([1, 1, 1, 1, .5]), 50, 3) == (0, 4, 'patience') and C.replay(H([3, 2, 1]), 3, 3) == (2, 3, 'cap')
       and C.replay(H([3, 2, 1]), 9, 3)[2] == 'unfinished')
    ok('window counts = ad_split.starts', all(C.windows(n, s, t) == len(A.starts(n, s, t)) for n in (100, 101, 250, 1003, 3520) for s in (1, 7, 100) for t in (False, True)))
    # ---- a finished job
    man, rng = manifest(), np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        st_ = os.path.join(d, 'state'); att = {}
        sig = {('F', q): .35 for q in J.DS} | {('R', q): .30 for q in J.DS} | {('D', q): .35 for q in J.DS}
        sig['R', 'PSM'] = .5
        for j in man['jobs']:
            if j['kind'] == 'ade':
                p = os.path.join(st_, 'jobs', j['id'], 'a1', 'out'); os.makedirs(p)
                dump(os.path.join(p, 'eval.json'), dict(weights_sha='w', gate=1, ap=.1489181, auroc=.7413162, anomaly_frac=.0415641, n_points=708400)); dump(os.path.join(st_, 'jobs', j['id'], 'DONE'), dict(attempt='a1'))
            else:
                att[j['id']] = fake(st_, j, rng, sig[j['model'], j['ds']])
        ok('36 made-up finished jobs are accepted', all(C.check_ad(j, att[j['id']][0]) == '' for j in man['jobs'][1:]), [C.check_ad(j, att[j['id']][0]) for j in man['jobs'][1:] if C.check_ad(j, att[j['id']][0])][:1])
        ok('the stored-test gate accepts equal 6-decimal values', C.check_ade(man['jobs'][0], os.path.join(st_, 'jobs', 'gate-test-SMD-F-s42', 'a1')) == '')
        cases = []
        log = lambda i, f: os.path.join(att[i][1], 'log', f)
        by = {j['id']: j for j in man['jobs']}

        def case(name, i, change, reason):
            keep = os.path.join(d, 'keep'); shutil.copytree(os.path.join(st_), keep)
            change()
            why = C.check_ad(by[i], att[i][0])
            shutil.rmtree(st_); shutil.move(keep, st_)
            cases.append((name, reason in why, why[:110]))
        F, R, D = 'SMD-F-s42', 'MSL-R-s7', 'PSM-D-s2026'

        def rawedit(i, x, y):
            p = os.path.join(att[i][0], 'res', 'raw.txt'); t = open(p).read(); assert x in t; open(p, 'w').write(t.replace(x, y))

        def hist(i, k, **kw):
            p = log(i, 'val_history.json'); h = json.load(open(p)); h[k].update(kw); dump(p, h)

        def argedit(i, k, v):
            p = os.path.join(att[i][1], 'logargs.txt'); t = open(p).read().splitlines()
            open(p, 'w').write('\n'.join(f'{k:-<30s}{v:->70s}' if re.match(rf'^{k}-', l) else l for l in t) + '\n')
        case('another condition in the RESULT row', F, lambda: rawedit(F, 'cond=rd_pop_lif_memd', 'cond=spkall_lif'), 'RESULT fields')
        case('state not reset (option)', R, lambda: argedit(R, 'neo_memoryless', 'False'), 'options of the run')
        case('state not reset (model)', R, lambda: edit(log(R, 'selection.json'), neo_memoryless=False), 'selection record')
        case('state carried in one validation epoch of R', R, lambda: hist(R, 3, neo_steps_val=[16]), 'Neocortex steps')
        case('state carried in the test of R', R, lambda: edit(log(R, 'eval.json'), neo_steps_test=[16]), 'Neocortex steps')
        case('state reset in the test of F', F, lambda: edit(log(F, 'eval.json'), neo_steps_test=[1]), 'Neocortex steps')
        case('legacy split', F, lambda: edit(log(F, 'selection.json'), split='legacy'), 'selection record')
        case('rows in both parts', F, lambda: edit(log(F, 'selection.json'), index=dict(json.load(open(log(F, 'selection.json')))['index'], rows_in_both=1)), 'index report')
        case('validation starts before the cut', F, lambda: edit(log(F, 'selection.json'), index=dict(json.load(open(log(F, 'selection.json')))['index'], val_first_row=100)), 'index report')
        case('test file opened in the training', D, lambda: edit(log(D, 'selection.json'), files_opened=['/d/train.csv', '/d/test.csv']), 'data files opened before the test')
        case('test file opened before the threshold', D, lambda: edit(log(D, 'threshold.json'), files_opened=['/d/train.csv', '/d/test.csv']), 'data files opened before the test')
        case('another training file', D, lambda: edit(log(D, 'selection.json'), train_file_sha='zz'), 'selection record')
        case('stopped too early', F, lambda: edit(log(F, 'selection.json'), epochs_run=5), 'early stopping')
        case('not the epoch of the lowest validation loss', F, lambda: edit(log(F, 'selection.json'), best_epoch=3), 'early stopping')
        case('validation loss of the history changed', F, lambda: hist(F, 2, val_loss=.69), 'validation history')
        case('csv against full-precision history', F, lambda: csvedit(log(F, 'best_log_0.csv'), ',0.900000,', ',0.910000,'), 'best_log_0.csv')
        case('weights changed after the test', F, lambda: open(os.path.join(att[F][1], 'model_state', 'best+model.pt'), 'a').write('x'), 'weights')
        case('threshold differs from the one fixed before the test', F, lambda: edit(log(F, 'threshold.json'), thr_val=9.), 'test record')
        case('a row without a score', F, lambda: edit(log(F, 'eval.json'), rows_scored=3500), 'test record')
        case('count 0', F, lambda: edit(log(F, 'eval.json'), count_min=0), 'test record')
        case('time columns differ', D, lambda: edit(log(D, 'eval.json'), label_time_equal=False), 'test record')
        case('validation MSE not repeated', F, lambda: edit(log(F, 'eval.json'), val_mse_repeat=.8), 'not repeated')
        case('non-finite AP', F, lambda: edit(log(F, 'eval.json'), ap=float('nan')), 'metrics')
        case('F1 against its counts', F, lambda: edit(log(F, 'eval.json'), raw_tp=json.load(open(log(F, 'eval.json')))['raw_tp'] + 1), 'raw F1')
        case('false alarms changed by the adjustment', F, lambda: edit(log(F, 'eval.json'), **(lambda e: dict(pa_fp=e['pa_fp'] - 1, pa_tn=e['pa_tn'] + 1, pa_f1=2 * e['pa_tp'] / (2 * e['pa_tp'] + e['pa_fp'] - 1 + e['pa_fn'])))(json.load(open(log(F, 'eval.json'))))), 'point adjustment counts')
        case('score file changed', F, lambda: open(log(F, 'scores.npz'), 'ab').write(b'x'), 'score file')
        case('run folder of another job', F, lambda: (open(os.path.join(att[F][0], 'run_dir.txt'), 'w').write(att[D][1] + '\n'), rawedit(F, att[F][1], att[D][1])), 'log root')
        case('AP of the RESULT row', F, lambda: rawedit(F, 'ap=0.', 'ap=0.0'), 'RESULT row against')
        for name, good, why in cases:
            ok(f'refused: {name}', good, why)
        p = os.path.join(att[F][0], 'res', 'raw.txt'); old = open(p).read(); open(p, 'a').write('SKIP(training rc=1)\n')
        try:
            C.check_ad(by[F], att[F][0]); why = ''
        except ValueError as e:
            why = str(e)
        open(p, 'w').write(old)
        ok('refused: a SKIP line beside the RESULT row', '1 other lines' in why, why)
        # ---- second attempt: only the test is repeated
        i = 'SMAP-D-s7'
        b = os.path.join(st_, 'jobs', i); os.makedirs(os.path.join(b, 'a2')); open(os.path.join(att[i][0], 'res', 'run_dir.txt'), 'w').write(att[i][1] + '\n')
        x1 = C.trained_before(os.path.join(b, 'a2')); os.rename(log(i, 'eval.json'), log(i, 'e')); x2 = C.trained_before(os.path.join(b, 'a2'))
        drv = type('X', (), dict(ph={'{ADDATA}': '/data'}))()
        t2 = C.body_ad(drv, by[i], os.path.join(b, 'a2'), '/lr', 0); t1 = C.body_ad(drv, by[i], os.path.join(b, 'a1'), '/lr', 0)
        ok('a second attempt tests the trained weights of the first; a first attempt or a tested run starts anew', x1 == '' and x2 == att[i][1] and f'RUN_DIR={x2}' in t2 and 'RUN_DIR' not in t1)
        os.rename(log(i, 'e'), log(i, 'eval.json')); shutil.rmtree(os.path.join(b, 'a2'))
        # ---- the judge
        mp = os.path.join(d, 'man.json'); dump(mp, man); sha = C.sha256(mp)

        def judge(out, state=st_, m=mp, s=sha):
            r = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_qa38_ad.py'), '--state', state, '--manifest', m, '--manifest_sha', s, '--out', out],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return r.returncode, r.stdout
        rc, txt = judge(os.path.join(d, 'out'))
        ok('the judge runs on 36 runs and the gate', rc == 0, '' if rc == 0 else txt[-300:])
        dec = json.load(open(os.path.join(d, 'out', 'decision_ad.json')))
        ind = {}                                                       # AP / ROC-AUC / F1 from the score files alone
        for j in man['jobs'][1:]:
            z = np.load(log(j['id'], 'scores.npz')); th = np.percentile(z['val_score'], 100 - A.SPECS[j['ds']]['ar'])
            ind[j['ds'], j['model'], j['seed']] = dict(ap=average_precision_score(z['label'], z['test_score']), auroc=roc_auc_score(z['label'], z['test_score']), raw_f1=f1_score(z['label'], z['test_score'] > th))
        good = True
        for x, y in (('F', 'R'), ('F', 'D'), ('R', 'D')):
            for k in ('ap', 'auroc', 'raw_f1'):
                e = [ind[q, x, s][k] - ind[q, y, s][k] for q in S.DSS for s in S.SEEDS]
                r = dec[f'{x}-{y}:{k}']
                good &= abs(r['mean'] - st.fmean(e)) < 1e-12 and r['pos'] == sum(v > 0 for v in e) and all(abs(r['datasets'][q]['mean'] - st.fmean(e[3 * n:3 * n + 3])) < 1e-12 for n, q in enumerate(S.DSS))
                if k == 'ap':
                    good &= r['verdict'] == ('higher' if st.fmean(e) >= .01 and sum(v > 0 for v in e) >= 8 else 'lower' if st.fmean(e) <= -.01 and sum(v < 0 for v in e) >= 8 else 'no clear difference')
        ok('differences, signs and verdicts = my own calculation from the score files', good, {k: (round(100 * dec[k]['mean'], 2), dec[k]['verdict']) for k in ('F-R:ap', 'F-D:ap')})
        ok('only AP gets a verdict', dec['F-R:pa_f1']['verdict'] == 'report only' and dec['F-D:auroc']['role'] == 'report only')
        ok('AP of random scores is near the share of anomalous rows', all(abs(dec['random'][q]['ap'] - dec['random'][q]['share']) < .06 for q in S.DSS))
        ok('the table shows the planted cell means', all(f"{100 * st.fmean(ind[q, 'F', s]['ap'] for s in S.SEEDS):.2f} (" in txt for q in S.DSS))
        ok('an existing output folder stops', judge(os.path.join(d, 'out'))[0] != 0 and 'exists' in judge(os.path.join(d, 'out'))[1])
        ok('another manifest sha stops', 'manifest sha256' in judge(os.path.join(d, 'o2'), s='0' * 64)[1])
        os.rename(os.path.join(st_, 'jobs', F, 'DONE'), os.path.join(st_, 'jobs', F, 'x')); r = judge(os.path.join(d, 'o3')); os.rename(os.path.join(st_, 'jobs', F, 'x'), os.path.join(st_, 'jobs', F, 'DONE'))
        ok('a job that is not DONE stops', r[0] != 0 and 'not DONE' in r[1] and not os.path.exists(os.path.join(d, 'o3')))
        old = open(log(D, 'eval.json')).read(); edit(log(D, 'eval.json'), label_sha='other'); r = judge(os.path.join(d, 'o4')); open(log(D, 'eval.json'), 'w').write(old)
        ok('other labels in one run stop', r[0] != 0 and 'label_sha differs' in r[1])
        old = open(log(D, 'selection.json')).read(); edit(log(D, 'selection.json'), scaler_sha='other'); r = judge(os.path.join(d, 'o5')); open(log(D, 'selection.json'), 'w').write(old)
        ok('another scaler in one run stops', r[0] != 0 and 'scaler' in r[1])
        old = open(log(D, 'selection.json')).read(); edit(log(D, 'selection.json'), source='def'); r = judge(os.path.join(d, 'o9')); open(log(D, 'selection.json'), 'w').write(old)
        ok('two code versions stop', r[0] != 0 and 'code versions' in r[1])
        old = open(log(R, 'eval.json')).read(); edit(log(R, 'eval.json'), neo_steps_test=[16]); r = judge(os.path.join(d, 'o6')); open(log(R, 'eval.json'), 'w').write(old)
        ok('a run that fails its check after DONE stops', r[0] != 0 and 'Neocortex steps' in r[1])
        g = os.path.join(st_, 'jobs', 'gate-test-SMD-F-s42', 'a1', 'out', 'eval.json'); old = open(g).read(); edit(g, ap=.14892); r = judge(os.path.join(d, 'o7')); open(g, 'w').write(old)
        ok('a gate that differs in the 6th decimal stops', r[0] != 0 and 'stored test values' in r[1])
        m2 = copy.deepcopy(man); m2['jobs'] = m2['jobs'][:-1]; dump(os.path.join(d, 'm2.json'), m2); r = judge(os.path.join(d, 'o8'), m=os.path.join(d, 'm2.json'), s=C.sha256(os.path.join(d, 'm2.json')))
        ok('35 runs stop', r[0] != 0 and '35 runs' in r[1])
    LOG.append(f'{len(LOG)} checks, {len(BAD)} failed')
    print(LOG[-1])
    if a.out:
        open(a.out, 'w').write('\n'.join(LOG) + '\n')
    sys.exit(bool(BAD))


def csvedit(p, x, y):
    t = open(p).read()
    assert x in t, (x, t)
    open(p, 'w').write(t.replace(x, y))


if __name__ == '__main__':
    main()

"""MODI 2026-12-24 (qa35 / E37): tests of summarize_qa35.py (the joint stage-2 label; adapted from test_summarize_qa31.py) on planted
recomputed decisions; the expected labels are written by hand from the registered rule (not computed with the script's own function).
The label comes from the G1 = S2 - Q1 accuracy verdicts and the S2 activity checks of registered decisions; an SHD bar withheld at the
energy rounding never changes it; the decision files must equal the recomputation; the MIT-BIH weight list must hold every weight file
the judge read; the efficiency labels are shown beside the label and never change it. Codex BX2: the MIT-BIH 4-corner rounding output of
the MIT-BIH judge's own cmp() at an energy-ratio bar flip (accuracy stable) carried into the joint label (BX2-12); the SHD bar-withheld
list from the comparison records (also under a shown reading); the run-end list = the weight list and the list of lists (BX2-04 /
BX2-06); the complete official marker, the one attempt root, earlier attempts reported (real folders; BX2-03 / BX2-10), the efficiency
fixture with the registered batch / parameters / UUID / checks (BX2-01 / BX2-02).
usage (classification folder): python test_summarize_qa35.py
"""
import contextlib
import hashlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa35 as J  # noqa: E402

SHA = 'abc1234'
TMP = tempfile.mkdtemp(prefix='qa35joint_')
PASS, FAIL = [], []
VM = ('better', 'worse', 'no clear difference', 'withheld')          # MIT-BIH G1 status (rounding withholds the comparison)
VS = ('better', 'worse', 'no clear difference')                      # SHD G1 accuracy verdict (exact counts: never withheld)
AC = ('pass', 'fail')                                                # S2 activity check per task
RS = {'better': 'shown', 'worse': 'reversed', 'no clear difference': 'not shown'}


def want(vm, vs, am='pass', as_='pass'):
    if vm == 'withheld' or am == 'fail' or as_ == 'fail':
        return 'withheld'
    if vm == 'worse' or vs == 'worse':
        return 'not supported'
    if vm == 'better' or vs == 'better':
        return 'supported'
    return 'not shown'


def act(r, rq='pass'):
    return dict(S2=dict(result=r), S2q=dict(result=rq))


def dec(vm, vs, shd_read=None, am='pass', as_='pass', shd_bar=None):
    m = dict(sha=SHA, task='MIT-BIH', verdicts=dict(G1=vm, G2='no clear difference', G3='better'),
             comparisons={g: dict(rounding='stable' if (g != 'G1' or vm != 'withheld') else 'rounding boundary: bar differ at a corner (withheld)')
                          for g in ('G1', 'G2', 'G3')},
             readings=dict(G1={'better': 'shown', 'worse': 'reversed', 'withheld': 'withheld'}.get(vm, 'bar only'), G2='not shown', G3='shown'),
             labels=dict(soma_label='x'), weights_sha256={}, activity=act(am),
             registration=dict(registered=True, code_checked=True, artifacts_checked=True, gate_rows=1, rows=10, artifacts=11, tag=J.JM.TAG))
    s = dict(sha=SHA, task='SHD', registered_reading=True, verdicts=dict(G1=vs, G2='worse', G3='no clear difference'),
             comparisons={g: dict(bar='below', bar_rev='below') for g in ('G1', 'G2', 'G3')},
             readings=dict(G1=shd_read or RS[vs], G2='reversed', G3='not shown'), labels=dict(soma_label='y'), activity=act(as_),
             registration=dict(registered=True, gate_passed=True, rows=10, artifacts=10, gate={}, tag=J.JS.TAG, weights=dict(files=44)))
    if shd_read == 'bar withheld':
        s['comparisons']['G1']['bar'] = 'withheld'
    for g, (b, br) in (shd_bar or {}).items():
        s['comparisons'][g].update(bar=b, bar_rev=br)
    return m, s


def run(m, s, expect_stop=None, name='', eff=None):
    try:
        o, L = J.joint(m, s, SHA, eff)
    except J.Stop as e:
        ok = expect_stop is not None and expect_stop in str(e)
        (PASS if ok else FAIL).append(f'{name}: stop "{e}"' + ('' if ok else f' (want {expect_stop!r})'))
        return None, None
    if expect_stop is not None:
        FAIL.append(f'{name}: no stop (want {expect_stop!r})')
    return o, L


def eq(name, got, w):
    (PASS if got == w else FAIL).append(f'{name}: {got!r}' + ('' if got == w else f' (want {w!r})'))


for vm, vs, am, as_ in itertools.product(VM, VS, AC, AC):
    o, _ = run(*dec(vm, vs, am=am, as_=as_), name=f'{vm} / {vs} / {am} / {as_}')
    eq(f'G1 MIT-BIH {vm} (activity {am}) / SHD {vs} (activity {as_})', o and o['label'], want(vm, vs, am, as_))
for vm in VM:
    o, L = run(*dec(vm, 'no clear difference', shd_read='bar withheld'), name=f'{vm} / SHD bar withheld')
    eq(f'MIT-BIH {vm} + SHD bar withheld -> as SHD not shown', o and o['label'], want(vm, 'no clear difference'))
o, L = run(*dec('withheld', 'better'))
eq('Codex BX-07: MIT-BIH G1 withheld by its 4-corner check (e.g. a bar flip at energy 1.5 with a stable accuracy verdict) + SHD shown '
   '-> withheld (no joint label)', o['label'], 'withheld')
o, L = run(*dec('better', 'no clear difference', shd_read='bar withheld'))
eq('supported with the SHD bar withheld', (o['label'], o['shd_bar_withheld']), ('supported', ['G1']))
eq('the bar withhold is shown beside the label', 'rounding (the accuracy verdict stands; from the comparison records): G1' in '\n'.join(L), True)
# Codex BX2-12: an SHD bar withheld under a shown / reversed reading is listed too (from the comparison records)
o, L = run(*dec('no clear difference', 'better', shd_bar={'G1': ('withheld', 'below'), 'G3': ('below', 'withheld')}))
eq('SHD G1 shown with bar A withheld and G3 bar B withheld: label supported, both listed', (o['label'], o['shd_bar_withheld']),
   ('supported', ['G1', 'G3']))
# Codex BX2-12: the MIT-BIH judge's own cmp() at an energy bar flip (f1 0.910000 vs 0.900000 in 5 seeds = +1 %p, stable; energy 12.00 / 8.00
# = ratio 1.5 exactly: bar A passes at the printed values and fails at a corner) -> status withheld -> the joint label withheld
JMS = ('42', '7', '2026', '123', '1024')
cA = {x: dict(f1='0.910000', syn_energy_uJ='12.00') for x in JMS}
cB = {x: dict(f1='0.900000', syn_energy_uJ='8.00') for x in JMS}
cm = J.JM.cmp(cA, cB, list(JMS), 'f1', 'test BX2-12')
eq('MIT-BIH cmp at the bar flip: verdict better at every corner, bar withheld -> status withheld', (cm['verdict'], cm['bar'], cm['status'],
   cm['rounding'].startswith('rounding boundary: bar')), ('better', 'pass', 'withheld', True))
m, s = dec(cm['status'], 'better')
m['comparisons']['G1'] = cm
o, L = run(m, s)
eq('the cmp() output carried into the joint: label withheld (SHD shown), the MIT-BIH rounding shown', (o['label'], o['g1_input']['MIT-BIH'],
   'MIT-BIH G1 rounding: rounding boundary: bar' in '\n'.join(L)), ('withheld', 'withheld', True))
o, _ = run(*dec('better', 'worse'))
eq('not supported names the reversed task only', ('SHD' in o['text'], 'MIT-BIH' in o['text'].split(' in ', 1)[1].split(' ->')[0]),
   (True, False))
o, _ = run(*dec('no clear difference', 'better'))
eq('supported text: SHD, not a single-factor test', 'in SHD and not reversed in the other task' in o['text']
   and 'not a single-factor test' in o['text'], True)
o, _ = run(*dec('no clear difference', 'no clear difference'))
eq('not shown text: not an equivalence, stands or falls on time + memory', 'not an equivalence' in o['text']
   and 'stands or falls on its stated reason (time + memory' in o['text'], True)
o, _ = run(*dec('better', 'better', as_='fail'))
eq('SHD S2 activity fail: withheld, names SHD (activity)', (o['label'], o['g1_input']['SHD'], 'SHD (withheld (activity))' in o['text']),
   ('withheld', 'withheld (activity)', True))
m, s = dec('better', 'better')
s['activity']['S2q']['result'] = 'fail'
o, L = run(m, s)
eq('S2q activity fail alone does not change the joint label (only G3 labels); shown in the table',
   (o['label'], o['activity']['SHD'], '| SHD | better (shown) | shown | reversed | not shown | pass / fail |' in '\n'.join(L)),
   ('supported', {'S2': 'pass', 'S2q': 'fail'}, True))
LB = {e: {t: dict(train_step_s='lower', train_peak_bytes='lower' if e == 'E1' else 'higher', infer_s='similar', infer_peak_bytes='lower')
          for t in ('mitbih', 'shd')} for e in ('E1', 'E2', 'E3')}
EFF = dict(attempt=2, dir='results/flif-v1-qa35-eff-a2', labels=LB, ratios={}, earlier=['flif-v1-qa35-eff-a1'])
o, L = run(*dec('no clear difference', 'no clear difference'), eff=EFF)
eq('efficiency labels beside the label, label unchanged; both lower only for E1 training',
   (o['label'], o['efficiency'], '| E1 S2 / S2q | shd | lower | lower | similar | lower | training |' in L,
    '| E2 S2 / F | mitbih | lower | higher | similar | lower | - |' in L, any('official attempt 2' in x and 'flif-v1-qa35-eff-a1' in x for x in L)),
   ('not shown', EFF, True, True, True))
for name, f, w in (('MIT-BIH without the code check', lambda m, s: m['registration'].update(code_checked=False), 'MIT-BIH: not a registered'),
                   ('MIT-BIH without artifacts', lambda m, s: m['registration'].update(artifacts_checked=False, artifacts=0),
                    'MIT-BIH: not a registered'),
                   ('MIT-BIH 16 artifacts (the qa31 count)', lambda m, s: m['registration'].update(artifacts=16), 'MIT-BIH: not a registered'),
                   ('MIT-BIH 15 rows', lambda m, s: m['registration'].update(rows=15), 'MIT-BIH: not a registered'),
                   ('MIT-BIH other tag', lambda m, s: m['registration'].update(tag='exp/x'), 'MIT-BIH: not a registered'),
                   ('MIT-BIH no registration record', lambda m, s: m.pop('registration'), 'MIT-BIH: not a registered'),
                   ('SHD without the gate', lambda m, s: s['registration'].update(gate_passed=False), 'SHD: not a registered'),
                   ('SHD rows-only', lambda m, s: s.update(registered_reading=False), 'SHD: not a registered'),
                   ('SHD 15 rows', lambda m, s: s['registration'].update(rows=15), 'SHD: not a registered'),
                   ('SHD without its weight list', lambda m, s: s['registration'].update(weights=None), 'SHD: not a registered'),
                   ('SHD other tag', lambda m, s: s['registration'].update(tag='exp/y'), 'SHD: not a registered'),
                   ('MIT-BIH other sha', lambda m, s: m.update(sha='def5678'), 'sha / task'),
                   ('SHD file of the wrong task', lambda m, s: s.update(task='MIT-BIH'), 'sha / task'),
                   ('a verdict missing', lambda m, s: m['verdicts'].pop('G3'), 'verdicts / readings'),
                   ('a qa31 verdict key G4', lambda m, s: s['verdicts'].update(G4='better'), 'verdicts / readings'),
                   ('SHD G1 verdict withheld (not a registered SHD verdict)', lambda m, s: s['verdicts'].update(G1='withheld'),
                    'not a registered verdict'),
                   ('unknown verdict', lambda m, s: m['verdicts'].update(G1='clear'), 'not a registered verdict'),
                   ('MIT-BIH without the activity check', lambda m, s: m.update(activity=None), 'no registered S2 activity check'),
                   ('SHD activity of another form', lambda m, s: s.update(activity='not checked (rows only)'), 'no registered S2 activity check')):
    m, s = dec('better', 'better')
    f(m, s)
    run(m, s, expect_stop=w, name=name)
m, s = dec('better', 'no clear difference')
p = os.path.join(TMP, 'm.json')
json.dump(J.norm(m), open(p, 'w'), indent=1)
try:
    J.same_as_file('MIT-BIH', m, p)
    PASS.append('decision file = recomputation passes')
except J.Stop as e:
    FAIL.append(f'decision file = recomputation: stop {e}')
for name, f in (('a reading changed in the file', lambda x: x['readings'].update(G1='not shown')),
                ('the registration record changed in the file', lambda x: x['registration'].update(code_checked=False)),
                ('the activity changed in the file', lambda x: x['activity']['S2'].update(result='fail')),
                ('an extra key in the file', lambda x: x.update(note='x'))):
    x = J.norm(m); f(x); json.dump(x, open(p, 'w'))
    try:
        J.same_as_file('MIT-BIH', m, p)
        FAIL.append(f'{name}: no stop')
    except J.Stop as e:
        (PASS if 'differs from the recomputed decision' in str(e) else FAIL).append(f'{name}: stop "{e}"')
try:
    J.same_as_file('SHD', s, os.path.join(TMP, 'nope.json'))
    FAIL.append('missing decision file: no stop')
except J.Stop as e:
    (PASS if 'missing' in str(e) else FAIL).append(f'missing decision file: stop "{e}"')
# the MIT-BIH weight list: the gate + 10 runs read by the judge
W = os.path.join(TMP, 'w')
dirs = [os.path.join(W, f'r{i}') for i in range(11)]
H = {}
for i, d in enumerate(dirs):
    os.makedirs(os.path.join(d, 'model_state'))
    os.makedirs(os.path.join(d, 'log'))
    for g_ in J.MW_FILES:                                              # the 5 files of a run (Codex BX-05 / BX-06)
        f_ = os.path.join(d, g_)
        open(f_, 'wb').write(b'%s %d' % (g_.encode(), i))
        H[f_] = hashlib.sha256(open(f_, 'rb').read()).hexdigest()
mm = dict(weights_sha256={d: H[os.path.join(d, 'model_state', 'best+model.pt')] for d in dirs})
WL = os.path.join(TMP, 'weights_mitbih.sha256')


def wl(entries):
    open(WL, 'w').write(''.join(f'{h}  {os.path.relpath(f_, HERE)}\n' for f_, h in entries))


ALL = sorted(H.items())
wl(ALL)
eq('MW_FILES / MW_N', (J.MW_FILES, J.MW_N), (('log/best_log_0.csv', 'log/final+result.csv', 'log/neuron_energy.csv', 'model_state/best+model.pt',
                                            'model_state/config.pt'), 55))
eq('weight list: 55 listed, 11 read by the judge', J.check_weights(WL, mm), (55, 11))
XF = os.path.join(W, 'r0', 'log', 'extra.csv')
open(XF, 'w').write('x\n')
BM = os.path.join(dirs[4], 'model_state', 'best+model.pt')
for name, ent, w in (('a judged weight file not listed', [x for x in ALL if x[0] != BM], 'not the 55'),
                     ('a log CSV not listed', [x for x in ALL if not x[0].endswith('r2/log/neuron_energy.csv')], 'not the 55'),
                     ('an extra file listed', ALL + [(XF, hashlib.sha256(b'x\n').hexdigest())], 'not the 55'),
                     ('a hash in upper case', [(ALL[0][0], ALL[0][1].upper())] + ALL[1:], 'not a sha256sum line'),
                     ('a listed hash that is not the file', [(ALL[0][0], '0' * 64)] + ALL[1:], 'differs from the list'),
                     ('a file listed twice', ALL + [ALL[0]], 'listed twice')):
    wl(ent)
    try:
        J.check_weights(WL, mm)
        FAIL.append(f'{name}: no stop')
    except J.Stop as e:
        (PASS if w in str(e) else FAIL).append(f'{name}: stop "{e}"' + ('' if w in str(e) else f' (want {w!r})'))
wl(ALL)
try:
    J.check_weights(WL, dict(weights_sha256=dict(list(mm['weights_sha256'].items())[:10])))
    FAIL.append('10 weight files read: no stop')
except J.Stop as e:
    (PASS if 'want 11' in str(e) else FAIL).append(f'10 weight files read: stop "{e}"')
open(ALL[3][0], 'wb').write(b'changed')
try:
    J.check_weights(WL, mm)
    FAIL.append('a weight file changed after stage 2: no stop')
except J.Stop as e:
    (PASS if 'differs from the list' in str(e) else FAIL).append(f'a weight file changed after stage 2: stop "{e}"')
try:
    J.check_weights(os.path.join(TMP, 'nolist'), mm)
    FAIL.append('no weight list: no stop')
except J.Stop as e:
    (PASS if 'missing' in str(e) else FAIL).append(f'no weight list: stop "{e}"')
# Codex BX2-04: the run-end list = the weight list (line for line, as a set); BX2-06: the list of lists
wl(ALL)
RL = os.path.join(TMP, 'runend_mitbih.sha256')
open(RL, 'w').write(''.join(f'{h}  {os.path.relpath(f_, HERE)}\n' for f_, h in reversed(ALL)))
eq('run-end list = the weight list (another line order): 55', J.check_runend(RL, WL), 55)
for name, ent, w in (('a run-end hash differs (the file changed between run end and stage 2)', [(ALL[0][0], '1' * 64)] + ALL[1:], 'not the 55'),
                     ('a run-end line missing', ALL[1:], 'not the 55'),
                     ('a run-end line twice', ALL + [ALL[0]], 'not the 55'),
                     ('a run-end line not a sha256sum line', [(ALL[0][0], 'x' * 64)] + ALL[1:], 'not a sha256sum line')):
    open(RL, 'w').write(''.join(f'{h}  {os.path.relpath(f_, HERE)}\n' for f_, h in ent))
    try:
        J.check_runend(RL, WL)
        FAIL.append(f'{name}: no stop')
    except J.Stop as e:
        (PASS if w in str(e) else FAIL).append(f'{name}: stop "{e}"' + ('' if w in str(e) else f' (want {w!r})'))
open(RL, 'w').write(''.join(f'{h}  {os.path.relpath(f_, HERE)}\n' for f_, h in ALL))
WSF = os.path.join(TMP, 'weights_shd.sha256')
open(WSF, 'w').write('0' * 64 + '  log/x/model_state/best+model.pt\n')
LL = os.path.join(TMP, 'lists.sha256')
lines = lambda fs: ''.join(f'{hashlib.sha256(open(f_, "rb").read()).hexdigest()}  {os.path.basename(f_)}\n' for f_ in fs)
open(LL, 'w').write(lines([WSF, WL, RL]))
eq('list of lists: the three lists with their hashes', J.check_lists(LL, [WSF, WL, RL]), 3)
for name, txt in (('one line only (a valid line passes sha256sum -c alone)', lines([WSF])), ('two lines', lines([WSF, WL])),
                  ('another order', lines([WL, WSF, RL])), ('an extra fourth line', lines([WSF, WL, RL, RL]))):
    open(LL, 'w').write(txt)
    try:
        J.check_lists(LL, [WSF, WL, RL])
        FAIL.append(f'list of lists: {name}: no stop')
    except J.Stop as e:
        (PASS if 'is not the three lists' in str(e) else FAIL).append(f'list of lists: {name}: stop "{e}"')
open(LL, 'w').write(lines([WSF, WL, RL]))
open(RL, 'a').write('')
open(WSF, 'a').write('1' * 64 + '  log/y\n')
try:
    J.check_lists(LL, [WSF, WL, RL])
    FAIL.append('list of lists: a list changed after it: no stop')
except J.Stop as e:
    (PASS if 'is not the three lists' in str(e) else FAIL).append(f'list of lists: a list changed after it: stop "{e}"')
# the efficiency reading (Codex BX-03): the one OFFICIAL attempt, verified by qa35_efficiency.verify
import shutil  # noqa: E402
import qa35_efficiency as E  # noqa: E402
DEV = ('GPU-aaa', 'NVIDIA RTX A6000', '49140')


def wres(t, m, i):
    v = 1.0 if m != 'F' else 1.1
    rb = E.REG_BATCH[t]
    return dict(train_step_s=v, train_peak_bytes=100, infer_s=1.0, infer_peak_bytes=100 + 10 * i, task=t, model=m, repeat=i,
                **{k: rb[k] for k in E.BATCH_KEYS}, gpu=DEV[1], gpu_total_mib=48676, cuda_visible=DEV[0], device_uuids=[DEV[0]],
                torch=E.REG_TORCH, omp='4', threads=4, params=E.REG_PARAMS[t][m], lr=list(E.REG_LR[t]), criterion_weighted=(t == 'mitbih'),
                steps=E.STEPS, warmup=E.WARMUP, gpu_index=0)


def chk(t, m, i, after=True):
    return dict(task=t, model=m, repeat=i, gpu=0, before=True, before_detail='idle', uuid_before=DEV[0], training_before=[], host_load_before=[0.1, 0.1, 0.1],
                apps_before=[], after=after, after_detail='idle', uuid_after=DEV[0], training_after=[], rc=0, run=True,
                host_load_after=[0.1, 0.1, 0.1], apps_after=[])


def marker(n, sha=SHA, extra=None):
    return extra if extra is not None else f'sha {sha}\nattempt {n}\nverified 2026-12-24 20:00:00 +0900\nend\n'


def attempt(root, n, registered=True, marker_txt=True, msha=None, partial=None, status=None, bx2=False):
    """an attempt folder as the driver and qa35_efficiency.py write it; partial = k: only the first k measurements logged, no decision
    file (an interrupted attempt); status = the driver's DRIVER_STATUS text; bx2: the Codex BX2-01 fixture values (batch 64, shapes
    [3, 2] / [3], fake hashes, other parameter counts) written consistently with a forged registered summary"""
    M = {t: {m: [wres(t, m, i) for i in range(E.REPEATS)] for m in E.MODELS[t]} for t in E.MODELS}
    if bx2:
        for t in E.MODELS:
            for m in E.MODELS[t]:
                for r in M[t][m]:
                    r.update(batch=512 if t == 'mitbih' else 64, x_sha256='x' + t, y_sha256='y' + t, x_shape=[3, 2], y_shape=[3],
                             params={'F': 100, 'Q1': 200, 'S2': 200, 'S2q': 200}[m])
    ch = [chk(t, m, i, after=registered) for i, od in enumerate(E.orders()) for t, m in od]
    o = E.summarize(M, ch, [], SHA, True, E.STEPS, E.WARMUP, 0, DEV)
    if bx2:
        o.update(registered=True, labels=o['observed_labels'], consistency_problems=[])
    d = os.path.join(root, f'{J.EFF_PREFIX}{n}')
    os.makedirs(os.path.join(d, 'workers'))
    k = len(ch) if partial is None else partial
    for c in ch[:k]:
        json.dump(M[c['task']][c['model']][c['repeat']], open(os.path.join(d, 'workers', f"{c['task']}_{c['model']}_{c['repeat']}.json"), 'w'))
    with open(os.path.join(d, 'measurements.jsonl'), 'w') as f:
        for c in ch[:k]:
            f.write(json.dumps(dict(c, result=M[c['task']][c['model']][c['repeat']])) + '\n')
    if partial is None:
        json.dump(o, open(os.path.join(d, E.OUT_NAME), 'w'), indent=1)
    if marker_txt:
        open(os.path.join(d, E.OFFICIAL), 'w').write(marker(n, msha or SHA, marker_txt if isinstance(marker_txt, str) else None))
    if status is not None:
        open(os.path.join(d, E.STATUS), 'w').write(status)
    return d


def eff_case(name, build, want):
    root = tempfile.mkdtemp(prefix='qa35eff_', dir=TMP)
    build(root)
    try:
        got = J.efficiency(root, SHA, own=False)
        (PASS if want is None or (callable(want) and want(got)) else FAIL).append(f'{name}: {got["attempt"]} {got["earlier"]}')
    except J.Stop as x:
        (PASS if isinstance(want, str) and want in str(x) else FAIL).append(f'{name}: stop "{x}"')


eff_case('one official attempt (1)', lambda r: attempt(r, 1),
         lambda g: g['attempt'] == 1 and g['earlier'] == [] and g['labels']['E2']['shd']['train_step_s'] == 'lower')
eff_case('a failed attempt 1 kept, official attempt 2', lambda r: (attempt(r, 1, registered=False, marker_txt=False), attempt(r, 2)),
         lambda g: g['attempt'] == 2 and g['earlier'] == ['flif-v1-qa35-eff-a1']
         and g['earlier_reports'][0]['reason'] == 'decision written, not registered (driver stage: 미확인)' and g['earlier_reports'][0]['run_ok'] == 24)
eff_case('Codex BX2-10: an interrupted attempt 1 (9 logged, no decision file) reported, official attempt 2',
         lambda r: (attempt(r, 1, marker_txt=False, partial=9), attempt(r, 2)),
         lambda g: (g['earlier_reports'][0]['reason'], g['earlier_reports'][0]['log_rows'], g['earlier_reports'][0]['worker_files'])
         == ('interrupted or stopped before its decision file (driver stage: 미확인)', 9, 9))
eff_case('Codex BX2-10: an earlier attempt that is a symlink', lambda r: (os.symlink(attempt(tempfile.mkdtemp(dir=TMP), 1, marker_txt=False),
                                                                                     os.path.join(r, J.EFF_PREFIX + '1')), attempt(r, 2)),
         'not a real attempt folder')
eff_case('no official attempt', lambda r: attempt(r, 1, marker_txt=False), 'with an OFFICIAL marker (want exactly 1)')
eff_case('two official attempts', lambda r: (attempt(r, 1), attempt(r, 2)), 'with an OFFICIAL marker (want exactly 1)')
eff_case('an attempt after the official one', lambda r: (attempt(r, 1), attempt(r, 2, marker_txt=False)), 'attempts after the official one')
eff_case('attempt numbers with a gap', lambda r: (attempt(r, 1, marker_txt=False), attempt(r, 3)), 'without gaps')
eff_case('a marker of another sha', lambda r: attempt(r, 1, msha='fff0000'), 'not the complete marker')
eff_case('Codex BX2-03: an incomplete marker (its first line only)', lambda r: attempt(r, 1, marker_txt=f'sha {SHA}\n'), 'not the complete marker')
eff_case('Codex BX2-03: a marker without its end line', lambda r: attempt(r, 1, marker_txt=f'sha {SHA}\nattempt 1\nverified 2026-12-24 20:00:00 +0900\n'),
         'not the complete marker')
eff_case('Codex BX2-03: a marker naming another attempt', lambda r: attempt(r, 1, marker_txt=f'sha {SHA}\nattempt 2\nverified 2026-12-24 20:00:00 +0900\nend\n'),
         'not the complete marker')
eff_case('an attempt folder name a01', lambda r: (attempt(r, 1), os.makedirs(os.path.join(r, J.EFF_PREFIX + '01'))), 'not an attempt folder name')
eff_case('a marked attempt that is not registered (verify)', lambda r: attempt(r, 1, registered=False), 'not a registered measurement')


def tampered(r):
    d = attempt(r, 1)
    p_ = os.path.join(d, E.OUT_NAME)
    x = json.load(open(p_))
    x['labels']['E1']['mitbih']['infer_s'] = 'lower'
    json.dump(x, open(p_, 'w'))


eff_case('a marked attempt with a changed label (verify recomputes from the log)', tampered, 'differs from the recomputation from the measurement log')
eff_case('no results folder', lambda r: shutil.rmtree(r), 'with an OFFICIAL marker (want exactly 1)')
# Codex BX3-07: earlier attempts with the driver's stage / rc ('미확인' without), their numbers, worker files without a log row, events
eff_case('BX3-07: an earlier attempt with DRIVER_STATUS (stage verify, rc 3) and its 24 logged numbers',
         lambda r: (attempt(r, 1, marker_txt=False, status='stage verify\nrc 3\nwhen 2026-12-24 21:00:00 +0900\n'), attempt(r, 2)),
         lambda g: g['earlier_reports'][0]['status'] == dict(stage='verify', rc='3', when='2026-12-24 21:00:00 +0900')
         and '(driver: stage verify, rc 3)' in g['earlier_reports'][0]['reason'] and len(g['earlier_reports'][0]['measurements']) == 24
         and g['earlier_reports'][0]['measurements'][0]['model'] == 'F' and g['earlier_reports'][0]['measurements'][0]['values']['train_step_s'] == 1.1)


def killed(r):
    d = attempt(r, 1, marker_txt=False, partial=9)
    json.dump(wres('shd', 'S2', 1), open(os.path.join(d, 'workers', 'shd_S2_1.json'), 'w'))      # a worker that finished, no log row
    open(os.path.join(d, E.EVENTS), 'w').write(json.dumps(dict(check='after the measurement', task='shd', model='S2q', repeat=1,
                                                               training=['7 python ./train.py'])) + '\n')
    attempt(r, 2)


eff_case('BX3-07: an interrupted attempt without DRIVER_STATUS -> 미확인; its worker file without a log row and its event reported', killed,
         lambda g: g['earlier_reports'][0]['status'].startswith('미확인') and '(driver stage: 미확인)' in g['earlier_reports'][0]['reason']
         and [x['file'] for x in g['earlier_reports'][0]['worker_only']] == ['shd_S2_1.json']
         and g['earlier_reports'][0]['worker_only'][0]['values']['infer_s'] == 1.0 and len(g['earlier_reports'][0]['events']) == 1)
eff_case('BX3-07: the official attempt with a DRIVER_STATUS', lambda r: attempt(r, 1, status='stage marker\nrc 1\n'), 'driver failure record')
eff_case('BX3-01: the official attempt with an events file', lambda r: open(os.path.join(attempt(r, 1), E.EVENTS), 'w').write('{}\n'),
         'a training process was seen')
eff_case('BX3-09: the BX2-01 fixture written consistently with a forged registered summary and a marker',
         lambda r: attempt(r, 1, bx2=True), 'not registered')


def eff_lines_case():
    root = tempfile.mkdtemp(prefix='qa35eff_', dir=TMP)
    killed(root)
    return '\n'.join(J.eff_lines(J.efficiency(root, SHA, own=False)))


Lk = eff_lines_case()
eq('BX3-07: the efficiency lines list the earlier attempt\'s driver stage, numbers, worker file without a log row and event',
   ('driver: 미확인' in Lk, 'worker file without a log row shd_S2_1.json: 1 / 100 / 1 / 110' in Lk, 'event: training process alive' in Lk,
    Lk.count('  - mitbih ') + Lk.count('  - shd ')), (True, True, True, 9))


# Codex BX3-02: an attempt folder / marker / root that cannot be listed or checked stops (only a missing path is absent)
def unreadable(mode, which='a1'):
    def b(r):
        a1 = attempt(r, 1, marker_txt=False)
        attempt(r, 2)
        os.chmod(a1 if which == 'a1' else r, mode)
    return b


for name, mode, which, want in (('attempt 1 not readable (mode 000)', 0o000, 'a1', 'cannot be listed'),
                                ('attempt 1 readable, not searchable (mode 600): its marker cannot be checked', 0o600, 'a1', 'cannot be checked'),
                                ('the results folder not readable (mode 300)', 0o300, 'root', 'cannot be listed')):
    root = tempfile.mkdtemp(prefix='qa35eff_', dir=TMP)
    unreadable(mode, which)(root)
    try:
        J.efficiency(root, SHA, own=False)
        FAIL.append(f'BX3-02: {name}: no stop')
    except J.Stop as x:
        (PASS if want in str(x) else FAIL).append(f'BX3-02: {name}: stop "{x}"')
    finally:
        os.chmod(root, 0o700)
        for f in os.listdir(root):
            os.chmod(os.path.join(root, f), 0o700)
R0 = tempfile.mkdtemp(prefix='qa35eff_', dir=TMP)
attempt(R0, 1)
try:
    J.efficiency(R0, SHA)
    FAIL.append('Codex BX3-05: the judge outside the registered worktree RUNWT: no stop')
except J.Stop as x:
    (PASS if 'not the registered worktree' in str(x) else FAIL).append(f'Codex BX3-05: the judge outside RUNWT: stop "{x}"')
OWN_NSMT = os.path.dirname(os.path.dirname(os.path.realpath(HERE)))       # this checkout's NSMT folder, standing in for RUNWT
try:
    J.efficiency(R0, SHA, runwt=OWN_NSMT)
    FAIL.append('Codex BX2-05: an attempt root other than this worktree\'s results folder: no stop')
except J.Stop as x:
    (PASS if 'not the results folder of this worktree' in str(x) else FAIL).append(f'Codex BX2-05: another attempt root: stop "{x}"')
eq('Codex BX3-05: RUNWT of the joint judge = the driver\'s', E.RUNWT, '/dev/shm/claude_scratch_29521dc8/wt-qa35run/NSMT')
# main() without the registering tag commit: stops before any reading
try:
    with contextlib.redirect_stdout(io.StringIO()):
        J.main(['--mitbih', p, '--shd', p, '--shd-raw', p, '--shd-gate-raw', p, '--shd-weights', p, '--npz', p, '--log_root', TMP,
                '--mitbih-weights', p, '--mitbih-runend', p, '--weight-lists', p, '--sha', SHA, '--out', os.path.join(TMP, 'o')])
    FAIL.append('main with a sha that is not the tag commit: no stop')
except J.Stop as e:
    ok = 'not found' in str(e) or 'is not the pre-registration tag commit' in str(e)
    (PASS if ok else FAIL).append(f'main with a sha that is not the tag commit: stop "{e}"')
eq('the two judges register the same tag', J.JM.TAG == J.JS.TAG == 'exp/nsmt-flif-neo-20261224-qa35-prereg', True)
shutil.rmtree(TMP)
print('\n'.join('FAIL ' + x for x in FAIL))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)

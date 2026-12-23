"""MODI 2026-12-23 (qa31 / E33): tests of summarize_qa31.py (the joint stage-2 direction label) on planted recomputed decisions; the
expected labels are written by hand from the registered rule (not computed with the script's own function). Codex BN P1-1 / P1-2: the
label comes from the G1 accuracy verdicts of registered decisions; an SHD bar withheld at the energy rounding never changes it; the
decision files must equal the recomputation; the weight list must hold every weight file the judges read.
usage (classification folder): python test_summarize_qa31.py
"""
import contextlib
import copy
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
import summarize_qa31 as J  # noqa: E402

SHA = 'abc1234'
TMP = tempfile.mkdtemp(prefix='qa31joint_')
PASS, FAIL = [], []
VM = ('better', 'worse', 'no clear difference', 'withheld')          # MIT-BIH G1 status (rounding withholds the comparison)
VS = ('better', 'worse', 'no clear difference')                      # SHD G1 accuracy verdict (exact counts: never withheld)
RS = {'better': 'shown', 'worse': 'reversed', 'no clear difference': 'not shown'}


def want(vm, vs):
    if vm == 'withheld':
        return 'withheld'
    if vm == 'worse' or vs == 'worse':
        return 'not supported'
    if vm == 'better' or vs == 'better':
        return 'supported'
    return 'not shown'


def dec(vm, vs, shd_read=None, act='pass'):
    m = dict(sha=SHA, task='MIT-BIH', verdicts=dict(G1=vm, G2='no clear difference', G3='better', G4='no clear difference'),
             readings=dict(G1={'better': 'shown', 'worse': 'reversed', 'withheld': 'withheld'}.get(vm, 'bar only'), G2='not shown',
                           G3='shown', G4='bar only'),
             labels=dict(branch_label='x'), weights_sha256={},
             registration=dict(registered=True, code_checked=True, artifacts_checked=True, gate_rows=1, rows=15, artifacts=16,
                               tag=J.JM.TAG))
    s = dict(sha=SHA, task='SHD', registered_reading=True, verdicts=dict(G1=vs, G2='worse', G3='no clear difference', G4='no clear difference'),
             readings=dict(G1=shd_read or RS[vs], G2='reversed', G3='not shown', G4='not shown'), labels=dict(branch_label='y'),
             q2_activity=dict(result=act), registration=dict(registered=True, gate_passed=True, rows=15, artifacts=15, gate={}))
    return m, s


def run(m, s, expect_stop=None, name=''):
    try:
        o, L = J.joint(m, s, SHA)
    except J.Stop as e:
        ok = expect_stop is not None and expect_stop in str(e)
        (PASS if ok else FAIL).append(f'{name}: stop "{e}"' + ('' if ok else f' (want {expect_stop!r})'))
        return None, None
    if expect_stop is not None:
        FAIL.append(f'{name}: no stop (want {expect_stop!r})')
    return o, L


def eq(name, got, w):
    (PASS if got == w else FAIL).append(f'{name}: {got!r}' + ('' if got == w else f' (want {w!r})'))


for vm, vs in itertools.product(VM, VS):
    o, _ = run(*dec(vm, vs), name=f'{vm} / {vs}')
    eq(f'G1 MIT-BIH {vm} / SHD {vs}', o and o['direction'], want(vm, vs))
# Codex BN P1-2: an SHD bar withheld at the energy rounding (verdict no clear difference) never withholds the joint label
for vm in VM:
    o, L = run(*dec(vm, 'no clear difference', shd_read='bar withheld'), name=f'{vm} / SHD bar withheld')
    eq(f'MIT-BIH {vm} + SHD bar withheld -> as SHD not shown', o and o['direction'], want(vm, 'no clear difference'))
o, L = run(*dec('better', 'no clear difference', shd_read='bar withheld'))
eq('supported with the SHD bar withheld (the audit case)', (o['direction'], o['shd_bar_withheld']), ('supported', ['G1']))
eq('the bar withhold is shown beside the label', 'SHD bar readings withheld at the energy rounding: G1' in '\n'.join(L), True)
o, _ = run(*dec('better', 'worse'))
eq('not supported names the reversed task only', ('SHD' in o['text'], 'MIT-BIH' in o['text'].split(' in ', 1)[1].split(' ->')[0]),
   (True, False))
o, _ = run(*dec('no clear difference', 'better'))
eq('supported text: SHD, the shared query form only', 'in SHD and not reversed in the other task' in o['text']
   and 'only the graded 4D -> D Linear + BN query form' in o['text'], True)
o, L = run(*dec('better', 'better', act='low activity'))
eq('G2 limits in the table (Codex BN P1-4 / P2-7)', (o['g2_limits'], '| SHD | better (shown) | shown | reversed | G2 label withheld: '
   'low activity |' in '\n'.join(L)), ({'MIT-BIH': 'Q2 query activity not checked', 'SHD': 'G2 label withheld: low activity'}, True))
# registration (Codex BN P1-1)
for name, f, w in (('MIT-BIH without the code check', lambda m, s: m['registration'].update(code_checked=False), 'MIT-BIH: not a registered'),
                   ('MIT-BIH without artifacts', lambda m, s: m['registration'].update(artifacts_checked=False, artifacts=0),
                    'MIT-BIH: not a registered'),
                   ('MIT-BIH 15 artifacts', lambda m, s: m['registration'].update(artifacts=15), 'MIT-BIH: not a registered'),
                   ('MIT-BIH other tag', lambda m, s: m['registration'].update(tag='exp/x'), 'MIT-BIH: not a registered'),
                   ('MIT-BIH no registration record', lambda m, s: m.pop('registration'), 'MIT-BIH: not a registered'),
                   ('SHD without the gate', lambda m, s: s['registration'].update(gate_passed=False), 'SHD: not a registered'),
                   ('SHD rows-only', lambda m, s: s.update(registered_reading=False), 'SHD: not a registered'),
                   ('SHD 14 rows', lambda m, s: s['registration'].update(rows=14), 'SHD: not a registered'),
                   ('MIT-BIH other sha', lambda m, s: m.update(sha='def5678'), 'sha / task'),
                   ('SHD file of the wrong task', lambda m, s: s.update(task='MIT-BIH'), 'sha / task'),
                   ('a verdict missing', lambda m, s: m['verdicts'].pop('G4'), 'verdicts / readings'),
                   ('SHD G1 verdict withheld (not a registered SHD verdict)', lambda m, s: s['verdicts'].update(G1='withheld'),
                    'not a registered verdict'),
                   ('unknown verdict', lambda m, s: m['verdicts'].update(G1='clear'), 'not a registered verdict')):
    m, s = dec('better', 'better')
    f(m, s)
    run(m, s, expect_stop=w, name=name)
# the decision files must equal the recomputation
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
# the weight list (Codex BN P2-1)
W = os.path.join(TMP, 'w')
dm, ds_ = os.path.join(W, 'm1'), os.path.join(W, 's1')
for d in (dm, ds_):
    os.makedirs(os.path.join(d, 'model_state'))
fm, fc, fb = (os.path.join(dm, 'model_state', 'best+model.pt'), os.path.join(ds_, 'model_state', 'checkpoint.pth'),
              os.path.join(ds_, 'model_state', 'best+model.pt'))
for f_, b in ((fm, b'm'), (fc, b'c'), (fb, b'b')):
    open(f_, 'wb').write(b)
H = {f_: hashlib.sha256(open(f_, 'rb').read()).hexdigest() for f_ in (fm, fc, fb)}
mm = dict(weights_sha256={dm: H[fm]})
smf = dict(runs={'Q1 seed 42': dict(dir=ds_, checkpoint_sha256=H[fc], best_model_sha256=H[fb])})
WL = os.path.join(TMP, 'weights.sha256')


def wl(entries):
    open(WL, 'w').write(''.join(f'{h}  {os.path.relpath(f_, HERE)}\n' for f_, h in entries))


wl([(fm, H[fm]), (fc, H[fc]), (fb, H[fb])])
eq('weight list: 3 listed, 3 read by the judges', J.check_weights(WL, mm, smf), (3, 3))
for name, ent, w in (('a judged file not listed', [(fm, H[fm]), (fc, H[fc])], 'not in the list'),
                     ('a listed hash that is not the file', [(fm, '0' * 64), (fc, H[fc]), (fb, H[fb])], 'differs from the list'),
                     ('a file listed twice', [(fm, H[fm]), (fm, H[fm]), (fc, H[fc]), (fb, H[fb])], 'listed twice')):
    wl(ent)
    try:
        J.check_weights(WL, mm, smf)
        FAIL.append(f'{name}: no stop')
    except J.Stop as e:
        (PASS if w in str(e) else FAIL).append(f'{name}: stop "{e}"' + ('' if w in str(e) else f' (want {w!r})'))
wl([(fm, H[fm]), (fc, H[fc]), (fb, H[fb])])
open(fc, 'wb').write(b'changed')
try:
    J.check_weights(WL, mm, smf)
    FAIL.append('a weight file changed after stage 2: no stop')
except J.Stop as e:
    (PASS if 'differs from the list' in str(e) else FAIL).append(f'a weight file changed after stage 2: stop "{e}"')
# main() without the registering tag commit: stops before any reading
try:
    with contextlib.redirect_stdout(io.StringIO()):
        J.main(['--mitbih', p, '--shd', p, '--shd-raw', p, '--shd-gate-raw', p, '--npz', p, '--log_root', TMP, '--sha', SHA,
                '--out', os.path.join(TMP, 'o')])
    FAIL.append('main with a sha that is not the tag commit: no stop')
except J.Stop as e:
    ok = 'not found' in str(e) or 'is not the pre-registration tag commit' in str(e)
    (PASS if ok else FAIL).append(f'main with a sha that is not the tag commit: stop "{e}"')
shutil.rmtree(TMP)
print('\n'.join('FAIL ' + x for x in FAIL))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)

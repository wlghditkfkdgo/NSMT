"""Dry run of the AD tuning variant flif-v1-ad-tune3 on planted rows (2026-11-29, before training): adtune.py --queue / --select for the
six stages (window normalisation fixed, no norm stage), then summarize_adtune3.py and recheck_adtune3.py, in a temporary ADT_ROOT.
The reference suites (energy, iand, sfde) are copied; flif-v1-ad-tune2 is replaced by PLANTED rows: the MSL window path of the epochs
and width stages (as in the real tune2, whose MSL path was window) and none-normalised SMAP / PSM rows that must be ignored.
Planted AUC-PR = the real start (G5) row of the same dataset and seed + a bonus fixed per (dataset, setting value):
  MSL  epochs 3 and width 32 (both from the planted tune2 rows: no new run), depth (1, 2), patch (20, 1), lr kept, res add
  SMAP epochs 1 / 3 tie the current 10 -> kept 10, width 128 ties -> kept 64, depth kept, patch (4, 1), lr 0.004, res iand
  PSM  epochs 1, width 32, depth (1, 2) and (2, 1) tie -> (1, 2) (earlier in the list), patch kept, lr 0.001, res kept iand
  none-normalised rows carry a +0.05 bonus: a variant that still tuned the normalisation would pick them.
Checks: queue sizes (epochs 18, width 12: no MSL run; depth 18, patch 27, lr 18, res 18), the selections, the final tags, summary +
independent recheck pass, every final norm is window; stop cases (exit 2): SKIP line in tune3, a missing seed, a selection file with a
different selection, a duplicate row across tune2 / tune3, an unknown ADT_SUITE; the recheck fails on a tampered selection; without
ADT_SUITE the module keeps the seven tune2 stages.
usage (from cinc_mixer_v1/): python -B results/check-adtune3-20261129/dry_adtune3.py --tmp <empty folder>
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
RS = os.path.join(C, 'results')
sys.path.insert(0, C)
ap = argparse.ArgumentParser(); ap.add_argument('--tmp', required=True); a = ap.parse_args()
R = os.path.join(a.tmp, 'results')
shutil.rmtree(R, ignore_errors=True)
for su in ('flif-v1-ad-energy', 'flif-v1-ad-iand', 'flif-v1-ad-sfde'):
    os.makedirs(os.path.join(R, su))
    for f in ('raw.txt', 'selected_lr.json'):
        if os.path.exists(os.path.join(RS, su, f)):
            shutil.copy(os.path.join(RS, su, f), os.path.join(R, su, f))
for su in ('flif-v1-ad-tune2', 'flif-v1-ad-tune3'):
    os.makedirs(os.path.join(R, su))
ENV = dict(os.environ, ADT_ROOT=R, ADT_OUT=os.path.join(a.tmp, 'out'), ADT_SUITE='flif-v1-ad-tune3')
os.environ['ADT_ROOT'] = R
os.environ['ADT_SUITE'] = 'flif-v1-ad-tune3'
import adtune as T                                                       # noqa: E402
bad = 0


def ok(c, m):
    global bad
    bad += not c
    print(('PASS ' if c else 'FAIL ') + m, flush=True)


def run(*args, script='adtune.py', env=None):
    p = subprocess.run([sys.executable, '-B', os.path.join(C, script) if not script.startswith('/') else script, *args], cwd=C, env=env or ENV,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


ok(T.SUITE == 'flif-v1-ad-tune3' and T.NAMES == ['epochs', 'width', 'depth', 'patch', 'lr', 'res'] and T.SUITES[-2:] == ('flif-v1-ad-tune2', 'flif-v1-ad-tune3'),
   f'variant tune3: stages {T.NAMES}, sources {T.SUITES}')
BON = {'MSL': {('ep', 3): 0.004, ('ep', 1): 0.001, ('ep', 30): -0.001, ('emb', 32): 0.002, ('emb', 128): 0.001, ('ml', 2): 0.001, ('bl', 2): -0.001,
               ('pt', 20): 0.001, ('pt', 4): 0.0005, ('lr', '0.004'): -0.001, ('res', 'add'): 0.0005, ('res', 'iand'): -0.0005},
       'SMAP': {('ep', 30): -0.002, ('emb', 128): 0.0, ('emb', 32): -0.001, ('bl', 2): -0.001, ('ml', 2): -0.001, ('pt', 4): 0.002,
                ('lr', '0.004'): 0.001, ('res', 'iand'): 0.0007, ('res', 'add'): -0.0003},
       'PSM': {('ep', 1): 0.003, ('ep', 3): 0.001, ('emb', 32): 0.001, ('bl', 2): 0.002, ('ml', 2): 0.002, ('pt', 20): -0.002, ('pt', 4): -0.001,
               ('lr', '0.001'): 0.001, ('res', 'or'): -0.001, ('res', 'add'): -0.0002}}
for ds in BON:
    BON[ds][('norm', 'none')] = 0.05
WANT = {'epochs': {'MSL': [3], 'SMAP': [10], 'PSM': [1]}, 'width': {'MSL': [32], 'SMAP': [64], 'PSM': [32]},
        'depth': {'MSL': [1, 2], 'SMAP': [1, 1], 'PSM': [1, 2]}, 'patch': {'MSL': [20, '1'], 'SMAP': [4, '1'], 'PSM': [8, '1']},
        'lr': {'MSL': ['0.002'], 'SMAP': ['0.004'], 'PSM': ['0.001']}, 'res': {'MSL': ['add'], 'SMAP': ['iand'], 'PSM': ['iand']}}
SIZES = {'epochs': 18, 'width': 12, 'depth': 18, 'patch': 27, 'lr': 18, 'res': 18}
base = {}
for l in open(os.path.join(R, 'flif-v1-ad-energy', 'raw.txt')):
    if l.startswith('RESULT'):
        r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
        if r['holdout'] == '0' and r['tag'] == T.tag(T.BASE[r['ds']]):
            base[(r['ds'], r['seed'])] = l.strip()
assert len(base) == 9, len(base)


def setk(l, **ch):
    return ' '.join((f'{t.split("=", 1)[0]}={ch[t.split("=", 1)[0]]}' if '=' in t and t.split('=', 1)[0] in ch else t) for t in l.split())


def planted(qline, sha='dryTUNE3'):
    env = dict(x.split('=', 1) for x in qline.split() if '=' in x and x.split('=', 1)[0].isupper())
    ds, seed = qline.split()[-2], qline.split()[-1]
    c = dict(res=env['COND'].split('_')[-1], lr=env['LR'], ml=int(env['MLAYERS']), bl=int(env['BLOCKS']), emb=int(env['EMB']), pt=int(env['PATCH']),
             mlp=env['MLP'], norm=env['ADNORM'], ep=int(env['EPOCHS']))
    b = sum(v for (k, val), v in BON[ds].items() if c[k] == val)
    tmpl = base[(ds, seed)]
    au = float(dict(t.split('=', 1) for t in tmpl.split()[1:] if '=' in t)['aucpr']) + b
    return setk(tmpl, cond=env['COND'], tag=T.tag(c), lr=c['lr'], layers=str(c['ml']), aucpr=f'{au:.6f}', sha=sha)


# planted tune2: MSL window path of epochs (ep 1 / 3 / 30) and width (emb 32 / 128 at ep 3); SMAP / PSM none rows (start + ep 1)
t2 = []
for s in T.SEEDS:
    for ep in (1, 3, 30):
        t2.append(planted(T.line('MSL', dict(T.BASE['MSL'], ep=ep), s), 'dryTUNE2'))
    for emb in (32, 128):
        t2.append(planted(T.line('MSL', dict(T.BASE['MSL'], ep=3, emb=emb), s), 'dryTUNE2'))
    for ds in ('SMAP', 'PSM'):
        for ep in (10, 1):
            t2.append(planted(T.line(ds, dict(T.BASE[ds], norm='none', ep=ep), s), 'dryTUNE2'))
open(os.path.join(R, 'flif-v1-ad-tune2', 'raw.txt'), 'w').write('\n'.join(t2) + '\n')
raw = os.path.join(R, 'flif-v1-ad-tune3', 'raw.txt')
open(raw, 'w').close()
sizes = {}
for st in T.NAMES:
    q = os.path.join(a.tmp, f'q_{st}.txt')
    rc, txt = run('--stage', st, '--queue', q)
    L = [l.strip() for l in open(q) if l.strip()] if rc == 0 else []
    sizes[st] = len(L)
    if any('ADNORM=window' not in l or 'SUITE=flif-v1-ad-tune3' not in l for l in L):
        ok(False, f'stage {st}: a queue line is not window-normalised or not in suite tune3')
    with open(raw, 'a') as f:
        for l in L:
            f.write(planted(l) + '\n')
    rc, txt = run('--stage', st, '--select')
    sel = json.load(open(os.path.join(R, 'flif-v1-ad-tune3', f'selected_{st}.json')))['selected'] if rc == 0 else None
    ok(rc == 0 and sel == WANT[st] and sizes[st] == SIZES[st], f'stage {st}: {len(L)} queued runs (want {SIZES[st]}), selected {sel} (want {WANT[st]})')
ok(not os.path.exists(os.path.join(R, 'flif-v1-ad-tune3', 'selected_norm.json')), 'no norm selection file written')
ok(sum(sizes.values()) == 111, f'total new runs {sum(sizes.values())} (want 111)')
rc, txt = run('--stage', 'lr', '--select')
ok(rc == 0, 're-selecting an existing stage with the same result is allowed')
rc, txt = run(script=os.path.join(HERE, 'summarize_adtune3.py'))
ok(rc == 0, 'summarize_adtune3.py on the planted flow' + ('' if rc == 0 else ' ' + txt[-400:]))
S = json.load(open(os.path.join(a.tmp, 'out', 'summary_adtune3.json')))
want_tags = {'MSL': 'spkmx_lif_muxlin_add_lr0.002_L2_e32_p20_ep3', 'SMAP': 'spkmx_lif_muxlin_iand_lr0.004_L1_p4', 'PSM': 'spkmx_lif_muxlin_iand_lr0.001_L2_e32_ep1'}
ok(all(S['final_config'][ds]['tag'] == want_tags[ds] for ds in want_tags) and all(S['final_config'][ds]['norm'] == 'window' for ds in want_tags),
   f"final tags {[S['final_config'][ds]['tag'] for ds in ('MSL', 'SMAP', 'PSM')]}, all window")
c = {(x['metric'], x['B']): x for x in S['comparisons']}
ok(c[('aucpr', 'SpkMixer start (11-19 G5)')]['d_mean'] > 0, f"tuned - start AUC-PR mean {c[('aucpr', 'SpkMixer start (11-19 G5)')]['d_mean']:+.4f} > 0 (planted bonuses)")
rc, txt = run(script=os.path.join(HERE, 'recheck_adtune3.py'))
ok(rc == 0 and 'ALL CHECKS PASSED' in txt, 'recheck on the planted flow: ' + txt.strip().splitlines()[-1])
p = os.path.join(R, 'flif-v1-ad-tune3', 'selected_width.json'); js = json.load(open(p)); keep = json.dumps(js)
js['selected']['SMAP'] = [128]; json.dump(js, open(p, 'w'))
rc, txt = run(script=os.path.join(HERE, 'recheck_adtune3.py'))
ok('FAIL' in txt and 'ALL CHECKS PASSED' not in txt, 'recheck on a tampered selection: ' + txt.strip().splitlines()[-1])
rc, txt = run('--stage', 'width', '--select')
ok(rc == 2 and 'not overwritten' in txt, 'selection file with a different selection is not overwritten: exit %d' % rc)
open(p, 'w').write(keep)
L = open(raw).read().splitlines()
open(raw, 'w').write('\n'.join(L + ['SKIP(rc=1, no result) ds=MSL']) + '\n')
rc, txt = run('--stage', 'res', '--select'); ok(rc == 2 and 'SKIP' in txt, f'SKIP line in tune3 stops: exit {rc}')
drop = [l for l in L if 'ds=PSM' in l and 'seed=7 ' in l and 'tag=spkmx_lif_muxlin_iand_lr0.001_L2_e32_ep1 ' in l]
open(raw, 'w').write('\n'.join([l for l in L if l not in drop]) + '\n')
rc, txt = run('--stage', 'res', '--select'); ok(len(drop) == 1 and rc == 2 and 'missing seed' in txt, f'missing seed stops: exit {rc}')
open(raw, 'w').write('\n'.join(L + [t2[0]]) + '\n')
rc, txt = run('--stage', 'res', '--select'); ok(rc == 2 and 'duplicate row' in txt, f'duplicate row across tune2 / tune3 stops: exit {rc}')
open(raw, 'w').write('\n'.join(L) + '\n')
rc, txt = run('--stage', 'res', '--select', env=dict(ENV, ADT_SUITE='flif-v1-ad-tune9')); ok(rc == 2 and 'unknown ADT_SUITE' in txt, f'unknown ADT_SUITE stops: exit {rc}')
e2 = {k: v for k, v in ENV.items() if k != 'ADT_SUITE'}
p2 = subprocess.run([sys.executable, '-B', '-c', 'import adtune as T; print(T.SUITE, T.NAMES, T.SUITES)'], cwd=C, env=e2, capture_output=True, text=True)
ok("flif-v1-ad-tune2 ['norm', 'epochs', 'width', 'depth', 'patch', 'lr', 'res'] ('flif-v1-ad-energy', 'flif-v1-ad-iand', 'flif-v1-ad-tune2')" in p2.stdout,
   'without ADT_SUITE: ' + p2.stdout.strip())
print('ALL DRY CHECKS PASSED' if bad == 0 else f'{bad} FAIL')
sys.exit(0 if bad == 0 else 1)

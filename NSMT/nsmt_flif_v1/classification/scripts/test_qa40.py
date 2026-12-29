"""MODI 2026-12-29 (qa40 / E42): planted end-to-end tests of qa40_checks.py, summarize_qa40.py and recompute_qa40.py (no real result is read).

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/scripts/test_qa40.py <qa40_manifest.json>

All 159 registered jobs and the 85 stored rows get complete planted run folders with chosen effects. The real completion checks must accept every attempt,
the judge must give the planted readings, and the recomputation must agree with it; then one planted fault at a time must be refused by the check, the
judge or the recomputation.
"""
import copy
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa40_checks as C                                                # noqa: E402
import summarize_qa40 as S                                             # noqa: E402

N, BAD = 0, []


def ok(name, cond, msg=''):
    global N
    N += 1
    if not cond:
        BAD.append(name)
        print('FAIL', name, str(msg)[-900:])


def put(p, t):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write(t)


MAN = json.load(open(sys.argv[1]))
TMP = tempfile.mkdtemp(prefix='qa40test.')
CLASS_N = (27177, 834, 2173, 241, 2408)                                # any five class sizes with the registered total
assert sum(CLASS_N) == 32833


def f1s(c):
    return [200. * c[i][i] / (sum(c[i]) + sum(c[t][i] for t in range(5))) for i in range(5)]


def confusion(target, rng):
    """a 5 x 5 table with macro-F1 close to the target (%), found by moving single beats"""
    c = [[0] * 5 for _ in range(5)]
    for i, n in enumerate(CLASS_N):
        c[i][i] = n - rng.randint(5, 9)
        c[i][(i + 1) % 5] = n - c[i][i]
    for step in (4, 1, 2, 0):                                          # fine classes last
        while sum(f1s(c)) / 5 > target + (0. if step else 2e-4) and c[step][step] > 10:
            c[step][step] -= 1
            c[step][(step + 1) % 5] += 1
        if step and sum(f1s(c)) / 5 < target:
            c[step][step] += 1
            c[step][(step + 1) % 5] -= 1
    return c


def row_text(kind, d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items()) + '\n'


def logargs_text(j, run, root):
    a = dict(j['args'], date='261229', device='cuda:0', save_result_path=run, save_log_path=run + '/log', save_model_state_path=run + '/model_state', root_path=root)
    return ''.join(f'{k:-<30s}{str(v):->70s}\n' for k, v in a.items())


def neuron_csv(rq, layers):
    h = 'module,kind,path,T,neurons_per_sample,rho,rho_syops,alpha,E_lif_J,E_fft_J,E_direct_J\n'
    return h + ''.join(f'layer{i},lif,hippo,4,100.0,0.1,0.1,1.0,1e-07,1e-07,1e-07\n' for i in range(layers - 1)) + (f'{C.QLIF},lif,hippo,4,100.0,{rq!r},0.1,1.0,1e-07,1e-07,1e-07\n' if rq is not None else '')


def mit_files(run, c, e, rq, rng):
    """log files of an MIT-BIH run; -> the metric fields of the row"""
    f = f1s(c)
    neu = 2.366
    put(run + '/log/confusion_matrix.csv', 'true\\pred,0,1,2,3,4\n' + ''.join(f'{i},' + ','.join(map(str, x)) + '\n' for i, x in enumerate(c)))
    ac = round(rng.uniform(3.5, 4.5), 6)
    mac = (e - .9 * ac) / 4.6
    rh, rn = f'{rng.uniform(.08, .12):.6f}', f'{rng.uniform(.05, .09):.6f}'
    put(run + '/log/final+result.csv', 'f1, ACop, MACop, energy, neuron_model_fft_uJ, total_fft_uJ, rho_neo, rho_hippo\n'
        + f'{sum(f) / 500:.6f}, {ac:.2f} M Ops, {mac:.2f} M Ops, {e:.2f} uJ, {neu:.6f}, {e + neu:.6f}, {rn}, {rh}\n')
    put(run + '/log/neuron_energy.csv', neuron_csv(rq, 11))
    return dict(overall_acc='0.980000', f1=f'{sum(f) / 500:.6f}', **{f'f1_{i}': f'{x / 100:.6f}' for i, x in enumerate(f)}, neuron_model_fft_uJ=f'{neu:.6f}', total_fft_uJ=f'{e + neu:.6f}',
                rho_neo=rn, rho_hippo=rh, n_test='32833', syn_energy_uJ=f'{e:.2f}', firing_rate='0.4985')


def ett_files(run, v, n, layers, rq, epochs, rng, steps=133, mac=None):
    """log files of an ETT run; v: full-precision mse, mae, last_mse, last_mae, val -> the metric fields of the row"""
    E = rng.randint(14, 22)
    be, k = E - 11, rng.randint(0, 3)
    marks = [math.ceil(steps * i / 4) for i in (1, 2, 3)] + [steps]
    vi, h = [], []
    for e in range(E):
        for i, m in enumerate(marks):
            x = v['val'] if (e, i) == (be, k) else v['val'] + rng.uniform(1e-4, .05)
            vi.append((e, m, steps, f'{x:.6f}', f'{x * 1.3:.6f}', f'{x * 1.01:.6f}'))
        h.append((e, f'{.4 - e / 1000:.6f}') + vi[-1][3:])
    put(run + '/log/best_log_0.csv', 'epoch,train_loss,val_loss,val_mse,val_mae\n' + ''.join(','.join(map(str, x)) + '\n' for x in h))
    put(run + '/log/val_inner.csv', 'epoch,step,steps_per_epoch,val_loss,val_mse,val_mae\n' + ''.join(','.join(map(str, x)) + '\n' for x in vi))
    put(run + '/log/best_epoch.txt', f"{be} {v['val']:.6f} {E} {marks[k]}/{steps}\n")
    mac = f"{v['e'] / 6 if mac is None else mac:.4f}"
    ac = f"{(v['e'] - 4.6 * float(mac)) / .9:.4f}" if mac is None or v['e'] > 4.6 * float(mac) else f'{rng.uniform(.6, .8):.4f}'
    syn = .9 * float(ac) + 4.6 * float(mac)
    rh, rn = f'{rng.uniform(.08, .12):.6f}', f'{rng.uniform(.02, .04):.6f}'
    com = dict(val_loss_best=f"{v['val']:.6f}", n=str(n), total_op_M='5.0000', AC_op_M=ac, MAC_op_M=mac, params_M='0.1', syops_firing_rate='0.5', syn_energy_uJ=f'{syn:.6f}', neuron_lif_uJ='1.9',
               neuron_model_fft_uJ='2.9', neuron_model_direct_uJ='2.9', total_fft_uJ='8.0', total_direct_uJ='8.0', rho_neo=rn, rho_hippo=rh, n_spiking_layers=str(layers), kappa='5.1')
    for w, sub, a, b in (('best', '', v['mse'], v['mae']), ('last', 'last/', v['last_mse'], v['last_mae'])):
        t = dict(weights=w, mse=f'{a:.6f}', mae=f'{b:.6f}', **com)
        put(run + f'/log/{sub}final+result.csv', ','.join(t) + '\n' + ','.join(t.values()) + '\n')
        put(run + f'/log/{sub}full_precision.json', json.dumps(dict(weights=w, mse=a, mae=b, n=n)))
    put(run + '/log/neuron_energy.csv', neuron_csv(rq, layers))
    con = ''.join(f'epoch                        {e} (lr=0.0005)\ntrain_loss             0.4\nepoch {e} (lr=5.000e-04) train L1 0.4 val L1 0.5 (best 0.5 @ {be}) 9s\n' for e in range(E))
    con += 'Early stopping\n[last] test mse=x mae=x syn_uJ=1\n[best] test mse=x mae=x syn_uJ=1\ndone in 9s\npeak_mem_GB 0.6\n'
    return dict(mse=f"{v['mse']:.6f}", mae=f"{v['mae']:.6f}", **com, last_mse=f"{v['last_mse']:.6f}", last_mae=f"{v['last_mae']:.6f}", best_epoch_val_epochs=f"{be}:{v['val']:.6f}:{E}:{marks[k]}/{steps}"), con


def plant(tag, mit, ett, seed=0, noise=.02):
    """one planted world. mit {rank: 5 differences in %p}, ett {rank: f(dataset, horizon, seed) = relative MSE change in %} -> (root, state, manifest)"""
    rng = random.Random(seed)
    root = os.path.join(TMP, tag)
    man = copy.deepcopy(MAN)
    truth = {}
    for k, v in man['stored'].items():
        who, d, h, s = k.split('|')
        run = f'{root}/stored/{who}-{d}-{h}-{s}'
        if d == 'MIT':
            t = {'F': 91.6, 'mem': 91.2, 'D': 91.0}[who] + rng.uniform(-.3, .3)
            m = mit_files(run, confusion(t, rng), rng.uniform(7.6, 8.) if who != 'mem' else 15.3, None if who != 'mem' else .05, rng)
        else:
            b = .15 + .3 * rng.random()
            m, _ = ett_files(run, dict(mse=b, mae=b * .95, last_mse=b * 1.01, last_mae=b * .96, val=b * 1.2, e=float(v['row']['syn_energy_uJ'])), int(v['row']['n']), int(v['row']['n_spiking_layers']), None, 50, rng, mac=float(v['row']['MAC_op_M']))
            truth[k] = b
        v['row'].update(m, dir=run)
    for j in man['jobs']:
        s, r, mt = j['seed'], j['rank'], j['part'] == 'mit'
        lr = f"{root}/log/{j['id']}/a1"
        att = f"{root}/state/jobs/{j['id']}/a1"
        run = f"{lr}/{'MITBIH' if mt else j['dataset'] + '/p' + str(j['pred_len'])}/261229/x/seed{s}"
        base = man['stored'][j['ref']]['row']
        if mt:
            d = mit[r][S.S5.index(s)]
            m = mit_files(run, confusion(100 * float(base['f1']) + d, rng), float(base['total_fft_uJ']) - 2.366 + .75 * r / 16, .05 + r / 1e4, rng)
            row = dict(exp='nsmt_flif_v1_cls', cond=j['cond'], dataset='MITBIH', seed=str(s), lr='0.01', val='0', **m, epochs='30', epochs_run='30', lr_final='0', params=str(j['params']), time_s='9', pe='0', wdx='1',
                       tlast='1', sha='x', alpha='0.5', aux='0', dir=run)
            put(run + '/log/best_log_0.csv', 'epoch,train_loss,train_ce,train_mse\n' + ''.join(f'{e},0.1,0.1,0.0\n' for e in range(30)))
            con = 'test_last: weights of the last epoch saved\n[CONFUSION] 1\n'
        else:
            b, x = truth[j['ref']], ett[r](j['dataset'], j['pred_len'], s) + rng.uniform(-noise, noise)
            v = dict(mse=b * (1 + x / 100), mae=b * .95 * (1 + x / 200), last_mse=b * 1.01 * (1 + x / 90), last_mae=b * .96 * (1 + x / 190), val=b * 1.2 * (1 + x / 150), e=0.)
            m, con = ett_files(run, v, j['n'], j['n_layers'], .05 + r / 1e4, j['epochs'], rng, mac=j['mac_M'])
            row = dict(exp='nsmt_flif_v1_ett_dual', ds=j['dataset'], pl=str(j['pred_len']), cond=j['cond'], seed=str(s), **m, params=str(j['params']), time_s='9', seq_len='96', drop='0.1', wdx='1', vpe='4', hwd='10', nw='0',
                       pe='0', sha='x', dir=run)
            put(run + '/model_state/checkpoint.pth', 'w')
        put(run + '/logargs.txt', logargs_text(j, run, j['root']))
        k = f"{j['D'] * r * (11 if mt else 168) / 1e3:.2f} K Ops"
        put(run + '/log/model+info+per+layer.txt', f'      (q_linear): LowRankLinear(\n        (down): Linear(512, 0.1% Params, 0.0 Ops, 0.000% ACs, {k}, 3.4% MACs, 100.000% Spike Rate)\n'
            f'        (up): Linear(512, 0.1% Params, 0.0 Ops, 0.000% ACs, {k}, 3.4% MACs, 100.000% Spike Rate)\n      )\n')
        for p in ('model_state/best+model.pt', 'model_state/config.pt', 'log/train_0/events.out', 'log/val_0/events.out'):
            put(f'{run}/{p}', 'w')
        put(f'{att}/res/raw.txt', row_text('r', row))
        put(f'{att}/console.txt', con), put(f'{att}/lroot.txt', lr + '\n'), put(f'{att}/run_dir.txt', run + '\n')
        put(f"{root}/state/jobs/{j['id']}/DONE", json.dumps(dict(attempt='a1')))
    put(f'{root}/manifest.json', json.dumps(man))
    return root, man


def judge(root, out='out'):
    p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'summarize_qa40.py'), '--state', f'{root}/state', '--manifest', f'{root}/manifest.json', '--out', f'{root}/{out}'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout, json.load(open(f'{root}/{out}/decision_qa40.json')) if p.returncode == 0 else None


def recompute(root, out='out'):
    p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'recompute_qa40.py'), '--state', f'{root}/state', '--manifest', f'{root}/manifest.json', '--decision', f'{root}/{out}/decision_qa40.json'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout


# ------------------------------------------------------------------------------------------------ the rules on numbers worked out by hand
ok('Holm', [round(x, 6) for x in S.holm([.01, .04, .03])] == [.03, .06, .06] and S.holm([.5, .9, .4]) == [1., 1., 1.])
t = S.tline([1., 2., 3., 4., 5.])                                      # mean 3, SD sqrt(2.5), se .7071, t(.975, 4) 2.776445
ok('t interval', abs(t['lo'] - (3 - 2.776445 * .5 ** .5)) < 1e-5 and abs(t['hi'] - (3 + 2.776445 * .5 ** .5)) < 1e-5 and t['p_flip'] == .0625 and abs(t['p'] - .0132351) < 1e-6 and (t['pos'], t['neg']) == (5, 0), t)
for d, need, want in (([.6, .6, .6, .6, .1], 4, S.UP), ([3, .1, .1, -.1, -.1], 4, S.NO), ([-.7, -.7, -.7, -.7, .1], 4, S.DN), ([.49] * 5, 4, S.NO)):
    ok(f'MIT-BIH rule {d}', S.rule_mit(d, need) == want)
ok('ETT rule', S.rule_ett([-1.5] * 32 + [-.0] * 16, 32) == S.DN and S.rule_ett([-1.6] * 31 + [.0] * 17, 32) == S.NO and S.rule_ett([2.] * 32 + [-.1] * 16, 32) == S.UP and S.rule_ett([-.9] * 48, 32) == S.NO)
ok('sentences', len({S.reading(a, b, S.UP) for a in (S.UP, S.DN, S.NO) for b in (S.UP, S.DN, S.NO)}) == 8 and S.reading(S.UP, S.UP, S.UP).endswith('좋다') and S.reading(S.UP, S.UP, S.DN).endswith('나쁘다'))

# ------------------------------------------------------------------------------------------------ worlds
flat = lambda x: (lambda d, h, s: x)
WORLDS = {
    'a': (dict(((16, (.9, .8, .85, .95, .7)), (32, (.05, -.06, .02, -.03, .01)), (64, (-.21, -.19, -.22, -.2, -.18)))),
          dict(((16, flat(-2.)), (32, lambda d, h, s: .5 if (h + s) % 3 else -1.), (64, flat(.3)))),
          {('mit', 16): (S.UP, S.UP, True), ('mit', 32): (S.NO, S.NO, False), ('mit', 64): (S.DN, S.NO, True), ('ett', 16): (S.DN, S.DN, True), ('ett', 32): (S.NO, S.NO, None), ('ett', 64): (S.UP, S.NO, None)}),
    'b': (dict(((16, (-.9, -.8, -.85, -.95, -.7)), (32, (2.6, .05, .1, .2, -.1)), (64, (.6, .5, .7, -.1, .15)))),
          dict(((16, flat(1.6)), (32, lambda d, h, s: -9. if (d, h) == ('ETTh2', 720) else -.75 if h != 96 else .1), (64, lambda d, h, s: -6. if d == 'ETTh1' else 1.))),
          {('mit', 16): (S.DN, S.DN, True), ('mit', 32): (S.NO, S.UP, True), ('mit', 64): (S.NO, S.NO, True), ('ett', 16): (S.UP, S.UP, True), ('ett', 32): (S.NO, S.DN, None), ('ett', 64): (S.NO, S.NO, None)}),
}
roots = {}
for name, (mit, ett, want) in WORLDS.items():
    root, man = plant(name, mit, ett, seed=ord(name))
    roots[name] = (root, man)
    why = {j['id']: C.CHECK[j['kind']](j, f"{root}/state/jobs/{j['id']}/a1") for j in man['jobs']}
    ok(f'world {name}: every planted attempt passes its completion check', not any(why.values()), [(k, v) for k, v in why.items() if v][:3])
    rc, out, dec = judge(root)
    ok(f'world {name}: the judge runs', rc == 0, out)
    if dec is None:
        continue
    for (t, r), (st, ru, obs) in want.items():
        k = dec[t][f'r{r}']
        ok(f'world {name}: {t} r{r}', k['stat'] == st and k['rule'] == ru and (obs is None or k['observed'] == obs) and k['reading'] == S.reading(st, ru, S.UP if t == 'mit' else S.DN), {x: k[x] for x in ('mean', 'p_holm', 'stat', 'rule', 'observed', 'reading')})
    for r in S.RANKS:
        ok(f'world {name}: planted MIT-BIH differences r{r}', max(abs(x - y) for x, y in zip(dec['mit'][f'r{r}']['diff'], mit[r])) < .02, dec['mit'][f'r{r}']['diff'])
        g = [ett[r](c, h, s) for c, h in S.CELLS for s in S.S3]
        ok(f'world {name}: planted ETT change r{r}', abs(dec['ett'][f'r{r}']['mean'] - sum(g) / 48) < .01 and dec['ett'][f'r{r}']['pairs_lower'] == sum(x < 0 for x in g), dec['ett'][f'r{r}']['mean'])
    rc, out = recompute(root)
    ok(f'world {name}: the recomputation agrees', rc == 0 and re.search(r'\n\d{4,} values compared with the judge, 0 differ', out), out)
    tab = open(f'{root}/out/tables_qa40.md').read()
    ok(f'world {name}: tables', tab.count('저장 실행 없음') == 16 and len(list(csv.reader(open(f'{root}/out/pairs_qa40.csv')))) == 160 and all(f'## {i}.' in tab for i in range(1, 8)) and 'nan' not in tab)
    if name == 'a':
        print(out.splitlines()[-1])

# ------------------------------------------------------------------------------------------------ one fault at a time in the completion checks
root, man = roots['a']
J = {j['id']: j for j in man['jobs']}
E, M = 'ETTm1-336-r32-s7', 'MIT-r64-s123'


def fault(name, jid, file, a, b, text, count=1):
    j = J[jid]
    src = f'{root}/state/jobs/{jid}/a1'
    run = open(src + '/run_dir.txt').read().strip()
    p = f'{src}/{file[1:]}' if file.startswith('@') else f'{run}/{file}'
    old = open(p).read()
    new = b(old) if callable(b) else old.replace(a, b, count)
    assert new != old, (name, p)
    put(p, new)
    try:
        why = C.CHECK[j['kind']](j, src)
    except Exception as e:
        why = f'check error {type(e).__name__}: {e}'
    put(p, old)
    ok(f'fault refused: {name}', text in why, why or 'accepted')


pad = lambda k, v: f'{k:-<30s}{v:->70s}'
for jid in (E, M):
    j = J[jid]
    r = str(j['rank'])
    fault(f'{jid} other rank', jid, 'logargs.txt', pad('neo_qrank', r), pad('neo_qrank', '16'), 'neo_qrank')
    fault(f'{jid} other readout', jid, 'logargs.txt', pad('neo_readout', 'mem'), pad('neo_readout', 'memd'), 'neo_readout')
    fault(f'{jid} an unknown option', jid, 'logargs.txt', '', lambda t: t + pad('extra_option', '1') + '\n', 'extra_option')
    fault(f'{jid} an option missing', jid, 'logargs.txt', pad('lr', j['args']['lr']) + '\n', '', "'lr'")
    fault(f'{jid} other data folder', jid, 'logargs.txt', j['root'][-30:], j['root'][-29:], 'data folder')
    fault(f'{jid} two rows', jid, '@res/raw.txt', '', lambda t: t + t, '2 RESULT rows')
    fault(f'{jid} other parameter count', jid, '@res/raw.txt', f" params={j['params']}", f" params={j['params'] + 1}", 'params')
    fault(f'{jid} other seed', jid, '@res/raw.txt', f" seed={j['seed']}", ' seed=42', 'seed')
    fault(f'{jid} other projection operations', jid, 'log/model+info+per+layer.txt', '', lambda t: re.sub(r'(\(up\).*?)(\d+)\.(\d\d) K Ops', lambda m: f'{m[1]}{int(m[2]) + 1}.{m[3]} K Ops', t), 'operations of the projection')
    fault(f'{jid} one full projection', jid, 'log/model+info+per+layer.txt', '', lambda t: t.replace('LowRankLinear(', 'Linear('), 'operations of the projection')
    fault(f'{jid} no query LIF', jid, 'log/neuron_energy.csv', C.QLIF, 'other', 'query LIF')
    fault(f'{jid} log root of another attempt', jid, '@lroot.txt', '/a1', '/a2', 'log root')
fault('MIT-BIH F1 not that of the confusion matrix', M, '@res/raw.txt', ' f1=0.9', ' f1=0.8', 'F1')
fault('MIT-BIH test before the end', M, '@console.txt', '', lambda t: '[CONFUSION] 0\n' + t, 'before the end')
fault('MIT-BIH 29 epochs', M, 'log/best_log_0.csv', '29,0.1,0.1,0.0\n', '', 'epochs logged')
fault('ETT workers', E, '@res/raw.txt', ' nw=0', ' nw=2', 'nw')
fault('ETT an extra field', E, '@res/raw.txt', ' pe=0', ' patch=16 pe=0', 'RESULT fields')
fault('ETT window count', E, '@res/raw.txt', f" n={J[E]['n']}", f" n={J[E]['n'] - 7}", 'RESULT values')
fault('ETT metric not that of the files', E, '@res/raw.txt', ' mse=0.', ' mse=0.9', 'differ')
fault('ETT last metric', E, '@res/raw.txt', ' last_mse=0.', ' last_mse=0.9', 'differ')
fault('ETT NaN', E, '@res/raw.txt', '', lambda t: re.sub(r' rho_neo=\S+', ' rho_neo=nan', t), 'non-finite')
fault('ETT real-valued operations', E, '@res/raw.txt', '', lambda t: re.sub(r' MAC_op_M=(\S+)', lambda m: f' MAC_op_M={float(m[1]) + .001:.4f}', t), 'real-valued operations')
fault('ETT energy', E, '@res/raw.txt', '', lambda t: re.sub(r' syn_energy_uJ=(\S+)', lambda m: f' syn_energy_uJ={float(m[1]) + .01:.6f}', t), 'energy')
fault('ETT a validation missing', E, 'log/val_inner.csv', '', lambda t: '\n'.join(t.splitlines()[:-1]) + '\n', '4 per epoch')
fault('ETT stopped early', E, 'log/best_epoch.txt', '', lambda t: re.sub(r'^(\d+)', lambda m: str(int(m[1]) + 1), t), 'lowest validation')


def lower(t):                                                          # another validation below the recorded best
    L = t.splitlines()
    x = L[2].split(',')
    x[3] = '0.000001'
    return '\n'.join(L[:2] + [','.join(x)] + L[3:]) + '\n'


fault('ETT not the best weights', E, 'log/val_inner.csv', '', lower, 'lowest validation')
fault('ETT test before the end', E, '@console.txt', '', lambda t: '[last] test mse=1\n' + t.replace('[last] test mse=x mae=x syn_uJ=1\n', ''), 'after the training')
fault('ETT three tests', E, '@console.txt', '', lambda t: t + '[best] test mse=1\n', 'once per weights')
fault('ETT no early stop line', E, '@console.txt', 'Early stopping\n', '', 'early stopping line')
run = open(f'{root}/state/jobs/{E}/a1/run_dir.txt').read().strip()
os.rename(run + '/model_state/checkpoint.pth', run + '/model_state/x')
ok('fault refused: ETT weights missing', 'checkpoint' in C.check_e(J[E], f'{root}/state/jobs/{E}/a1'))
os.rename(run + '/model_state/x', run + '/model_state/checkpoint.pth')
# a run that stops at the epoch limit is accepted; the same run with a larger limit is not
j9 = copy.deepcopy(J[E])
ne = int(open(run + '/log/best_epoch.txt').read().split()[2])
j9['epochs'] = ne - 1
ok('fault refused: more epochs than the limit', 'stopping rule' in C.check_e(j9, f'{root}/state/jobs/{E}/a1'))

# ------------------------------------------------------------------------------------------------ the judge and the recomputation refuse
def broken(name, f, text, who='judge'):
    r2 = os.path.join(TMP, 'broken')
    shutil.rmtree(r2, ignore_errors=True)
    os.makedirs(r2)
    shutil.copytree(f'{root}/state', f'{r2}/state')
    m = copy.deepcopy(man)
    f(r2, m)
    put(f'{r2}/manifest.json', json.dumps(m))
    rc, out, _ = judge(r2)
    ok(f'judge refuses: {name}', rc != 0 and text in out, out)


broken('a job not done', lambda r, m: os.remove(f'{r}/state/jobs/{E}/DONE'), 'is not DONE')
broken('a failed job', lambda r, m: put(f'{r}/state/jobs/{E}/FAILED', '{}'), 'is not DONE')
broken('the row of another run', lambda r, m: shutil.copy(f'{r}/state/jobs/ETTm1-336-r32-s42/a1/res/raw.txt', f'{r}/state/jobs/{E}/a1/res/raw.txt'), 'the row of another run')
broken('158 jobs', lambda r, m: m['jobs'].pop(), 'not the registered one')
broken('other stored rows', lambda r, m: m['stored_files'].update({k: '0' * 64 for k in list(m['stored_files'])[:1]}), 'not the stored rows')
dec = json.load(open(f'{root}/out/decision_qa40.json'))


def tampered(name, path, f):
    d = copy.deepcopy(dec)
    x = d
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = f(x[path[-1]])
    put(f'{root}/t/decision_qa40.json', json.dumps(d))
    rc, out = recompute(root, 't')
    ok(f'recomputation refuses: {name}', rc == 1 and ' 0 differ' not in out and str(path[-1]) in out, out)


tampered('a mean', ('mit', 'r32', 'mean'), lambda v: v + .001)
tampered('a verdict', ('ett', 'r64', 'stat'), lambda v: S.NO)
tampered('a sentence', ('mit', 'r16', 'reading'), lambda v: v + ' ')
tampered('a corrected p value', ('mit', 'r32', 'p_holm'), lambda v: v - .01)
tampered('an interval', ('ett', 'r16', 'hi'), lambda v: v + .01)
tampered('a cost', ('costs', 'ETTh2-336', 'r16', 'ratio'), lambda v: v * 1.001)
tampered('an extra number', ('mit', 'mem-F'), lambda v: dict(v, new_key=1.))
shutil.rmtree(TMP)
print(f'{N} tests, {len(BAD)} failed')
sys.exit(1 if BAD else 0)

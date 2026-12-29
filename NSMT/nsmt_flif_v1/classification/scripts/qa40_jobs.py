"""MODI 2026-12-29 (qa40 / E42; pre-registered in docs/MODI_PROJECT_LOG.md): the registered job table of qa40 (159 trainings) and the matching table.

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/scripts/qa40_jobs.py <out manifest.json> <out matching.tsv>

Low-rank membrane query, r = 16 / 32 / 64 (conditions rd_pop_lif_mem_qr<r>); nothing else is trained:
  kind 't'  MIT-BIH, 11 patches (32 / 16), position bias off, full training file, weights of the last (30th) epoch, seeds 42 / 7 / 2026 / 123 / 1024,
            by the stored runner with TLAST=1: 3 x 5 = 15 runs
  kind 'e'  ETTh1 / ETTh2 / ETTm1 / ETTm2, input 96, horizons 96 / 192 / 336 / 720, seeds 42 / 7 / 2026, recipe hd01 (HWD=10 DROP=0.1), by the stored
            runner with NW=0 (no data loader worker processes: a run-time setting, the batches stay the same): 3 x 4 x 4 x 3 = 144 runs
Each run is paired with the stored run of F (rd_pop_lif_memd) of the same data, horizon and seed (53 stored runs). For every pair the complete argument
list of the new run (the training script's own parser, printed by Config.print_info as in logargs.txt) is compared with the stored logargs.txt. Allowed
differences: neo_readout memd -> mem, neo_qrank = r, ETT num_workers 2 -> 0, MIT-BIH test_last = 1 (qa38: the test file is evaluated once, after the
last epoch; the qa38 gates reproduced the stored rows and weights with it), date and paths (the data folder must resolve to the same place), and
options added to the code after the stored run, which must have their default values. Anything else stops this script.
Stored rows kept for the judge: F (53), the full-rank projection mem (MIT-BIH, 3 seeds), Spikformer(DE) (MIT-BIH 5 seeds; ETT horizons 96 and 720 only).
"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_jobs as q36                                                # noqa: E402
from qa38_checks import logargs                                        # noqa: E402
from qa38_jobs import sha256                                           # noqa: E402

CLS = os.path.abspath(os.path.join(HERE, '..'))
FC = os.path.abspath(os.path.join(CLS, '..', 'forecasting'))
RANKS, S3, S5 = (16, 32, 64), (42, 7, 2026), (42, 7, 2026, 123, 1024)
DS = {'ETTh1': 32, 'ETTh2': 64, 'ETTm1': 64, 'ETTm2': 64}              # embedding width D
PL = (96, 192, 336, 720)
MAXEP = {'ETTh1': 50, 'ETTh2': 100, 'ETTm1': 50, 'ETTm2': 50}
F, MEM, SPK = 'rd_pop_lif_memd', 'rd_pop_lif_mem', 'spkall_lif'
NEED = {'t': 5000, 'e': 3000}                                          # MiB per job on the GPU (measured 2,900 / 2,220 for the whole process, with a margin)
# RESULT fields that only a run with another setting has
EXTRA = {'patch', 'stride', 'head', 'hrank', 'emb', 'tl', 'pt', 'bs', 'wu', 'lr', 'wd', 'kdw', 'auxs', 'prefix', 'sync', 'patience', 'taulr', 'dhtau', 'dhlr', 'nw'}
EXTRA_MIT = {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'asm', 'bs', 'wu', 'lpad', 'kdw', 'taulr', 'auxs'}
ETT_SUITE = {F: {96: 'flif-v1-ett-hdrop0.1h96', 192: 'flif-v1-ett-hd01-mid', 336: 'flif-v1-ett-hd01-mid', 720: 'flif-v1-ett-hdrop0.1'},
             SPK: {('ETTh1', 96): 'flif-v1-ett-ordctl', ('ETTm1', 96): 'flif-v1-ett-ordctl', ('ETTh2', 96): 'flif-v1-ett-qa17p32', ('ETTm2', 96): 'flif-v1-ett-qa17p32',
                   **{(d, 720): 'flif-v1-ett-hd01-wo96' for d in DS}}}
MIT_SUITE = {F: 'rd', MEM: 'rd', SPK: 'r1'}                            # seeds 123 / 1024: qa15t
PATHS = ('date', 'device', 'save_result_path', 'save_log_path', 'save_model_state_path', 'root_path')
PARSE = r'''
import argparse, contextlib, io, json, os, sys
cls, src, dst = sys.argv[1:4]
sys.path.insert(0, cls); os.chdir(cls)
lines = json.load(open(src))
defaults, K = {}, argparse.ArgumentParser.parse_known_args
def pk(self, *a, **k):
    for x in self._actions:
        defaults.setdefault(x.dest, x.default)                         # train_forecast.split_args parses before config.py
    return K(self, *a, **k)
argparse.ArgumentParser.parse_known_args = pk
import train_forecast as T
from config import Config, parse_arguments
out = []
for i, line in enumerate(lines):
    defaults.clear()
    sys.argv = list(line)
    a = Config()
    with contextlib.redirect_stdout(io.StringIO()):
        if line[0] == './train.py':
            a.set_args(parse_arguments())
        else:
            fc = T.split_args()
            a.set_args(parse_arguments())
            for k, v in vars(fc).items():
                setattr(a, k, v)
            a.num_classes, a.num_channels = 1, 1
        a.print_info()
    out.append([a.save_result_path, {k: str(v) for k, v in defaults.items()}, {k: str(v) for k, v in vars(a).items()}])
json.dump(out, open(dst, 'w'))
'''


def rows(path):
    return [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(path) if l.startswith('RESULT ')]


def stored(cond, ds, pl, seed):
    """(tracked raw.txt, the one stored RESULT row of this condition and recipe)"""
    if ds == 'MIT':
        p = os.path.join(CLS, 'results', f"flif-v1-mitbih-{'qa15t' if seed in (123, 1024) else MIT_SUITE[cond]}", 'raw.txt')
        hit = [d for d in rows(p) if (d['cond'], d['seed'], d.get('dataset')) == (cond, str(seed), 'MITBIH') and (d['pe'], d['val'], d['epochs'], d['epochs_run'], d['wdx'], d['lr']) == ('0', '0', '30', '30', '1', '0.01')
               and not EXTRA_MIT & set(d)]
    else:
        su = ETT_SUITE[cond]
        p = os.path.join(FC, 'results', su[pl] if cond == F else su[ds, pl], 'raw.txt')
        hit = [d for d in rows(p) if (d['cond'], d['ds'], d['pl'], d['seed']) == (cond, ds, str(pl), str(seed)) and (d.get('hwd'), d.get('drop'), d['seq_len'], d['pe'], d['wdx'], d['vpe']) == ('10', '0.1', '96', '0', '1', '4')
               and not EXTRA & set(d)]
    if len(hit) != 1:
        raise SystemExit(f'{p}: {len(hit)} rows for {cond} {ds} {pl} {seed}')
    return os.path.relpath(p, os.path.join(CLS, '..')), hit[0]


def parse(lines, tmp):
    """[(logargs dict, defaults, values)] of the command lines, by the training scripts' own parsers (logargs.txt loses a leading minus sign)"""
    src, dst = os.path.join(tmp, 'lines.json'), os.path.join(tmp, 'parsed.json')
    json.dump(lines, open(src, 'w'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, '-I', '-B', '-c', PARSE, CLS, src, dst], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise SystemExit(p.stdout[-3000:])
    out = [(logargs(d), df, v) for d, df, v in json.load(open(dst))]
    if any(set(l) != set(v) or any(l[k] != v[k].lstrip('-') for k in l) for l, _, v in out):
        raise SystemExit('logargs.txt does not hold the parsed values')
    return out


def match(jid, new, defaults, value, ref, allow):
    """the differences between two argument lists; stops at anything not allowed -> (number of equal arguments, changed, later options)"""
    a, b = ({k: v for k, v in x.items() if k not in PATHS} for x in (new, ref))
    gone = sorted(set(b) - set(a))
    ch = {k: (b[k], a[k]) for k in a if k in b and a[k] != b[k]}
    later = {k: a[k] for k in a if k not in b}
    want = {k: v for k, v in allow.items() if k in b}
    rest = {k: v for k, v in later.items() if k not in allow}
    bad = {k: (value[k], defaults.get(k)) for k in rest if value[k] != defaults.get(k)}
    if gone or ch != want or bad or any(later.get(k) != v[1] for k, v in allow.items() if k not in b):
        raise SystemExit(f'{jid}: missing {gone}; changed {ch} (allowed {allow}); later options not at their default {bad}')
    if os.path.realpath(new['root_path']) != os.path.realpath(ref['root_path']):
        raise SystemExit(f"{jid}: data folder {new['root_path']} against {ref['root_path']}")
    return sum(1 for k in a if k in b and a[k] == b[k]), ch, rest


def main():
    dst, tsv = sys.argv[1:3]
    for p in (dst, tsv):
        if os.path.exists(p):
            raise SystemExit(f'{p} exists')
    cells = [('MIT', None, s) for s in S5] + [(d, h, s) for d in DS for h in PL for s in S3]
    ref = {c: stored(F, *c) for c in cells}
    keep = {f'{n}|{d}|{h}|{s}': stored(c, d, h, s) for n, c, ks in (
        ('F', F, cells), ('mem', MEM, [('MIT', None, s) for s in S3]),
        ('D', SPK, [('MIT', None, s) for s in S5] + [(d, h, s) for d in DS for h in (96, 720) for s in S3])) for d, h, s in ks}
    jobs = []
    with tempfile.TemporaryDirectory(prefix='qa40jobs.') as tmp:
        def capture(k):
            d, h, s, r = k
            t = tempfile.mkdtemp(dir=tmp)
            env = f'COND={MEM}_qr{r} ' + ('TLAST=1' if d == 'MIT' else 'HWD=10 DROP=0.1 NW=0')
            args = [s, 0] if d == 'MIT' else [d, h, s, 0]
            return env, args, q36.capture(env + ' SUITE=qa40cap', q36.RM if d == 'MIT' else q36.RD, args, t)
        keys = [(d, h, s, r) for d, h, s in cells for r in RANKS]
        with cf.ThreadPoolExecutor(24) as ex:
            cap = dict(zip(keys, ex.map(capture, keys)))
        lines = []
        for i, k in enumerate(keys):
            l = list(cap[k][2])
            l[l.index('--log_dir') + 1] = os.path.join(tmp, f'x{i}')
            l[l.index('--root_path') + 1] = q36.MITDATA if k[0] == 'MIT' else q36.ETTDATA
            lines.append(l)
        parsed = parse(lines, tmp)
        table = []
        for k, (new, df, val) in zip(keys, parsed):
            d, h, s, r = k
            D, mit = 384 if d == 'MIT' else DS[d], d == 'MIT'
            src, row = ref[d, h, s]
            old = logargs(row['dir'])
            allow = {'neo_readout': ('memd', 'mem'), 'neo_qrank': (None, str(r)), **({'test_last': (None, '1')} if mit else {'num_workers': ('2', '0')})}
            jid = f'MIT-r{r}-s{s}' if mit else f'{d}-{h}-r{r}-s{s}'
            n, ch, later = match(jid, new, df, val, old, allow)
            env, args, argv = cap[k]
            argv = list(argv)
            argv[argv.index('--log_dir') + 1] = '{LOG}/MITBIH' if mit else '{LOG}/' + f'{d}/p{h}'
            argv[argv.index('--root_path') + 1] = '{MITDATA}' if mit else '{ETTDATA}'
            ep, st = (30, 0) if mit else (int(row['best_epoch_val_epochs'].split(':')[2]), int(row['best_epoch_val_epochs'].split('/')[1]))
            j = dict(id=jid, part='mit' if mit else 'ett', kind='t' if mit else 'e', dataset=d, pred_len=h, rank=r, D=D, cond=f'{MEM}_qr{r}', seed=s, mem=NEED['t' if mit else 'e'],
                     epochs=30 if mit else MAXEP[d], params=int(row['params']) + 2 * D * r, env=env, suite='flif-v1-mitbih-qa40' if mit else 'flif-v1-ett-qa40',
                     runner=f"{env} bash {q36.RM if mit else q36.RD} {' '.join(str(a) for a in args[:-1])} <gpu>", argv=argv, args={a: v for a, v in new.items() if a not in PATHS}, root=q36.MITDATA if mit else q36.ETTDATA, gate=None,
                     opts={'neo_readout': 'mem', 'neo_qrank': str(r), 'seed': str(s)}, est_s=1100 if mit else round(ep * st / 4.5), ref=f'F|{d}|{h}|{s}')
            if not mit:
                j.update(n=int(row['n']), n_layers=int(row['n_spiking_layers']) + 1, mac_M=float(row['MAC_op_M']) + 168 * (2 * D * r + 6 * D) / 1e6)
            jobs.append(j)
            table.append([jid, d, str(h), str(s), str(r), str(D), src, row['sha'], str(n), '; '.join(f'{a} {x} -> {y}' for a, (x, y) in sorted(ch.items())) + f'; neo_qrank {r}' + ('; test_last 1' if mit else ''), str(len(later)), row['params'], str(j['params']), row['dir']])
            later_names = sorted(later)
    jobs.sort(key=lambda j: (-j['est_s'], cells.index((j['dataset'], j['pred_len'], j['seed'])), j['rank']))
    for i, j in enumerate(jobs):
        j['order'] = i
    data = {os.path.basename(f): dict(sha256=sha256(f), bytes=os.path.getsize(f)) for f in [os.path.join(q36.MITDATA, '5class_mitbih_train_7_187.csv')] + sorted(glob.glob(os.path.join(q36.ETTDATA, 'ETT*.csv')))}
    t = os.stat(os.path.join(q36.MITDATA, '5class_mitbih_test_3_187.csv'))
    data['5class_mitbih_test_3_187.csv'] = dict(bytes=t.st_size, mtime=int(t.st_mtime), note='not opened here')
    files = sorted({v[0] for v in keep.values()})
    man = dict(exp='qa40', n_jobs=len(jobs), placeholders={'{MITDATA}': q36.MITDATA, '{ETTDATA}': q36.ETTDATA, '{LOG}': 'the attempt log root'}, data=data,
               stored_files={f: sha256(os.path.join(CLS, '..', f)) for f in files}, stored={k: dict(file=f, row=r) for k, (f, r) in keep.items()}, jobs=jobs)
    n = {k: sum(1 for j in jobs if j['part'] == k) for k in ('mit', 'ett')}
    if n != {'mit': 15, 'ett': 144} or len({j['id'] for j in jobs}) != 159 or len({json.dumps(j['argv']) for j in jobs}) != 159 or len(keep) != 53 + 3 + 5 + 24:
        raise SystemExit(f'{n}, {len(keep)} stored rows')
    with open(dst + '.tmp', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(dst + '.tmp', dst)
    with open(tsv, 'w') as f:
        f.write('\t'.join(['job', 'data', 'horizon', 'seed', 'r', 'D', 'stored F row', 'code of F', 'equal arguments', 'changed (F -> new)', 'later options at default', 'params F', 'params new', 'run folder of F']) + '\n')
        f.write('\n'.join('\t'.join(x) for x in table) + '\n')
    print(f"{len(jobs)} runs (MIT-BIH {n['mit']}, ETT {n['ett']}), estimated {sum(j['est_s'] for j in jobs) / 3600:.1f} run hours; equal arguments {sorted({int(x[8]) for x in table})}; "
          f'later options (last job): {later_names}')
    print('sha256', sha256(dst), 'manifest;', sha256(tsv), 'matching table')


if __name__ == '__main__':
    main()

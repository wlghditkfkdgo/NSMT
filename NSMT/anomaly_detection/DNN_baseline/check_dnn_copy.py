"""Checks of the DNN_baseline copy against the original TSLib code (2026-11-29, exp/f-lif-pop-v3; no training). Fails closed (exit 2).
  c1  every copied file equals the original at the commit except the import lines MANIFEST.json lists (and those follow the rule);
      md5 of original and copy as recorded.
  c2  settings.RUN_DEFAULTS = the argparse defaults of run.py (AST).
  c3  for all 15 (dataset, model) cells, settings.configs(model, ds) = the namespace TSLib's own run.py parser builds from the cell's
      command line: the cell's script when TSLib has one, else the dataset's Autoformer.sh with the model swapped (+ ETSformer's
      extra keys of MSL/ETSformer.sh). Also: per dataset the Transformer-family scripts (Autoformer.sh, Transformer.sh and, for MSL,
      Informer / FEDformer / ETSformer.sh) agree on every key but the model (ETSformer: pred_len, d_layers).
  c4  for every cell: the original Model (imported from the checkout in a separate process) and DNNReconstructor built with the same
      seed have identical parameters, and identical outputs on one fixed input in eval mode and in train mode (same dropout seed).
usage: python -I check_dnn_copy.py <TSLib checkout at the commit> <scratch dir>    (GPU needed: AutoCorrelation uses .cuda())
"""
import ast
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch                                                             # noqa: E402
import numpy as np                                                       # noqa: E402
import random                                                            # noqa: E402
import DNN_baseline as DB                                                # noqa: E402
from DNN_baseline import settings as ST                                  # noqa: E402

SRC, TMP = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(TMP, exist_ok=True)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def git_show(path):
    return subprocess.run(['git', '-C', SRC, 'show', f'{ST.TSLIB_COMMIT}:{path}'], capture_output=True, check=True).stdout


# c1
man = json.load(open(os.path.join(HERE, 'MANIFEST.json')))
check(man['commit'] == ST.TSLIB_COMMIT, f'MANIFEST commit {man["commit"][:7]} = settings commit')
import hashlib                                                           # noqa: E402
for f, m in man['files'].items():
    orig = git_show(f)
    copy = open(os.path.join(HERE, m['copy']), 'rb').read()
    ok = hashlib.md5(orig).hexdigest() == m['md5_original'] and hashlib.md5(copy).hexdigest() == m['md5_copy']
    a, b = orig.decode().split('\n'), copy.decode().split('\n')
    ok = ok and len(a) == len(b)
    diff = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    listed = [c['line'] for c in m['changed']]
    ok = ok and diff == listed
    for c in m['changed']:
        x, y = a[c['line'] - 1], b[c['line'] - 1]
        ok = ok and ((x.startswith('from layers.') and y == 'from ..layers.' + x[len('from layers.'):]) or
                     (x.startswith('from utils.masking ') and y == 'from ..utils.masking ' + x[len('from utils.masking '):]))
    check(ok, f'c1 {f}: identical to the original except {len(listed)} rewritten import line(s) {listed}')

# c2
run_src = git_show('run.py').decode()
tree = ast.parse(run_src)
defaults, parser_stmts = {}, []
main = next(n for n in tree.body if isinstance(n, ast.If))                # if __name__ == '__main__':
for st in main.body:
    seg = ast.get_source_segment(run_src, st)
    if seg.startswith('parser') and ('ArgumentParser' in seg or 'add_argument' in seg):
        parser_stmts.append(seg)
for n in ast.walk(tree):
    if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'add_argument':
        kw = {k.arg: k.value for k in n.keywords}
        act = kw['action'].value if 'action' in kw else None
        d = ast.literal_eval(kw['default']) if 'default' in kw else (False if act == 'store_true' else True if act == 'store_false' else None)
        defaults[n.args[0].value.lstrip('-')] = d
check(defaults == ST.RUN_DEFAULTS, f'c2 RUN_DEFAULTS = run.py argparse defaults ({len(defaults)} keys)')
import argparse                                                          # noqa: E402,F401
ns_env = {'argparse': __import__('argparse')}
exec('\n'.join(parser_stmts), ns_env)
parser = ns_env['parser']


def script_args(ds, model):
    txt = git_show(f'scripts/anomaly_detection/{ds}/{model}.sh').decode()
    txt = txt.replace('\\\n', ' ')
    toks = shlex.split(txt[txt.index('run.py') + len('run.py'):])
    return toks


def as_dict(toks):
    return {toks[i].lstrip('-'): toks[i + 1] for i in range(0, len(toks), 2)}


cells = {}
for ds in ST.DATASETS:
    pat = as_dict(script_args(ds, 'Autoformer'))
    tr = as_dict(script_args(ds, 'Transformer'))
    check({k: v for k, v in pat.items() if k != 'model'} == {k: v for k, v in tr.items() if k != 'model'},
          f'c3 {ds}: Autoformer.sh and Transformer.sh agree on every key but the model')
    for model in ST.MODEL_NAMES:
        if (ds, model) in ST.SCRIPTED:
            toks = script_args(ds, model)
            if ds == 'MSL' and model != 'Autoformer':
                d = as_dict(toks)
                extra = {'pred_len': '100', 'd_layers': '3'} if model == 'ETSformer' else {}
                want = dict(pat, model=model); want.update(extra)
                check(d == want, f'c3 MSL/{model}.sh = MSL/Autoformer.sh with the model swapped' + (' + pred_len 100, d_layers 3' if extra else ''))
        else:
            d = dict(pat, model=model)
            if model in ST.MODEL_EXTRA:
                d.update({k: str(v) for k, v in ST.MODEL_EXTRA[model].items()})
            toks = sum([[f'--{k}', v] for k, v in d.items()], [])
        ns = parser.parse_args(toks)
        ours = vars(ST.configs(model, ds))
        theirs = vars(ns)
        theirs['root_path'] = theirs['root_path'].rstrip('/')
        ours = dict(ours, root_path=ours['root_path'].rstrip('/'))
        check(ours == theirs, f'c3 {ds} {model}: configs() = run.py parser on {"its script" if (ds, model) in ST.SCRIPTED else "the dataset pattern"}'
              + ('' if ours == theirs else f' diff {[(k, ours.get(k), theirs.get(k)) for k in set(ours) | set(theirs) if ours.get(k) != theirs.get(k)]}'))
        cells[(ds, model)] = theirs

# c4
ORIG = r'''
import sys, json, random, numpy as np, torch
sys.path.insert(0, sys.argv[1])
from types import SimpleNamespace
args = SimpleNamespace(**json.load(open(sys.argv[2])))
import importlib
M = importlib.import_module('models.' + args.model)
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
seed(0)
m = M.Model(args).float().cuda()
g = torch.Generator().manual_seed(1)
x = torch.randn(4, args.seq_len, args.enc_in, generator=g).cuda()
m.eval()
with torch.no_grad():
    ye = m(x, None, None, None)
m.train(); seed(5)
with torch.no_grad():
    yt = m(x, None, None, None)
torch.save(dict(sd={k: v.cpu() for k, v in m.state_dict().items()}, ye=ye.cpu(), yt=yt.cpu(), x=x.cpu()), sys.argv[3])
'''
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


for (ds, model), theirs in cells.items():
    jp, op = os.path.join(TMP, f'args_{ds}_{model}.json'), os.path.join(TMP, f'orig_{ds}_{model}.pt')
    json.dump(theirs, open(jp, 'w'))
    r = subprocess.run([sys.executable, '-I', '-c', ORIG, SRC, jp, op], capture_output=True, text=True, cwd=TMP)
    if r.returncode != 0:
        check(False, f'c4 {ds} {model}: original failed: {r.stderr[-800:]}')
        continue
    o = torch.load(op)
    seed(0)
    m = DB.DNNReconstructor(model, ds, ST.DATASET[ds]['enc_in']).cuda()
    sd = {k[len('net.'):]: v.cpu() for k, v in m.state_dict().items()}
    same_p = list(sd) == list(o['sd']) and all(torch.equal(sd[k], o['sd'][k]) for k in sd)
    x = o['x'].cuda()
    m.eval()
    with torch.no_grad():
        ye = m(x).cpu()
    m.train(); seed(5)
    with torch.no_grad():
        yt = m(x).cpu()
    n_p = sum(p.numel() for p in m.parameters())
    check(same_p and torch.equal(ye, o['ye']) and torch.equal(yt, o['yt']) and tuple(ye.shape) == (4, 100, ST.DATASET[ds]['enc_in']),
          f'c4 {ds} {model}: parameters ({len(sd)} tensors, {n_p} values) and eval / train outputs identical to the original '
          f'(max |diff| eval {float((ye - o["ye"]).abs().max()):.3g}, train {float((yt - o["yt"]).abs().max()):.3g}), output {tuple(ye.shape)}')

print('ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED')
sys.exit(2 if FAIL else 0)

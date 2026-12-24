"""MODI 2026-12-24 (qa33 / E35; Codex plan audit BV P1-1; registered before any result). Re-evaluation of the tested MIT-BIH weights:
ties every judged MIT-BIH run (2 reproduction gates in flif-v1-mitbih-qa33-repro + 30 runs in flif-v1-mitbih-qa33t) to the weights
it was evaluated with. Nothing is trained; no RESULT row is changed.

For each run (the exact registered folders: the gate rows via summarize_qa33_mitbih.gates, the 30 rows via load_new, both with every
row check of the judge):
  1. read model_state/config.pt and model_state/best+model.pt ONCE as bytes, record their sha256, and build the model from those bytes
     (as order_eval_rand.build: config dict -> args with device cuda, torch.manual_seed(0), load_model.LOAD_MODEL[model](args, True),
     the state dict loaded non-strictly with no missing key and only weak_decoder keys unexpected; the judge's config / state-dict
     checks (cfg_problems against the manifest, KEYSIG, LIF buffers, finiteness) on the same objects);
  2. evaluate the whole MIT-BIH test set as test.evaluation does: dataloader.create_loader(train=False, batch_size 512 (= the config),
     data_root = DATA/5class_mitbih_test_3_187.csv, window 187), model.eval(), train_mode 'testing', shuffle_replay off,
     spikingjelly reset_net before the loop and after every batch, prediction = utils.get_pred (top-1); one cuDNN policy for the whole
     process (deterministic, no benchmark, CUBLAS_WORKSPACE_CONFIG :16:8 = config.set_random_seed);
  3. compute the 5 x 5 confusion matrix (rows = true class), per-class F1 2 TP / (2 TP + FP + FN), macro-F1 = their mean, per-class
     accuracy (recall) and the overall accuracy, exactly (Fractions) from the counts; the torcheval values of test.py beside;
  4. record every spiking module's test firing with energy.FiringRateRecorder (the definition neuron_energy.csv was written with: rho =
     spikes / elements over all forward calls), in particular data_block.0.ssa.k_lif.neuron (absent in K_m).
Fail-closed (exit 1 'STOP: ...', nothing written): |macro-F1 - final+result.csv f1|, every |per-class F1 - f1_i|, every |per-class
accuracy - acc_i| and |overall accuracy - overall_acc| <= qa33_reg.F1_TOL; torcheval macro-F1 within F1_TOL of the count value; the
confusion matrix = log/confusion_matrix.csv exactly; n = n_test = 32833; the module list = neuron_energy.csv and every |rho -
neuron_energy.csv rho| <= qa33_reg.RHO_TOL; DATA = the read-only snapshot (summarize_qa33_mitbih.data_check, before and after);
config / weights / CSV bytes unchanged at the end (re-hashed). Registered mode (no --smoke / --no-code-check): --sha = the tag
commit = HEAD with the registered code (summarize_qa33_mitbih.registered_code), --out = results/flif-v1-qa33-mitbih-reeval.json only;
an existing --out is refused.
Output (json): header (what, registered, sha, tag, data, batch_size, f1_tol, rho_tol, backend) and runs{<key> seed <s>: dir, files
(sha256 of config.pt, best+model.pt, final+result.csv, neuron_energy.csv, confusion_matrix.csv as evaluated / compared), n, f1,
f1_cls, acc, acc_cls, confusion, torcheval_f1, k_lif_rho, rho (per module), dev (max deviations)}. summarize_qa33_mitbih.py
(registered reading) requires this file (listed in the weight list) and checks it against what the judge read.
usage (classification folder; one GPU via CUDA_VISIBLE_DEVICES):
  python -I -B reeval_qa33_mitbih.py --sha S --data DATA --out results/flif-v1-qa33-mitbih-reeval.json
  python -I -B reeval_qa33_mitbih.py --sha S --data DATA --out O --no-code-check --smoke results/scratch-qa33-smoke-m/raw.txt \
      --smoke-log log/scratch-qa33-smoke-m      (tests: the 1-epoch smoke folders; not a registered re-evaluation)
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from fractions import Fraction as Fr
from types import SimpleNamespace as NS

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')          # as config.set_random_seed, before torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa33_reg as REG  # noqa: E402
import summarize_qa33_mitbih as JM  # noqa: E402

stop = JM.stop
NCLS = 5
NTEST = 32833
TEST_CSV = '5class_mitbih_test_3_187.csv'
OUT_REG = os.path.join(HERE, 'results', REG.REEVAL)
CHECK_FILES = ('model_state/config.pt', 'model_state/best+model.pt', 'log/final+result.csv', 'log/neuron_energy.csv',
               'log/confusion_matrix.csv')


def policy():
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True
    return dict(cudnn_deterministic=True, cudnn_benchmark=False, cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))


def runs_registered(cls, log, sha):
    """[(label, key, seed, row, suite root)] of the registered pool: 2 gates + 30 runs, every row check of the judge"""
    out = [(f'{k} seed 42', k, '42', x['row'], os.path.join(log, JM.GM)) for k, x in JM.gates(cls, sha).items()]
    Nw = JM.load_new(cls, sha)
    out += [(f'{c} seed {s}', c, s, Nw[c][s], os.path.join(log, JM.ST)) for c in JM.NEWC for s in JM.S5]
    return out


def runs_smoke(raw, root):
    """the 1-epoch smoke rows (tests): the 6 new conditions and the two gate conditions, seed 42"""
    out, seen = [], set()
    for d in JM.strict_raw(raw):
        m = [c for c in JM.NEWC + JM.STOREDC if JM.match(d, c, epochs='1')]
        if len(m) != 1 or d.get('seed') != '42':
            stop(f'smoke {raw}: unexpected row {d.get("cond")} ht {d.get("ht")} seed {d.get("seed")}')
        c = m[0]
        key = {'F4': 'gateF', 'D4': 'gateD'}.get(c, c)
        if key in seen:
            stop(f'smoke {raw}: {key} twice')
        seen.add(key)
        JM.check_row(d, c, f'smoke {key}', epochs='1')
        if not JM.folder_exact(d, c, os.path.basename(os.path.normpath(root)), '42', epochs=1):
            stop(f'smoke {key}: run folder is not the registered name: {d.get("dir")}')
        out.append((f'{key} seed 42', key, '42', d, root))
    return out


def file_sha(p):
    return hashlib.sha256(JM.read_real(p, p)).hexdigest()


_LOADER = {}


def loader(data, bs):
    if bs not in _LOADER:
        from dataloader import create_loader
        _LOADER[bs] = create_loader(train=False, num_classes=NCLS, batch_size=bs, data_root=os.path.join(data, TEST_CSV),
                                    data_window_size=187, num_workers=4)[0]
    return _LOADER[bs]


def build_model(cb, wb, key, s, d, epoch, smoke):
    """the model of one run from the config / weight bytes (the judge's config and state-dict checks on the same objects)"""
    import torch
    where = f'{key} seed {s}'
    cfg = torch.load(io.BytesIO(cb), map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    if smoke:                                                      # smoke configs carry the pre-snapshot root_path (same files)
        bad = {k: cfg.get(k) for k, v in dict(seed=int(s), batch_size=REG.REEVAL_BATCH, num_classes=NCLS, model='myModel').items()
               if cfg.get(k) != v}
    else:
        bad = JM.cfg_problems(cfg, key, s, d, epoch)
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {dict(list(bad.items())[:6])}')
    if cfg.get('batch_size') != REG.REEVAL_BATCH:
        stop(f'{where}: config batch_size {cfg.get("batch_size")} (want {REG.REEVAL_BATCH})')
    sd = torch.load(io.BytesIO(wb), map_location='cpu')
    c = JM.GATES[key][0] if key in JM.GATES else key
    JM.check_weights(sd, c, where)
    from load_model import LOAD_MODEL
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    m = LOAD_MODEL[a.model](a, True)
    r = m.load_state_dict(sd, strict=False)
    if r.missing_keys or not all('weak_decoder' in k for k in r.unexpected_keys):
        stop(f'{where}: weights do not fit (missing {r.missing_keys[:3]}, unexpected {r.unexpected_keys[:3]})')
    m = m.cuda().eval()
    m.train_mode = 'testing'
    for _, mod in m.named_modules():                               # test.set_shuffle_replay_flag(model, False), without printing
        if hasattr(mod, 'mca') and hasattr(mod, 'shuffle_replay'):
            mod.shuffle_replay = False
    return m


def evaluate(m, dl):
    import torch
    from energy import FiringRateRecorder
    from spikingjelly.clock_driven import functional
    from torcheval.metrics import MulticlassF1Score
    from utils import get_pred
    conf = torch.zeros(NCLS, NCLS, dtype=torch.long)
    f1t = MulticlassF1Score(num_classes=NCLS, average='macro').to('cuda')
    with torch.no_grad():
        rec = FiringRateRecorder(m)
        functional.reset_net(m)
        for batch in dl:
            data = batch[0].float().to('cuda')
            label = batch[1].long().squeeze(-1).to('cuda')
            out = m(data)
            rec.add_samples(data.shape[0])
            if isinstance(out, tuple):
                out = out[0]
            functional.reset_net(m)
            pred = get_pred(out)
            f1t.update(pred, label)
            conf += torch.bincount((label * NCLS + pred).cpu(), minlength=NCLS ** 2).reshape(NCLS, NCLS)
        rec.detach()
    return conf.tolist(), float(f1t.compute()), {r['module']: float(r['rho']) for r in rec.layers()}


def metrics(conf):
    n = sum(map(sum, conf))
    tp = [conf[i][i] for i in range(NCLS)]
    sup = [sum(conf[i]) for i in range(NCLS)]
    prd = [sum(conf[j][i] for j in range(NCLS)) for i in range(NCLS)]
    f1c = [Fr(2 * tp[i], sup[i] + prd[i]) if sup[i] + prd[i] else Fr(0) for i in range(NCLS)]
    accc = [Fr(tp[i], sup[i]) if sup[i] else Fr(0) for i in range(NCLS)]
    return dict(n=n, f1=float(sum(f1c) / NCLS), f1_cls=[float(x) for x in f1c], acc=float(Fr(sum(tp), n)), acc_cls=[float(x) for x in accc])


def confusion_csv(b, where):
    rows = JM.csv_rows(b, 'confusion_matrix.csv', ['true\\pred'] + [str(i) for i in range(NCLS)], where)
    if [r['true\\pred'] for r in rows] != [str(i) for i in range(NCLS)]:
        stop(f'{where}: confusion_matrix.csv rows are not 0..{NCLS - 1}')
    try:
        return [[int(r[str(j)]) for j in range(NCLS)] for r in rows]
    except ValueError:
        stop(f'{where}: confusion_matrix.csv has a non-integer count')


def one(label, key, s, d, root, data, epoch, smoke):
    where = label
    if not JM.under(d['dir'], root):
        stop(f'{where}: run folder is not a real folder below {root}: {d["dir"]}')
    raw = {f_: JM.read_real(os.path.join(d['dir'], f_), where) for f_ in CHECK_FILES}
    sha = {f_: hashlib.sha256(b).hexdigest() for f_, b in raw.items()}
    fr = JM.csv_rows(raw['log/final+result.csv'], 'final+result.csv', JM.FR_HEAD, where)
    ne = JM.csv_rows(raw['log/neuron_energy.csv'], 'neuron_energy.csv', JM.NE_HEAD, where)
    if len(fr) != 1:
        stop(f'{where}: final+result.csv has {len(fr)} rows')
    fr = fr[0]
    if fr['f1'] != d['f1']:
        stop(f'{where}: final+result.csv f1 {fr["f1"]} != RESULT f1 {d["f1"]}')
    m = build_model(raw['model_state/config.pt'], raw['model_state/best+model.pt'], key, s, d, epoch, smoke)
    conf, f1_te, rho = evaluate(m, loader(data, REG.REEVAL_BATCH))
    del m
    q = metrics(conf)
    dev = dict(f1=abs(q['f1'] - float(fr['f1'])), f1_cls=max(abs(q['f1_cls'][i] - float(fr[f'f1_{i}'])) for i in range(NCLS)),
               acc=abs(q['acc'] - float(fr['overall_acc'])), acc_cls=max(abs(q['acc_cls'][i] - float(fr[f'acc{i}'])) for i in range(NCLS)),
               torcheval=abs(f1_te - q['f1']))
    bad = [k for k, v in dev.items() if not v <= REG.F1_TOL]
    if bad:
        stop(f'{where}: re-evaluated {bad} differ from final+result.csv beyond {REG.F1_TOL}: {dev} (f1 {q["f1"]:.7f} vs {fr["f1"]})')
    if q['n'] != NTEST or fr['n_test'] != str(NTEST):
        stop(f'{where}: n {q["n"]} / n_test {fr["n_test"]} (want {NTEST})')
    if conf != confusion_csv(raw['log/confusion_matrix.csv'], where):
        stop(f'{where}: the re-evaluated confusion matrix differs from log/confusion_matrix.csv')
    csv_rho = {x['module']: float(x['rho']) for x in ne}
    if list(csv_rho) != list(rho):
        stop(f'{where}: spiking modules {list(rho)[:3]}... differ from neuron_energy.csv {list(csv_rho)[:3]}...')
    dev['rho'] = max(abs(rho[k] - csv_rho[k]) for k in rho)
    if not dev['rho'] <= REG.RHO_TOL:
        k = max(rho, key=lambda k_: abs(rho[k_] - csv_rho[k_]))
        stop(f'{where}: re-evaluated rho of {k} {rho[k]!r} != neuron_energy.csv {csv_rho[k]!r} (tolerance {REG.RHO_TOL})')
    return dict(key=key, seed=s, dir=d['dir'], files=sha, n=q['n'], f1=q['f1'], f1_cls=q['f1_cls'], acc=q['acc'], acc_cls=q['acc_cls'],
                confusion=conf, torcheval_f1=f1_te, k_lif_rho=rho.get(JM.KLMOD), rho=rho, dev=dev), raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cls', default=os.path.join(HERE, 'results'))
    ap.add_argument('--log', default=os.path.join(HERE, 'log'))
    ap.add_argument('--no-code-check', action='store_true', help='tests only: not a registered re-evaluation')
    ap.add_argument('--smoke', default=None, help='tests only: a 1-epoch smoke raw.txt instead of the registered pool')
    ap.add_argument('--smoke-log', default=None, help='tests only: the smoke suite log folder')
    ap.add_argument('--only', default=None, help='tests only: comma-separated run labels')
    a = ap.parse_args(argv)
    t0 = time.time()
    import re
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    registered = not (a.no_code_check or a.smoke or a.only)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        stop(f'{a.out} exists (an earlier re-evaluation is not overwritten)')
    if registered != (os.path.realpath(os.path.dirname(out)) == os.path.realpath(os.path.dirname(OUT_REG))
                      and os.path.basename(out) == REG.REEVAL):
        stop(f'{a.out}: a registered re-evaluation writes {OUT_REG} only, and nothing else writes it')
    if registered:
        JM.registered_code(a.sha)
    dat = JM.data_check(a.data)
    if a.smoke:
        if not a.smoke_log:
            stop('--smoke needs --smoke-log')
        R = runs_smoke(a.smoke, a.smoke_log)
        epoch = 1
    else:
        R = runs_registered(a.cls, a.log, a.sha)
        epoch = None
    if a.only:
        keep = set(a.only.split(','))
        R = [r for r in R if r[0] in keep]
        if {r[0] for r in R} != keep:
            stop(f'--only {sorted(keep)}: not all found')
    if registered and len(R) != 32:
        stop(f'{len(R)} runs (want 32)')
    be = policy()
    res, raws = {}, {}
    for label, key, s, d, root in R:
        res[label], raws[label] = one(label, key, s, d, root, a.data, epoch, bool(a.smoke))
        r = res[label]
        print(f"{label}: f1 {r['f1']:.6f} (dev {r['dev']['f1']:.1e}), key-LIF rho {r['k_lif_rho']}, max |d rho| {r['dev']['rho']:.1e}",
              flush=True)
    for label, key, s, d, root in R:                               # the bytes evaluated are still the bytes on disk
        for f_, b in raws[label].items():
            if file_sha(os.path.join(d['dir'], f_)) != hashlib.sha256(b).hexdigest():
                stop(f'{label}: {f_} changed during the re-evaluation')
    if JM.data_check(a.data) != dat:
        stop('DATA changed during the re-evaluation')
    o = dict(what='qa33 MIT-BIH re-evaluation', registered=registered, sha=a.sha, tag=REG.TAG, data=dat, batch_size=REG.REEVAL_BATCH,
             f1_tol=REG.F1_TOL, rho_tol=REG.RHO_TOL, backend=be, smoke=a.smoke, n_runs=len(res), time_s=round(time.time() - t0, 1),
             max_dev={k: max(r['dev'][k] for r in res.values()) for k in ('f1', 'f1_cls', 'acc', 'acc_cls', 'torcheval', 'rho')},
             runs=res)
    with open(out, 'x') as f:
        json.dump(o, f, indent=1, allow_nan=False)
        f.write('\n')
    print(f"REEVAL PASS: {len(res)} runs, max deviations {o['max_dev']}, written {a.out} ({'registered' if registered else 'NOT registered'})")
    return o


if __name__ == '__main__':
    main()

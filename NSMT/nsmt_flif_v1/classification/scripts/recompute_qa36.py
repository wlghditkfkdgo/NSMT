"""MODI 2026-12-27 (qa36 / E38): my independent recomputation, v2 (written after the pre-registration correction bc4aa3939 = tag
exp/nsmt-flif-neo-20261227-qa36-prereg2, before any registered validation value was read), of every registered comparison from the
raw files, then a value-by-value and verdict-by-verdict comparison with the judge's decision.json, and the prediction scoring
(58 units, correction entry docs/MODI_PROJECT_LOG.md 2026-12-27 23:09 section 4).

Independence from the judge (summarize_qa36.py) and the driver (qa36_driver.py, qa36_reeval.py): none of them is imported.
  - own file reading (comma split of raw lines; json), own row selection (the row whose epoch field is '29' for MIT-BIH; the
    stopped epoch recomputed from the full-precision validation history for ETT), own job selection (the DONE attempt; for MIT-BIH
    the re-evaluation r<k> with eval.rc 0 and compare.json ok, none if a PRECHECK_FAILED file, an eval.rc 3 / 4 or a failed compare
    exists), own lookup of the stored QA15 / QA21 runs (a directory walk, not a glob) and own byte comparison.
  - MIT-BIH values are taken from the first (registered v1) evaluation and must equal the re-evaluation in every value used.
  - rules written from the registration text (20:35 section 6 and the correction 23:09 section 3): exact fractions; the MIT-BIH
    rounding check evaluates all 2^3 corners of the per-seed gaps (the judge: the two common shifts; the rule is monotone, so the
    two must agree); stride-8 labels with interval semantics (each seed value and each seed mean within +-w).

v3 (after correction 2 = Codex audit CE, before any registered validation value was read): the two new rules, written here from
the correction text (docs/MODI_PROJECT_LOG.md 2026-12-28 00:00 section 2), not from the judge's code:
  - a re-evaluation try that ended without eval.rc carries dead.json; final (dead.json final != false, or unreadable) -> the job
    is not used (as rc 3 / 4 and a failed compare: a final try anywhere excludes the job); an unreadable compare.json is final too.
  - ETT re-certification: an ETT job without DONE whose FAILED reason consists only of the v2b driver's energy messages (each at
    most once), naming the job's last attempt, is used when my own record checks pass and a raw syops firing rate in energy or
    energy_r0 is above 1; the set is compared with the judge's 'recertified'.

v4 (after correction 3 = Codex audit CF, before any registered validation value was read; written from the third correction entry
of docs/MODI_PROJECT_LOG.md, not from the judge's code):
  - CF-02: the first evaluation and the re-evaluation are compared field by field in both directions; only time_s and the output
    fields that the second version of eval_qa36.py added (my reading of its diff 29956f7e8 -> bc4aa3939: 10 top-level fields,
    events.counts.A_nz / B_nz, events.current) may differ. Before, any fb / nou job was excluded (its events object always differs).
  - CF-01: a re-evaluation is used only when every try of the job is settled, no try holds final evidence (also after another exit
    code: 3 / 4 left in eval.rc.tmp, the exit-4 message in eval.stdout, a complete eval.json that records 'differs' or differs from
    the first evaluation), and the last try succeeded (eval.rc 0, compare.json ok).
  - CF-06: a zero ETT denominator -> 'withheld (zero denominator)' (no exception); the ETT evaluation MSE must lie within 1e-4 of
    the stopped-epoch MSE (absolute form, also for 0); when the 33 reproduction lines are not all identical, every verdict / bar /
    label of mine is withheld as the judge's are; any difference from the judge -> exit code 1 and no prediction score.
  - CF-12: the used jobs, their attempts and evaluation folders are compared with the judge's provenance per job id; a
    re-certified job needs the energy items of its FAILED reason to be exactly the items whose raw firing rate is above 1.
  - --check_only (blind, before the first judgement): the number of jobs my record checks use and, for every other job, the reason
    with all digits masked; no comparison is computed.

usage (from NSMT/ of any checkout; reads only):
  python -I -B nsmt_flif_v1/classification/scripts/recompute_qa36.py --manifest M --sources sources.json --decision D --out TXT
  python -I -B nsmt_flif_v1/classification/scripts/recompute_qa36.py --manifest M --sources sources.json --check_only
  python -I -B nsmt_flif_v1/classification/scripts/recompute_qa36.py --selftest
"""
import argparse
import itertools
import json
import math
import os
import re
import sys
from fractions import Fraction as Q

SEEDS = (42, 7, 2026)
DS = ('ETTh1', 'ETTm1')
CELLS = ('c16s8', 'c24s12', 'c24s8', 'c8s8', 'c32s8')
S8 = ('c8s8', 'c16s8', 'c24s8', 'c32s8')
STORED = {'mitbih': '/dev/shm/claude_scratch_29521dc8/wt-qa15/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-qa15v/MITBIH',
          'ett': '/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa21orig'}
W = Q(1, 10000)                         # a gap of two 6-decimal F1s in %p: each F1 within +-5e-7 -> the gap within +-1e-6 = 1e-4 %p
HALF, TENTH, PCT, X15 = Q(1, 2), Q(1, 10), Q(1, 100), Q(3, 2)
ETT_WIN = {'ETTh1': 2785, 'ETTm1': 11425}
MIT_N = 15323
PAIRS1 = (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F'))
PAIRS2 = (('F', 'S'), ('F', 'M'), ('M', 'S'), ('F', 'D'))
BETWEEN = (('c24s8', 'c16s8'), ('c24s8', 'c24s12'), ('c16s8', 'c24s12'))


def q(x):
    """exact rational: a decimal string as written, a float by its binary value."""
    if isinstance(x, Q):
        return x
    if isinstance(x, bool) or x is None:
        raise TypeError(f'not a number: {x!r}')
    return Q(x) if isinstance(x, str) else Q(float(x))


def avg(xs):
    xs = [q(x) for x in xs]
    return sum(xs, Q(0)) / len(xs)


# ------------------------------------------------------------------------------------------------------------ rules (mine)
def three_seed(d):
    """the registered MIT-BIH 3-seed rule on d (%p)."""
    m = avg(d)
    if m >= HALF and sum(1 for x in d if x > 0) >= 2:
        return 'better'
    if m <= -HALF and sum(1 for x in d if x < 0) >= 2:
        return 'worse'
    return 'no clear difference'


def adopt(m, ex):
    return 'pass' if (m >= TENTH and ex <= X15) else 'below'


def mit_rule(d, w=Q(0), ex=None, labels=('better', 'worse')):
    """d: per-seed values (%p, exact), each within +-w; every corner of the box is evaluated (2^3)."""
    d = [q(x) for x in d]
    vs, bs = set(), set()
    for sg in itertools.product((-1, 0, 1), repeat=len(d)):
        dd = [x + s * w for x, s in zip(d, sg)]
        vs.add(three_seed(dd))
        if ex is not None:
            bs.add(adopt(avg(dd), ex))
    tr = {'better': labels[0], 'worse': labels[1], 'no clear difference': 'no clear difference'}
    out = dict(mean=avg(d), d=d, verdict=tr[vs.pop()] if len(vs) == 1 else 'withheld (rounding)')
    if ex is not None:
        out['energy_x'] = ex
        out['bar'] = bs.pop() if len(bs) == 1 else 'withheld (rounding)'
    return out


def ett_rule(a, b, need=4, labels=('better', 'worse')):
    if any(q(y) == 0 for y in b):                                     # v4 (CF-06): no ratio to a zero MSE
        return dict(verdict='withheld (zero denominator)', zero_denominators=sum(1 for y in b if q(y) == 0))
    r = [q(x) / q(y) - 1 for x, y in zip(a, b)]
    R = avg(r)
    lo, hi = sum(1 for x in r if x < 0), sum(1 for x in r if x > 0)
    v = 'better' if (R <= -PCT and lo >= need) else ('worse' if (R >= PCT and hi >= need) else 'no clear difference')
    v = {'better': labels[0], 'worse': labels[1]}.get(v, v)
    return dict(R=R, r=r, lower=lo, higher=hi, verdict=v)


def gt3(a, b, w):
    """a > b with both within +-w: 'yes' (certain), 'no' (impossible), None (open)."""
    if a - w > b + w:
        return 'yes'
    if a + w <= b - w:
        return 'no'
    return None


def label_set(V, w):
    """V: {cell: [3 seed values]} on the stride-8 cells; my reading of 'largest at 8/8', 'monotone', '8/8 mean > 0'."""
    V = {c: [q(x) for x in V[c]] for c in S8}
    M = {c: avg(V[c]) for c in S8}
    rest = [c for c in S8 if c != 'c8s8']
    certain, impossible = True, False
    for c in rest:
        g = gt3(M['c8s8'], M[c], w)
        sure = sum(1 for i in range(3) if gt3(V['c8s8'][i], V[c][i], w) == 'yes')
        maybe = sum(1 for i in range(3) if gt3(V['c8s8'][i], V[c][i], w) != 'no')
        if g == 'no' or maybe < 2:
            impossible = True
        if g != 'yes' or sure < 2:
            certain = False
    largest = 'no' if impossible else ('yes' if certain else 'withheld (rounding)')
    if all(gt3(M[S8[i]], M[S8[i + 1]], w) == 'yes' for i in range(3)):
        mono = 'yes'
    elif any(M[S8[i]] + w <= M[S8[k]] - w for i in range(4) for k in range(i + 1, 4)):
        mono = 'no'
    else:
        mono = 'withheld (rounding)'
    m8 = M['c8s8']
    pos = 'yes' if m8 - w > 0 else ('no' if m8 + w <= 0 else 'withheld (rounding)')
    return dict(means={c: M[c] for c in S8}, largest_at_8=largest, monotone=mono, mean_8_positive=pos)


# ------------------------------------------------------------------------------------------------------------ reading (mine)
def txt(p):
    with open(p, encoding='utf-8', errors='strict') as f:
        return f.read()


def jload(p):
    return json.loads(txt(p))


def table(p):
    L = [x for x in txt(p).splitlines() if x != '']
    if any('"' in x for x in L):
        raise ValueError(f'{p}: a quoted csv field')
    h = L[0].split(',')
    rows = [x.split(',') for x in L[1:]]
    if any(len(r) != len(h) for r in rows):
        raise ValueError(f'{p}: ragged rows')
    return h, rows


def macro_f1(conf):
    k = len(conf)
    per = []
    for c in range(k):
        tp, row, col = conf[c][c], sum(conf[c]), sum(conf[r][c] for r in range(k))
        per.append(Q(2 * tp, row + col) if row + col else Q(0))
    return sum(per, Q(0)) / k


def obj(p):
    """a JSON object file -> dict; no file -> None; unreadable / not an object -> False."""
    if not os.path.isfile(p):
        return None
    try:
        v = jload(p)
    except ValueError:
        return False
    return v if isinstance(v, dict) else False


def leaves(o, pre=''):
    """every value of a nested JSON object by its path ('/a/b'); lists and empty objects are values."""
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(leaves(v, f'{pre}/{k}'))
        return out
    return {pre: o}


# v4 (CF-02): the output fields only the second version of eval_qa36.py writes (my reading of git diff 29956f7e8 bc4aa3939)
SECOND_ONLY = {'/eval_version', '/job', '/source', '/manifest_sha', '/eval_sha', '/trained_depth', '/seed', '/data_read',
               '/val_result_files', '/reeval', '/events/counts/A_nz', '/events/counts/B_nz'}


def second_only(p):
    return p in SECOND_ONLY or p == '/events/current' or p.startswith('/events/current/')


def eval_diff(ev1, ev2):
    """v4 (CF-02): the paths on which the first evaluation and the re-evaluation disagree (both directions; time_s aside)."""
    a, b = leaves(ev1), leaves(ev2)
    d = [p for p, v in a.items() if p != '/time_s' and (second_only(p) or p not in b or json.dumps(b[p]) != json.dumps(v))]
    d += [p for p in b if p not in a and p != '/time_s' and not second_only(p)]
    return sorted(d)


ENERGY_MSG = ('energy: missing fields / samples / non-finite / non-positive / params',      # the v2b driver's messages (bc4aa3939)
              'energy_r0: missing fields / samples / non-finite / non-positive / params')


def energy_items_of(why):
    """v4 (CF-12): the energy items an energy-only FAILED reason names."""
    return {x.split(':', 1)[0] for x in why[len('evaluation: '):].split('; ')} if energy_only(why) else set()


def energy_only(why):
    """v3: the FAILED reason is 'evaluation: ' + one or both energy messages, each at most once."""
    if not isinstance(why, str) or not why.startswith('evaluation: '):
        return False
    parts = why[len('evaluation: '):].split('; ')
    return 1 <= len(parts) <= 2 and len(set(parts)) == len(parts) and set(parts) <= set(ENERGY_MSG)


def above_one(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 1


def done_attempt(state, jid, task='mitbih'):
    """(attempt, None) for DONE; v3: (attempt, 'recert') for an ETT re-certification candidate; (None, why) otherwise."""
    d = os.path.join(state, 'jobs', jid)
    if not os.path.isfile(os.path.join(d, 'DONE')):
        if not os.path.isfile(os.path.join(d, 'FAILED')):
            return None, 'not done'
        try:
            fj = jload(os.path.join(d, 'FAILED'))
        except ValueError:
            return None, 'FAILED (unreadable)'
        ks = sorted(int(x[1:]) for x in os.listdir(d) if x[:1] == 'a' and x[1:].isdigit())
        if task == 'ett' and isinstance(fj, dict) and energy_only(fj.get('why')) and ks and fj.get('attempt') == f'a{ks[-1]}':
            return os.path.join(d, fj['attempt']), 'recert'
        return None, 'FAILED'
    return os.path.join(d, jload(os.path.join(d, 'DONE'))['attempt']), None


# the two exit-4 messages of eval_qa36.py (--reeval 1 with a stored result file missing), my reading of its code
EXIT4 = (r'--reeval 1 but the stored \[[^\]]*\] missing', r'--reeval 1: .+: the stored \[[^\]]*\] missing \(nothing evaluated\)')


def final_mark(p, ev1):
    """v4 (CF-01): why the try folder p is a final failure whatever its exit code, or None."""
    rc = txt(os.path.join(p, 'eval.rc')).strip() if os.path.isfile(os.path.join(p, 'eval.rc')) else None
    tmp = txt(os.path.join(p, 'eval.rc.tmp')).strip() if os.path.isfile(os.path.join(p, 'eval.rc.tmp')) else None
    if rc in ('3', '4'):
        return f'eval.rc {rc}'
    if rc is None and tmp in ('3', '4'):
        return f'eval.rc.tmp {tmp} (never renamed)'
    c, dead = obj(os.path.join(p, 'compare.json')), obj(os.path.join(p, 'dead.json'))
    if c is not None and (c is False or c.get('ok') is not True):
        return 'compare.json not ok / unreadable'
    if dead is not None and (dead is False or dead.get('final') is not False):
        return 'dead.json final / unreadable'
    if os.path.isfile(os.path.join(p, 'eval.stdout')):
        with open(os.path.join(p, 'eval.stdout'), errors='replace') as f:
            out = f.read()
        if any(re.search(x, out) for x in EXIT4):
            return 'the exit-4 message (stored result file missing) in eval.stdout'
    ev = obj(os.path.join(p, 'eval.json'))
    if isinstance(ev, dict) and ev.get('eval_version') == 'v2' and ev.get('reeval') == 1 and 'time_s' in ev:
        if ev.get('val_result_files') == 'differs':
            return "eval.json records 'differs'"
        if ev1 is not None and eval_diff(ev1, ev):
            return f'eval.json differs from the first evaluation in {len(eval_diff(ev1, ev))} fields'
    return None


def reeval_dir(root, jid, ev1=None):
    """(the re-evaluation folder used, None) or (None, why)."""
    d = os.path.join(root, jid)
    if not os.path.isdir(d):
        return None, 'no re-evaluation folder'
    if os.path.exists(os.path.join(d, 'PRECHECK_FAILED')):
        return None, 'PRECHECK_FAILED'
    ks = sorted(int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'r\d+', x))
    if not ks:
        return None, 'no re-evaluation try'
    for k in ks:
        why = final_mark(os.path.join(d, f'r{k}'), ev1)
        if why:
            return None, f'r{k}: final ({why})'
    for k in ks:                                                      # v4: every try settled
        p = os.path.join(d, f'r{k}')
        rc = txt(os.path.join(p, 'eval.rc')).strip() if os.path.isfile(os.path.join(p, 'eval.rc')) else None
        if (rc is None and obj(os.path.join(p, 'dead.json')) is None) or (rc == '0' and obj(os.path.join(p, 'compare.json')) is None):
            return None, f'r{k}: not settled'
    p = os.path.join(d, f'r{ks[-1]}')
    c = obj(os.path.join(p, 'compare.json'))
    rc = txt(os.path.join(p, 'eval.rc')).strip() if os.path.isfile(os.path.join(p, 'eval.rc')) else None
    if rc == '0' and isinstance(c, dict) and c.get('ok') is True:
        return p, None
    return None, f'the last try r{ks[-1]} did not succeed (eval.rc {rc})'


def stored_run(j):
    """my lookup of the stored run: a walk under the stored suite (MIT-BIH QA15, ETT QA21 <dataset>/p96)."""
    tag = j['argv'][j['argv'].index('--tag') + 1]
    s = j['seed']
    root = STORED['mitbih'] if j['task'] == 'mitbih' else os.path.join(STORED['ett'], j['dataset'], 'p96')
    hits = []
    for dp, dns, _ in os.walk(root):
        if os.path.basename(dp).startswith(f'seed{s}_') and f'+{tag}+seed{s}+' in os.path.basename(os.path.dirname(dp)):
            hits.append(dp)
            dns[:] = []
    return hits


def ett_stop(H, patience=3, cap=50):
    """my early stopping on the full-precision validation L1: strict improvement, patience 3, cap 50."""
    best, be, wait = None, None, 0
    for i, h in enumerate(H):
        if int(h['epoch']) != i:
            raise ValueError('history epochs not contiguous')
        v = q(h['val_l1'])
        if best is None or v < best:
            best, be, wait = v, i, 0
        else:
            wait += 1
        if wait >= patience:
            return be, best, i + 1
    return be, best, min(len(H), cap)


def mit_record(j, att, rdir, notes):
    run = txt(os.path.join(att, 'run_dir.txt')).strip()
    h, rows = table(os.path.join(run, 'log', 'best_log_0.csv'))
    ep = [r[h.index('epoch')] for r in rows]
    if ep != [str(i) for i in range(30)]:
        raise ValueError(f'epochs {ep[:3]}... ({len(ep)})')
    f1s = rows[ep.index('29')][h.index('val_f1')]
    so = txt(os.path.join(att, 'train.stdout')) if True else ''
    cl = [x[len('[CONFUSION] '):] for x in so.splitlines() if x.startswith('[CONFUSION] ')]
    if len(cl) != 30:
        raise ValueError(f'{len(cl)} confusion lines')
    conf = [[int(v) for v in row.split()] for row in cl[29].split(' | ')]
    if sum(map(sum, conf)) != MIT_N:
        raise ValueError(f'confusion total {sum(map(sum, conf))}')
    dconf = abs(macro_f1(conf) - q(f1s))
    if dconf > Q(1, 10 ** 6):
        raise ValueError(f'confusion F1 differs from the logged F1 by {float(dconf):.2e}')
    ev1, ev2 = jload(os.path.join(att, 'eval.json')), jload(os.path.join(rdir, 'eval.json'))
    if ev2.get('run') != run or ev2.get('val_result_files') != 'identical' or ev2.get('reeval') != 1 or ev2.get('job') != j['id']:
        raise ValueError('re-evaluation run / val_result_files / reeval / job')
    df = eval_diff(ev1, ev2)                                          # v4 (CF-02): both directions, field by field
    if df:
        raise ValueError(f're-evaluation differs from the first evaluation in {len(df)} fields {df[:6]}')
    fh, fr_ = table(os.path.join(run, 'log', 'final+result.csv'))
    dfin = abs(q(fr_[0][fh.index('f1')]) - q(f1s))
    if q(ev1['base']['f1']) != macro_f1(ev1['base']['conf']) and abs(q(ev1['base']['f1']) - macro_f1(ev1['base']['conf'])) > Q(1, 10 ** 12):
        raise ValueError('evaluation F1 != its confusion matrix')
    notes['mit_conf_vs_log_max'] = max(notes.get('mit_conf_vs_log_max', Q(0)), dconf)
    notes['mit_eval_vs_log_max'] = max(notes.get('mit_eval_vs_log_max', Q(0)), dfin)
    return dict(id=j['id'], run=run, f1=f1s, ev=ev1, energy=q(ev1['energy']['syn_energy_uJ']))


def ett_record(j, att, notes):
    run = txt(os.path.join(att, 'run_dir.txt')).strip()
    last = jload(os.path.join(run, 'log', 'last', 'full_precision.json'))
    best = jload(os.path.join(run, 'log', 'full_precision.json'))
    n = ETT_WIN[j['dataset']] * 96 * 7
    for nm, x in (('last', last), ('best', best)):
        if x.get('split') != 'val' or int(x.get('n', -1)) != n:
            raise ValueError(f'{nm} full_precision split {x.get("split")} n {x.get("n")} != val {n}')
    be = txt(os.path.join(run, 'log', 'best_epoch.txt')).split()
    H = jload(os.path.join(run, 'log', 'qa36_val_hist.json'))['epochs']
    mb, mbest, mrun = ett_stop(H)
    if (int(be[0]), int(be[2]), be[1]) != (mb, mrun, f'{float(mbest):.6f}') or len(H) != mrun:
        raise ValueError(f'best_epoch.txt {be} != my stop ({mb}, {float(mbest):.6f}, {mrun}; history {len(H)})')
    h, rows = table(os.path.join(run, 'log', 'best_log_0.csv'))
    if [r[h.index('epoch')] for r in rows] != [str(i) for i in range(mrun)]:
        raise ValueError('best_log_0.csv epochs != the history')
    ev = jload(os.path.join(att, 'eval.json'))
    if ev.get('run') != run or ev.get('job') != j['id']:
        raise ValueError('eval run / job')
    dm = abs(q(ev['base']['mse']) - q(last['mse']))                   # v4 (CF-06): absolute form (also for a zero MSE)
    if dm > Q(1, 10000) * q(last['mse']):
        raise ValueError(f'evaluation MSE differs from the stopped-epoch MSE by {float(dm):.3e}')
    if q(last['mse']) != 0:
        notes['ett_eval_vs_last_rel_max'] = max(notes.get('ett_eval_vs_last_rel_max', Q(0)), dm / q(last['mse']))
    return dict(id=j['id'], run=run, mse=q(last['mse']), mae=q(last['mae']), mse_best=q(best['mse']), ev=ev,
                energy=q(ev['energy']['syn_energy_uJ']), stop=(mb, mrun))


# ------------------------------------------------------------------------------------------------------------ computation
def load(man, src):
    """the records my own checks accept: (records, notes, {other job id: reason})."""
    notes, R, excluded = {}, {}, {}
    for j in man['jobs']:
        t = 'mitbih' if j['task'] == 'mitbih' else 'ett'
        att, why = done_attempt(src[t]['state'], j['id'], t)
        if att is None:
            excluded[j['id']] = why
            continue
        try:
            if t == 'mitbih':
                rd, why = reeval_dir(src['mitbih']['reeval'], j['id'], obj(os.path.join(att, 'eval.json')) or None)
                if rd is None:
                    excluded[j['id']] = why
                    continue
                R[j['id']] = mit_record(j, att, rd, notes)
                R[j['id']].update(attempt=os.path.basename(att), eval_dir=rd)
            else:
                r_ = ett_record(j, att, notes)
                if why == 'recert':                                   # v3: a raw firing rate above 1 (energy or energy_r0)
                    over = {k for k in ('energy', 'energy_r0') if isinstance(r_['ev'].get(k), dict) and above_one(r_['ev'][k].get('syops_firing_rate'))}
                    named = energy_items_of(jload(os.path.join(src['ett']['state'], 'jobs', j['id'], 'FAILED')).get('why'))
                    if not over or over != named:                     # v4 (CF-12): exactly the items the v2b driver refused
                        excluded[j['id']] = f'FAILED (v2b energy check {sorted(named)}), firing rate above 1 in {sorted(over)}: not re-certified'
                        continue
                    r_['recertified'] = True
                r_.update(attempt=os.path.basename(att), eval_dir=att)
                R[j['id']] = r_
        except (ValueError, KeyError, OSError, TypeError) as e:
            excluded[j['id']] = f'{type(e).__name__}: {e}'
    return R, notes, excluded


def compute(man, src):
    R, notes, excluded = load(man, src)
    # stored identity (my lookup and byte comparison)
    ov = [j for j in man['jobs'] if j.get('qa15_same') or j.get('qa21_same')]
    ident = {}
    for j in ov:
        hits = stored_run(j)
        if j['id'] not in R or len(hits) != 1:
            ident[j['id']] = None if j['id'] not in R else f'{len(hits)} stored runs'
            continue
        names = ('best_log_0.csv',) + (('best_epoch.txt',) if j['task'] != 'mitbih' else ())
        ident[j['id']] = all(open(os.path.join(R[j['id']]['run'], 'log', nm), 'rb').read() ==
                             open(os.path.join(hits[0], 'log', nm), 'rb').read() for nm in names)
    all_ident = len(ov) == 33 and all(v is True for v in ident.values())
    recert = sorted(k for k, v in R.items() if v.get('recertified'))
    out = dict(n_used=len(R), excluded=excluded, recertified=recert, used={k: (v['attempt'], v['eval_dir']) for k, v in R.items()},
               stored_identity=dict(lines=len(ov), identical=sum(1 for v in ident.values() if v is True),
                                                                       per=ident, all_identical=all_ident), notes=notes)

    def mit(cell, c):
        rs = [R.get(f'mit-{cell}-{c}-s{s}') for s in SEEDS]
        return rs if all(rs) else None

    def ett(c):
        rs = [R.get(f'ett-{d}-{c}-s{s}') for d in DS for s in SEEDS]
        return rs if all(rs) else None

    def ex(A, B):
        return avg([a['energy'] for a in A]) / avg([b['energy'] for b in B])

    # study 1 MIT-BIH
    s = {}
    for a, b in PAIRS1:
        A, B = mit('c16s8', a), mit('c16s8', b)
        s[f'{a}-{b}'] = None if not (A and B) else mit_rule([100 * (q(x['f1']) - q(y['f1'])) for x, y in zip(A, B)], W, ex(A, B))
    for k in ('fb', 'nou'):
        A = mit('c16s8', k)
        if not A:
            continue
        sw = [x['ev']['rsweep'] for x in A]
        s[f'{k}@1-{k}@0'] = mit_rule([100 * (q(x['1']['f1']) - q(x['0']['f1'])) for x in sw])
        s[f'{k}@r-{k}@1'] = {str(r): mit_rule([100 * (q(x[str(r)]['f1']) - q(x['1']['f1'])) for x in sw]) for r in (2, 3, 4, 5)}
        s[f'{k} energy r1 / r0 (same weights)'] = avg([x['energy'] for x in A]) / avg([x['ev']['energy_r0']['syn_energy_uJ'] for x in A])
    F = mit('c16s8', 'F')
    if F:
        s['zeroshot F_fb@r - F@0 (report only)'] = {str(r): mit_rule([100 * (q(x['ev']['zeroshot_fb'][str(r)]['f1']) - q(x['ev']['base']['f1']))
                                                                      for x in F]) for r in (1, 2, 3, 4, 5)}
    s['events'] = {k: ev_rule([R.get(f'mit-c16s8-{k}-s{x}') for x in SEEDS], 'mitbih') for k in ('fb', 'nou')}
    out['study1_mitbih'] = s
    # study 1 ETT
    e = {}
    for a, b in PAIRS1:
        A, B = ett(a), ett(b)
        if not (A and B):
            e[f'{a}-{b}'] = None
            continue
        c = ett_rule([x['mse'] for x in A], [y['mse'] for y in B])
        c['per_dataset'] = {d: ett_rule([x['mse'] for x in A[i * 3:i * 3 + 3]], [y['mse'] for y in B[i * 3:i * 3 + 3]], need=2)
                            for i, d in enumerate(DS)}
        c['mae'] = ett_rule([x['mae'] for x in A], [y['mae'] for y in B])
        c['best_weights_mse'] = ett_rule([x['mse_best'] for x in A], [y['mse_best'] for y in B])
        c['energy_x (separately trained models)'] = ex(A, B)
        e[f'{a}-{b}'] = c
    for k in ('fb', 'nou'):
        A = ett(k)
        if not A:
            continue
        sw = [x['ev']['rsweep'] for x in A]
        e[f'{k}@1-{k}@0'] = ett_rule([x['1']['mse'] for x in sw], [x['0']['mse'] for x in sw])
        e[f'{k}@r-{k}@1'] = {str(r): ett_rule([x[str(r)]['mse'] for x in sw], [x['1']['mse'] for x in sw]) for r in (2, 3, 4, 5)}
        e[f'{k} energy r1 / r0 (same weights)'] = dict(
            all=avg([x['energy'] for x in A]) / avg([x['ev']['energy_r0']['syn_energy_uJ'] for x in A]),
            **{d: avg([x['energy'] for x in A[i * 3:i * 3 + 3]]) / avg([x['ev']['energy_r0']['syn_energy_uJ'] for x in A[i * 3:i * 3 + 3]])
               for i, d in enumerate(DS)})
    F = ett('F')
    if F:
        e['zeroshot F_fb@r - F@0 (report only)'] = {str(r): ett_rule([x['ev']['zeroshot_fb'][str(r)]['mse'] for x in F],
                                                                     [x['ev']['base']['mse'] for x in F]) for r in (1, 2, 3, 4, 5)}
    e['events'] = {k: ev_rule([R.get(f'ett-{d}-{k}-s{x}') for d in DS for x in SEEDS], 'ett') for k in ('fb', 'nou')}
    out['study1_ett'] = e
    # study 2
    s2 = {}
    for c in CELLS:
        cc = {}
        for a, b in PAIRS2:
            A, B = mit(c, a), mit(c, b)
            cc[f'{a}-{b}'] = None if not (A and B) else mit_rule([100 * (q(x['f1']) - q(y['f1'])) for x, y in zip(A, B)], W, ex(A, B))
        for k in ('F', 'S', 'M'):
            A = mit(c, k)
            cc[f'dep {k}'] = None if not A else dep_rows(A, k)
        A, B = mit(c, 'F'), mit(c, 'D')
        if A and B:
            cc['cost F vs D'] = dict(F_syn_uJ=avg([x['energy'] for x in A]), D_syn_uJ=avg([x['energy'] for x in B]),
                                     F_params=A[0]['ev']['params'], D_params=B[0]['ev']['params'])
        s2[c] = cc
    bt = {}
    for a, b in BETWEEN:
        A, B = mit(a, 'F'), mit(b, 'F')
        bt[f'F {a} - F {b}'] = None if not (A and B) else mit_rule([100 * (q(x['f1']) - q(y['f1'])) for x, y in zip(A, B)], W, ex(A, B))
        for g in (('F', 'S'), ('F', 'M')):
            ga, gb = gap(mit, a, *g), gap(mit, b, *g)
            bt[f'({g[0]}-{g[1]}) {a} - ({g[0]}-{g[1]}) {b} (report only)'] = None if ga is None or gb is None else \
                mit_rule([x - y for x, y in zip(ga, gb)], 2 * W, labels=('larger', 'smaller'))
    s2['between cells'] = bt
    lab = {}
    for name, fn, w in (('F-S', lambda c: gap(mit, c, 'F', 'S'), W), ('F-M', lambda c: gap(mit, c, 'F', 'M'), W),
                        ('dep F (F1 drop %p)', lambda c: dep_seed(mit, c, 'drop'), Q(0)),
                        ('dep F score_rel', lambda c: dep_seed(mit, c, 'score_rel'), Q(0)),
                        ('dep F attn_rel', lambda c: dep_seed(mit, c, 'attn_rel'), Q(0)),
                        ('dep F mem_rel', lambda c: dep_seed(mit, c, 'mem_rel'), Q(0))):
        V = {c: fn(c) for c in S8}
        lab[name] = None if any(v is None for v in V.values()) else label_set(V, w)
    s2['stride-8 labels'] = lab
    out['study2_mitbih'] = s2
    if not all_ident:                                                 # v4 (CF-06): registered: no verdict without the reproduction
        out['withheld'] = f'reproduction lines identical {out["stored_identity"]["identical"]} / {len(ov)}'
        withhold({k: out[k] for k in ('study1_mitbih', 'study1_ett', 'study2_mitbih')}, out['withheld'])
    return out


def withhold(o, why):
    """v4 (CF-06): every verdict / bar / label string -> withheld; the numbers stay."""
    if isinstance(o, dict):
        for k in list(o):
            if k in ('verdict', 'bar', 'largest_at_8', 'monotone', 'mean_8_positive') and isinstance(o[k], str):
                o[k] = f'withheld ({why})'
            else:
                withhold(o[k], why)
    elif isinstance(o, list):
        for x in o:
            withhold(x, why)


def gap(mit, c, a, b):
    A, B = mit(c, a), mit(c, b)
    return None if not (A and B) else [100 * (q(x['f1']) - q(y['f1'])) for x, y in zip(A, B)]


def dep_one(x, what):
    dp = x['ev']['dep']
    if what == 'drop':
        return avg([100 * (q(dp['base']['f1']) - q(p['metric']['f1'])) for p in dp['perms']])
    return avg([p[what] for p in dp['perms']])


def dep_seed(mit, c, what):
    A = mit(c, 'F')
    return None if not A else [dep_one(x, what) for x in A]


def dep_rows(A, k):
    rows = [dict(drop=dep_one(x, 'drop'), score_rel=dep_one(x, 'score_rel'), attn_rel=dep_one(x, 'attn_rel'),
                 mem_rel=dep_one(x, 'mem_rel'), flip=dep_one(x, 'flip'), n_perm=len(x['ev']['dep']['perms'])) for x in A]
    o = dict(drop_pp_mean=avg([r['drop'] for r in rows]), score_rel_mean=avg([r['score_rel'] for r in rows]),
             attn_rel_mean=avg([r['attn_rel'] for r in rows]), mem_rel_mean=avg([r['mem_rel'] for r in rows]), rows=rows)
    if k == 'M':
        o['M_exactly_zero'] = all(r[m] == 0 for r in rows for m in ('drop', 'score_rel', 'attn_rel', 'mem_rel', 'flip'))
    return o


def ev_rule(rs, task):
    """my reading of the registered event usefulness: all 3 seeds (MIT-BIH) / 6 pairs (ETT) need events of the kind."""
    need = 3 if task == 'mitbih' else 6
    have = [x for x in rs if x is not None]
    key = 'f1' if task == 'mitbih' else 'mse'
    res = {}
    for kind in ('A', 'B'):
        per = []
        for x in have:
            E = x['ev']['events']
            per.append(dict(id=x['id'], n=int(E['counts'][kind]), base=q(E['base'][key]), restore=q(E[f'restore_{kind}'][key]),
                            ctl=avg([E[f'ctl_{kind}'][str(g)][key] for g in (0, 1, 2)])))
        if len(have) != need:
            c = dict(verdict='withheld (missing)')
        elif any(p['n'] == 0 for p in per):
            c = dict(verdict='estimation impossible')
        elif task == 'mitbih':
            c = mit_rule([100 * (p['ctl'] - p['restore']) for p in per], labels=('useful', 'not useful (restore better)'))
        else:
            c = ett_rule([p['restore'] for p in per], [p['ctl'] for p in per], labels=('not useful (restore better)', 'useful'))
        c['counts'] = [p['n'] for p in per]
        c['per'] = per
        res[kind] = c
    return res


# ------------------------------------------------------------------------------------------------------------ comparison
def same_num(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(b, str):
        try:
            return q(a) == Q(b)
        except (ValueError, ZeroDivisionError):
            return False
    return float(a) == float(b)


def same_word(a, b):
    a, b = str(a), str(b)
    return a == b or (a.startswith('withheld') and b.startswith('withheld')) or \
        (a.startswith('estimation impossible') and b.startswith('estimation impossible'))


def compare(mine, J):
    L, bad, n = [], [], [0, 0]

    def put(path, a, b, word=False):
        ok = same_word(a, b) if word else same_num(a, b)
        n[1 if word else 0] += 1
        if not ok:
            bad.append(path)
        L.append(f"{'same' if ok else 'DIFF'} {path}: mine {fmt(a)} | judge {fmt(b)}")

    def cmp_rule(path, m, j):
        if m is None:
            put(path + ' verdict', 'withheld (missing)', (j or {}).get('verdict'), True)
            return
        if 'mean' in m:
            put(path + ' mean', m['mean'], j.get('mean_exact', j.get('mean')))
        if 'R' in m:
            put(path + ' R', m['R'], j.get('R_exact', j.get('R')))
        put(path + ' verdict', m['verdict'], j.get('verdict'), True)
        if 'bar' in m:
            put(path + ' bar', m['bar'], j.get('bar'), True)
            put(path + ' energy_x', m['energy_x'], j.get('energy_x'))

    def gj(d, *ks):
        for k in ks:
            d = (d or {}).get(k) if isinstance(d, dict) else None
        return d

    si = J.get('stored_identity', {})
    put('stored identity lines', mine['stored_identity']['lines'], si.get('lines'))
    put('stored identity identical', mine['stored_identity']['identical'], si.get('identical'))
    put('stored identity all', str(mine['stored_identity']['all_identical']), str(si.get('all_identical')), True)
    put('jobs used', mine['n_used'], J.get('n_used'))
    put('re-certified ETT jobs (v3)', ','.join(mine['recertified']) or '-', ','.join(sorted(J.get('recertified', []))) or '-', True)
    jp = {k: (v.get('attempt'), os.path.dirname(v.get('eval_path') or '')) for k, v in (J.get('provenance') or {}).items()}
    odd = sorted(k for k in set(mine['used']) | set(jp) if mine['used'].get(k) != jp.get(k))   # v4 (CF-12): per job id
    put('used jobs, attempts and evaluation folders (per id)', f'{len(odd)} different: {odd[:12]}' if odd else 'same', 'same', True)
    for sec in ('study1_mitbih', 'study1_ett'):
        m, j = mine[sec], J.get(sec, {})
        for a, b in PAIRS1:
            k = f'{a}-{b}'
            cmp_rule(f'{sec} {k}', m.get(k), j.get(k, {}))
            if sec == 'study1_ett' and m.get(k):
                for d in DS:
                    cmp_rule(f'{sec} {k} [{d}]', m[k]['per_dataset'][d], gj(j, k, 'per_dataset', d))
                cmp_rule(f'{sec} {k} mae', m[k]['mae'], gj(j, k, 'mae'))
                cmp_rule(f'{sec} {k} best-weights mse', m[k]['best_weights_mse'], gj(j, k, 'best_weights_mse'))
                put(f'{sec} {k} energy_x', m[k]['energy_x (separately trained models)'], gj(j, k, 'energy_x (separately trained models)'))
        for kk in ('fb', 'nou'):
            if f'{kk}@1-{kk}@0' not in m:
                continue
            cmp_rule(f'{sec} {kk}@1-{kk}@0', m[f'{kk}@1-{kk}@0'], j.get(f'{kk}@1-{kk}@0', {}))
            for r in ('2', '3', '4', '5'):
                cmp_rule(f'{sec} {kk}@{r}-{kk}@1', m[f'{kk}@r-{kk}@1'][r], gj(j, f'{kk}@r-{kk}@1', r) or {})
            er = m[f'{kk} energy r1 / r0 (same weights)']
            je = j.get(f'{kk} energy r1 / r0 (same weights)')
            if isinstance(er, dict):
                for d in er:
                    put(f'{sec} {kk} energy r1/r0 [{d}]', er[d], (je or {}).get(d))
            else:
                put(f'{sec} {kk} energy r1/r0', er, je)
        zs = m.get('zeroshot F_fb@r - F@0 (report only)')
        if zs:
            for r in zs:
                cmp_rule(f'{sec} zeroshot r{r}', zs[r], gj(j, 'zeroshot F_fb@r - F@0 (report only)', r) or {})
        for kk in ('fb', 'nou'):
            for kind in ('A', 'B'):
                mm, jj = m['events'][kk][kind], gj(j, 'events', kk, kind) or {}
                put(f'{sec} events {kk} {kind} verdict', mm['verdict'], jj.get('verdict'), True)
                jper = jj.get('per', [])
                put(f'{sec} events {kk} {kind} counts', str(mm['counts']), str([p.get('events') for p in jper]), True)
                for p, jp in zip(mm['per'], jper):
                    for f_ in ('base', 'restore', 'ctl'):
                        put(f'{sec} events {kk} {kind} {p["id"]} {f_}', p[f_], jp.get(f_))
                if 'mean' in mm:
                    put(f'{sec} events {kk} {kind} mean', mm['mean'], jj.get('mean_exact', jj.get('mean')))
                if 'R' in mm:
                    put(f'{sec} events {kk} {kind} R', mm['R'], jj.get('R_exact', jj.get('R')))
    m2, j2 = mine['study2_mitbih'], J.get('study2_mitbih', {})
    for c in CELLS:
        for a, b in PAIRS2:
            cmp_rule(f'S2 {c} {a}-{b}', m2[c][f'{a}-{b}'], gj(j2, c, f'{a}-{b}') or {})
        for k in ('F', 'S', 'M'):
            md, jd = m2[c][f'dep {k}'], gj(j2, c, f'dep {k}') or {}
            if md is None:
                put(f'S2 {c} dep {k}', 'withheld (missing)', jd.get('verdict'), True)
                continue
            for f_ in ('drop_pp_mean', 'score_rel_mean', 'attn_rel_mean', 'mem_rel_mean'):
                put(f'S2 {c} dep {k} {f_}', md[f_], jd.get(f_))
            if k == 'M':
                put(f'S2 {c} dep M exactly zero', str(md['M_exactly_zero']), 'True', True)
        if 'cost F vs D' in m2[c]:
            for f_ in ('F_syn_uJ', 'D_syn_uJ', 'F_params', 'D_params'):
                put(f'S2 {c} cost {f_}', m2[c]['cost F vs D'][f_], gj(j2, c, 'cost F vs D', f_))
    for k, v in m2['between cells'].items():
        cmp_rule(f'S2 between {k}', v, gj(j2, 'between cells', k) or {})
    for k, v in m2['stride-8 labels'].items():
        jl = gj(j2, 'stride-8 labels', k) or {}
        if v is None:
            put(f'S2 label {k}', 'withheld (missing)', jl.get('verdict', jl.get('largest_at_8')), True)
            continue
        for c in S8:
            put(f'S2 label {k} mean {c}', v['means'][c], gj(jl, 'means', c))
        for f_ in ('largest_at_8', 'monotone', 'mean_8_positive'):
            put(f'S2 label {k} {f_}', v[f_], jl.get(f_), True)
    return L, bad, n


def fmt(x):
    if isinstance(x, Q):
        return f'{float(x):+.9g}'
    if isinstance(x, float):
        return f'{x:+.9g}'
    return str(x)


# ------------------------------------------------------------------------------------------------------------ prediction scoring
def score(m):
    """the 58 atomic units (correction entry section 4); 'withheld' and an unpredicted 'estimation impossible' leave the denominator."""
    U = []

    def unit(item, name, ok, out):
        U.append((item, name, ok, out))

    def vd(x):
        return None if x is None else x['verdict']

    s1 = {'MIT-BIH': m['study1_mitbih'], 'ETT': m['study1_ett']}
    NCD = 'no clear difference'
    for t, s in s1.items():
        v = vd(s.get('fb-F'))
        unit('E1', f'{t} fb-F {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
    for t, s in s1.items():
        for k in ('fb-nou', 'fb-inj', 'inj-F', 'nou-F'):
            v = vd(s.get(k))
            unit('E2', f'{t} {k} {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
    for t, s in s1.items():
        v = vd(s.get('fb@1-fb@0'))
        unit('E3', f'{t} fb@1-fb@0 {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
        for r in ('2', '3', '4', '5'):
            v = None if 'fb@r-fb@1' not in s else s['fb@r-fb@1'][r]['verdict']
            unit('E3', f'{t} fb@{r}-fb@1 {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
    for t, s in s1.items():
        for k in ('fb', 'nou'):
            A = s['events'][k]['A']
            v = A['verdict']
            ok = None if v.startswith('withheld') else (all(c == 0 for c in A['counts']) and v == 'estimation impossible')
            unit('E4', f'{t} {k} events A zero in every run -> estimation impossible', ok, f"{v} counts {A['counts']}")
            B = s['events'][k]['B']
            v = B['verdict']
            ok = None if (v.startswith('withheld') or v == 'estimation impossible') else v == NCD
            unit('E5', f'{t} {k} events B present, usefulness {NCD}', ok, f"{v} counts {B['counts']}")
    for t, s in s1.items():
        c = s.get('fb-F')
        x = None if c is None else c.get('energy_x', c.get('energy_x (separately trained models)'))
        unit('E6', f'{t} energy fb / F in [1.1, 1.5]', None if x is None else Q(11, 10) <= x <= X15, None if x is None else float(x))
    s2 = m['study2_mitbih']
    for c, k, want in (('c8s8', 'F-S', 'better'), ('c8s8', 'F-M', 'better'), ('c8s8', 'M-S', NCD), ('c32s8', 'F-S', NCD), ('c32s8', 'F-M', NCD)):
        v = vd(s2[c][k])
        unit('E7' if c == 'c8s8' else 'E8', f'{c} {k} {want}', None if v is None or v.startswith('withheld') else v == want, v)
    for c in ('c16s8', 'c24s8', 'c24s12'):
        for k in ('F-S', 'F-M'):
            v = vd(s2[c][k])
            unit('E9', f'{c} {k} {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
    for name, f_, want in (('F-M', 'largest_at_8', 'yes'), ('F-M', 'monotone', 'no'), ('dep F (F1 drop %p)', 'largest_at_8', 'yes'),
                           ('dep F (F1 drop %p)', 'monotone', 'yes')):
        lb = s2['stride-8 labels'][name]
        v = None if lb is None else lb[f_]
        unit('E10', f'{name} {f_} {want}', None if v is None or v.startswith('withheld') else v == want, v)
    for c in CELLS:
        want = 'better' if c == 'c8s8' else NCD
        v = vd(s2[c]['F-D'])
        unit('E11', f'{c} F-D {want}', None if v is None or v.startswith('withheld') else v == want, v)
    for c in CELLS:
        x = None if s2[c]['F-D'] is None else s2[c]['F-D']['energy_x']
        unit('E11', f'{c} energy F / D in [1.2, 1.5]', None if x is None else Q(6, 5) <= x <= X15, None if x is None else float(x))
    for a, b in BETWEEN:
        v = vd(s2['between cells'][f'F {a} - F {b}'])
        unit('E12', f'F {a} - F {b} {NCD}', None if v is None or v.startswith('withheld') else v == NCD, v)
    return U


# ------------------------------------------------------------------------------------------------------------ self test
def selftest():
    bad = []

    def t(name, got, want):
        if got != want:
            bad.append(f'{name}: got {got!r} want {want!r}')

    t('3seed better', three_seed([Q(6, 10)] * 3), 'better')
    t('3seed boundary', three_seed([Q(1), Q(1), Q(-1, 2)]), 'better')
    t('3seed ncd', three_seed([Q(6, 10), Q(6, 10), Q(-1, 10)]), 'no clear difference')
    t('3seed worse', three_seed([Q(-6, 10), Q(-6, 10), Q(1, 10)]), 'no clear difference')
    t('3seed worse 2', three_seed([Q(-1), Q(-1), Q(1, 10)]), 'worse')
    t('rounding withheld', mit_rule([HALF] * 3, W)['verdict'], 'withheld (rounding)')
    t('rounding clear', mit_rule([HALF + 2 * W] * 3, W)['verdict'], 'better')
    t('bar withheld', mit_rule([TENTH] * 3, W, Q(1))['bar'], 'withheld (rounding)')
    t('bar energy', mit_rule([Q(1)] * 3, W, Q(16, 10))['bar'], 'below')
    t('ett boundary R = -1 % exactly', ett_rule([Q(99)] * 6, [Q(100)] * 6)['verdict'], 'better')
    t('ett R -0.67 % (5 of 6 lower) is not better', ett_rule([Q(99)] * 4 + [Q(101), Q(99)], [Q(100)] * 6)['verdict'], 'no clear difference')
    t('ett R -1 % exactly with 4 of 6 lower', ett_rule([Q(98)] * 4 + [Q(101)] * 2, [Q(100)] * 6)['verdict'], 'better')
    t('ett R -1 % with 3 of 6 lower', ett_rule([Q(97)] * 3 + [Q(101)] * 3, [Q(100)] * 6)['verdict'], 'no clear difference')
    t('ett need', ett_rule([Q(97)] * 3 + [Q(101)] * 3, [Q(100)] * 6)['verdict'], 'no clear difference')
    t('ett labels', ett_rule([Q(102)] * 6, [Q(100)] * 6, labels=('not useful (restore better)', 'useful'))['verdict'], 'useful')
    V = {'c8s8': [3, 3, 3], 'c16s8': [2, 2, 2], 'c24s8': [1, 1, 1], 'c32s8': [0, 0, 0]}
    L = label_set(V, Q(0))
    t('label mono', (L['largest_at_8'], L['monotone'], L['mean_8_positive']), ('yes', 'yes', 'yes'))
    L = label_set({'c8s8': [0, 0, 0], 'c16s8': [W, W, W], 'c24s8': [2 * W] * 3, 'c32s8': [3 * W] * 3}, W)
    t('label CD-06 counterexample', L['monotone'], 'no')
    L = label_set({'c8s8': [W] * 3, 'c16s8': [0] * 3, 'c24s8': [-W] * 3, 'c32s8': [-2 * W] * 3}, W)
    t('label open', (L['monotone'], L['largest_at_8']), ('withheld (rounding)', 'withheld (rounding)'))
    L = label_set({'c8s8': [1, 1, -5], 'c16s8': [0, 0, 0], 'c24s8': [0, 0, 0], 'c32s8': [0, 0, 0]}, Q(0))
    t('label mean not max', L['largest_at_8'], 'no')
    t('pos', label_set({c: [0, 0, 0] for c in S8}, Q(0))['mean_8_positive'], 'no')
    t('pos open', label_set({c: [W / 2] * 3 for c in S8}, W)['mean_8_positive'], 'withheld (rounding)')
    t('macro f1', macro_f1([[2, 0], [0, 2]]), Q(1))
    t('macro f1 2', macro_f1([[1, 1], [0, 2]]), (Q(2, 3) + Q(4, 5)) / 2)
    H = [dict(epoch=i, val_l1=v) for i, v in enumerate([5, 4, 4, 4, 4, 3])]
    t('stop', ett_stop(H), (1, Q(4), 5))
    H = [dict(epoch=i, val_l1=50 - i) for i in range(50)]
    t('stop cap', ett_stop(H), (49, Q(1), 50))
    t('same_num exact', same_num(Q(1, 3), str(Q(1, 3))), True)
    t('same_word', same_word('withheld (rounding)', 'withheld (rounding: [a, b])'), True)
    # v3: the re-certification reason and the re-evaluation finality (planted folders)
    import tempfile
    for name, why, want in (('energy', 'evaluation: ' + ENERGY_MSG[0], True), ('both', f'evaluation: {ENERGY_MSG[0]}; {ENERGY_MSG[1]}', True),
                            ('other', f'evaluation: {ENERGY_MSG[0]}; rsweep keys []', False), ('twice', f'evaluation: {ENERGY_MSG[1]}; {ENERGY_MSG[1]}', False),
                            ('none', None, False), ('bare', ENERGY_MSG[0], False)):
        t(f'v3 energy_only {name}', energy_only(why), want)
    root = tempfile.mkdtemp(prefix='rc36.')

    def mk(jid, tries_):
        for k, (rc, cmp_, dead) in enumerate(tries_, 1):
            p = os.path.join(root, jid, f'r{k}')
            os.makedirs(p)
            for nm, v in (('eval.rc', rc), ('compare.json', cmp_), ('dead.json', dead)):
                if v is not None:
                    with open(os.path.join(p, nm), 'w') as f:
                        f.write(v if isinstance(v, str) else json.dumps(v))
        return reeval_dir(root, jid)
    OK = dict(ok=True)
    t('v3 reeval ok', mk('a', [('0\n', OK, None)])[0] is not None, True)
    t('v3 reeval exit 3 then ok', mk('b', [('3\n', None, None), ('0\n', OK, None)])[0], None)
    t('v3 reeval final dead then ok', mk('c', [(None, None, dict(final=True)), ('0\n', OK, None)])[0], None)
    t('v3 reeval interrupted dead then ok', mk('d', [(None, None, dict(final=False)), ('0\n', OK, None)])[0] is not None, True)
    t('v3 reeval unreadable dead', mk('e', [(None, None, '{')])[0], None)
    t('v3 reeval unreadable compare', mk('f', [('0\n', '{', None)])[0], None)
    t('v3 reeval rc 0 without compare', mk('g', [('0\n', None, None)])[0], None)
    st = os.path.join(root, 'state')
    for jid, files in (('ett-x', {'FAILED': dict(attempt='a1', why='evaluation: ' + ENERGY_MSG[0])}),
                       ('ett-y', {'FAILED': dict(attempt='a1', why='evaluation: ' + ENERGY_MSG[0])}),
                       ('mit-z', {'FAILED': dict(attempt='a1', why='evaluation: ' + ENERGY_MSG[0])})):
        os.makedirs(os.path.join(st, 'jobs', jid, 'a1'))
        for nm, v in files.items():
            with open(os.path.join(st, 'jobs', jid, nm), 'w') as f:
                f.write(json.dumps(v))
    os.makedirs(os.path.join(st, 'jobs', 'ett-y', 'a2'))
    t('v3 done_attempt ETT recert candidate', done_attempt(st, 'ett-x', 'ett')[1], 'recert')
    t('v3 done_attempt not the last attempt', done_attempt(st, 'ett-y', 'ett'), (None, 'FAILED'))
    t('v3 done_attempt MIT-BIH never recert', done_attempt(st, 'mit-z', 'mitbih'), (None, 'FAILED'))
    # v4 (correction 3): CF-06 zero denominators / withholding, CF-02 the two versions, CF-12 items, CF-01 evidence in every try
    t('v4 zero ETT denominator', ett_rule([Q(1)] * 6, [Q(1)] * 5 + [Q(0)])['verdict'], 'withheld (zero denominator)')
    o = dict(a=dict(verdict='better', bar='pass', mean=1), b=[dict(monotone='yes', largest_at_8='no', mean_8_positive='yes')])
    withhold(o, 'x')
    t('v4 withhold', o, dict(a=dict(verdict='withheld (x)', bar='withheld (x)', mean=1),
                             b=[dict(monotone='withheld (x)', largest_at_8='withheld (x)', mean_8_positive='withheld (x)')]))
    v1 = dict(run='r', base=dict(f1=0.9, conf=[[1, 2]]), events=dict(counts=dict(A=1, B=2), change=dict(U_rms=1.0)), time_s=1.0)
    v2 = dict(run='r', base=dict(f1=0.9, conf=[[1, 2]]), events=dict(counts=dict(A=1, B=2, A_nz=1, B_nz=2), change=dict(U_rms=1.0),
              current=dict(A=dict(restore_abs=1.0, ctl_rel={'0': 0.1}))), time_s=2.0, eval_version='v2', job='j', source='s', manifest_sha='m',
              eval_sha='e', trained_depth=1, seed=42, data_read=None, val_result_files='identical', reeval=1)
    t('v4 a normal pair (events with the added fields)', eval_diff(v1, v2), [])
    t('v4 a changed event count', eval_diff(v1, dict(v2, events=dict(v2['events'], counts=dict(A=1, B=3, A_nz=1, B_nz=2)))), ['/events/counts/B'])
    t('v4 a field only in the second evaluation', eval_diff(dict(v1, base=dict(f1=0.9)), v2), ['/base/conf'])
    t('v4 a field only in the first evaluation', eval_diff(dict(v1, extra=1), v2), ['/extra'])
    t('v4 the first evaluation holds a second-version field', eval_diff(dict(v1, seed=42), v2), ['/seed'])
    t('v4 a changed list', eval_diff(v1, dict(v2, base=dict(f1=0.9, conf=[[1, 3]]))), ['/base/conf'])
    t('v4 items', (energy_items_of('evaluation: ' + ENERGY_MSG[1]), energy_items_of(f'evaluation: {ENERGY_MSG[0]}; {ENERGY_MSG[1]}'), energy_items_of('x')),
      ({'energy_r0'}, {'energy', 'energy_r0'}, set()))
    t('v4 above one', (above_one(1.2), above_one(1), above_one(True), above_one('2'), above_one(float('inf'))), (True, False, False, False, False))

    def mk4(jid, *tr):
        for k, files in enumerate(tr, 1):
            p_ = os.path.join(root, jid, f'r{k}')
            os.makedirs(p_)
            for nm, v in files.items():
                with open(os.path.join(p_, {'rc': 'eval.rc', 'tmp': 'eval.rc.tmp', 'cmp': 'compare.json', 'dead': 'dead.json', 'out': 'eval.stdout',
                                            'ev': 'eval.json'}[nm]), 'w') as f:
                    f.write(v if isinstance(v, str) else json.dumps(v))
        d_, _ = reeval_dir(root, jid, v1)
        return d_ and os.path.basename(d_)
    good = dict(rc='0', cmp=OK, ev=v2)
    for i, (name, tr, want) in enumerate((
            ('good', [good], 'r1'), ("rc 137 with 'differs'", [dict(rc='137', ev=dict(v2, val_result_files='differs')), good], None),
            ('rc 1 with another value', [dict(rc='1', ev=dict(v2, run='q')), good], None), ('rc 137 identical', [dict(rc='137', ev=v2), good], 'r2'),
            ('3 in eval.rc.tmp', [dict(tmp='3', dead=dict(final=False)), good], None), ('4 in eval.rc.tmp', [dict(tmp='4'), good], None),
            ('exit-4 message 1', [dict(rc='1', out="/r: --reeval 1 but the stored ['x'] missing"), good], None),
            ('exit-4 message 2', [dict(rc='1', out="--reeval 1: /r: the stored ['x'] missing (nothing evaluated)"), good], None),
            ('an unsettled earlier try', [dict(), good], None), ('an uncompared earlier try', [dict(rc='0', ev=v2), good], None),
            ('interrupted, then good', [dict(dead=dict(final=False)), good], 'r2'), ('good, then interrupted', [good, dict(dead=dict(final=False))], None),
            ('dead.json a list', [dict(dead='[1]'), good], None), ('compare.json a list', [dict(rc='0', cmp='[1]')], None))):
        t(f'v4 reeval {name}', mk4(f'k{i}', *tr), want)
    print('\n'.join(bad) if bad else 'SELFTEST ALL PASS')
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest')
    ap.add_argument('--sources')
    ap.add_argument('--decision')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--check_only', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.check_only:
        man = jload(a.manifest)
        R, _, excluded = load(man, jload(a.sources))
        for t in ('mitbih', 'ett'):
            ids = [j['id'] for j in man['jobs'] if (j['task'] == 'mitbih') == (t == 'mitbih')]
            print(f'{t}: used {sum(1 for i in ids if i in R)} / {len(ids)}')
            for i in ids:
                if i not in R:
                    print(f'  {i}: ' + re.sub(r'\d', '#', str(excluded[i]))[:300])
        return 0
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    man, src, J = jload(a.manifest), jload(a.sources), jload(a.decision)
    mine = compute(man, src)
    L, bad, n = compare(mine, J)
    head = [f'my recomputation (recompute_qa36.py v4): jobs used {mine["n_used"]} / {len(man["jobs"])}; excluded {len(mine["excluded"])} '
            f'{sorted(mine["excluded"].items())[:10]}; re-certified {mine["recertified"]}',
            f'stored identity (my walk + byte comparison): {mine["stored_identity"]["identical"]} / {mine["stored_identity"]["lines"]} '
            f'identical; all {mine["stored_identity"]["all_identical"]}',
            'notes: ' + ', '.join(f'{k} {float(v):.3e}' for k, v in sorted(mine['notes'].items()))]
    if mine.get('withheld'):
        head.append(f'ALL VERDICTS WITHHELD: {mine["withheld"]}')
    tail = [f'compared values {n[0]}, readings {n[1]}', f'DIFFERENCES {len(bad)}: {bad}' if bad else 'ALL SAME (my recomputation = the judge)']
    if bad or mine.get('withheld'):                                   # v4 (CF-06): no prediction score from an unsettled comparison
        why = f'{len(bad)} differences from the judge' if bad else mine['withheld']
        text = '\n'.join(head + L + tail + ['', f'prediction scoring: WITHHELD ({why})']) + '\n'
        with open(a.out, 'w') as f:
            f.write(text)
        print('\n'.join(head + tail + [f'prediction scoring: WITHHELD ({why})']))
        return 1
    U = score(mine)
    sc = ['', 'prediction scoring (58 units; None = withheld / unpredicted estimation impossible, outside the denominator):']
    items = sorted({u[0] for u in U}, key=lambda x: int(x[1:]))
    tot = [0, 0, 0]
    for it in items:
        us = [u for u in U if u[0] == it]
        hit, den, out_ = sum(1 for u in us if u[2] is True), sum(1 for u in us if u[2] is not None), sum(1 for u in us if u[2] is None)
        tot[0] += hit
        tot[1] += den
        tot[2] += out_
        sc.append(f'  {it}: {hit} / {den}' + (f' (+{out_} outside)' if out_ else ''))
        for u in us:
            sc.append(f'    {"right" if u[2] is True else ("wrong" if u[2] is False else "n/a  ")} {u[1]} -> {u[3]}')
    sc.append(f'  total: {tot[0]} / {tot[1]} (+{tot[2]} outside), units {len(U)}')
    text = '\n'.join(head + L + tail + sc) + '\n'
    with open(a.out, 'w') as f:
        f.write(text)
    print('\n'.join(head + tail + sc))
    return 0


if __name__ == '__main__':
    sys.exit(main())

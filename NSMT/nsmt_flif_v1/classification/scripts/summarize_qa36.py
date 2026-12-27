"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): the registered judge of qa36 (both studies).

v2 (2026-12-27, after Codex audit CC; correction entry in docs/MODI_PROJECT_LOG.md). usage (from NSMT/ of the corrected checkout):
  python -I -B nsmt_flif_v1/classification/scripts/summarize_qa36.py --manifest M --sources sources.json --out <folder>
  sources.json: {"mitbih": {"state", "nsmt", "train_source", "reeval"}, "ett": {"state", "nsmt", "train_source"}, "eval_source"}
    mitbih: the registered driver's state / checkout (trained at train_source) and the re-evaluation folder (qa36_reeval.py);
    ett: the corrected driver's state / checkout; eval_source: the commit of the evaluation code (this checkout).
  writes <out>/summary.txt and <out>/decision.json (refuses existing files). A job is used only when its state has DONE, its attempt
  passes the completion checks again (qa36_driver.check_attempt on the raw files, with the evaluation it is judged on: MIT-BIH the
  re-evaluation, ETT the attempt's own) and, for MIT-BIH, the re-evaluation equals the first evaluation (base F1 and confusion
  matrix and every other value of the first evaluation: v2 only adds fields). A comparison with a missing job is 'withheld'.

Rules (the stored ones):
  MIT-BIH, 3 paired seeds (42 / 7 / 2026), d_s = 100 (A - B) macro-F1 [%p]: better = mean >= 0.5 and >= 2 of 3 d_s > 0; worse = mean
    <= -0.5 and >= 2 of 3 d_s < 0; else no clear difference. Adoption bar: mean >= 0.1 and energy (syops, 3-run means) A / B <= 1.5.
    Rounding check: the logged F1 has 6 decimals, so each true value lies within +-0.5e-6 of it; the verdict and the bar are
    monotone in every d_s, so the two corners (every d_s at -+ 1e-4 %p) bound them; a corner that differs -> 'withheld (rounding)'.
    Comparisons of full-precision evaluation values (r-sweep, zero-shot, events, dependency): the same rule, no rounding check.
  ETT, 6 pairs (ETTh1 / ETTm1 x 3 seeds), validation MSE: R = mean(MSE_A / MSE_B - 1); better = R <= -1 % and >= 4 of 6 pairs lower;
    worse = R >= +1 % and >= 4 of 6 higher; else no clear difference. Per dataset (3 pairs, >= 2 of 3): report only.
  Events: kind A ('first contribution 0 -> active') and B ('weak candidate -> top candidate') separately; usefulness = the metric after
    the matched perturbation (mean of 3 draws) minus after the restore (MIT-BIH F1 %p: ctl - restore; ETT: R = mean(MSE_restore /
    MSE_ctl - 1)); 'useful' / 'not useful (restore better)' by the same rules. A verdict needs events of the kind in all 3 seeds
    (MIT-BIH) / all 6 pairs (ETT); otherwise 'estimation impossible' (추정 불가). Every run's counts and paired differences are
    reported either way (CC-09).
  Study 2 stride-8 labels (F, cells 8/8, 16/8, 24/8, 32/8): for each measure X (trained gaps F - S, F - M; fixed-weight dependency
    = base F1 - perturbed F1 [%p], mean of the 5 prefix permutations; relative score change; relative attention-current change;
    relative membrane change): 'largest at 8/8' = the 8/8 seed-mean is the strict maximum and larger than every other cell in >= 2
    of 3 seeds; 'monotone' = the seed-means strictly decrease 8 > 16 > 24 > 32. M's fixed-weight dependency must be exactly 0 (sanity;
    else the judge stops).
v2 additions (CC-02 / CC-04 / CC-07 / CC-08 / CC-09 / CC-14):
  - exact rational arithmetic (fractions) on the logged decimal strings and on the float values; no float rounding at a boundary.
  - stride-8 labels and the between-cell gap differences carry the rounding intervals of the 6-decimal F1s (a gap +-1e-4 %p, a
    difference of gaps +-2e-4 %p); three-valued evaluation (yes / no / unknown per comparison, Kleene and / at-least-2-of-3), an
    unknown label -> 'withheld (rounding)' (conservative: comparisons that share a cell are bounded separately).
  - the reproduction lines (the 33 jobs that repeat a stored QA15 / QA21 run) must all be present, checked and identical before any
    verdict: otherwise every verdict, bar and label is 'withheld (stored-history identity: ...)' and only the numbers are given.
  - ETT same-weight cost r1 / r0 of fb and nou (overall and per dataset; fb - F energy_x is a cost of two separately trained models).
  - events: per run the event counts, the events whose score changes (S1 != S2), the restored score mass, the relative change of the
    attention current under the restore and under each control draw, the control's applied fraction, base / restore / control and
    the paired differences; supplementary flags (not verdict rules): 'zero intervention' (events but no score change), 'control
    shortfall' (fewer control targets than events in some row), the control / restore current-size ratio.
  - provenance per job (attempt, run, train / eval source, eval sha, manifest sha, trained depth).
v3 (2026-12-27, correction 2 after Codex audit CE; second correction entry in docs/MODI_PROJECT_LOG.md). usage as above, with
  sources.json: {"mitbih": {"state", "nsmt", "train_source", "reeval", "reeval_nsmt", "eval_source"},
                 "ett": {"state", "nsmt", "train_source", "eval_source"}, "judge_source"}
    the evaluation source per task (CE): MIT-BIH = the commit of the re-evaluation checkout reeval_nsmt (its eval.json 'source'),
    ETT = the training checkout's commit (the attempt's own evaluation; must equal train_source); judge_source = this checkout.
    Every checkout must be a clean commit; eval_qa36.py of each must be the registered one (sha256 8e7005a9..., unchanged since
    bc4aa3939); the manifest must be the registered one (CE-12).
  - ETT re-certification (registered before any ETT result was read): the v2b driver of the ETT run (bc4aa3939) required a syops
    firing rate <= 1, a bound that does not hold for fb / nou (CE-06). An ETT job whose state has FAILED (no DONE) is used when
    (a) its FAILED reason consists only of that driver's energy check messages ('energy: ...' / 'energy_r0: missing fields /
    samples / non-finite / non-positive / params'), (b) the attempt named is the job's last attempt, (c) the corrected completion
    checks (qa36_driver.check_attempt v3) pass on its raw files and (d) they flag a firing rate above 1 in energy or energy_r0
    (the only check that v2b had and v3 dropped). It is marked 'recertified' in the provenance and listed in the summary.
  - CE-05: a zero denominator (an ETT MSE ratio) -> 'withheld (zero denominator)' instead of an exception.
  - CE-10: the provenance of the 33 reproduction lines carries the stored run folder and the sha256 of both byte streams.
  - the completion-check flags (a firing rate above 1) are listed per job.

v4 (2026-12-28, correction 3 after Codex audit CF; third correction entry). usage and sources.json as in v3, with eval_source /
judge_source = the correction 3 commit (the re-evaluation checkout and this one):
  - CF-12: the training sources are pinned: MIT-BIH 29956f7e8 (the registered commit), ETT bc4aa3939 (correction 1).
  - CF-12: ETT re-certification also needs the energy items named in the v2b FAILED reason ('energy' / 'energy_r0') to be exactly
    the items whose firing rate the corrected checks flag above 1 (for intact v2b records this always holds).
  - CF-01: the re-evaluation folder is judged with the attempt (every try settled, no final evidence in any try; qa36_reeval v4).
  - CF-07: the reported dependency means (drop_pp / score_rel / attn_rel / mem_rel) are exact until one final rounding: the mean over
    the seeds of the exact per-seed means over the 5 permutations (before: per-seed means rounded to float, then averaged). A
    reporting change of at most the last float digit; no label or verdict used the rounded values.
  - --check_only 1 (blind certification, run before the first judgement, after all 93 jobs are decided and re-evaluated): only the
    number of certified jobs per task and, for every other job, the reason with all digits masked; no comparison is computed and
    nothing is written, so a false rejection of a normal record can be found before any result is seen.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_driver as drv                                             # noqa: E402

SEEDS = (42, 7, 2026)
ETT_DS = ('ETTh1', 'ETTm1')
CELLS = ('c16s8', 'c24s12', 'c24s8', 'c8s8', 'c32s8')
S8 = ('c8s8', 'c16s8', 'c24s8', 'c32s8')
EPS6 = Fr(1, 2_000_000)                                               # half a unit of the 6th decimal (F1 as a fraction)
W_GAP = 100 * 2 * EPS6                                                # +-1e-4 %p: a difference of two logged F1s, in %p
HALF, TENTH, ONEPCT, X15 = Fr(1, 2), Fr(1, 10), Fr(1, 100), Fr(3, 2)
N_OVERLAP = 33
# CD-05: the registered stored-history overlap (QA15 val stage: 16/8 F; 8/8 and 32/8 F / S / M / D; QA21 rule (b): ETT F), 27 + 6
REG_OVERLAP = ([f'mit-c16s8-F-s{s}' for s in (42, 7, 2026)] +
               [f'mit-{c}-{m}-s{s}' for c in ('c8s8', 'c32s8') for m in ('F', 'S', 'M', 'D') for s in (42, 7, 2026)] +
               [f'ett-{d}-F-s{s}' for d in ('ETTh1', 'ETTm1') for s in (42, 7, 2026)])


def fr(x):
    """the exact rational of a logged decimal string or of a float's binary value."""
    if isinstance(x, Fr):
        return x
    if isinstance(x, str):
        return Fr(x)
    return Fr(float(x))


def mean(xs):
    xs = [fr(x) for x in xs]
    return sum(xs, Fr(0)) / len(xs)


def f(x):
    return None if x is None else float(x)


# ------------------------------------------------------------------------------------------------------------ rules
def rule3(d):
    """d: per-seed differences in %p (Fractions)."""
    m = mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= HALF and pos >= 2) else 'worse' if (m <= -HALF and neg >= 2) else 'no clear difference'
    return m, pos, neg, v


def bar_of(m, ex):
    return 'pass' if (m >= TENTH and ex <= X15) else 'below'


def relabel(v, labels):
    return v.replace('better', labels[0]).replace('worse', labels[1])


def verdict_iv(d, w, labels=('better', 'worse'), ex=None):
    """the 3-seed rule on d (Fractions, %p) whose entries each lie within +-w; the bar when ex (energy ratio) is given."""
    m, pos, neg, v = rule3(d)
    lo, hi = rule3([x - w for x in d]), rule3([x + w for x in d])
    out = dict(d=[float(x) for x in d], mean=float(m), mean_exact=str(m), pos=pos, neg=neg)
    vs = {v, lo[3], hi[3]}
    out['verdict'] = relabel(v, labels) if len(vs) == 1 else f'withheld (rounding: {sorted(relabel(x, labels) for x in vs)})'
    if ex is not None:
        bs = {bar_of(m, ex), bar_of(lo[0], ex), bar_of(hi[0], ex)}
        out['energy_x'] = float(ex)
        out['bar'] = bs.pop() if len(bs) == 1 else 'withheld (rounding)'
    return out


def mit_cmp(fa, fb, ea=None, eb=None, labels=('better', 'worse'), rounded=True):
    """fa, fb: per-seed F1 (fractions) of A and B: the logged 6-decimal strings (rounded) or full-precision floats (rounded=False);
    ea, eb: per-seed energies (full precision) or None."""
    d = [100 * (fr(a) - fr(b)) for a, b in zip(fa, fb)]
    ex = (mean(ea) / mean(eb)) if ea and eb else None
    return verdict_iv(d, W_GAP if rounded else Fr(0), labels, ex)


def ett_cmp(ma, mb, n_need=4, labels=('better', 'worse')):
    """ma, mb: paired MSE lists (A, B), full precision; v3 (CE-05): a zero denominator -> withheld."""
    if any(fr(b) == 0 for b in mb):
        return dict(verdict='withheld (zero denominator)', zero_denominators=sum(1 for b in mb if fr(b) == 0))
    r = [fr(a) / fr(b) - 1 for a, b in zip(ma, mb)]
    R = mean(r)
    lo, hi = sum(x < 0 for x in r), sum(x > 0 for x in r)
    v = 'better' if (R <= -ONEPCT and lo >= n_need) else 'worse' if (R >= ONEPCT and hi >= n_need) else 'no clear difference'
    return dict(r=[float(x) for x in r], R=float(R), R_exact=str(R), lower=lo, higher=hi, verdict=relabel(v, labels))


def t_and(xs):
    xs = list(xs)
    return False if any(x is False for x in xs) else (None if any(x is None for x in xs) else True)


def t_gt(a, b, w):
    """a > b for values each within +-w: True / False / None (unknown)."""
    if a - w > b + w:
        return True
    if a + w <= b - w:
        return False
    return None


def t_atleast(xs, k):
    xs = list(xs)
    yes, maybe = sum(x is True for x in xs), sum(x is None for x in xs)
    return True if yes >= k else (False if yes + maybe < k else None)


def yn(x):
    return 'yes' if x is True else ('no' if x is False else 'withheld (rounding)')


def labels_s8(vals, w=Fr(0)):
    """vals: {cell: [3 per-seed values]} for the stride-8 cells, each value within +-w (the seed-mean too) -> 'largest at 8/8',
    'monotone' as yes / no / withheld (rounding), with the means and the sign of the 8/8 mean (CC-11: a maximum can be negative)."""
    V = {c: [fr(x) for x in vals[c]] for c in S8}
    M = {c: mean(V[c]) for c in S8}
    others = [c for c in S8 if c != 'c8s8']
    largest = t_and([t_gt(M['c8s8'], M[c], w) for c in others] +
                    [t_atleast([t_gt(V['c8s8'][i], V[c][i], w) for i in range(3)], 2) for c in others])
    # MODI 2026-12-27 (Codex audit CD-06): strictly decreasing 8/8 > 16/8 > 24/8 > 32/8 -- 'yes' if every adjacent pair is certain,
    # 'no' if some pair i < j has M_i + w <= M_j - w (then no choice within the intervals decreases), else withheld (exact for intervals)
    if all(t_gt(M[S8[i]], M[S8[i + 1]], w) is True for i in range(3)):
        mono = True
    elif any(M[S8[i]] + w <= M[S8[k]] - w for i in range(4) for k in range(i + 1, 4)):
        mono = False
    else:
        mono = None
    m8 = M['c8s8']                                                     # the sign of the 8/8 mean (0 is exact, the mean is within +-w)
    pos = True if m8 - w > 0 else (False if m8 + w <= 0 else None)
    return dict(means={c: float(M[c]) for c in S8}, largest_at_8=yn(largest), monotone=yn(mono),
                mean_8_positive=yn(pos), rounding_halfwidth=float(w))


# ------------------------------------------------------------------------------------------------------------ data
def git_head(path):
    """(HEAD, clean): clean = no tracked change and no untracked .py file (qa36_driver.clean_problem, CD-13)."""
    h = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True)
    return (h.stdout.strip() if h.returncode == 0 else None), drv.clean_problem(path) is None


ENERGY_WHY = ('energy: missing fields / samples / non-finite / non-positive / params',
              'energy_r0: missing fields / samples / non-finite / non-positive / params')   # the v2b driver's energy check messages


def energy_only_failure(why):
    """v3: True when a v2b driver FAILED reason consists only of its energy check messages (each at most once)."""
    if not isinstance(why, str) or not why.startswith('evaluation: '):
        return False
    parts = why[len('evaluation: '):].split('; ')
    return bool(parts) and len(set(parts)) == len(parts) and all(p in ENERGY_WHY for p in parts)


def rate_flagged(chk):
    return any(str(x).startswith(('energy: syops firing rate', 'energy_r0: syops firing rate')) for x in chk.get('flags', []))


def energy_items(why):
    """v4 (CF-12): the energy items a v2b energy-only FAILED reason names, e.g. {'energy', 'energy_r0'}."""
    return {p.split(':', 1)[0] for p in why[len('evaluation: '):].split('; ')} if energy_only_failure(why) else set()


def flag_items(chk):
    """v4 (CF-12): the energy items whose firing rate the corrected checks flag above 1."""
    return {str(x).split(':', 1)[0] for x in chk.get('flags', []) if str(x).startswith(('energy: syops firing rate',
                                                                                       'energy_r0: syops firing rate'))}


# v4 (CF-12): the training commits of the registered plan: MIT-BIH = the pre-registration, ETT = correction 1
REG_TRAIN_SOURCE = dict(mitbih='29956f7e8ed1656d6bea3824987c20a0bca099f4', ett='bc4aa3939bd9059bd216665a25864281b537575e')


class Data:
    def __init__(self, manifest, sources):
        self.man = json.load(open(manifest))
        self.msha = drv.sha256(manifest)
        if self.msha != drv.REG_MANIFEST_SHA:                         # v3 (CE-12)
            raise SystemExit(f'manifest sha256 {self.msha} != the registered {drv.REG_MANIFEST_SHA}')
        self.src = json.load(open(sources))
        self.esha = drv.sha256(drv.EVAL)
        if self.esha != drv.REG_EVAL_SHA:
            raise SystemExit(f'this checkout eval_qa36.py {self.esha} != the registered {drv.REG_EVAL_SHA}')
        self.rec, self.missing, self.bad, self.prov, self.recert = {}, [], {}, {}, []
        for t in ('mitbih', 'ett'):
            if self.src[t]['train_source'] != REG_TRAIN_SOURCE[t]:     # v4 (CF-12)
                raise SystemExit(f'{t}: train source {self.src[t]["train_source"]} != the registered {REG_TRAIN_SOURCE[t]}')
            head, clean = git_head(self.src[t]['nsmt'])
            if head != self.src[t]['train_source'] or not clean:
                raise SystemExit(f'{t}: checkout {self.src[t]["nsmt"]} at {head} (clean {clean}) != train source {self.src[t]["train_source"]}')
        head, clean = git_head(drv.NSMT)
        if head != self.src['judge_source'] or not clean:
            raise SystemExit(f'this checkout {drv.NSMT} at {head} (clean {clean}) != judge source {self.src["judge_source"]}')
        rn = self.src['mitbih']['reeval_nsmt']                        # v3: the MIT-BIH re-evaluation checkout (its own commit)
        head, clean = git_head(rn)
        if head != self.src['mitbih']['eval_source'] or not clean:
            raise SystemExit(f'mitbih: re-evaluation checkout {rn} at {head} (clean {clean}) != eval source {self.src["mitbih"]["eval_source"]}')
        if self.src['ett']['eval_source'] != self.src['ett']['train_source']:
            raise SystemExit('ett: the evaluation runs inside the training attempt: eval_source must equal train_source')
        for nsmt in (rn, self.src['ett']['nsmt']):
            es = drv.sha256(os.path.join(nsmt, 'nsmt_flif_v1', 'classification', 'eval_qa36.py'))
            if es != drv.REG_EVAL_SHA:
                raise SystemExit(f'{nsmt}: eval_qa36.py {es} != the registered {drv.REG_EVAL_SHA}')
        expect = {t: dict(source=self.src[t]['eval_source'], manifest_sha=self.msha, eval_sha=drv.REG_EVAL_SHA) for t in ('mitbih', 'ett')}
        expect['mitbih']['val_result_files'] = ('identical',)         # CD-03: a MIT-BIH re-evaluation must agree with the stored files
        for j in self.man['jobs']:
            t = 'mitbih' if j['task'] == 'mitbih' else 'ett'
            S = self.src[t]
            jd = os.path.join(S['state'], 'jobs', j['id'])
            recert = None
            if not os.path.exists(os.path.join(jd, 'DONE')):
                fj = None
                if os.path.exists(os.path.join(jd, 'FAILED')):
                    try:
                        fj = json.load(open(os.path.join(jd, 'FAILED')))
                    except ValueError:
                        fj = None
                ks = sorted(int(x[1:]) for x in os.listdir(jd) if x[0] == 'a' and x[1:].isdigit()) if os.path.isdir(jd) else []
                if t == 'ett' and isinstance(fj, dict) and energy_only_failure(fj.get('why')) and ks and fj.get('attempt') == f'a{ks[-1]}':
                    recert = fj                                       # v3: re-certification candidate (checked below)
                else:
                    self.missing.append(j['id'])
                    if os.path.exists(os.path.join(jd, 'FAILED')):
                        self.bad[j['id']] = 'FAILED: ' + open(os.path.join(jd, 'FAILED')).read().strip()
                    continue
            att = os.path.join(jd, (recert or json.load(open(os.path.join(jd, 'DONE'))))['attempt'])
            k = int(os.path.basename(att)[1:])
            log_root = os.path.join(S['nsmt'], drv.SUITE[j['task']], j['id'], f'a{k}')
            argv = drv.fill_argv(self.man, j, log_root)
            cmd = json.load(open(os.path.join(att, 'cmd.json')))
            if not cmd['cwd'].startswith(S['nsmt'].rstrip('/') + '/') or (t == 'ett' and cmd.get('source') != S['train_source']):
                self.bad[j['id']] = f'attempt command outside the {t} checkout / source'
                continue
            if t == 'mitbih':
                import qa36_reeval as rv
                erc1 = os.path.join(att, 'eval.rc')
                if not os.path.exists(erc1) or open(erc1).read().strip() != '0':   # CD-03: the first evaluation itself succeeded
                    self.bad[j['id']] = 'first evaluation eval.rc != 0'
                    continue
                rdir = rv.latest_ok(S['reeval'], j['id'], att)         # v4 (CF-01): with the attempt (first evaluation)
                if rdir is None:
                    fp_ = rv.final_problem(S['reeval'], j['id'], att)
                    self.bad[j['id']] = 'no identical re-evaluation' + (f' ({fp_})' if fp_ else '')
                    continue
                eval_path = os.path.join(rdir, 'eval.json')
            else:
                eval_path = os.path.join(att, 'eval.json')
            try:
                chk = drv.check_attempt(j, att, log_root, argv, eval_path=eval_path, expect=expect[t])
            except Exception as e:
                chk = dict(ok=False, why=f'check error {type(e).__name__}: {e}')
            if not chk['ok']:
                if recert is not None:
                    self.missing.append(j['id'])
                    self.bad[j['id']] = f'FAILED (energy check of the v2b driver) and not re-certified: {chk["why"]}'
                else:
                    self.bad[j['id']] = chk['why']
                continue
            if recert is not None and not rate_flagged(chk):
                self.missing.append(j['id'])
                self.bad[j['id']] = 'FAILED (energy check of the v2b driver), but the corrected checks find no firing rate above 1: not re-certified'
                continue
            if recert is not None and energy_items(recert['why']) != flag_items(chk):   # v4 (CF-12)
                self.missing.append(j['id'])
                self.bad[j['id']] = (f'FAILED (energy check of the v2b driver) for {sorted(energy_items(recert["why"]))}, but the corrected '
                                     f'checks flag a firing rate above 1 for {sorted(flag_items(chk))}: not re-certified')
                continue
            ev = json.load(open(eval_path))
            if t == 'mitbih':                                         # CD-03: the first evaluation (registered driver) = the
                ev1 = json.load(open(os.path.join(att, 'eval.json')))     # re-evaluation in every v1 field (same field set, V2_ONLY aside)
                dif = drv.v1_v2_problem(ev1, ev)
                if dif:
                    self.bad[j['id']] = f'the re-evaluation differs from the first evaluation: {dif[:6]}'
                    continue
            r = dict(job=j, att=att, chk=chk, ev=ev)
            if t == 'mitbih':
                r['f1'] = chk['val_f1_str']                           # the logged 6-decimal string (exact rational)
            else:
                fp = json.load(open(os.path.join(chk['run'], 'log', 'last', 'full_precision.json')))
                fb = json.load(open(os.path.join(chk['run'], 'log', 'full_precision.json')))
                r['mse'], r['mae'], r['mse_best'] = float(fp['mse']), float(fp['mae']), float(fb['mse'])
            r['energy'] = float(ev['energy']['syn_energy_uJ']) if 'energy' in ev else None
            self.rec[j['id']] = r
            self.prov[j['id']] = dict(attempt=os.path.basename(att), run=chk['run'], train_source=S['train_source'],
                                      eval_source=ev.get('source'), eval_sha=ev.get('eval_sha'), manifest_sha=ev.get('manifest_sha'),
                                      trained_depth=ev.get('trained_depth'), eval_path=eval_path, flags=chk.get('flags', []))
            if 'stored_identical' in chk:                             # v3 (CE-10): the stored-history identity of this line
                self.prov[j['id']]['stored_identity'] = {k: chk.get(k) for k in chk if k == 'stored_dir' or k == 'stored_identical'
                                                         or k.startswith(('stored_sha256 ', 'new_sha256 '))}
            if recert is not None:
                self.prov[j['id']]['recertified'] = f'v2b driver FAILED ({recert.get("why")}); the v3 checks pass and flag {chk["flags"]}'
                self.recert.append(j['id'])

    def get(self, jid):
        return self.rec.get(jid)

    def mit(self, cell, cond):
        rs = [self.get(f'mit-{cell}-{cond}-s{s}') for s in SEEDS]
        return None if any(r is None for r in rs) else rs

    def avail(self, ids):
        """CD-09: the records of the jobs that are available (for per-run reports when a group is incomplete)."""
        return [self.rec[i] for i in ids if i in self.rec]

    def ett(self, cond, ds=None):
        rs = [self.get(f'ett-{d}-{cond}-s{s}') for d in (ETT_DS if ds is None else (ds,)) for s in SEEDS]
        return None if any(r is None for r in rs) else rs


def withheld(*ids):
    return dict(verdict='withheld (missing or failed runs)', missing=[i for i in ids])


def withhold_all(o, reason):
    """CC-02: every verdict / bar / label -> withheld (the numbers stay)."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('verdict', 'bar', 'largest_at_8', 'monotone', 'mean_8_positive') and isinstance(v, str):
                o[k] = f'withheld ({reason})'
            else:
                withhold_all(v, reason)
    elif isinstance(o, list):
        for v in o:
            withhold_all(v, reason)


# ------------------------------------------------------------------------------------------------------------ judge
def judge(D):
    out = dict(missing=D.missing, failed=D.bad, n_used=len(D.rec), n_jobs=len(D.man['jobs']), provenance=D.prov,
               recertified=D.recert, flags={k: v['flags'] for k, v in D.prov.items() if v.get('flags')},
               sources=D.src, manifest_sha=D.msha, eval_sha=D.esha)
    # reproduction lines (CC-02)
    overlap = [j['id'] for j in D.man['jobs'] if j.get('qa15_same') or j.get('qa21_same')]
    if sorted(overlap) != sorted(REG_OVERLAP):                         # CD-05: the registered overlap set, written out independently
        raise SystemExit(f'the manifest overlap set != the registered one: {sorted(set(overlap) ^ set(REG_OVERLAP))}')
    same = {jid: D.rec[jid]['chk'].get('stored_identical') for jid in overlap if jid in D.rec}
    unchecked = [jid for jid in overlap if same.get(jid) is None]
    not_identical = [jid for jid in overlap if same.get(jid) is False]
    ident_ok = len(overlap) == N_OVERLAP and not unchecked and not not_identical
    out['stored_identity'] = dict(lines=len(overlap), checked=len(overlap) - len(unchecked), identical=sum(1 for v in same.values() if v),
                                  not_identical=not_identical, not_checked=unchecked,
                                  gates={g: same.get(g) for g in D.man['gates']}, all_identical=ident_ok)
    # ---------------- study 1, MIT-BIH 16/8
    s1m = {}
    for a, b in (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F')):
        A, B = D.mit('c16s8', a), D.mit('c16s8', b)
        s1m[f'{a}-{b}'] = withheld(a, b) if not (A and B) else mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                         [r['energy'] for r in A], [r['energy'] for r in B])
    for k in ('fb', 'nou'):
        A = D.mit('c16s8', k)
        if not A:
            s1m[f'{k}@r'] = withheld(k)
            continue
        sw = [r['ev']['rsweep'] for r in A]
        s1m[f'{k}@1-{k}@0'] = mit_cmp([x['1']['f1'] for x in sw], [x['0']['f1'] for x in sw], rounded=False)
        s1m[f'{k}@r-{k}@1'] = {str(q): mit_cmp([x[str(q)]['f1'] for x in sw], [x['1']['f1'] for x in sw], rounded=False) for q in (2, 3, 4, 5)}
        s1m[f'{k} energy r1 / r0 (same weights)'] = float(mean([r['energy'] for r in A]) /
                                                          mean([r['ev']['energy_r0']['syn_energy_uJ'] for r in A]))
    F = D.mit('c16s8', 'F')
    if F:
        s1m['zeroshot F_fb@r - F@0 (report only)'] = {str(q): mit_cmp([r['ev']['zeroshot_fb'][str(q)]['f1'] for r in F],
                                                                        [r['ev']['base']['f1'] for r in F], rounded=False) for q in (1, 2, 3, 4, 5)}
    s1m['events'] = {k: events(D.avail([f'mit-c16s8-{k}-s{s}' for s in SEEDS]), 'mitbih') for k in ('fb', 'nou')}
    out['study1_mitbih'] = s1m
    # ---------------- study 1, ETT
    s1e = {}
    for a, b in (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F')):
        A, B = D.ett(a), D.ett(b)
        if not (A and B):
            s1e[f'{a}-{b}'] = withheld(a, b)
            continue
        c = ett_cmp([r['mse'] for r in A], [r['mse'] for r in B])
        c['per_dataset'] = {ds: ett_cmp([r['mse'] for r in A[i * 3:(i + 1) * 3]], [r['mse'] for r in B[i * 3:(i + 1) * 3]], n_need=2)
                            for i, ds in enumerate(ETT_DS)}
        c['mae'] = ett_cmp([r['mae'] for r in A], [r['mae'] for r in B])
        c['best_weights_mse'] = ett_cmp([r['mse_best'] for r in A], [r['mse_best'] for r in B])
        c['energy_x (separately trained models)'] = float(mean([r['energy'] for r in A]) / mean([r['energy'] for r in B]))
        s1e[f'{a}-{b}'] = c
    for k in ('fb', 'nou'):
        A = D.ett(k)
        if not A:
            s1e[f'{k}@r'] = withheld(k)
            continue
        sw = [r['ev']['rsweep'] for r in A]
        s1e[f'{k}@1-{k}@0'] = ett_cmp([x['1']['mse'] for x in sw], [x['0']['mse'] for x in sw])
        s1e[f'{k}@r-{k}@1'] = {str(q): ett_cmp([x[str(q)]['mse'] for x in sw], [x['1']['mse'] for x in sw]) for q in (2, 3, 4, 5)}
        s1e[f'{k} energy r1 / r0 (same weights)'] = dict(                                                   # CC-07
            all=float(mean([r['energy'] for r in A]) / mean([r['ev']['energy_r0']['syn_energy_uJ'] for r in A])),
            **{ds: float(mean([r['energy'] for r in A[i * 3:(i + 1) * 3]]) /
                         mean([r['ev']['energy_r0']['syn_energy_uJ'] for r in A[i * 3:(i + 1) * 3]])) for i, ds in enumerate(ETT_DS)})
    F = D.ett('F')
    if F:
        s1e['zeroshot F_fb@r - F@0 (report only)'] = {str(q): ett_cmp([r['ev']['zeroshot_fb'][str(q)]['mse'] for r in F],
                                                                       [r['ev']['base']['mse'] for r in F]) for q in (1, 2, 3, 4, 5)}
    s1e['events'] = {k: events(D.avail([f'ett-{d}-{k}-s{s}' for d in ETT_DS for s in SEEDS]), 'ett') for k in ('fb', 'nou')}
    out['study1_ett'] = s1e
    # ---------------- study 2, MIT-BIH
    s2 = {}
    for c in CELLS:
        cc = {}
        for a, b in (('F', 'S'), ('F', 'M'), ('M', 'S'), ('F', 'D')):
            A, B = D.mit(c, a), D.mit(c, b)
            cc[f'{a}-{b}'] = withheld(a, b) if not (A and B) else mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                           [r['energy'] for r in A], [r['energy'] for r in B])
        for k in ('F', 'S', 'M'):
            A = D.mit(c, k)
            cc[f'dep {k}'] = withheld(k) if not A else dep_summary(A)
        A, B = D.mit(c, 'F'), D.mit(c, 'D')
        if A and B:
            cc['cost F vs D'] = dict(F_syn_uJ=float(mean([r['energy'] for r in A])), D_syn_uJ=float(mean([r['energy'] for r in B])),
                                     F_params=A[0]['ev']['params'], D_params=B[0]['ev']['params'],
                                     F_neuron=mean_neuron(A), D_neuron=mean_neuron(B))
        s2[c] = cc
    between = {}
    for a, b, what in (('c24s8', 'c16s8', 'patch length 24 vs 16 at the same 24 end points'),
                       ('c24s8', 'c24s12', 'end points 24 vs 16 at the same patch 24'),
                       ('c16s8', 'c24s12', 'the first pair (16/8 vs 24/12)')):
        A, B = D.mit(a, 'F'), D.mit(b, 'F')
        between[f'F {a} - F {b}'] = withheld(a, b) if not (A and B) else dict(what=what, **mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                                                    [r['energy'] for r in A], [r['energy'] for r in B]))
        for g in (('F', 'S'), ('F', 'M')):
            ga, gb = gap(D, a, *g), gap(D, b, *g)
            between[f'({g[0]}-{g[1]}) {a} - ({g[0]}-{g[1]}) {b} (report only)'] = withheld(a, b) if ga is None or gb is None else \
                dict(what=what, **verdict_iv([x - y for x, y in zip(ga, gb)], 2 * W_GAP, labels=('larger', 'smaller')))
    s2['between cells'] = between
    lab = {}
    for name, fn, w in (('F-S', lambda c: gap(D, c, 'F', 'S'), W_GAP), ('F-M', lambda c: gap(D, c, 'F', 'M'), W_GAP),
                        ('dep F (F1 drop %p)', lambda c: dep_vals(D, c, 'F', 'drop'), Fr(0)),
                        ('dep F score_rel', lambda c: dep_vals(D, c, 'F', 'score_rel'), Fr(0)),
                        ('dep F attn_rel', lambda c: dep_vals(D, c, 'F', 'attn_rel'), Fr(0)),
                        ('dep F mem_rel', lambda c: dep_vals(D, c, 'F', 'mem_rel'), Fr(0))):
        v = {c: fn(c) for c in S8}
        lab[name] = withheld(*S8) if any(x is None for x in v.values()) else labels_s8(v, w)
    s2['stride-8 labels'] = lab
    out['study2_mitbih'] = s2
    if not ident_ok:
        reason = (f'stored-history identity: {len(not_identical)} not identical {not_identical}, {len(unchecked)} not checked '
                  f'{unchecked[:8]}{"..." if len(unchecked) > 8 else ""}')
        withhold_all({k: out[k] for k in ('study1_mitbih', 'study1_ett', 'study2_mitbih')}, reason)
        out['verdicts_withheld'] = reason
    return out


def gap(D, c, a, b):
    """per-seed 100 (A - B) %p from the logged F1 strings (exact; each within +-1e-4 %p of the true gap)."""
    A, B = D.mit(c, a), D.mit(c, b)
    return None if not (A and B) else [100 * (fr(x['f1']) - fr(y['f1'])) for x, y in zip(A, B)]


def dep_vals(D, c, k, what):
    A = D.mit(c, k)
    if not A:
        return None
    out = []
    for r in A:
        dp = r['ev']['dep']
        if what == 'drop':
            out.append(mean([100 * (fr(dp['base']['f1']) - fr(p['metric']['f1'])) for p in dp['perms']]))
        else:
            out.append(mean([p[what] for p in dp['perms']]))
    return out


def dep_summary(A):
    """v4 (CF-07): exact per-seed means (Fractions) over the permutations; every reported float is rounded once, at the end."""
    rows, exact = [], []
    for r in A:
        dp = r['ev']['dep']
        drops = [100 * (fr(dp['base']['f1']) - fr(p['metric']['f1'])) for p in dp['perms']]
        ex = dict(drop_pp=mean(drops), **{k: mean([p[k] for p in dp['perms']]) for k in ('mem_rel', 'score_rel', 'attn_rel', 'flip')})
        exact.append(ex)
        rows.append(dict(seed=r['job']['seed'], n_pre=dp['n_pre'], base_f1=dp['base']['f1'], drop_pp=float(ex['drop_pp']),
                         drop_pp_each=[float(x) for x in drops], mem_rel=float(ex['mem_rel']), score_rel=float(ex['score_rel']),
                         attn_rel=float(ex['attn_rel']), flip=float(ex['flip'])))
    if A[0]['job']['cond'] == 'M':
        nz = [x for x in exact if any(x[k] != 0 for k in ('drop_pp', 'mem_rel', 'score_rel', 'attn_rel', 'flip'))]
        if nz:
            raise SystemExit(f'sanity: the memoryless model M changed under a prefix permutation: {[{k: float(v) for k, v in x.items()} for x in nz]}')
    return dict(rows=rows, **{f'{k}_mean': float(mean([x[k] for x in exact])) for k in ('drop_pp', 'score_rel', 'attn_rel', 'mem_rel')})


def mean_neuron(A):
    keys = [k for k in A[0]['ev']['energy']['neuron'] if isinstance(A[0]['ev']['energy']['neuron'][k], float)]
    return {k: float(mean([r['ev']['energy']['neuron'][k] for r in A])) for k in keys}


def events(A, task):
    """A: the available runs (CD-09: per-run rows from every available run; the verdict needs all 3 / 6 runs with events)."""
    if not A:
        return withheld('events')
    res = {}
    key = 'f1' if task == 'mitbih' else 'mse'
    for kind in ('A', 'B'):
        per = []
        for r in A:
            e = r['ev']['events']
            n, nz = int(e['counts'][kind]), int(e['counts'][f'{kind}_nz'])
            mass = [e['ctl_mass'][f'{kind}{g}'] for g in (0, 1, 2)]
            cur = e['current'][kind]
            base, rest = fr(e['base'][key]), fr(e[f'restore_{kind}'][key])
            ctl = mean([e[f'ctl_{kind}'][str(g)][key] for g in (0, 1, 2)])
            row = dict(id=r['job']['id'], events=n, events_score_changed=nz, rows_with=int(e['counts'][f'rows_with_{kind}']),
                       eligible=int(e['counts']['eligible']), rows=int(e['counts']['rows']), restore_score_mass=cur['restore_abs'],
                       restore_current_rel=cur['restore_rel'], ctl_current_rel=[cur['ctl_rel'][str(g)] for g in (0, 1, 2)],
                       ctl_applied_n_frac=[(m['applied_n'] / m['total_n']) if m['total_n'] else None for m in mass],
                       ctl_matched_abs_frac=[(m['applied_abs'] / m['total_abs']) if m['total_abs'] else None for m in mass],
                       base=float(base), restore=float(rest), ctl=float(ctl))
            if task == 'mitbih':                                      # paired differences of this run (CC-09), %p
                row.update(restore_minus_base=float(100 * (rest - base)), ctl_minus_base=float(100 * (ctl - base)),
                           ctl_minus_restore=float(100 * (ctl - rest)))
            else:                                                     # v3 (CE-05): None for a zero denominator
                row.update(restore_over_base_m1=float(rest / base - 1) if base else None, ctl_over_base_m1=float(ctl / base - 1) if base else None,
                           restore_over_ctl_m1=float(rest / ctl - 1) if ctl else None)
            flags = []                                                # supplementary (CC-08), not verdict rules
            if n > 0 and (nz == 0 or cur['restore_abs'] == 0):
                flags.append('zero intervention (events without a score change)')
            if any(m['applied_n'] < m['total_n'] for m in mass):
                flags.append('control shortfall (fewer non-event eligible keys than events in some row)')
            if cur['restore_rel'] > 0:
                row['ctl_over_restore_current'] = float(mean([cur['ctl_rel'][str(g)] for g in (0, 1, 2)]) / fr(cur['restore_rel']))
            row['flags'] = flags
            row['_exact'] = (rest, ctl)
            per.append(row)
        ok = [p for p in per if p['events'] > 0]
        need = 3 if task == 'mitbih' else 6
        if len(per) != need:
            c = dict(verdict=f'withheld (missing or failed runs: {len(per)} of {need} available)')
        elif len(ok) < need:
            c = dict(verdict=f'estimation impossible (추정 불가: events of kind {kind} in {len(ok)} of {len(per)} runs)')
        elif task == 'mitbih':
            c = verdict_iv([100 * (p['_exact'][1] - p['_exact'][0]) for p in ok], Fr(0), labels=('useful', 'not useful (restore better)'))
        else:
            c = ett_cmp([p['_exact'][0] for p in ok], [p['_exact'][1] for p in ok], n_need=4, labels=('not useful (restore better)', 'useful'))
        for p in per:
            del p['_exact']
        res[kind] = dict(per=per, with_events=len(ok), **c)
    return res


# ------------------------------------------------------------------------------------------------------------ text
def text(o):
    L = [f"qa36 judge (v4): {o['n_used']} / {o['n_jobs']} jobs used; missing {len(o['missing'])}, failed {len(o['failed'])}"]
    if o.get('verdicts_withheld'):
        L.append(f"ALL VERDICTS WITHHELD: {o['verdicts_withheld']}")
    if o['failed']:
        L += [f'  FAILED {k}: {v}' for k, v in o['failed'].items()]
    if o.get('recertified'):
        L.append(f"re-certified ETT jobs (v2b energy check only; v3 checks pass with a firing rate above 1): {len(o['recertified'])} "
                 f"{o['recertified']}")
    for k, v in (o.get('flags') or {}).items():
        L.append(f'  flag {k}: {v}')
    si = o['stored_identity']
    L.append(f"stored-history identity (QA15 val stage / QA21 rule (b) lines): {si['identical']} / {si['lines']} identical, "
             f"{si['checked']} checked; gates {si['gates']}; not identical {si['not_identical']}; not checked {len(si['not_checked'])}")

    def cmpline(name, c):
        if not isinstance(c, dict):
            return f'  {name:30s} {c}'
        if 'R' in c:
            return f"  {name:30s} R {100 * c['R']:+.2f} %  lower {c['lower']} / higher {c['higher']}  -> {c['verdict']}"
        if 'mean' in c:
            return (f"  {name:30s} {' '.join(f'{x:+.3f}' for x in c['d'])}  mean {c['mean']:+.3f} %p  -> {c['verdict']}" +
                    (f"  energy x {c['energy_x']:.3f}  bar {c['bar']}" if c.get('energy_x') is not None else ''))
        if 'all' in c:
            return f"  {name:30s} " + '  '.join(f'{k} {v:.4f}' for k, v in c.items())
        return f"  {name:30s} {c.get('verdict')}"
    for sec, title in (('study1_mitbih', 'Study 1 MIT-BIH 16/8 (A - B, %p; seeds 42 / 7 / 2026)'), ('study1_ett', 'Study 1 ETT 96 -> 96 (6 pairs)')):
        L.append(title)
        for k, c in o[sec].items():
            if k == 'events':
                for m, ev in c.items():
                    for kind in ('A', 'B'):
                        e = ev.get(kind, ev)
                        L.append(f"  events {m} kind {kind} -> {e.get('verdict')}" + (f"  (mean {e['mean']:+.3f} %p)" if 'mean' in e else '') +
                                 (f"  (R {100 * e['R']:+.2f} %)" if 'R' in e else ''))
                        for p in e.get('per', []):
                            def pc(x):
                                return 'n/a (zero denominator)' if x is None else f'{100 * x:+.3f} %'
                            pd_ = (f"restore-base {p['restore_minus_base']:+.4f} ctl-base {p['ctl_minus_base']:+.4f} ctl-restore {p['ctl_minus_restore']:+.4f} %p"
                                   if 'restore_minus_base' in p else
                                   f"restore/base-1 {pc(p['restore_over_base_m1'])} ctl/base-1 {pc(p['ctl_over_base_m1'])} "
                                   f"restore/ctl-1 {pc(p['restore_over_ctl_m1'])}")
                            L.append(f"    {p['id']:22s} n {p['events']} (score changed {p['events_score_changed']}, rows {p['rows_with']} / {p['rows']}) "
                                     f"base {p['base']:.6g} restore {p['restore']:.6g} ctl {p['ctl']:.6g}  "
                                     f"mass {p['restore_score_mass']:.4g} cur restore {p['restore_current_rel']:.4g} ctl {sum(p['ctl_current_rel']) / 3:.4g} "
                                     f"applied n {p['ctl_applied_n_frac']} |d| {p['ctl_matched_abs_frac']}  {pd_}"
                                     + (f"  FLAGS {p['flags']}" if p['flags'] else ''))
            elif isinstance(c, dict) and 'verdict' not in c and 'R' not in c and 'all' not in c and all(isinstance(v, dict) for v in c.values()):
                for kk, cc in c.items():
                    L.append(cmpline(f'{k} r={kk}', cc))
            elif isinstance(c, dict):
                L.append(cmpline(k, c))
                for sub in ('per_dataset',):
                    for ds, cd in (c.get(sub) or {}).items():
                        L.append(cmpline(f'   {ds}', cd))
            else:
                L.append(f'  {k:30s} {c:.4f}')
    L.append('Study 2 MIT-BIH (A - B, %p)')
    for c, cc in o['study2_mitbih'].items():
        if c in ('between cells', 'stride-8 labels'):
            continue
        L.append(f' cell {c}')
        for k, v in cc.items():
            if k.startswith('dep '):
                L.append(f"  {k:30s} " + (f"drop {v['drop_pp_mean']:+.3f} %p  score_rel {v['score_rel_mean']:.4f}  attn_rel {v['attn_rel_mean']:.4f}  "
                                          f"mem_rel {v['mem_rel_mean']:.4f}" if 'rows' in v else v['verdict']))
            elif k == 'cost F vs D':
                L.append(f"  {k:30s} syops uJ F {v['F_syn_uJ']:.4f} D {v['D_syn_uJ']:.4f} (x {v['F_syn_uJ'] / v['D_syn_uJ']:.3f}); params F {v['F_params']} D {v['D_params']}")
            else:
                L.append(cmpline(k, v))
    L.append(' between cells')
    for k, v in o['study2_mitbih']['between cells'].items():
        L.append(cmpline(k, v))
    L.append(' stride-8 labels (8/8, 16/8, 24/8, 32/8 seed means)')
    for k, v in o['study2_mitbih']['stride-8 labels'].items():
        L.append(f"  {k:30s} " + (' '.join(f"{c} {v['means'][c]:+.4f}" for c in S8) + f"  largest at 8/8: {v['largest_at_8']}  "
                                   f"monotone: {v['monotone']}  8/8 mean > 0: {v['mean_8_positive']}" if 'means' in v else v['verdict']))
    return '\n'.join(L) + '\n'


def cert_text(D):
    """v4: the certification alone, without any value: counts per task, and the reasons of the other jobs with all digits masked."""
    L = []
    for t in ('mitbih', 'ett'):
        ids = [j['id'] for j in D.man['jobs'] if (j['task'] == 'mitbih') == (t == 'mitbih')]
        L.append(f'{t}: certified {sum(1 for i in ids if i in D.rec)} / {len(ids)}')
        L += [f'  {i}: ' + re.sub(r'\d', '#', str(D.bad.get(i, 'no DONE / FAILED record')))[:300] for i in ids if i not in D.rec]
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--sources', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--check_only', type=int, choices=[0, 1], default=0, help='1: blind certification only (nothing computed or written)')
    a = ap.parse_args()
    if a.check_only:
        print(cert_text(Data(a.manifest, a.sources)))
        return
    if not a.out:
        raise SystemExit('--out is required')
    os.makedirs(a.out, exist_ok=True)
    for x in ('summary.txt', 'decision.json'):
        if os.path.exists(os.path.join(a.out, x)):
            raise SystemExit(f'{a.out}/{x} exists')
    D = Data(a.manifest, a.sources)
    o = judge(D)
    with open(os.path.join(a.out, 'decision.json'), 'w') as fo:
        json.dump(o, fo, indent=1, allow_nan=False, default=str)
    t = text(o)
    with open(os.path.join(a.out, 'summary.txt'), 'w') as fo:
        fo.write(t)
    print(t)


if __name__ == '__main__':
    main()

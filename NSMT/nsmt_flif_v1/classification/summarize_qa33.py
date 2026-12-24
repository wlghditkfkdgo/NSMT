"""MODI 2026-12-24 (qa33 / E35; pre-registered in docs/MODI_PROJECT_LOG.md): the joint table of part A (hippocampus repetitions T_h 1 / 2)
over SHD and MIT-BIH. No new verdict: every entry is a registered label or reading of the two task judges
(summarize_qa33_shd.py, summarize_qa33_mitbih.py). The joint reading is never drawn from the decision files alone; this script
  1. re-runs both judges itself with every check on and the registered paths (code at --sha = tag = HEAD = BASE_SHA + the registered
     change; gates re-checked; every run folder; the weight list results/flif-v1-qa33-weights.sha256; SHD: the npz link
     dataset/shd/shd_bin10ms_1s.npz resolving to the read-only snapshot; MIT-BIH: --data = the read-only snapshot REG.MIT_DATA and
     --reeval = results/flif-v1-qa33-mitbih-reeval.json, the re-evaluation of the tested weights, Codex BV P1-1 / P1-3);
  2. requires both recomputed decisions to be registered readings of the registering commit (SHD 40 new rows / 40 run folders / 2 gate
     rows / npz sha256 = the snapshot; MIT-BIH 30 new rows / 32 run folders / 2 gate rows / data = the snapshot / a re-evaluation of 32
     runs; weight list 329 files, of them SHD 168 and MIT-BIH 160) and the decision files the judges wrote (--shd / --mitbih folders,
     decision.json) to equal the recomputation (whole json);
  3. writes the table of the per-task part-A labels (rep_label, th1_cost_label, th2_cost_label, split_label) with the A1 - A10 readings
     (A9 = F2 - F1, A10 = D2 - D1: readings only, Codex BV P2), and two registered joint entries (counts of registered task labels, not
     verdicts):
       th1_joint    tasks whose th1_cost_label is 'supported': 'both tasks' / 'one task (<name>)' / 'neither'
       split_joint  tasks whose split_label is 'supported': same wording
     each with the number of tasks 'supported' and the number 'withheld' (a result beginning with 'withheld') beside it, so that a
     'neither' that holds a withheld task says so (Codex BV K / joint); a not-supported task label counts as not supported; each task's
     result stands beside the entry. Never an equivalence, non-inferiority or cross-task generalisation claim; th2 and the other part
     labels (SHD B / C, MIT-BIH K) are shown by their results only, not combined;
  4. scores the pre-registered predictions (results/flif-v1-qa33-prereg/predictions_qa33.md, sha256 = REG.PRED_SHA, else STOP; the table
     is transcribed in PRED below) by the rules of Codex BV Q5, fixed here before any result:
       - verdict and range are scored separately (ranges inclusive at both ends); the verdict scored is the registered effective verdict
         (MIT-BIH: 'withheld' at a rounding boundary = not scored; SHD: exact counts, never withheld); a range is not scored when moving
         the mean by its rounding bound (MIT-BIH comparison 'bound', SHD 0) changes the hit;
       - PA5 per task (MIT-BIH A7, SHD A7);
       - PA6: four ratios of condition-mean syn energy (F1 / F4, D1 / D4, both tasks; energy_to_twin of the judges), each not scored when
         its two rounding corners disagree on the hit;
       - PA7: 'run' = part-A RESULT rows 40 / 40 (SHD and MIT-BIH F1 / F2 / D1 / D2 x 5 seeds); 'activity' = mean rho_hippo(T_h 1) <
         mean rho_hippo(T_h 4) for 2 tasks x F / D (not scored when |difference| <= 1e-6);
       - PK1: H1 verdict and range, and 'label' = MIT-BIH cost_label 'supported' (hit), a withheld cost label not scored;
       - PK2: H2 numeric (effective) verdict and range; a key_label withheld for low activity is noted beside, not a scoring change;
       - PK3: 'activity' = K_ms key activity 'pass' on every seed (both rho sources), 'low activity' = miss;
     the denominators (scored / not scored) are printed per category (verdict, range, label, run, activity); an incomplete batch is never
     scored (this script runs only on registered readings).
Outputs: <out>/joint.json and <out>/summary.md (default results/flif-v1-qa33/; an existing joint.json is never overwritten; the
registered output folder takes only the registered task folders).
usage (classification folder): python summarize_qa33.py --sha S --shd results/flif-v1-shd-qa33 --mitbih results/flif-v1-qa33-mitbih [--out O]
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa33_reg as REG  # noqa: E402
import summarize_qa33_mitbih as JM  # noqa: E402
import summarize_qa33_shd as JS  # noqa: E402

TASKS = ('SHD', 'MIT-BIH')
A_LABELS = ('rep_label', 'th1_cost_label', 'th2_cost_label', 'split_label')
A_CMP = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10')
LABELS = {'SHD': ('rep_label', 'th1_cost_label', 'th2_cost_label', 'split_label', 'bias_label', 'causal_label'),
          'MIT-BIH': ('rep_label', 'th1_cost_label', 'th2_cost_label', 'split_label', 'cost_label', 'key_label', 'reference_label')}
CMP = {'SHD': tuple(x[0] for x in REG.SHD_CMP + REG.CMP_AUX), 'MIT-BIH': tuple(x[0] for x in REG.MIT_CMP + REG.CMP_AUX)}
REG_OUT = os.path.join(HERE, 'results', REG.OUT_JOINT)
REG_IN = {'SHD': os.path.join(HERE, 'results', REG.OUT_SHD), 'MIT-BIH': os.path.join(HERE, 'results', REG.OUT_MIT)}
WL = os.path.join(HERE, 'results', REG.WEIGHTS)
REEVAL = os.path.join(HERE, 'results', REG.REEVAL)
N_SHD_FILES, N_MIT_FILES = 42 * len(REG.SHD_RUN_FILES), 32 * len(REG.MIT_RUN_FILES)      # 168 + 160 + the re-evaluation json = 329


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def norm(o):
    """the json form a judge writes (floats round-trip exactly)"""
    return json.loads(json.dumps(o, indent=1, default=str, allow_nan=False))


def shd_args(sha, weights=WL):
    """the registered SHD judge call (scripts/qa33_driver.sh), paths below the classification folder"""
    return ['--raw', os.path.join(HERE, 'results', REG.SHD_MAIN, 'raw.txt'), '--sha', sha, '--npz', JS.NPZ,
            '--log_root', os.path.join(HERE, 'log', REG.SHD_MAIN), '--gate_raw', os.path.join(HERE, 'results', REG.SHD_GATE, 'raw.txt'),
            '--ref', JS.REF, '--weights', weights]


def recompute(sha):
    """both judges re-run with every check on (registered paths); returns (SHD decision, MIT-BIH decision)"""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            s, _, _ = JS.build(JS.parse_args(shd_args(sha)))
            m, _ = JM.build(os.path.join(HERE, 'results'), sha, check_code=True, check_art=True, weights=WL, log=os.path.join(HERE, 'log'),
                            data=REG.MIT_DATA, reeval=REEVAL)
    except JS.Stop as e:
        stop(f'recomputation (SHD judge): {e}')
    except JM.Stop:                                   # the MIT-BIH judge prints 'STOP: <reason>' and exits with 1
        stop('recomputation (MIT-BIH judge): ' + ((buf.getvalue().strip().splitlines() or ['?'])[-1]))
    return s, m


def check_registered(s, m, sha):
    """both recomputed decisions are registered readings of the registering commit, with the registered counts and every label drawn"""
    for t, o in (('SHD', s), ('MIT-BIH', m)):
        if o.get('sha') != sha or o.get('task') != t or o.get('registered_reading') is not True:
            stop(f'{t}: not a registered reading of {sha} (sha {o.get("sha")}, task {o.get("task")}, registered {o.get("registered_reading")})')
        r = o.get('registration', {})
        if r.get('registered') is not True or r.get('tag') != REG.TAG or (r.get('weights') or {}).get('files') != REG.N_WEIGHTS:
            stop(f'{t}: registration fields {({k: v for k, v in r.items() if k != "gate"})}')
        if set(o.get('verdicts', {})) != set(CMP[t]) or set(o.get('readings', {})) != set(CMP[t]):
            stop(f'{t}: comparisons {sorted(o.get("verdicts", {}))} (want {list(CMP[t])})')
        lab = o.get('labels', {})
        if set(lab) != set(LABELS[t]) or any(not isinstance(v, dict) or str(v.get('result', '')).startswith('none') for v in lab.values()):
            stop(f'{t}: labels {sorted(lab)} are not the registered set or carry no registered result')
    rs, rm = s['registration'], m['registration']
    if not (rs.get('gate_passed') is True and (rs.get('gate') or {}).get('rows') == 2 and rs.get('rows') == 40 and rs.get('artifacts') == 40
            and str(rs.get('code_checked', '')).startswith(f'--sha {sha} = tag') and rs.get('npz_sha256') == REG.SHD_NPZ_SHA
            and (rs.get('weights') or {}).get('shd_files') == N_SHD_FILES):
        stop(f'SHD: not the registered counts ({ {k: v for k, v in rs.items() if k != "gate"} })')
    rv = rm.get('reeval') or {}
    if not (rm.get('code_checked') is True and rm.get('artifacts_checked') is True and rm.get('gate_rows') == 2 and rm.get('rows') == 30
            and rm.get('artifacts') == 32 and (rm.get('weights') or {}).get('mit_files') == N_MIT_FILES
            and rm.get('data') == dict(path=REG.MIT_DATA, csv_sha256=dict(REG.MIT_CSV_SHA), read_only=True)
            and rv.get('runs') == 32 and re.fullmatch(r'[0-9a-f]{64}', str(rv.get('sha256', ''))) is not None):
        stop(f'MIT-BIH: not the registered counts ({rm})')


def same_as_file(task, fresh, folder):
    """the decision file the judge wrote = the recomputation (whole json)"""
    p = os.path.join(folder, 'decision.json')
    if not os.path.isfile(p):
        stop(f'{task} decision file {p}: missing')
    filed = json.load(open(p))
    f = norm(fresh)
    if filed != f:
        bad = sorted(k for k in set(f) | set(filed) if f.get(k) != filed.get(k))
        stop(f'{task} decision file {p} differs from the recomputed decision in {bad[:6]}')


def joint_of(res, what):
    """res: task -> the task label's result; the registered joint wording for 'supported', with the supported and withheld counts beside
    (Codex BV: a 'neither' may hold withheld task labels)"""
    sup = [t for t in TASKS if res[t] == 'supported']
    wh = [t for t in TASKS if str(res[t]).startswith('withheld')]
    v = 'both tasks' if len(sup) == 2 else f'one task ({sup[0]})' if sup else 'neither'
    beside = '; '.join(f'{t} {res[t]}' for t in TASKS)
    return dict(result=v, supported=len(sup), withheld=len(wh), per_task=dict(res),
                text=(f'{what} supported in {v} (supported {len(sup)} / {len(TASKS)}, withheld {len(wh)} / {len(TASKS)}'
                      + (f": {', '.join(wh)}" if wh else '') + f') [{beside}] (a count of the registered task labels; no new verdict, no '
                      'equivalence or cross-task claim)'))


# ---------------------------------------------------------------- predictions (Codex BV Q5; fixed before any result)
PRED_PATH = os.path.join(HERE, REG.PRED_FILE)
NCD = 'no clear difference'
# the table of predictions_qa33.md: id -> [(task, comparison, expected verdict, inclusive mean range in %p)]
PRED_CMP = {
    'PA1': [('MIT-BIH', 'A1', NCD, ('-0.3', '0.8'))], 'PA2': [('SHD', 'A1', NCD, ('-1.5', '1.5'))],
    'PA3': [('MIT-BIH', 'A3', 'better', ('0.5', '2.0'))], 'PA4': [('SHD', 'A3', NCD, ('-1.5', '1.5'))],
    'PA5': [('MIT-BIH', 'A7', NCD, ('-0.5', '1.5')), ('SHD', 'A7', NCD, ('-2', '2'))],
    'PB1': [('SHD', 'B1', 'better', ('2', '6'))], 'PB2': [('SHD', 'B3', 'better', ('2', '7'))], 'PB3': [('SHD', 'B4', NCD, ('-1.5', '1.5'))],
    'PC1': [('SHD', 'C1', 'better', ('2', '6'))], 'PC2': [('SHD', 'C2', 'better', ('1.5', '6'))], 'PC3': [('SHD', 'C3', NCD, ('-2', '1'))],
    'PK1': [('MIT-BIH', 'H1', NCD, ('-0.5', '0.5'))], 'PK2': [('MIT-BIH', 'H2', NCD, ('-0.5', '0.5'))],
}
# PA6: ratios of condition-mean syn energy (energy_to_twin keys of both judges)
PRED_ENERGY = [('MIT-BIH', 'F1 / F4', ('0.30', '0.40')), ('MIT-BIH', 'D1 / D4', ('0.22', '0.32')),
               ('SHD', 'F1 / F4', ('0.30', '0.45')), ('SHD', 'D1 / D4', ('0.22', '0.32'))]
PART_A = ('F1', 'F2', 'D1', 'D2')
RHO_EPS = Fr(1, 10 ** 6)
CATS = ('verdict', 'range', 'label', 'run', 'activity')


def pred_file():
    """the predictions file is the registered one (sha256 = REG.PRED_SHA)"""
    try:
        b = open(PRED_PATH, 'rb').read()
    except OSError as e:
        stop(f'predictions file {REG.PRED_FILE}: {e}')
    h = hashlib.sha256(b).hexdigest()
    if h != REG.PRED_SHA:
        stop(f'predictions file {REG.PRED_FILE}: sha256 {h[:12]} is not the registered {REG.PRED_SHA[:12]}')
    return h


def _item(pid, cat, what, expected, observed, hits, note=''):
    """hits: the set of hit values over the rounding corners (one value = scored; two = not scored)"""
    res = 'not scored' if len(hits) != 1 else 'hit' if True in hits else 'miss'
    return dict(id=pid, category=cat, what=what, expected=expected, observed=observed, score=res, note=note)


def inside(x, lohi):
    lo, hi = Fr(lohi[0]), Fr(lohi[1])
    return lo <= x <= hi


def mean_fr(xs):
    return sum((Fr(x) for x in xs), Fr(0)) / len(xs)


def score(D):
    """the predictions scored on the two registered decisions D (task -> decision) by the rules in the docstring (item 4)"""
    out = []
    for pid, parts in PRED_CMP.items():
        for t, gid, ev, rg in parts:
            c = D[t]['comparisons'][gid]
            what = f'{t} {gid} {c["name"]}'
            v = D[t]['verdicts'][gid]
            out.append(_item(pid, 'verdict', what, ev, v, {True, False} if v == 'withheld' else {v == ev},
                             'effective verdict withheld (rounding boundary): not scored' if v == 'withheld' else ''))
            m = Fr(c['mean_exact'])
            b = Fr(str(c['bound'])) if t == 'MIT-BIH' else Fr(0)
            hs = {inside(m - b, rg), inside(m + b, rg)}
            out.append(_item(pid, 'range', what, f'[{rg[0]}, {rg[1]}] %p', f"{c['mean_d']:+.4f} %p", hs,
                             '' if len(hs) == 1 else f'a range end within the rounding bound {float(b):.1e}: not scored'))
            if pid == 'PK2':
                kl = D['MIT-BIH']['labels']['key_label']['result']
                if str(kl).startswith('withheld'):
                    out[-2]['note'] = f'key_label {kl} (scored on the numeric H2 verdict, Codex BV Q5)'
    for t, k, rg in PRED_ENERGY:
        r = D[t]['report_only']['energy_to_twin'][k]
        x = Fr(r['energy_exact'] if 'energy_exact' in r else r['energy_x_exact'])
        hs = {inside(x, rg)} | {inside(Fr(y), rg) for y in r['corners']}
        out.append(_item('PA6', 'range', f'{t} syn energy {k} (condition means)', f'{rg[0]} - {rg[1]}',
                         f"{float(x):.4f} (corners {r['corners'][0]:.4f} / {r['corners'][1]:.4f})", hs,
                         '' if len(hs) == 1 else 'the rounding corners disagree: not scored'))
    n = sum(len(D[t]['cells'][c]['acc_per_seed' if t == 'SHD' else 'f1_per_seed']) for t in TASKS for c in PART_A)
    out.append(_item('PA7', 'run', 'part-A RESULT rows (SHD + MIT-BIH, F1 / F2 / D1 / D2 x 5 seeds)', '40 / 40', f'{n} / 40', {n == 40}))
    for t in TASKS:
        for fam in ('F', 'D'):
            a, b = (mean_fr(D[t]['cells'][fam + h]['rho_hippo_per_seed']) for h in ('1', '4'))
            hs = {a < b} if abs(b - a) > RHO_EPS else {True, False}
            out.append(_item('PA7', 'activity', f'{t} mean rho_hippo {fam}1 < {fam}4', 'T_h 1 < T_h 4', f'{float(a):.6f} vs {float(b):.6f}', hs,
                             '' if len(hs) == 1 else f'|difference| <= {float(RHO_EPS):.0e}: not scored'))
    cl = D['MIT-BIH']['labels']['cost_label']['result']
    out.append(_item('PK1', 'label', 'MIT-BIH cost_label (H1)', 'supported', cl,
                     {True, False} if str(cl).startswith('withheld') else {cl == 'supported'},
                     'cost label withheld: not scored' if str(cl).startswith('withheld') else ''))
    ka = D['MIT-BIH']['kms_activity']
    out.append(_item('PK3', 'activity', f"MIT-BIH K_ms key-LIF activity (>= {REG.KEY_LIF_MIN}, every seed; {ka.get('sources')})", 'pass',
                     ka['result'], {ka['result'] == 'pass'} if ka['result'] in ('pass', 'low activity') else {True, False}))
    tot = {k: dict(hit=sum(i['score'] == 'hit' for i in out if i['category'] == k), miss=sum(i['score'] == 'miss' for i in out
                                                                                            if i['category'] == k),
                   not_scored=sum(i['score'] == 'not scored' for i in out if i['category'] == k)) for k in CATS}
    for v in tot.values():
        v['scored'] = v['hit'] + v['miss']
    return out, tot


def joint(s, m, sha):
    check_registered(s, m, sha)
    D = {'SHD': s, 'MIT-BIH': m}
    table = {t: {k: dict(result=D[t]['labels'][k]['result'], text=D[t]['labels'][k]['text']) for k in A_LABELS} for t in TASKS}
    th1 = joint_of({t: D[t]['labels']['th1_cost_label']['result'] for t in TASKS}, 'th1 cost label (T_h 1 cheaper without a clear loss)')
    spl = joint_of({t: D[t]['labels']['split_label']['result'] for t in TASKS}, "split label (F's gap over D larger at T_h 1, A7)")
    ph = pred_file()
    items, tot = score(D)
    o = dict(sha=sha, tag=REG.TAG, th1_joint=th1, split_joint=spl, a_labels=table,
             a_readings={t: {g: D[t]['readings'][g] for g in A_CMP} for t in TASKS},
             a_verdicts={t: {g: D[t]['verdicts'][g] for g in A_CMP} for t in TASKS},
             other_labels={t: {k: D[t]['labels'][k]['result'] for k in LABELS[t] if k not in A_LABELS} for t in TASKS},
             predictions=dict(file=REG.PRED_FILE, sha256=ph, rules='Codex BV Q5 (summarize_qa33.py docstring item 4)', items=items,
                              totals=tot),
             note='no new verdict; both judges re-run with every check on; decision files = the recomputation (whole json)')
    L = [f'# qa33 joint part-A table (sha {sha}; {REG.TAG}; both judges re-run with every check on)', '',
         f"- th1_joint: **{th1['result']}** — {th1['text']}", f"- split_joint: **{spl['result']}** — {spl['text']}", '',
         '| task | rep_label | th1_cost_label | th2_cost_label | split_label |', '|---|---|---|---|---|']
    L += [f"| {t} | " + ' | '.join(table[t][k]['result'] for k in A_LABELS) + ' |' for t in TASKS]
    L += ['', '| task | ' + ' | '.join(A_CMP) + ' |', '|---|' + '---|' * len(A_CMP)]
    L += [f"| {t} | " + ' | '.join(o['a_readings'][t][g] for g in A_CMP) + ' |' for t in TASKS]
    L += ['', 'Other part labels (shown, not combined): ' + '; '.join(
        f"{t}: " + ', '.join(f'{k} {v}' for k, v in o['other_labels'][t].items()) for t in TASKS), '',
          'Metric: SHD test accuracy (exact counts / 2,264), MIT-BIH last-epoch test macro-F1; readings per the task judges.']
    L += ['', f'## predictions ({REG.PRED_FILE}, sha256 {ph[:12]}; scored by the registered rules, Codex BV Q5)', '',
          'Denominators: ' + '; '.join(f"{k} {v['hit']} / {v['scored']} hit ({v['not_scored']} not scored)" for k, v in tot.items()), '',
          '| ID | category | comparison | expected | observed | score | note |', '|---|---|---|---|---|---|---|']
    L += [f"| {i['id']} | {i['category']} | {i['what']} | {i['expected']} | {i['observed']} | {i['score']} | {i['note']} |" for i in items]
    return o, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', required=True)
    ap.add_argument('--shd', required=True, help='the folder holding the SHD judge decision.json')
    ap.add_argument('--mitbih', required=True, help='the folder holding the MIT-BIH judge decision.json')
    ap.add_argument('--out', default=REG_OUT)
    a = ap.parse_args(argv)
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if os.path.exists(os.path.join(a.out, 'joint.json')):
        stop(f'{a.out} already holds a joint.json (an earlier reading is not overwritten)')
    if os.path.realpath(a.out) == os.path.realpath(REG_OUT):
        for t, p in (('SHD', a.shd), ('MIT-BIH', a.mitbih)):
            if os.path.realpath(p) != os.path.realpath(REG_IN[t]):
                stop(f'{t} folder {p}: the registered output folder takes the registered task folder {REG_IN[t]} only')
    s, m = recompute(a.sha)
    same_as_file('SHD', s, a.shd)
    same_as_file('MIT-BIH', m, a.mitbih)
    o, L = joint(s, m, a.sha)
    os.makedirs(a.out, exist_ok=True)
    json.dump(o, open(os.path.join(a.out, 'joint.json'), 'w'), indent=1, allow_nan=False)
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return o


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)

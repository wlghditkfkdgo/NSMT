"""MODI 2026-12-24 (qa35 / E37; to be pre-registered in docs/MODI_PROJECT_LOG.md): the joint label of the dendrite proposal stage 2
(the soma-free Neocortex S2; adapted from summarize_qa31.py). The label is never read from a decision file alone. This script
  1. requires --sha = the commit of the pre-registration tag (summarize_qa35_mitbih.TAG = summarize_qa35_shd.TAG);
  2. re-runs both judges itself with every check on: summarize_qa35_mitbih.build (code at --sha = the registered change, the gate, the
     gate + 10 run folders, the activity check) and summarize_qa35_shd.build (the gate re-checked, the 10 run folders, the SHD weight
     list, the activity check);
  3. requires both recomputed decisions to be registered readings and the decision files the judges wrote to equal the recomputation
     (whole json); the MIT-BIH weight list (written by the driver right after stage 2) to hold every weight file the MIT-BIH judge read
     with the same hash, every listed file unchanged; the MIT-BIH run-end list (hashed by the driver's pool right after each MIT-BIH run;
     Codex BX2-04) = that weight list line for line; the list of lists = exactly the three list files with their current sha256 (BX2-06);
  4. draws the label from the recomputed G1 = S2 - Q1 status / verdicts and the registered activity checks only: better -> shown, worse
     -> reversed, MIT-BIH 'withheld' -> withheld, no clear difference -> not shown; an S2 activity 'fail' in a task (a soma-free site
     outside [0.001, 0.5] in a seed) -> that task's input is 'withheld (activity)'. The adoption bars do not change the label, with one
     registered exception (Codex BX-07 / BX2-12): the MIT-BIH G1 status is 'withheld' when its verdict, bar A or bar B differs at any of the
     4 rounding corners, so a bar flip at the energy ratio 1.5 alone (an accuracy verdict stable at every corner) withholds the MIT-BIH input
     and so the joint label. An SHD bar withheld at the energy rounding never changes the label (the SHD accuracy verdict is exact); every
     SHD comparison with bar A or bar B 'withheld' is listed beside the label (from its comparison record, also when its reading is shown /
     reversed).
Registered rule on G1 = S2 - Q1 (the soma-free network with self-firing, resetting branches at every site vs Q1, the stage-1 network that
keeps the non-resetting branches and the soma and reads only the last site's 4 branch states into the query (the soma state sliced out);
the same parameter count and query projection form; the branch dynamics and reset, the 4 spike streams, per-branch BN and the soma
removal change together; Codex BX2-11):
  withheld       G1 withheld in either task (MIT-BIH rounding boundary, or S2 activity outside the bounds) -> no joint label
  not supported  G1 reversed (Q1 clearly better) in either task -> the soma-free network is not adopted on accuracy; the user decides
  supported      G1 shown in at least one task and not reversed in the other -> the soma-free network is clearly better than the
                 stage-1 readout in that task; the user decides whether to adopt it
  not shown      otherwise (no clear difference in both, bar-only readings included) -> no accuracy basis either way; stage 2 then
                 stands or falls on its stated reason (time + memory, qa35_efficiency.py, shown beside; not part of this label)
G2 (S2 - F) and G3 (S2 - S2q, graded vs spike query) and their labels are shown beside the label per task; they do not change it.
The time + memory labels (E1 S2 vs S2q primary, E2 S2 vs F, E3 S2 vs Q1 supporting; qa35_efficiency.py) are shown beside it when
--efficiency <results folder> is given: the one attempt the driver marked OFFICIAL (no earlier attempt marked, none after it), re-checked
and recomputed by qa35_efficiency.verify (Codex BX-03); they do not change it. The official efficiency reading itself is the EFF mode's
output (scripts/qa35_driver.sh eff: the attempt folder, its --verify pass, the OFFICIAL marker); this judge only shows it. Codex BX2-03 /
BX2-10: the folder must be this worktree's results folder; the marker must be complete ('sha <sha>', 'attempt <N>', 'verified <time>',
'end'); every earlier attempt must be a real folder and is reported with what it holds (measurement-log rows run / failed / not run,
worker files, its decision file's registered flag and problems, or 'interrupted before its decision file'), never with a label.
Codex BX3 (fixed before any result): only a missing path counts as absent when the attempts and markers are looked up; an attempt
folder, marker or file that cannot be listed / checked / read stops (BX3-02); --efficiency is read only in the registered worktree
RUNWT (physical path, BX3-05); earlier attempts are reported with the driver's stage and exit code (DRIVER_STATUS; '미확인' when the
driver left none), their logged numbers, the worker files without a log row and the training-process events (BX3-07); an official
attempt with a DRIVER_STATUS or events file is refused.
usage (classification folder): python summarize_qa35.py --mitbih M --shd S --shd-raw R --shd-gate-raw G --shd-weights WS --npz N
  --log_root L --mitbih-weights WM --mitbih-runend RE --weight-lists WL --sha SHA --out O [--cls results] [--efficiency results]
  (the driver's call has no --efficiency: the efficiency runs after training; the joint report with it = a second call with
  --efficiency results and a new --out; registration entry section 11)
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa35_mitbih as JM  # noqa: E402
import summarize_qa35_shd as JS  # noqa: E402

GS = ('G1', 'G2', 'G3')


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def norm(o):
    """the json form a judge writes (floats round-trip exactly)"""
    return json.loads(json.dumps(o, indent=1, default=str, allow_nan=False))


def g1_of(task, verdict, act):
    """the joint input from the recomputed G1 status (MIT-BIH: 'withheld' also when only bar A or bar B differs at a rounding corner;
    Codex BX-07 / BX2-12) or accuracy verdict (SHD) and the task's registered S2 activity check"""
    if not isinstance(act, dict) or act.get('S2', {}).get('result') not in ('pass', 'fail'):
        stop(f'{task}: no registered S2 activity check ({act})')
    if act['S2']['result'] == 'fail':
        return 'withheld (activity)'
    if verdict == 'better':
        return 'shown'
    if verdict == 'worse':
        return 'reversed'
    if verdict == 'no clear difference':
        return 'not shown'
    if verdict == 'withheld' and task == 'MIT-BIH':
        return 'withheld'
    stop(f'{task}: G1 verdict {verdict!r} is not a registered verdict')


def direction(rm, rs):
    if any(r.startswith('withheld') for r in (rm, rs)):
        return 'withheld', ('G1 is withheld in ' + ' and '.join(f'{t} ({r})' for t, r in (('MIT-BIH', rm), ('SHD', rs))
                                                               if r.startswith('withheld')) + ': no joint label is drawn')
    if 'reversed' in (rm, rs):
        return 'not supported', ('the soma-kept branch-state readout (Q1) was clearly better than the soma-free Neocortex (S2) in '
                                 + ' and '.join(t for t, r in (('MIT-BIH', rm), ('SHD', rs)) if r == 'reversed')
                                 + ' -> the soma-free network is not adopted on accuracy; the user decides')
    if 'shown' in (rm, rs):
        return 'supported', ('the soma-free Neocortex (S2) was clearly better than the soma-kept branch-state readout (Q1) in '
                             + ' and '.join(t for t, r in (('MIT-BIH', rm), ('SHD', rs)) if r == 'shown')
                             + ' and not reversed in the other task (several changes together, not a single-factor test); the user '
                               'decides whether to adopt it')
    return 'not shown', ('no clear accuracy difference between the soma-free Neocortex (S2) and the soma-kept branch-state readout (Q1) in '
                         'either task (not an equivalence) -> no accuracy basis either way; stage 2 stands or falls on its stated reason '
                         '(time + memory, measured separately); the user decides')


def check_registered(m, s, sha):
    """both recomputed decisions are registered readings of the registering commit"""
    rm, rs = m.get('registration', {}), s.get('registration', {})
    if m.get('sha') != sha or m.get('task') != 'MIT-BIH' or s.get('sha') != sha or s.get('task') != 'SHD':
        stop(f'sha / task: MIT-BIH {m.get("sha")} / {m.get("task")}, SHD {s.get("sha")} / {s.get("task")} (want {sha})')
    if not (rm.get('registered') is True and rm.get('code_checked') is True and rm.get('artifacts_checked') is True
            and rm.get('gate_rows') == 1 and rm.get('rows') == 10 and rm.get('artifacts') == 11 and rm.get('tag') == JM.TAG):
        stop(f'MIT-BIH: not a registered reading ({rm})')
    if not (rs.get('registered') is True and rs.get('gate_passed') is True and rs.get('rows') == 10 and rs.get('artifacts') == 10
            and s.get('registered_reading') is True and rs.get('tag') == JS.TAG and (rs.get('weights') or {}).get('files') == JS.NWEIGHTS):
        stop(f'SHD: not a registered reading ({ {k: v for k, v in rs.items() if k != "gate"} })')
    for t, o in (('MIT-BIH', m), ('SHD', s)):
        if set(o.get('verdicts', {})) != set(GS) or set(o.get('readings', {})) != set(GS):
            stop(f'{t}: verdicts / readings {o.get("verdicts")} / {o.get("readings")}')


def same_as_file(task, fresh, path):
    """the decision file the judge wrote = the recomputation (whole json)"""
    if not os.path.isfile(path):
        stop(f'{task} decision file {path}: missing')
    filed = json.load(open(path))
    f = norm(fresh)
    if filed != f:
        bad = sorted(k for k in set(f) | set(filed) if f.get(k) != filed.get(k))
        stop(f'{task} decision file {path} differs from the recomputed decision in {bad[:6]}')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# the files of every MIT-BIH run in the list the driver writes right after stage 2 (Codex BX-05 / BX-06: the weights and the 3 log CSV
# files the MIT-BIH judge reads); 11 runs (the gate + 10) x 5 = MW_N lines
MW_FILES = ('log/best_log_0.csv', 'log/final+result.csv', 'log/neuron_energy.csv', 'model_state/best+model.pt', 'model_state/config.pt')
MW_N = 11 * len(MW_FILES)


def check_weights(path, m):
    """the MIT-BIH list written right after stage 2 (sha256sum format, paths relative to the classification folder; Codex BX-06): exactly
    MW_N lines = the MW_FILES of each of the 11 run folders the MIT-BIH judge read (gate + 10 runs), nothing else; every listed file still
    has its hash; every weight file the judge read is listed with the hash it read -> (listed, read by the judge)"""
    if not path or not os.path.isfile(path):
        stop(f'MIT-BIH weight list {path}: missing')
    L = {}
    for i, ln in enumerate(open(path), 1):
        h, _, p = ln.rstrip('\n').partition('  ')
        if len(h) != 64 or any(c not in '0123456789abcdef' for c in h) or not p:
            stop(f'{path}:{i}: not a sha256sum line')
        rp = os.path.realpath(os.path.join(HERE, p))
        if rp in L:
            stop(f'{path}:{i}: {p} listed twice')
        L[rp] = h
    for rp, h in L.items():
        if not os.path.isfile(rp) or sha256(rp) != h:
            stop(f'{rp}: missing or its sha256 differs from the list written after stage 2')
    want = {os.path.realpath(os.path.join(d, 'model_state', 'best+model.pt')): h for d, h in m['weights_sha256'].items()}
    if len(want) != 11:
        stop(f'MIT-BIH judge read {len(want)} weight files (want 11)')
    exp = {os.path.realpath(os.path.join(d, f_)) for d in m['weights_sha256'] for f_ in MW_FILES}
    if set(L) != exp or len(L) != MW_N:
        stop(f'MIT-BIH weight list: {len(L)} files, not the {MW_N} = 11 judged runs x {MW_FILES} (only listed {sorted(set(L) - exp)[:2]}, '
             f'not listed {sorted(exp - set(L))[:2]})')
    bad = [p for p, h in want.items() if L.get(p) != h]
    if bad:
        stop(f'{len(bad)} weight files read by the MIT-BIH judge are not in the list with the same hash: {bad[:3]}')
    return len(L), len(want)


def read_list(path, what):
    """a sha256sum list (64 lower-case hex, two spaces, a path) -> [(hash, path)]"""
    if not path or not os.path.isfile(path):
        stop(f'{what} {path}: missing')
    L = []
    for i, ln in enumerate(open(path), 1):
        h, _, p = ln.rstrip('\n').partition('  ')
        if len(h) != 64 or any(c not in '0123456789abcdef' for c in h) or not p:
            stop(f'{path}:{i}: not a sha256sum line')
        L.append((h, p))
    return L


def check_runend(runend, weights):
    """Codex BX2-04: the MIT-BIH run-end list (each run's 5 judged files hashed by the driver's pool right after the run exited 0) = the
    MIT-BIH weight list written after stage 2, line for line as a set (MW_N lines, no path twice) -> the number of lines"""
    R, W = read_list(runend, 'MIT-BIH run-end list'), read_list(weights, 'MIT-BIH weight list')
    if len(R) != MW_N or len({p for _, p in R}) != MW_N or sorted(R) != sorted(W):
        stop(f'MIT-BIH run-end list {runend}: {len(R)} lines, not the {MW_N} lines of the weight list (only in the run-end list '
             f'{sorted(set(R) - set(W))[:2]}, only in the weight list {sorted(set(W) - set(R))[:2]})')
    return len(R)


def check_lists(path, lists):
    """Codex BX2-06: the list of lists the driver wrote after stage 2 = exactly one line per given list file (in this order, by name)
    with its current sha256"""
    L = read_list(path, 'list of lists')
    want = [(sha256(p), os.path.basename(p)) for p in lists]
    if L != want:
        stop(f'list of lists {path}: {[(h[:8], p) for h, p in L]} is not the three lists with their current hashes {[(h[:8], p) for h, p in want]}')
    return len(L)


EFF_PREFIX = 'flif-v1-qa35-eff-a'                               # the driver's attempt folders (scripts/qa35_driver.sh eff)


MARK_TIME = re.compile(r'verified \d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}')


def _lstat(p):
    """Codex BX3-02: None only when p does not exist (FileNotFoundError); any other error (permission, I/O, a file in the path) stops"""
    try:
        return os.lstat(p)
    except FileNotFoundError:
        return None
    except OSError as e:
        stop(f'{p}: cannot be checked ({e.strerror}); only a missing file counts as absent')


def _listdir(p):
    try:
        return sorted(os.listdir(p))
    except OSError as e:
        stop(f'{p}: cannot be listed ({e.strerror})')


def _read(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError as e:
        stop(f'{p}: cannot be read ({e.strerror})')


def _is_file(p):
    st = _lstat(p)
    return st is not None and stat.S_ISREG(st.st_mode)


def _real_dir(p):
    st = _lstat(p)
    return st is not None and stat.S_ISDIR(st.st_mode)


def _jsonl(p):
    rows, bad = [], 0
    for x in _read(p).splitlines():
        try:
            y = json.loads(x)
            rows.append(y if isinstance(y, dict) else {})
        except ValueError:
            bad += 1
    return rows, bad


def _vals(r):
    import qa35_efficiency as E
    return {k: r.get(k) for k in E.METRICS} if isinstance(r, dict) else None


def attempt_report(d):
    """Codex BX2-10 / BX3-07: what an earlier (not official) attempt holds, never a label: the driver's stage and exit code
    (DRIVER_STATUS, written by the driver when the attempt ends without the marker; '미확인' when it has none, e.g. a killed driver), the
    measurement-log rows (run with rc 0, failed, not run, unreadable) with their numbers, the worker files without a log row with theirs,
    the training-process events (BX3-01), the decision file's flags and problems, or why it has none. Every access is strict (BX3-02)"""
    import qa35_efficiency as E
    if not _real_dir(d):
        stop(f'{d}: not a real attempt folder')
    _listdir(d)
    r = dict(dir=os.path.relpath(d, HERE))
    sp_ = os.path.join(d, E.STATUS)
    if _is_file(sp_):
        kv = dict(x.split(' ', 1) for x in _read(sp_).splitlines() if ' ' in x)
        r['status'] = (dict(stage=kv['stage'], rc=kv['rc'], when=kv.get('when', '미확인'))
                       if set(kv) >= {'stage', 'rc'} and kv['rc'].isdigit() else '미확인 (DRIVER_STATUS unreadable)')
    else:
        r['status'] = '미확인 (no DRIVER_STATUS: the driver did not record how this attempt ended)'
    ml = os.path.join(d, 'measurements.jsonl')
    rows, bad = _jsonl(ml) if _is_file(ml) else ([], 0)
    r.update(log_rows=len(rows), log_unreadable=bad, run_ok=sum(x.get('run') is True and x.get('rc') == 0 for x in rows),
             failed=sum(x.get('run') is True and x.get('rc') != 0 for x in rows), not_run=sum(x.get('run') is False for x in rows))
    r['measurements'] = [dict(task=x.get('task'), model=x.get('model'), repeat=x.get('repeat'), run=x.get('run'), rc=x.get('rc'),
                              values=_vals(x.get('result'))) for x in rows]
    logged = {f"{x.get('task')}_{x.get('model')}_{x.get('repeat')}.json" for x in rows if isinstance(x.get('result'), dict)}
    wd = os.path.join(d, 'workers')
    wf = _listdir(wd) if _real_dir(wd) else []
    r['worker_files'] = len(wf)
    r['worker_only'] = []
    for f in wf:
        if f not in logged:
            try:
                y = json.loads(_read(os.path.join(wd, f)))
            except ValueError:
                y = None
            r['worker_only'].append(dict(file=f, values=_vals(y)))
    ev = os.path.join(d, E.EVENTS)
    r['events'] = ([dict(check=x.get('check'), task=x.get('task'), model=x.get('model'), repeat=x.get('repeat'), training=(x.get('training') or [])[:3])
                    for x in _jsonl(ev)[0]] if _is_file(ev) else [])
    p = os.path.join(d, E.OUT_NAME)
    o = None
    if _is_file(p):
        try:
            o = json.loads(_read(p))
        except ValueError:
            o = None
    if isinstance(o, dict):
        r['decision'] = dict(registered=o.get('registered'), code_checked=o.get('code_checked'), complete=o.get('complete'),
                             idle_checks_passed=o.get('idle_checks_passed'), registered_protocol=o.get('registered_protocol'),
                             consistency_problems=(o.get('consistency_problems') or [])[:3], errors=(o.get('errors') or [])[:3],
                             observed_ratios='ratios' in o)
        r['reason'] = 'decision written, not registered' if o.get('registered') is not True else 'registered measurement not made official'
    else:
        r['reason'] = 'decision file unreadable' if _is_file(p) else 'interrupted or stopped before its decision file'
    if isinstance(r['status'], dict):
        r['reason'] += f" (driver: stage {r['status']['stage']}, rc {r['status']['rc']})"
    else:
        r['reason'] += ' (driver stage: 미확인)'
    return r


def official_attempt(root, sha, own=True, runwt=None):
    """Codex BX-03: the official time + memory reading = the one attempt folder below root with the driver's OFFICIAL marker; no earlier
    attempt marked, no attempt after it; the attempt re-checked and its ratios / labels recomputed by qa35_efficiency.verify (from its
    measurement log; BX2-02) -> (attempt number, folder, the verified decision, the earlier attempts' reports). BX2-03 / BX2-10: root =
    this worktree's results folder (own); the marker = exactly 'sha <sha>', 'attempt <N>', 'verified <time>', 'end'; earlier attempts
    real folders (attempt_report). Codex BX3-05: own = also this judge's folder = the registered worktree RUNWT (physical path). BX3-02:
    only a missing path counts as absent; an attempt folder or marker that cannot be listed / checked stops"""
    import qa35_efficiency as E
    if own:
        want = os.path.realpath(os.path.join(runwt or E.RUNWT, 'nsmt_flif_v1', 'classification'))
        if os.path.realpath(HERE) != want:
            stop(f'{HERE}: not the registered worktree ({want}); the efficiency reading is made there only')
        if os.path.realpath(root) != os.path.realpath(os.path.join(HERE, 'results')):
            stop(f'{root}: not the results folder of this worktree (the one attempt root)')
    names = _listdir(root) if _lstat(root) is not None else []
    att = []
    for f in names:
        if f.startswith(EFF_PREFIX):
            n = f[len(EFF_PREFIX):]
            if not n.isdigit() or n != str(int(n)) or int(n) < 1:
                stop(f'{root}/{f}: not an attempt folder name ({EFF_PREFIX}<N>)')
            d = os.path.join(root, f)
            if not _real_dir(d):
                stop(f'{d}: not a real attempt folder')
            _listdir(d)                                       # readable (BX3-02)
            att.append((int(n), d, _lstat(os.path.join(d, E.OFFICIAL)) is not None))
    att.sort()
    if [n for n, _, _ in att] != list(range(1, len(att) + 1)):
        stop(f'{root}: attempt numbers {[n for n, _, _ in att]} (want 1 .. N without gaps)')
    off = [(n, d) for n, d, m in att if m]
    if len(off) != 1:
        stop(f'{root}: {len(off)} attempts with an {E.OFFICIAL} marker (want exactly 1)')
    n, d = off[0]
    if n != att[-1][0]:
        stop(f'{d}: attempts after the official one exist ({[x for x, _, _ in att if x > n]})')
    mk = os.path.join(d, E.OFFICIAL)
    if not _is_file(mk):
        stop(f'{mk}: not a marker file in a real attempt folder')
    ln = _read(mk).split('\n')
    if not (len(ln) == 5 and ln[0] == f'sha {sha}' and ln[1] == f'attempt {n}' and MARK_TIME.fullmatch(ln[2]) and ln[3] == 'end' and ln[4] == ''):
        stop(f'{mk}: not the complete marker of attempt {n}, sha {sha} ({ln[:4]})')
    if _lstat(os.path.join(d, E.STATUS)) is not None:
        stop(f'{d}/{E.STATUS}: the official attempt has a driver failure record')
    earlier = [attempt_report(x) for i, x, _ in att if i < n]
    try:
        o = E.verify(d, sha, code_check=False)           # the code at sha was checked by JM.build in main
    except E.Stop as e:
        stop(f'{d}: {e}')
    return n, d, o, earlier


def efficiency(root, sha, own=True, runwt=None):
    """the time + memory reading shown beside the label (never part of it): the official attempt, verified (official_attempt)"""
    n, d, o, earlier = official_attempt(root, sha, own, runwt)
    return dict(attempt=n, dir=os.path.relpath(d, HERE), labels=o['labels'], ratios=o['ratios'],
                earlier=[f'{EFF_PREFIX}{i}' for i in range(1, n)], earlier_reports=earlier)


def eff_lines(eff):
    """the efficiency table lines (E1 primary; 'time and memory both lower' only where both labels of a task and kind are 'lower')"""
    if not eff:
        return ['Time + memory (qa35_efficiency.py; beside the label, not part of it): not given']
    L = [f"Time + memory (qa35_efficiency.py, official attempt {eff['attempt']} = {eff['dir']}, verified; earlier attempts kept: "
         f"{', '.join(eff['earlier']) or 'none'}; beside the label, not part of it; E1 primary, E2 / E3 supporting):", '']
    fmt = lambda v: ('-' if v is None else ' / '.join(f'{v[k]:.6g}' if isinstance(v.get(k), (int, float)) else str(v.get(k))
                                                         for k in ('train_step_s', 'train_peak_bytes', 'infer_s', 'infer_peak_bytes')))
    for r in eff.get('earlier_reports', []):                                          # Codex BX2-10 / BX3-07: reported, never a label
        st = r['status'] if isinstance(r['status'], str) else f"stage {r['status']['stage']}, rc {r['status']['rc']}, {r['status']['when']}"
        L.append(f"- earlier attempt {r['dir']}: {r['reason']}; driver: {st}; measurement log {r['log_rows']} rows ({r['run_ok']} run, "
                 f"{r['failed']} failed, {r['not_run']} not run, {r['log_unreadable']} unreadable), {r['worker_files']} worker files"
                 + (f"; decision: registered {r['decision']['registered']}, complete {r['decision']['complete']}, idle "
                    f"{r['decision']['idle_checks_passed']}, problems {r['decision']['consistency_problems'] + r['decision']['errors']}"
                    if 'decision' in r else ''))
        for x in r.get('events', []):
            L.append(f"  - event: training process alive at the check {x['check']} ({x['task']} {x['model']} repeat {x['repeat']}): {x['training']}")
        for x in r.get('measurements', []):
            L.append(f"  - {x['task']} {x['model']} repeat {x['repeat']}: run {x['run']}, rc {x['rc']}; train s / train peak / infer s / "
                     f"infer peak = {fmt(x['values'])}")
        for x in r.get('worker_only', []):
            L.append(f"  - worker file without a log row {x['file']}: {fmt(x['values'])}")
    L += ['',
         '| comparison | task | train time | train peak | inference time | inference peak | both lower |', '|---|---|---|---|---|---|---|']
    for e, x, y in (('E1', 'S2', 'S2q'), ('E2', 'S2', 'F'), ('E3', 'S2', 'Q1')):
        for t in ('mitbih', 'shd'):
            lb = eff['labels'][e][t]
            both = [k for k, a_, b_ in (('training', 'train_step_s', 'train_peak_bytes'), ('inference', 'infer_s', 'infer_peak_bytes'))
                    if lb[a_] == 'lower' and lb[b_] == 'lower']
            L.append(f"| {e} {x} / {y} | {t} | {lb['train_step_s']} | {lb['train_peak_bytes']} | {lb['infer_s']} | {lb['infer_peak_bytes']} | "
                     f"{', '.join(both) or '-'} |")
    return L


def joint(m, s, sha, eff=None):
    """the label and the table from two recomputed registered decisions"""
    check_registered(m, s, sha)
    rm = g1_of('MIT-BIH', m['verdicts']['G1'], m.get('activity'))
    rs = g1_of('SHD', s['verdicts']['G1'], s.get('activity'))
    lab, txt = direction(rm, rs)
    act = {t: {k: x['activity'][k]['result'] for k in ('S2', 'S2q')} for t, x in (('MIT-BIH', m), ('SHD', s))}
    o = dict(sha=sha, label=lab, text=txt, g1_input={'MIT-BIH': rm, 'SHD': rs},
             verdicts={'MIT-BIH': m['verdicts'], 'SHD': s['verdicts']}, readings={'MIT-BIH': m['readings'], 'SHD': s['readings']},
             labels={'MIT-BIH': m['labels'], 'SHD': s['labels']}, activity=act,
             shd_bar_withheld=sorted(g for g, c in s['comparisons'].items() if 'withheld' in (c.get('bar'), c.get('bar_rev'))),
             mitbih_g1_rounding=m['comparisons']['G1'].get('rounding'), efficiency=eff)   # Codex BX2-12: from the comparison records
    L = [f'# qa35 joint label: dendrite proposal stage 2, the soma-free Neocortex (sha {sha}; both judges re-run with every check on)', '',
         f'**{lab}**: {txt}', '',
         'G1 input = the G1 = S2 - Q1 status (better -> shown, worse -> reversed, else not shown; MIT-BIH withheld when its verdict, bar A '
         'or bar B differs at a rounding corner: the one way a bar enters, Codex BX-07) and the S2 activity check (fail -> withheld). '
         f"MIT-BIH G1 rounding: {o['mitbih_g1_rounding']}.", '',
         '| task | G1 S2 - Q1 verdict (input) | G1 reading | G2 S2 - F reading | G3 S2 - S2q reading | activity S2 / S2q |',
         '|---|---|---|---|---|---|']
    for t, x, r_ in (('MIT-BIH', m, rm), ('SHD', s, rs)):
        r = x['readings']
        L.append(f"| {t} | {x['verdicts']['G1']} ({r_}) | {r['G1']} | {r['G2']} | {r['G3']} | {act[t]['S2']} / {act[t]['S2q']} |")
    L += ['', 'G2 and G3 are shown beside the label; they do not change it. SHD comparisons with an adoption bar withheld at the energy '
          'rounding (the accuracy verdict stands; from the comparison records): ' + (', '.join(o['shd_bar_withheld']) or 'none') + '.']
    L += [''] + eff_lines(eff)
    return o, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mitbih', required=True, help='the MIT-BIH decision json the judge wrote')
    ap.add_argument('--shd', required=True, help='the SHD decision.json the judge wrote')
    ap.add_argument('--shd-raw', dest='shd_raw', required=True)
    ap.add_argument('--shd-gate-raw', dest='shd_gate_raw', required=True)
    ap.add_argument('--shd-weights', dest='shd_weights', required=True)
    ap.add_argument('--shd-ref', dest='shd_ref', default=os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt'))
    ap.add_argument('--npz', required=True)
    ap.add_argument('--log_root', required=True)
    ap.add_argument('--mitbih-weights', dest='mitbih_weights', required=True)
    ap.add_argument('--mitbih-runend', dest='mitbih_runend', required=True, help='the run-end hashes of the MIT-BIH runs (Codex BX2-04)')
    ap.add_argument('--weight-lists', dest='weight_lists', required=True, help='the list of the three lists (Codex BX2-06)')
    ap.add_argument('--cls', default=os.path.join(HERE, 'results'))
    ap.add_argument('--efficiency', default=None, help='the results folder holding the EFF attempts (the official one is read and verified)')
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, 'joint.json')):
        stop(f'{a.out} already holds a joint.json (an earlier reading is not overwritten)')
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            tag = JM.tag_sha()
            if a.sha != tag:
                stop(f'--sha {a.sha} is not the pre-registration tag commit {tag}')
            m = JM.build(a.cls, a.sha, check_code=True, check_art=True)
            s, _, _ = JS.build(JS.parse_args(['--raw', a.shd_raw, '--sha', a.sha, '--npz', a.npz, '--log_root', a.log_root,
                                              '--gate_raw', a.shd_gate_raw, '--weights', a.shd_weights, '--ref', a.shd_ref,
                                              '--out', a.out]))
    except JS.Stop as e:
        stop(f'recomputation (SHD judge): {e}')
    except JM.Stop:                                   # the MIT-BIH judge prints 'STOP: <reason>' and exits with 1
        stop('recomputation (MIT-BIH judge): ' + ((buf.getvalue().strip().splitlines() or ['?'])[-1]))
    same_as_file('MIT-BIH', m, a.mitbih)
    same_as_file('SHD', s, a.shd)
    nl, nw = check_weights(a.mitbih_weights, m)
    nr = check_runend(a.mitbih_runend, a.mitbih_weights)
    nL = check_lists(a.weight_lists, [a.shd_weights, a.mitbih_weights, a.mitbih_runend])
    eff = efficiency(a.efficiency, a.sha) if a.efficiency else None
    o, L = joint(m, s, a.sha, eff)
    o['mitbih_weights_checked'] = dict(listed=nl, read_by_judge=nw, run_end=nr, lists=nL)
    L += ['', f'MIT-BIH weight files: {nl} listed after stage 2, all with their hash, = the {nr} run-end hashes; the {nw} the judge read '
          f'are among them; the list of lists holds the {nL} lists with their hashes; the SHD weight list is checked inside the SHD judge '
          f'({JS.NWEIGHTS} files).']
    os.makedirs(a.out, exist_ok=True)
    json.dump(o, open(os.path.join(a.out, 'joint.json'), 'w'), indent=1, allow_nan=False)
    open(os.path.join(a.out, 'joint_summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return o


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)

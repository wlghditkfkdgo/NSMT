#!/usr/bin/env bash
# MODI 2026-12-23 (qa31 / E33, qa31_driver.sh): command check of both runners, nothing trained. A fake python prints its arguments and
# fails.
#   k0a git diff BASE (the working tree, committed or not): every modified / deleted / renamed file is a registered training file
#       (summarize_qa31_mitbih.TRAIN_CHANGED) or a registration document (REG_DOCS, Codex BN P2-4); every added file is a registered
#       non-training file (NONTRAIN) or a text file under results / log / dataset / queues (an executable file there is refused)
#   k0b every legacy line gives the same python argv (after the tree / per-run folder prefixes) and the same stdout name through the
#       BASE runners (git archive of BASE, read only) and the current ones: run_mitbih4.sh = the MIT-BIH lines of the qa13, qa13tok0,
#       qa15, qa16, qa17, qa22, qa27 and qa29 driver queues + hand-written lines of the pop LIF family; run_shd_qa30.sh = the qa30 driver
#       queues + every qa30 condition x PE 0 / 1 x 5 seeds + EPOCHS=1 per condition. The 15 + 15 new lines (_q0 / _q1 / _q2, Q0 / Q1 /
#       Q2) are refused by the BASE runners ('bad cond') and accepted by the current ones
#   k0c the legacy lines are read by the BASE config.py and the current one into the same options apart from the added neo_qform =
#       'none', and the same run folder
#   k1  every qa31 queue line is read by the training parser without unknown options or conflicting repeats, and its effective options
#       equal the registered condition (MIT-BIH: summarize_qa31_mitbih.expect_cfg; SHD: summarize_qa31_shd.CFG_COMMON / CFG / CFG_DEFAULT
#       where the parser sets them); run tags = the judges' tags
#   k2  the queues are exactly the registered tables (stage 1: the 2 gate lines; stage 2: 15 SHD + 15 MIT-BIH lines); stdout names and
#       run tags distinct; STAGE=3 and an existing queue file are refused
#   k3  twins: every new line and its F twin (same seed; COND=rd_pop_lif_memd / COND=F) differ only in neo_qform (+ names)
#   kn  mutations of a real line are rejected; the runners refuse the suffixes on other models / wrong condition names; the parser
#       refuses a bad --neo_qform value
# usage (from NSMT/): BASE=<reference commit, default 8a95ef8fe> bash nsmt_flif_v1/classification/scripts/check_qa31_cmd.sh <scratch dir>
#   <scratch dir>: new or empty, outside any git checkout (a new mktemp folder inside it, removed at the end unless KEEP=1; nothing
#   else is removed). Run WITHOUT the conda LD_LIBRARY_PATH in the shell (bash's libtinfo warning would become the first output line).
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
SPA=${1:?scratch dir (new or empty, outside any git checkout)}
BASE=${BASE:-8a95ef8fe}
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { echo "BASE $BASE is not a commit"; exit 1; }
if [ -e "$SPA" ] || [ -L "$SPA" ]; then
  [ -d "$SPA" ] && [ ! -L "$SPA" ] || { echo "$SPA exists and is not a plain directory: refused"; exit 1; }
  [ -z "$(ls -A "$SPA")" ] || { echo "$SPA exists and is not empty: refused"; exit 1; }
else
  mkdir -p "$SPA" || exit 1
fi
SPA=$(cd "$SPA" && pwd -P)
git -C "$SPA" rev-parse --is-inside-work-tree >/dev/null 2>&1 && { echo "$SPA is inside a git checkout: refused"; exit 1; }
SP=$(mktemp -d "$SPA/qa31cmd.XXXXXX") || exit 1
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "kept $SP"; else case "$SP" in "$SPA"/qa31cmd.??????) rm -rf -- "$SP" ;; esac; fi; }
trap cleanup EXIT
mkdir -p "$SP/fakebin" "$SP/old" "$SP/oldtree"
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
CS=nsmt_flif_v1/classification/scripts; FS=nsmt_flif_v1/forecasting/scripts; RM=$CS/run_mitbih4.sh; RS=$CS/run_shd_qa30.sh
TOP=$(git rev-parse --show-toplevel) || exit 1
git show "$BASE:NSMT/nsmt_flif_v1/classification/config.py" > "$SP/old/config.py" || { echo "cannot read the base config.py"; exit 1; }
git -C "$TOP" archive "$BASE" NSMT/scripts NSMT/nsmt_flif_v1/classification/scripts NSMT/nsmt_flif_v1/forecasting/scripts | tar -x -C "$SP/oldtree" \
  || { echo "cannot extract the BASE runners"; exit 1; }
git diff --name-status "$BASE" -- . > "$SP/diff.txt" || { echo "git diff failed"; exit 1; }
git ls-files --others --exclude-standard -- . | grep -vE '/(results|log|dataset|queues)(/|$)' > "$SP/untracked.txt"
git ls-files --others --exclude-standard -- . | grep -E '/(results|log|queues)/' | grep -vE '/log/[^ ]*\.stdout$' > "$SP/untracked_all.txt"
# legacy lines
: > "$SP/legacy_m.txt"
for x in qa13:2 qa13tok0:2 qa15:1 qa15:2 qa16:1 qa16:2 qa17:1 qa17:2 qa22:1 qa22:2 qa27:1 qa27:2 qa29:1 qa29:2; do d=${x%%:*}; st=${x##*:}
  QONLY=$SP/l_${d}_${st}.txt STAGE=$st bash $FS/${d}_driver.sh >/dev/null 2>&1 || { echo "cannot write the $d stage $st queue"; exit 1; }
  grep -E "run_mitbih4.sh" "$SP/l_${d}_${st}.txt" >> "$SP/legacy_m.txt"; done
for c in rd_pop_lif_memd rd_pop_lif_memd_lf rd_pop_lif_memd_lfnml rd_pop_lif_memd_npos rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf \
         rd_pop_lif_memd_ntrep rd_pop_lif_memd_nqu rd_pop_lif_memd_nmlcal rd_pop_lif_spk rd_pop_lif_spk_nqk nsmt4q_pop_lif_msn_sde \
         spkall_lif rd_pop_lif_memr rd_pop_lif_spkd rd_lif_spk rd_pop_lif_memd_mtqm rd_pop_lif_memd_mtqs; do
  echo "COND=$c SUITE=x bash $RM 42"; done >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd PE=1 SUITE=x bash $RM 7" >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd EPOCHS=1 SUITE=x bash $RM 42" >> "$SP/legacy_m.txt"
: > "$SP/legacy_s.txt"
for st in 1 2; do QONLY=$SP/l_qa30_$st.txt STAGE=$st bash $CS/qa30_shd_driver.sh >/dev/null 2>&1 || { echo "cannot write the qa30 stage $st queue"; exit 1; }
  cat "$SP/l_qa30_$st.txt" >> "$SP/legacy_s.txt"; done
for pe in 0 1; do for c in F M S P L D; do for s in 42 7 2026 123 1024; do echo "COND=$c PE=$pe SUITE=chk bash $RS $s"; done; done; done >> "$SP/legacy_s.txt"
for c in F M S P L D; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; done >> "$SP/legacy_s.txt"
# qa31 queues
for st in 1 2; do QONLY=$SP/q$st.txt STAGE=$st bash $CS/qa31_driver.sh || { echo "driver QONLY stage $st failed"; exit 1; }; done
: > "$SP/qref.txt"
( QONLY=$SP/r3.q STAGE=3 bash $CS/qa31_driver.sh ) > "$SP/r3.out" 2>&1; echo "stage3|$?|$( [ -e "$SP/r3.q" ] && echo FILE || echo NOFILE)" >> "$SP/qref.txt"
cp "$SP/q1.txt" "$SP/rx.q"; ( QONLY=$SP/rx.q STAGE=1 bash $CS/qa31_driver.sh ) > "$SP/rx.out" 2>&1
echo "exists|$?|$(cmp -s "$SP/q1.txt" "$SP/rx.q" && echo SAME || echo CHANGED)" >> "$SP/qref.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; NSMT=$PWD
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended (the runner's 2nd argument)
  local tag=$1 which=$2; shift 2; local d=$SP/run_$which/$tag; mkdir -p "$d/res" "$d/log"
  if [ "$which" = old ]; then ( cd "$SP/oldtree/NSMT" && export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  else ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1; fi
  local rc=$?
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$which:$tag|$rc|$n|$(head -1 "$d/runner.out" | cut -c1-80 | tr '|' '/')|$a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "LM$j" new "$l"; run "LM$j" old "$l"; done < "$SP/legacy_m.txt"
j=0; while read -r l; do j=$((j+1)); run "LS$j" new "$l"; run "LS$j" old "$l"; done < "$SP/legacy_s.txt"
for st in 1 2; do j=0; while read -r l; do j=$((j+1)); run "Q${st}_$j" new "$l"; run "Q${st}_$j" old "$l"
  c=$(sed -E 's/.*COND=([^ ]+).*/\1/' <<<"$l")
  case $c in
    rd_pop_lif_memd_q?) run "T${st}_$j" new "${l/COND=$c /COND=rd_pop_lif_memd }" ;;
    Q?) run "T${st}_$j" new "${l/COND=$c /COND=F }" ;;
  esac
done < "$SP/q$st.txt"; done
n=0
for c in rd_pop_lif_spk_q0 rd_pop_lif_spk_q1 rd_lif_memd_q1 rd_flif_memd_q2 rd_pop_lif_mem_q0 rd_pop_lif_memr_q1 rd_pop_lif_spkd_q1 \
         rd_pop_lif_memd_nml_q1 rd_pop_lif_memd_q1_nml rd_pop_lif_memd_lf_q1 rd_pop_lif_memd_q1_lf rd_pop_lif_memd_q3 rd_pop_lif_memd_q \
         rd_pop_lif_memd_q01 spkall_lif_q1 nsmt4q_pop_lif_msn_sde_q1 rd_dh_memd_q1 rd_pop_lif_memd_nqk_q1; do
  n=$((n+1)); run "XM$n" new "COND=$c SUITE=x bash $RM 42"; done
for c in Q3 Q q1 Qs QQ1 "Q1 " "F Q1"; do n=$((n+1)); run "XS$n" new "COND='$c' SUITE=x bash $RS 42"; done
# Codex BN P3-5: Q0 / Q1 / Q2 without their own suite, with a stored qa30 suite, or with a RES / LOG override
for e in "COND=Q1" "COND=Q2 SUITE=flif-v1-shd-qa30" "COND=Q0 SUITE=flif-v1-shd-qa30-smoke"; do n=$((n+1)); run "XS$n" new "$e bash $RS 42"; done
for e in "COND=Q1 SUITE=x RES=$SP/s/results/flif-v1-shd-qa30" "COND=Q2 SUITE=x LOG=$SP/s/log/flif-v1-shd-qa30-smoke/"; do   # RES / LOG set
  n=$((n+1)); d=$SP/run_new/XS$n; mkdir -p "$d"                                                                        # after run()'s own
  ( eval "$e bash $RS 42 0" ) > "$d/runner.out" 2>&1; rc=$?
  echo "new:XS$n|$rc|NONE|$(head -1 "$d/runner.out" | cut -c1-80 | tr '|' '/')|$(grep -h '^ARGV' "$SP"/s/*/*/*.stdout 2>/dev/null | head -1)" >> "$SP/argv.txt"
done
echo "$n" > "$SP/nreject.txt"
cd "$SP" && LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
  "$RP" -B - "$SP" "$CLSDIR" "$NSMT" <<'EOF'
import argparse, contextlib, importlib.util, io, os, re, sys
sp, clsdir, nsmt = sys.argv[1:4]
sys.path.insert(0, clsdir)
import config as NEW                    # the training parser (current)
spec = importlib.util.spec_from_file_location('config_old', f'{sp}/old/config.py'); OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
import summarize_qa31_mitbih as JM
import summarize_qa31_shd as JS
CNT, FAIL, BY = [0, 0], [], {}
def ok(n, c, m=''):
    CNT[0 if c else 1] += 1
    k = n.split()[0]; BY.setdefault(k, [0, 0])[0 if c else 1] += 1
    if not c:
        FAIL.append(n); print('FAIL', n, m)
T = {}
for ln in open(f'{sp}/argv.txt'):
    t, rc, n, m, a = ln.rstrip('\n').split('|', 4)
    T[t] = dict(rc=rc, name=n, msg=m, argv=a)
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
LMl, LSl, Q1, Q2 = rd('legacy_m.txt'), rd('legacy_s.txt'), rd('q1.txt'), rd('q2.txt')
def norm(t, which):
    a = T[f'{which}:{t}']['argv']
    for p in (f'{sp}/run_{which}/{t}/', f'{sp}/oldtree/NSMT/', nsmt + '/'):
        a = a.replace(p, '<P>/')
    return a
def same(t):
    a, b = T[f'new:{t}'], T[f'old:{t}']
    return a['argv'] != '' and norm(t, 'new') == norm(t, 'old') and a['name'] == b['name'] and a['name'] != 'NONE' and a['rc'] == b['rc']
# ---------------- k0a
mod, added = [], []
for ln in open(f'{sp}/diff.txt'):
    st, *paths = ln.rstrip('\n').split('\t')
    (added if st == 'A' else mod).append((st, paths))
mp = [p for st, ps in mod for p in ps if p not in JM.REG_DOCS]             # Codex BN P2-4: the registration documents
ok('k0a modified / deleted / renamed files are registered training files', all(p in JM.TRAIN_CHANGED for p in mp), str(mp))
ok('k0a every registered training file is modified', set(mp) == JM.TRAIN_CHANGED, str(sorted(JM.TRAIN_CHANGED - set(mp))))
top_rel = os.path.relpath(nsmt, os.path.dirname(nsmt))          # 'NSMT'
unt = ['NSMT/' + x if not x.startswith('NSMT/') else x for x in rd('untracked.txt')]
adds = [p for st, ps in added for p in ps] + unt
ok('k0a added files are registered non-training files', all(p in JM.NONTRAIN for p in adds), str([p for p in adds if p not in JM.NONTRAIN]))
exe = [p for p in rd('untracked_all.txt') if p.endswith(JM.EXEC)]
ok('k0a no executable file below results / log / dataset / queues (Codex BN P2-4)', exe == [], str(exe[:4]))
ok('k0a the same rule as the judge: outside_change of the added / modified code paths is empty',
   JM.outside_change([p for p in mp + adds if p.startswith(('NSMT/nsmt_flif_v1/', 'NSMT/scripts/'))]) == [], '')
ok('k0a every registered non-training file exists', all(os.path.isfile(os.path.join(os.path.dirname(nsmt), p)) for p in JM.NONTRAIN),
   str([p for p in JM.NONTRAIN if not os.path.isfile(os.path.join(os.path.dirname(nsmt), p))]))
# ---------------- k0b
for j, l in enumerate(LMl, 1):
    ok(f'k0b MIT-BIH legacy line {j}: BASE runner = current runner', same(f'LM{j}'), l)
for j, l in enumerate(LSl, 1):
    ok(f'k0b SHD legacy line {j}: BASE runner = current runner', same(f'LS{j}'), l)
NLM = 63 + 9 + 7 + 93 + 4 + 30 + 1 + 15 + 1 + 17 + 1 + 5 + 1 + 10 + 20
ok(f'k0b legacy line counts: MIT-BIH {NLM}, SHD 2 + 30 + 60 + 6', (len(LMl), len(LSl)) == (NLM, 98), f'{len(LMl)} / {len(LSl)}')
for st, Q in ((1, Q1), (2, Q2)):
    for j, l in enumerate(Q, 1):
        t = f'Q{st}_{j}'
        if re.search(r'COND=(rd_pop_lif_memd_q[012]|Q[012]) ', l):
            ok(f'k0b {t}: refused by the BASE runner (bad cond), accepted by the current one',
               T[f'old:{t}']['argv'] == '' and T[f'old:{t}']['msg'].startswith('bad cond') and T[f'new:{t}']['argv'] != '', l)
        else:
            ok(f'k0b {t} (gate line): BASE runner = current runner', same(t), l)
# ---------------- k0c / k1 parsing
_orig = argparse.ArgumentParser.parse_args
CAP = {}
def _cap(self, args=None, namespace=None):
    CAP['p'] = self
    return _orig(self, args, namespace)
argparse.ArgumentParser.parse_args = _cap
class Bad(Exception):
    pass
def opts(a, mod=NEW, strict=True):
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    argv = t[i + 1:]
    old = sys.argv
    sys.argv = [os.path.basename(t[i])] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ns = mod.parse_arguments()
            c = mod.Config(); c.set_args(ns)
    except SystemExit as e:
        raise Bad(f'parse error {e}')
    finally:
        sys.argv = old
    acts = CAP['p']._option_string_actions
    isopt = lambda x: x.startswith('-') and not re.fullmatch(r'-\d.*', x)
    seen = {}
    for k, x in enumerate(argv):
        if isopt(x) and x in acts:
            d = acts[x].dest
            j = k + 1
            while j < len(argv) and not isopt(argv[j]):
                j += 1
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    val = getattr(CAP['p'].parse_known_args([x] + argv[k + 1:j])[0], d)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            if strict and d in seen and seen[d][1] != val:
                raise Bad(f'{d} given twice with different values ({seen[d][0]} {seen[d][1]}, {x} {val})')
            seen.setdefault(d, (x, val))
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    return vars(ns), c.save_result_path
def safe(a, mod=NEW, strict=True):
    try:
        return opts(a, mod, strict), None
    except Bad as e:
        return (None, None), str(e)
def nrun(a):
    return re.sub(r'/run_(new|old)/[A-Z0-9_]+/', '/<RUN>/', a)
for pre, Ls in (('LM', LMl), ('LS', LSl)):
    for j, l in enumerate(Ls, 1):
        a = T[f'new:{pre}{j}']['argv']
        (qn, pn), en = safe(a, NEW, False)   # legacy lines repeat --patch_size by design (the runner's later value wins)
        (qo, po), eo = safe(a, OLD, False)
        d = {k for k in set(qn or {}) | set(qo or {}) if (qn or {}).get(k, '<absent>') != (qo or {}).get(k, '<absent>')}
        ok(f'k0c {pre}{j}: BASE parser = current parser apart from neo_qform = none, same run folder', qn is not None and qo is not None
           and d == {'neo_qform'} and qn['neo_qform'] == 'none' and 'neo_qform' not in qo and nrun(pn) == nrun(po), f'{l} {en or eo or sorted(d)}')
def env(l):
    e = dict(x.split('=', 1) for x in l.split() if re.fullmatch(r'[A-Z]+=\S+', x))
    return e, l.split()[-1]
def same_v(g, v):
    return type(g) is type(v) and g == v
seen, tags = {}, set()
for st, Q in ((1, Q1), (2, Q2)):
    for j, l in enumerate(Q, 1):
        t = f'Q{st}_{j}'
        e, s = env(l)
        (q, _), eq_ = safe(T[f'new:{t}']['argv'])
        extra = sorted(k for k in e if k not in ('COND', 'SUITE', 'EPOCHS'))
        ok(f'k1 {t} parsed by the training parser, no conflicting repeat, no extra runner option', q is not None and not extra, f'{l} {eq_ or extra}')
        if q is None:
            continue
        if 'run_mitbih4.sh' in l:
            x = JM.sp(e['COND'])
            w = JM.expect_cfg(x, s)
            bad = {k: (q[k], v) for k, v in w.items() if k in q and not JM.same(q[k], v)}
            miss = [k for k in w if k not in q and k not in ('neo_linrec',)]
            ok(f'k1 {t} effective options = the registered MIT-BIH condition', not bad and not miss and 'EPOCHS' not in e, f'{l} {bad} {miss}')
            ok(f'k1 {t} run tag = the judge tag', q.get('tag') == [JM.tag_of(x), f'seed{s}'], str(q.get('tag')))
            key = ('MITBIH', e['SUITE'], e['COND'], s)
        else:
            c = e['COND']
            w = dict(JS.CFG_COMMON, **(JS.CFG[c] if c in JS.CFG else dict(JS.CFG_NEO, neo_qform='none')), seed=int(s), **JS.CFG_DEFAULT)
            ep = int(e.get('EPOCHS', '50'))
            w['epoch'] = ep
            for k in ('num_classes', 'num_channels', 'seq_len', 'cond'):   # set by train_shd_qa30.py after parsing
                w.pop(k, None)
            bad = {k: (q[k], v) for k, v in w.items() if k in q and not (same_v(q[k], v) or (type(v) is float and q[k] == v))}
            core = ('neo_qform', 'neo_linrec', 'neo_readout', 'hippo_xattn_mode', 'embed_dim', 'lr', 'epoch', 'ssa_pe', 'batch_size')
            ok(f'k1 {t} effective options = the registered SHD condition', not bad and all(k in q for k in core), f'{l} {bad}')
            ok(f'k1 {t} run tag', q.get('tag') == [f'{c}_pe0', f'seed{s}'], str(q.get('tag')))
            ok(f'k1 {t} epochs: gate 1, main 50', ep == (1 if st == 1 else 50))
            key = ('SHD', e['SUITE'], c, s)
        ok(f'k2 {t} not repeated', key not in seen, l)
        seen[key] = T[f'new:{t}']['name']
        tags.add((key[0], key[1], tuple(q.get('tag') or ())))
want = {('MITBIH', JM.GM, JM.POP, '42'), ('SHD', 'flif-v1-shd-qa31-gate', 'F', '42')}
want |= {('MITBIH', JM.ST, c, s) for c in (JM.Q0C, JM.Q1C, JM.Q2C) for s in JM.S5}
want |= {('SHD', 'flif-v1-shd-qa31', c, s) for c in JS.NEWC for s in JS.SEEDS}
ok('k2 queues: 2 + 30 lines', (len(Q1), len(Q2)) == (2, 30), f'{len(Q1)} / {len(Q2)}')
ok('k2 queue = the registered table (task x suite x condition x seed)', set(seen) == want,
   f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
ok('k2 stage 2: the 15 SHD lines first', all('run_shd_qa30.sh' in l for l in Q2[:15]) and all('run_mitbih4.sh' in l for l in Q2[15:]))
names = [(k[0], k[1], v) for k, v in seen.items()]
ok('k2 distinct stdout names within a suite', len(set(names)) == len(names) and all(v != 'NONE' for *_, v in names))
ok('k2 distinct run tags within a suite', len(tags) == len(seen))
qr = {x.split('|')[0]: x.strip().split('|')[1:] for x in open(f'{sp}/qref.txt')}
ok('k2 STAGE=3 refused, no queue file', qr['stage3'][0] != '0' and qr['stage3'][1] == 'NOFILE', str(qr['stage3']))
ok('k2 an existing queue file is refused and kept', qr['exists'][0] != '0' and qr['exists'][1] == 'SAME', str(qr['exists']))
# ---------------- k3 twins
NAMEOPT = {'tag', 'log_dir'}
for j, l in enumerate(Q2, 1):
    t = f'Q2_{j}'
    (q, _), _ = safe(T[f'new:{t}']['argv'])
    (b, _), eb = safe(T[f'new:T2_{j}']['argv'])
    d = {k for k in set(q or {}) | set(b or {}) if (q or {}).get(k) != (b or {}).get(k)}
    ok(f'k3 {t} vs its F twin: only neo_qform (+ names)', q is not None and b is not None and d - NAMEOPT == {'neo_qform'}
       and b['neo_qform'] == 'none' and q['neo_qform'] in ('soma_proj', 'branch_proj', 'branch_proj_lif'), f'{sorted(d)} {eb}')
# ---------------- kn
a1 = T['new:Q2_17']['argv']; e1, s1 = env(Q2[16]); x1 = JM.sp(e1['COND'])
def rejected(a):
    (q, _), e = safe(a)
    if q is None:
        return True
    w = JM.expect_cfg(x1, s1)
    return any(k in q and not JM.same(q[k], v) for k, v in w.items())
ok('kn the unmutated MIT-BIH line passes', 'run_mitbih4.sh' in Q2[16] and not rejected(a1), a1[:80])
for name, m in (('-e 1', a1.replace(' -e 30 ', ' -e 1 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')),
                ('--neo_qform branch_proj_lif', re.sub(r'--neo_qform \S+', '--neo_qform branch_proj_lif', a1)
                 if 'branch_proj_lif' not in a1 else re.sub(r'--neo_qform \S+', '--neo_qform branch_proj', a1)),
                ('--neo_qform none', re.sub(r'--neo_qform \S+', '--neo_qform none', a1)),
                ('--neo_readout spike added', a1 + ' --neo_readout spike'), ('--ssa_pe 0 removed', a1.replace(' --ssa_pe 0', '')),
                ('--neo_memoryless added', a1 + ' --neo_memoryless'), ('--neo_late_fuse 1 added', a1 + ' --neo_late_fuse 1'),
                ('--neo_linrec 1 added', a1 + ' --neo_linrec 1'), ('conflict --neo_qform twice', a1 + ' --neo_qform none'),
                ('--patch_size 16 added', a1 + ' --patch_size 16'), ('--seed 1', re.sub(r'--seed \d+', '--seed 1', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
(q, _), e = safe(re.sub(r'--neo_qform \S+', '--neo_qform branch', a1))
ok('kn the parser refuses --neo_qform branch', q is None and 'parse error' in (e or ''), str(e))
nx = int(open(f'{sp}/nreject.txt').read())
for k in range(1, nx + 1):
    t = next(x for x in (f'new:XM{k}', f'new:XS{k}') if x in T)
    ok(f'kn runner refuses {t} ({T[t]["msg"][:60]})', T[t]['argv'] == '' and T[t]['msg'] != '' and not T[t]['msg'].startswith('ARGV'), T[t]['msg'])
print(' '.join(f'{k} {v[0]}' for k, v in sorted(BY.items())))
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not FAIL else f'FAILED {len(FAIL)}')
sys.exit(1 if FAIL else 0)
EOF

#!/usr/bin/env bash
# MODI 2026-12-24 (qa32 / E34, qa32_driver.sh): command check of the SHD runner (and the shared parser), nothing trained. A fake python
# prints its arguments and fails.
#   k0a git diff BASE (the working tree, committed or not): every modified / deleted / renamed file is a registered training file
#       (summarize_qa32_shd.TRAIN_CHANGED) or a registration document (REG_DOCS); every added file is a registered non-training file
#       (NONTRAIN) or a text file under results / log / dataset / queues (an executable file there is refused)
#   k0b every legacy line gives the same python argv (after the tree / per-run folder prefixes) and the same stdout name through the
#       BASE runners (git archive of BASE, read only) and the current ones: run_shd_qa30.sh = the qa30 and qa31 driver SHD queues + every
#       qa30 / qa31 condition x PE 0 / 1 x 5 seeds + EPOCHS=1 per condition; run_mitbih4.sh (not changed) = the MIT-BIH lines of the
#       qa13 ... qa29 driver queues, the qa31 driver queues and hand-written lines of the pop LIF family. The 10 new lines (Km / Kms)
#       are refused by the BASE runner ('bad cond') and accepted by the current one; the gate line is the same through both
#   k0c the legacy lines are read by the BASE config.py and the current one into the same options apart from the added neo_key_mem =
#       'none', and the same run folder
#   k1  every qa32 queue line is read by the training parser without unknown options or conflicting repeats, and its effective options
#       equal the registered condition (summarize_qa32_shd.CFG_COMMON / CFG / CFG_DEFAULT where the parser sets them); run tags
#   k2  the queues are exactly the registered tables (stage 1: the gate line; stage 2: 10 SHD lines); stdout names and run tags
#       distinct; STAGE=3 and an existing queue file are refused
#   k3  twins: every new line and its F twin (same seed and suite; COND=F) differ only in neo_key_mem (+ names)
#   kn  mutations of a real line are rejected; the runner refuses other condition names, Km / Kms without their own suite or with a
#       stored suite / RES / LOG; the parser refuses a bad --neo_key_mem value
# usage (from NSMT/): BASE=<reference commit, default f8baf6425> bash nsmt_flif_v1/classification/scripts/check_qa32_cmd.sh <scratch dir>
#   <scratch dir>: new or empty, outside any git checkout (a new mktemp folder inside it, removed at the end unless KEEP=1; nothing
#   else is removed). Run WITHOUT the conda LD_LIBRARY_PATH in the shell (bash's libtinfo warning would become the first output line).
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
SPA=${1:?scratch dir (new or empty, outside any git checkout)}
BASE=${BASE:-f8baf6425}
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { echo "BASE $BASE is not a commit"; exit 1; }
if [ -e "$SPA" ] || [ -L "$SPA" ]; then
  [ -d "$SPA" ] && [ ! -L "$SPA" ] || { echo "$SPA exists and is not a plain directory: refused"; exit 1; }
  [ -z "$(ls -A "$SPA")" ] || { echo "$SPA exists and is not empty: refused"; exit 1; }
else
  mkdir -p "$SPA" || exit 1
fi
SPA=$(cd "$SPA" && pwd -P)
git -C "$SPA" rev-parse --is-inside-work-tree >/dev/null 2>&1 && { echo "$SPA is inside a git checkout: refused"; exit 1; }
SP=$(mktemp -d "$SPA/qa32cmd.XXXXXX") || exit 1
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "kept $SP"; else case "$SP" in "$SPA"/qa32cmd.??????) rm -rf -- "$SP" ;; esac; fi; }
trap cleanup EXIT
mkdir -p "$SP/fakebin" "$SP/old" "$SP/oldtree"
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
CS=nsmt_flif_v1/classification/scripts; FS=nsmt_flif_v1/forecasting/scripts; RM=$CS/run_mitbih4.sh; RS=$CS/run_shd_qa30.sh
TOP=$(git rev-parse --show-toplevel) || exit 1
git show "$BASE:NSMT/nsmt_flif_v1/classification/config.py" > "$SP/old/config.py" || { echo "cannot read the base config.py"; exit 1; }
git -C "$TOP" archive "$BASE" NSMT/scripts NSMT/nsmt_flif_v1/classification/scripts NSMT/nsmt_flif_v1/forecasting/scripts | tar -x -C "$SP/oldtree" \
  || { echo "cannot extract the BASE runners"; exit 1; }
git diff --name-status "$BASE" -- . > "$SP/diff.txt" || { echo "git diff failed"; exit 1; }
# Codex BQ P2-6: the git listing must succeed (a grep without a match is the normal empty result, exit 1; exit 2 = failure)
git ls-files --others --exclude-standard -- . > "$SP/untracked_raw.txt" || { echo "git ls-files failed"; exit 1; }
grep -vE '/(results|log|dataset|queues)(/|$)' "$SP/untracked_raw.txt" > "$SP/untracked.txt"; [ $? -le 1 ] || { echo "grep failed"; exit 1; }
grep -E '/(results|log|queues)/' "$SP/untracked_raw.txt" | grep -vE '/log/[^ ]*\.stdout$' > "$SP/untracked_all.txt"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -le 1 ] && [ "${PS[1]}" -le 1 ] || { echo "grep failed"; exit 1; }
# legacy lines
: > "$SP/legacy_m.txt"
for x in qa13:2 qa13tok0:2 qa15:1 qa15:2 qa16:1 qa16:2 qa17:1 qa17:2 qa22:1 qa22:2 qa27:1 qa27:2 qa29:1 qa29:2; do d=${x%%:*}; st=${x##*:}
  QONLY=$SP/l_${d}_${st}.txt STAGE=$st bash $FS/${d}_driver.sh >/dev/null 2>&1 || { echo "cannot write the $d stage $st queue"; exit 1; }
  grep -E "run_mitbih4.sh" "$SP/l_${d}_${st}.txt" >> "$SP/legacy_m.txt"; done
: > "$SP/legacy_s.txt"
for st in 1 2; do QONLY=$SP/l_qa31_$st.txt STAGE=$st bash $CS/qa31_driver.sh >/dev/null 2>&1 || { echo "cannot write the qa31 stage $st queue"; exit 1; }
  grep -E "run_mitbih4.sh" "$SP/l_qa31_$st.txt" >> "$SP/legacy_m.txt"; grep -E "run_shd_qa30.sh" "$SP/l_qa31_$st.txt" >> "$SP/legacy_s.txt"; done
for c in rd_pop_lif_memd rd_pop_lif_memd_lf rd_pop_lif_memd_lfnml rd_pop_lif_memd_npos rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf \
         rd_pop_lif_memd_ntrep rd_pop_lif_memd_nqu rd_pop_lif_memd_nmlcal rd_pop_lif_spk rd_pop_lif_spk_nqk nsmt4q_pop_lif_msn_sde \
         spkall_lif rd_pop_lif_memr rd_pop_lif_spkd rd_lif_spk rd_pop_lif_memd_mtqm rd_pop_lif_memd_mtqs rd_pop_lif_memd_q0 \
         rd_pop_lif_memd_q1 rd_pop_lif_memd_q2; do
  echo "COND=$c SUITE=x bash $RM 42"; done >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd PE=1 SUITE=x bash $RM 7" >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd EPOCHS=1 SUITE=x bash $RM 42" >> "$SP/legacy_m.txt"
for st in 1 2; do QONLY=$SP/l_qa30_$st.txt STAGE=$st bash $CS/qa30_shd_driver.sh >/dev/null 2>&1 || { echo "cannot write the qa30 stage $st queue"; exit 1; }
  cat "$SP/l_qa30_$st.txt" >> "$SP/legacy_s.txt"; done
for pe in 0 1; do for c in F M S P L D; do for s in 42 7 2026 123 1024; do echo "COND=$c PE=$pe SUITE=chk bash $RS $s"; done; done; done >> "$SP/legacy_s.txt"
for c in F M S P L D; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; done >> "$SP/legacy_s.txt"
for c in Q0 Q1 Q2; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; echo "COND=$c PE=1 SUITE=chk bash $RS 7"; done >> "$SP/legacy_s.txt"
# qa32 queues
for st in 1 2; do QONLY=$SP/q$st.txt STAGE=$st bash $CS/qa32_driver.sh || { echo "driver QONLY stage $st failed"; exit 1; }; done
: > "$SP/qref.txt"
( QONLY=$SP/r3.q STAGE=3 bash $CS/qa32_driver.sh ) > "$SP/r3.out" 2>&1; echo "stage3|$?|$( [ -e "$SP/r3.q" ] && echo FILE || echo NOFILE)" >> "$SP/qref.txt"
cp "$SP/q1.txt" "$SP/rx.q"; ( QONLY=$SP/rx.q STAGE=1 bash $CS/qa32_driver.sh ) > "$SP/rx.out" 2>&1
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
  case $c in Km|Kms) run "T${st}_$j" new "${l/COND=$c /COND=F }" ;; esac
done < "$SP/q$st.txt"; done
n=0; : > "$SP/xs_expect.txt"    # Codex BQ P2-6: each refusal with its expected first output line (and a non-zero exit)
for c in Km2 km KM Kmss K Kml "Km " "F Km" Kms0; do n=$((n+1)); run "XS$n" new "COND='$c' SUITE=x bash $RS 42"; echo "XS$n|bad cond" >> "$SP/xs_expect.txt"; done
# Km / Kms without their own suite, with a stored qa30 / qa31 suite name (any flif-v1-shd-qa30* / qa31*), or with a RES / LOG override
# into a stored folder (also through '.', '..', a link or a sub folder: the runner normalizes the path; Codex BQ P2-7)
for e in "COND=Km" "COND=Kms SUITE=flif-v1-shd-qa30" "COND=Km SUITE=flif-v1-shd-qa30-smoke" "COND=Kms SUITE=flif-v1-shd-qa31" \
         "COND=Km SUITE=flif-v1-shd-qa31-gate" "COND=Kms SUITE=flif-v1-shd-qa30-gate" "COND=Km SUITE=flif-v1-shd-qa30-feat"; do
  n=$((n+1)); run "XS$n" new "$e bash $RS 42"; echo "XS$n|SUITE: Km / Kms need their own suite" >> "$SP/xs_expect.txt"; done
mkdir -p "$SP/s/results/flif-v1-shd-qa30" && ln -s "$SP/s/results/flif-v1-shd-qa30" "$SP/s/lnk30" || { echo "cannot make the link case"; exit 1; }
for e in "COND=Km SUITE=x RES=$SP/s/results/flif-v1-shd-qa30" "COND=Kms SUITE=x LOG=$SP/s/log/flif-v1-shd-qa31/" \
         "COND=Km SUITE=x RES=$SP/s/results/flif-v1-shd-qa31-gate" "COND=Kms SUITE=x RES=$SP/s/results/./flif-v1-shd-qa30/." \
         "COND=Km SUITE=x LOG=$SP/s/x/../log/flif-v1-shd-qa31" "COND=Kms SUITE=x RES=$SP/s/lnk30" \
         "COND=Km SUITE=x RES=$SP/s/results/flif-v1-shd-qa30-gate/sub" "COND=Kms SUITE=x LOG=$SP/s/log/flif-v1-shd-qa30-feat"; do   # RES / LOG set after run()'s own
  n=$((n+1)); d=$SP/run_new/XS$n; mkdir -p "$d"
  ( eval "$e bash $RS 42 0" ) > "$d/runner.out" 2>&1; rc=$?
  echo "new:XS$n|$rc|NONE|$(head -1 "$d/runner.out" | cut -c1-80 | tr '|' '/')|$(grep -h '^ARGV' "$SP"/s/*/*/*.stdout 2>/dev/null | head -1)" >> "$SP/argv.txt"
  echo "XS$n|RES / LOG: not in the stored qa30 / qa31 folders" >> "$SP/xs_expect.txt"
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
import summarize_qa32_shd as JS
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
mp = [p for st, ps in mod for p in ps if p not in JS.REG_DOCS]
ok('k0a modified / deleted / renamed files are registered training files', all(p in JS.TRAIN_CHANGED for p in mp), str(mp))
ok('k0a every registered training file is modified', set(mp) == JS.TRAIN_CHANGED, str(sorted(JS.TRAIN_CHANGED - set(mp))))
unt = ['NSMT/' + x if not x.startswith('NSMT/') else x for x in rd('untracked.txt')]
adds = [p for st, ps in added for p in ps] + unt
ok('k0a added files are registered non-training files', all(p in JS.NONTRAIN for p in adds), str([p for p in adds if p not in JS.NONTRAIN]))
exe = [p for p in rd('untracked_all.txt') if p.endswith(JS.EXEC)]
ok('k0a no executable file below results / log / dataset / queues', exe == [], str(exe[:4]))
ok('k0a the same rule as the judge: outside_change of the added / modified code paths is empty',
   JS.outside_change([p for p in mp + adds if p.startswith(('NSMT/nsmt_flif_v1/', 'NSMT/scripts/'))]) == [], '')
ok('k0a every registered non-training file exists', all(os.path.isfile(os.path.join(os.path.dirname(nsmt), p)) for p in JS.NONTRAIN),
   str([p for p in JS.NONTRAIN if not os.path.isfile(os.path.join(os.path.dirname(nsmt), p))]))
# ---------------- k0b
for j, l in enumerate(LMl, 1):
    ok(f'k0b MIT-BIH legacy line {j}: BASE runner = current runner', same(f'LM{j}'), l)
for j, l in enumerate(LSl, 1):
    ok(f'k0b SHD legacy line {j}: BASE runner = current runner', same(f'LS{j}'), l)
NLM = 63 + 9 + 7 + 93 + 4 + 30 + 1 + 15 + 1 + 17 + 1 + 5 + 1 + 10 + 1 + 15 + 23
ok(f'k0b legacy line counts: MIT-BIH {NLM}, SHD 1 + 15 + 2 + 30 + 60 + 6 + 6', (len(LMl), len(LSl)) == (NLM, 120), f'{len(LMl)} / {len(LSl)}')
for st, Q in ((1, Q1), (2, Q2)):
    for j, l in enumerate(Q, 1):
        t = f'Q{st}_{j}'
        if re.search(r'COND=(Km|Kms) ', l):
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
        ok(f'k0c {pre}{j}: BASE parser = current parser apart from neo_key_mem = none, same run folder', qn is not None and qo is not None
           and d == {'neo_key_mem'} and qn['neo_key_mem'] == 'none' and 'neo_key_mem' not in qo and nrun(pn) == nrun(po),
           f'{l} {en or eo or sorted(d)}')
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
        c = e['COND']
        w = dict(JS.CFG_COMMON, **(JS.CFG[c] if c in JS.CFG else dict(JS.CFG_NEO, neo_key_mem='none')), seed=int(s), **JS.CFG_DEFAULT)
        ep = int(e.get('EPOCHS', '50'))
        w['epoch'] = ep
        for k in ('num_classes', 'num_channels', 'seq_len', 'cond'):   # set by train_shd_qa30.py after parsing
            w.pop(k, None)
        bad = {k: (q[k], v) for k, v in w.items() if k in q and not (same_v(q[k], v) or (type(v) is float and q[k] == v))}
        miss = sorted(k for k in w if k not in q)                    # Codex BQ P2-6: every registered key must be there
        ok(f'k1 {t} effective options = the registered SHD condition (every registered key present)', not bad and not miss, f'{l} {bad} missing {miss}')
        ok(f'k1 {t} run tag', q.get('tag') == [f'{c}_pe0', f'seed{s}'], str(q.get('tag')))
        ok(f'k1 {t} epochs: gate 1, main 50', ep == (1 if st == 1 else 50))
        key = ('SHD', e['SUITE'], c, s)
        ok(f'k2 {t} not repeated', key not in seen, l)
        seen[key] = T[f'new:{t}']['name']
        tags.add((key[0], key[1], tuple(q.get('tag') or ())))
want = {('SHD', JS.GS, 'F', '42')} | {('SHD', JS.MS, c, s) for c in JS.NEWC for s in JS.SEEDS}
ok('k2 queues: 1 + 10 lines', (len(Q1), len(Q2)) == (1, 10), f'{len(Q1)} / {len(Q2)}')
ok('k2 queue = the registered table (suite x condition x seed)', set(seen) == want,
   f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
ok('k2 every line uses the SHD runner', all('run_shd_qa30.sh' in l for l in Q1 + Q2))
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
    ok(f'k3 {t} vs its F twin: only neo_key_mem (+ names)', q is not None and b is not None and d - NAMEOPT == {'neo_key_mem'}
       and b['neo_key_mem'] == 'none' and q['neo_key_mem'] in ('graded', 'lif'), f'{sorted(d)} {eb}')
# ---------------- kn
a1 = T['new:Q2_1']['argv']; e1, s1 = env(Q2[0]); c1 = e1['COND']
def rejected(a):
    (q, _), e = safe(a)
    if q is None:
        return True
    w = dict(JS.CFG_COMMON, **JS.CFG[c1], seed=int(s1), **JS.CFG_DEFAULT)
    for k in ('num_classes', 'num_channels', 'seq_len', 'cond'):
        w.pop(k, None)
    return any(k not in q or not (same_v(q[k], v) or (type(v) is float and q[k] == v)) for k, v in w.items())
ok('kn the unmutated line passes', c1 in JS.NEWC and not rejected(a1), a1[:80])
alt = 'lif' if 'graded' in a1 else 'graded'
for name, m in (('-e 1', a1.replace(' -e 50 ', ' -e 1 ')), ('-lr 0.002', a1.replace(' -lr 0.001 ', ' -lr 0.002 ')),
                (f'--neo_key_mem {alt}', re.sub(r'--neo_key_mem \S+', f'--neo_key_mem {alt}', a1)),
                ('--neo_key_mem none', re.sub(r'--neo_key_mem \S+', '--neo_key_mem none', a1)),
                ('--neo_qform soma_proj added', a1 + ' --neo_qform soma_proj'), ('--ssa_pe 0 removed', a1.replace(' --ssa_pe 0', '')),
                ('--neo_memoryless added', a1 + ' --neo_memoryless'), ('--neo_late_fuse 1 added', a1 + ' --neo_late_fuse 1'),
                ('--neo_linrec 1 removed', a1.replace(' --neo_linrec 1', '')), ('conflict --neo_key_mem twice', a1 + ' --neo_key_mem none'),
                ('--neo_readout removed', re.sub(r' --neo_readout \S+', '', a1)), ('--seed 1', re.sub(r'--seed \d+', '--seed 1', a1)),
                ('-bs 16', a1.replace(' -bs 32 ', ' -bs 16 ')), ('--hippo_T 2', a1.replace(' --hippo_T 4 ', ' --hippo_T 2 '))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
(q, _), e = safe(re.sub(r'--neo_key_mem \S+', '--neo_key_mem spike', a1))
ok('kn the parser refuses --neo_key_mem spike', q is None and 'parse error' in (e or ''), str(e))
nx = int(open(f'{sp}/nreject.txt').read())
XE = dict(x.rstrip('\n').split('|', 1) for x in open(f'{sp}/xs_expect.txt'))
ok('kn every refusal has its expected message', sorted(XE) == sorted(f'XS{k}' for k in range(1, nx + 1)), str(len(XE)))
for k in range(1, nx + 1):
    t = f'new:XS{k}'
    ok(f'kn runner refuses {t} with a non-zero exit and the expected message ({T[t]["msg"][:60]})', T[t]['argv'] == '' and T[t]['rc'] != '0'
       and T[t]['msg'].startswith(XE.get(f'XS{k}', '<none>')), f"rc {T[t]['rc']} {T[t]['msg']}")
print(' '.join(f'{k} {v[0]}' for k, v in sorted(BY.items())))
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not FAIL else f'FAILED {len(FAIL)}')
sys.exit(1 if FAIL else 0)
EOF

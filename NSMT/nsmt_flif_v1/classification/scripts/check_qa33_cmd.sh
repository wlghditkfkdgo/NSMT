#!/usr/bin/env bash
# MODI 2026-12-24 (qa33 / E35, qa33_driver.sh): command check of the SHD and MIT-BIH runners (and the shared parser), nothing trained. A
# fake python prints its arguments and fails.
#   k0a git diff BASE (the working tree, committed or not): every modified / deleted / renamed file is a registered training file
#       (qa33_reg.TRAIN_CHANGED) or a registration document (REG_DOCS); every added file, untracked ones INCLUDING ignored ones (Codex BV
#       P1-4), is a registered non-training file (NONTRAIN) or a text file under results / log / dataset / queues (an executable file
#       there, .py / .sh / .bash / .so / .pyc / .ipynb, is refused; dataset included)
#   k0b every legacy line gives the same python argv (after the tree / per-run folder prefixes) and the same stdout name through the
#       BASE runners (git archive of BASE, read only) and the current ones: run_shd_qa30.sh = the qa30 / qa31 / qa32 driver SHD queues
#       + every condition x PE 0 / 1 x 5 seeds + EPOCHS=1 lines; run_mitbih4.sh = the MIT-BIH lines of the qa13 ... qa31 driver queues
#       and hand-written lines of the pop LIF family. The qa33 queue lines: PE=1 lines = the BASE runner (PE existed); HT / CAUSAL
#       lines and _nkm / _nkms lines differ from the BASE runner (it ignores HT / CAUSAL, refuses _nkm / _nkms with 'bad cond'); the
#       gate lines are the same through both
#   k0c the legacy lines are read by the BASE config.py and the current one into the same options apart from the added attn_causal =
#       0, and the same run folder
#   k1  every qa33 queue line is exactly '<NAME=value> ... bash <runner> <seed>' with the registered variable names of its condition and
#       nothing else; it is read by the training parser without unknown options or conflicting repeats; the parser's key set is exactly
#       the manifest's (family base + the condition's delta + seed) minus the keys only the run sets (MAN_ONLY) plus the run-name keys
#       (PAR_ONLY: tag, log_dir, num_device, each checked by value); every common key has the manifest value except the registered
#       RUNTIME keys (set from the data inside the trainer; the judges compare the run's config.pt with the manifest on them); run tags
#       exact for both tasks (Codex BV P1-4). Arguments are captured with their boundaries (the fake python prints %q-quoted words;
#       shlex splits them)
#   k2  the queues are exactly the registered tables, per stage (stage 1: the 4 gates; stage 2: 40 SHD + 30 MIT-BIH lines); stdout
#       names and run tags distinct; STAGE=3 and an existing queue file are refused
#   k3  twins: every new line and its default twin (same seed, the T_h 4 / no-mask / no-bias / hippocampus-key line of the same family)
#       differ only in hippo_T / attn_causal / ssa_pe / neo_key_mem (+ names)
#   kn  mutations of real lines are rejected by k1; the runners refuse HT / CAUSAL outside F / D (SHD) or rd_pop_lif_memd / spkall_lif
#       (MIT-BIH), bad values, CAUSAL with PE=1 or HT, HT / CAUSAL without their own suite or into a stored suite / RES / LOG, _nkm / _nkms
#       outside rd_pop_lif_memd; the parser refuses a bad --attn_causal value
# usage (from NSMT/): BASE=<reference commit, default e6169f471> bash nsmt_flif_v1/classification/scripts/check_qa33_cmd.sh <scratch dir>
#   <scratch dir>: new or empty, outside any git checkout (a new mktemp folder inside it, removed at the end unless KEEP=1). Run WITHOUT
#   the conda LD_LIBRARY_PATH in the shell.
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
SPA=${1:?scratch dir (new or empty, outside any git checkout)}
BASE=${BASE:-e6169f471}
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { echo "BASE $BASE is not a commit"; exit 1; }
if [ -e "$SPA" ] || [ -L "$SPA" ]; then
  [ -d "$SPA" ] && [ ! -L "$SPA" ] || { echo "$SPA exists and is not a plain directory: refused"; exit 1; }
  [ -z "$(ls -A "$SPA")" ] || { echo "$SPA exists and is not empty: refused"; exit 1; }
else
  mkdir -p "$SPA" || exit 1
fi
SPA=$(cd "$SPA" && pwd -P)
git -C "$SPA" rev-parse --is-inside-work-tree >/dev/null 2>&1 && { echo "$SPA is inside a git checkout: refused"; exit 1; }
SP=$(mktemp -d "$SPA/qa33cmd.XXXXXX") || exit 1
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "kept $SP"; else case "$SP" in "$SPA"/qa33cmd.??????) rm -rf -- "$SP" ;; esac; fi; }
trap cleanup EXIT
mkdir -p "$SP/fakebin" "$SP/old" "$SP/oldtree"
printf '#!/usr/bin/env bash\nprintf ARGV; printf " %%q" "$@"; printf "\\n"; exit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"   # %q: argument boundaries kept (Codex BV P1-4)
CS=nsmt_flif_v1/classification/scripts; FS=nsmt_flif_v1/forecasting/scripts; RM=$CS/run_mitbih4.sh; RS=$CS/run_shd_qa30.sh
TOP=$(git rev-parse --show-toplevel) || exit 1
git show "$BASE:NSMT/nsmt_flif_v1/classification/config.py" > "$SP/old/config.py" || { echo "cannot read the base config.py"; exit 1; }
git -C "$TOP" archive "$BASE" NSMT/scripts NSMT/nsmt_flif_v1/classification/scripts NSMT/nsmt_flif_v1/forecasting/scripts | tar -x -C "$SP/oldtree" \
  || { echo "cannot extract the BASE runners"; exit 1; }
git diff --name-status "$BASE" -- . > "$SP/diff.txt" || { echo "git diff failed"; exit 1; }
git ls-files --others -- . > "$SP/untracked_raw.txt" || { echo "git ls-files failed"; exit 1; }   # ignored files included (Codex BV P1-4)
grep -vE '/(results|log|dataset|queues)(/|$)' "$SP/untracked_raw.txt" > "$SP/untracked.txt"; [ $? -le 1 ] || { echo "grep failed"; exit 1; }
grep -E '/(results|log|dataset|queues)/' "$SP/untracked_raw.txt" | grep -vE '/log/[^ ]*\.stdout$' > "$SP/untracked_all.txt"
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
         rd_pop_lif_memd_q1 rd_pop_lif_memd_q2 spk_ssa spkall_flif spkall_pop_lif; do
  echo "COND=$c SUITE=x bash $RM 42"; done >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd PE=1 SUITE=x bash $RM 7" >> "$SP/legacy_m.txt"
echo "COND=spkall_lif PE=1 SUITE=x bash $RM 7" >> "$SP/legacy_m.txt"
echo "COND=rd_pop_lif_memd EPOCHS=1 SUITE=x bash $RM 42" >> "$SP/legacy_m.txt"
echo "COND=spkall_lif EPOCHS=1 SUITE=x bash $RM 42" >> "$SP/legacy_m.txt"
for st in 1 2; do QONLY=$SP/l_qa30_$st.txt STAGE=$st bash $CS/qa30_shd_driver.sh >/dev/null 2>&1 || { echo "cannot write the qa30 stage $st queue"; exit 1; }
  cat "$SP/l_qa30_$st.txt" >> "$SP/legacy_s.txt"; done
for st in 1 2; do QONLY=$SP/l_qa32_$st.txt STAGE=$st bash $CS/qa32_driver.sh >/dev/null 2>&1 || { echo "cannot write the qa32 stage $st queue"; exit 1; }
  cat "$SP/l_qa32_$st.txt" >> "$SP/legacy_s.txt"; done
for pe in 0 1; do for c in F M S P L D; do for s in 42 7 2026 123 1024; do echo "COND=$c PE=$pe SUITE=chk bash $RS $s"; done; done; done >> "$SP/legacy_s.txt"
for c in F M S P L D; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; done >> "$SP/legacy_s.txt"
for c in Q0 Q1 Q2; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; echo "COND=$c PE=1 SUITE=chk bash $RS 7"; done >> "$SP/legacy_s.txt"
for c in Km Kms; do echo "COND=$c EPOCHS=1 SUITE=chk bash $RS 42"; echo "COND=$c SUITE=chk bash $RS 7"; done >> "$SP/legacy_s.txt"
# qa33 queues
for st in 1 2; do QONLY=$SP/q$st.txt STAGE=$st bash $CS/qa33_driver.sh || { echo "driver QONLY stage $st failed"; exit 1; }; done
: > "$SP/qref.txt"
( QONLY=$SP/r3.q STAGE=3 bash $CS/qa33_driver.sh ) > "$SP/r3.out" 2>&1; echo "stage3|$?|$( [ -e "$SP/r3.q" ] && echo FILE || echo NOFILE)" >> "$SP/qref.txt"
cp "$SP/q1.txt" "$SP/rx.q"; ( QONLY=$SP/rx.q STAGE=1 bash $CS/qa33_driver.sh ) > "$SP/rx.out" 2>&1
echo "exists|$?|$(cmp -s "$SP/q1.txt" "$SP/rx.q" && echo SAME || echo CHANGED)" >> "$SP/qref.txt"
MROOT=/dev/shm/claude_scratch_29521dc8/qa33_data/mitbih   # the read-only snapshot (Codex BV P1-3) = the manifest root_path
export PY=$SP/fakebin/python DATA=${DATA:-$MROOT}   # the driver's DATA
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
twin() {   # the default twin of a qa33 line: T_h 4, no mask, no bias, hippocampus keys, same family, seed and suite
  local l=$1
  l=$(sed -E 's/ (HT|CAUSAL|PE)=[^ ]+//g; s/COND=rd_pop_lif_memd_nkms? /COND=rd_pop_lif_memd /' <<<"$l")
  echo "$l"
}
for st in 1 2; do j=0; while read -r l; do j=$((j+1)); run "Q${st}_$j" new "$l"; run "Q${st}_$j" old "$l"
  [ "$st" = 2 ] && run "T${st}_$j" new "$(twin "$l")"
done < "$SP/q$st.txt"; done
n=0; : > "$SP/xs_expect.txt"
xs() { n=$((n+1)); run "XS$n" new "$1"; echo "XS$n|$2" >> "$SP/xs_expect.txt"; }
for c in M S P L Q0 Q1 Q2 Km Kms; do xs "COND=$c HT=1 SUITE=x bash $RS 42" "HT: F and D only"; xs "COND=$c CAUSAL=1 SUITE=x bash $RS 42" "CAUSAL: F and D only"; done
for v in 0 3 4 01 1x " "; do xs "COND=F HT='$v' SUITE=x bash $RS 42" "HT: 1 or 2"; done
for v in 0 2 yes; do xs "COND=D CAUSAL='$v' SUITE=x bash $RS 42" "CAUSAL: 1"; done
xs "COND=F CAUSAL=1 PE=1 SUITE=x bash $RS 42" "CAUSAL: F and D only, with PE=0 and HT unset"
xs "COND=D CAUSAL=1 HT=1 SUITE=x bash $RS 42" "CAUSAL: F and D only, with PE=0 and HT unset"
for e in "COND=F HT=1" "COND=D CAUSAL=1 SUITE=flif-v1-shd-qa30" "COND=F HT=2 SUITE=flif-v1-shd-qa30-smoke" "COND=D HT=1 SUITE=flif-v1-shd-qa31" \
         "COND=F CAUSAL=1 SUITE=flif-v1-shd-qa32" "COND=D HT=2 SUITE=flif-v1-shd-qa32-gate"; do
  xs "$e bash $RS 42" "SUITE: HT / CAUSAL need their own suite"; done
mkdir -p "$SP/s/results/flif-v1-shd-qa30" && ln -s "$SP/s/results/flif-v1-shd-qa30" "$SP/s/lnk30" || { echo "cannot make the link case"; exit 1; }
for e in "COND=F HT=1 SUITE=x RES=$SP/s/results/flif-v1-shd-qa30" "COND=D CAUSAL=1 SUITE=x LOG=$SP/s/log/flif-v1-shd-qa32/" \
         "COND=F HT=2 SUITE=x RES=$SP/s/results/./flif-v1-shd-qa31/." "COND=D HT=1 SUITE=x RES=$SP/s/lnk30" \
         "COND=F CAUSAL=1 SUITE=x LOG=$SP/s/x/../log/flif-v1-shd-qa32-gate/sub"; do   # RES / LOG set after run()'s own
  n=$((n+1)); d=$SP/run_new/XS$n; mkdir -p "$d"
  ( eval "$e bash $RS 42 0" ) > "$d/runner.out" 2>&1; rc=$?
  echo "new:XS$n|$rc|NONE|$(head -1 "$d/runner.out" | cut -c1-80 | tr '|' '/')|$(grep -h '^ARGV' "$SP"/s/*/*/*.stdout 2>/dev/null | head -1)" >> "$SP/argv.txt"
  echo "XS$n|RES / LOG: not in the stored qa30 / qa31 / qa32 folders" >> "$SP/xs_expect.txt"
done
for c in rd_pop_lif_memd_lf rd_pop_lif_memd_nml rd_pop_lif_spk rd_pop_lif_memd_q1 rd_pop_lif_memd_nkm spk_ssa spkall_flif nsmt4q_pop_lif_msn_sde; do
  xs "COND=$c HT=1 SUITE=x bash $RM 42" "HT: rd_pop_lif_memd and spkall_lif only"; done
for v in 0 3 4 " " 2a; do xs "COND=spkall_lif HT='$v' SUITE=x bash $RM 42" "HT: 1 or 2"; done
for c in rd_pop_lif_spk_nkm rd_lif_memd_nkm rd_flif_memd_nkms rd_pop_lif_mem_nkm rd_pop_lif_memd_acc_nkm; do
  xs "COND=$c SUITE=x bash $RM 42" "bad cond"; done
echo "$n" > "$SP/nreject.txt"
cd "$SP" && LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
  "$RP" -B - "$SP" "$CLSDIR" "$NSMT" <<'EOF'
import argparse, contextlib, importlib.util, io, json, os, re, shlex, sys
sp, clsdir, nsmt = sys.argv[1:4]
sys.path.insert(0, clsdir)
import config as NEW                    # the training parser (current)
spec = importlib.util.spec_from_file_location('config_old', f'{sp}/old/config.py'); OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
import qa33_reg as R
EXEC = ('.py', '.sh', '.bash', '.so', '.pyc', '.ipynb')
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
mp = [p for st, ps in mod for p in ps if p not in R.REG_DOCS]
ok('k0a modified / deleted / renamed files are registered training files', all(p in R.TRAIN_CHANGED for p in mp), str(mp))
ok('k0a every registered training file is modified', set(mp) == R.TRAIN_CHANGED, str(sorted(R.TRAIN_CHANGED - set(mp))))
unt = ['NSMT/' + x if not x.startswith('NSMT/') else x for x in rd('untracked.txt')]
ART = re.compile(r'/(results|log|dataset|queues)(/|$)')
cadd = [p for st, ps in added for p in ps]
adds = [p for p in cadd if not ART.search(p)] + unt          # committed adds: text files below results / log / dataset / queues allowed
ok('k0a added files are registered non-training files', all(p in R.NONTRAIN for p in adds), str([p for p in adds if p not in R.NONTRAIN]))
exe = [p for p in rd('untracked_all.txt') + [p for p in cadd if ART.search(p)] if p.endswith(EXEC)]
exe = [p for p in exe if ('NSMT/' + p if not p.startswith('NSMT/') else p) not in R.NONTRAIN]   # registered non-training files excepted
ok('k0a no executable file below results / log / dataset / queues (registered non-training files excepted)', exe == [], str(exe[:4]))
ok('k0a every registered non-training file exists', all(os.path.isfile(os.path.join(os.path.dirname(nsmt), p)) for p in R.NONTRAIN),
   str([p for p in R.NONTRAIN if not os.path.isfile(os.path.join(os.path.dirname(nsmt), p))]))
# ---------------- k0b
for j, l in enumerate(LMl, 1):
    ok(f'k0b MIT-BIH legacy line {j}: BASE runner = current runner', same(f'LM{j}'), l)
for j, l in enumerate(LSl, 1):
    ok(f'k0b SHD legacy line {j}: BASE runner = current runner', same(f'LS{j}'), l)
print(f'legacy lines: MIT-BIH {len(LMl)}, SHD {len(LSl)}')
ok('k0b legacy lines present (MIT-BIH >= 300, SHD >= 130)', len(LMl) >= 300 and len(LSl) >= 130, f'{len(LMl)} / {len(LSl)}')
for st, Q in ((1, Q1), (2, Q2)):
    for j, l in enumerate(Q, 1):
        t = f'Q{st}_{j}'
        if re.search(r'COND=rd_pop_lif_memd_nkms? ', l):
            ok(f'k0b {t}: refused by the BASE runner (bad cond), accepted by the current one',
               T[f'old:{t}']['argv'] == '' and T[f'old:{t}']['msg'].startswith('bad cond') and T[f'new:{t}']['argv'] != '', l)
        elif re.search(r' (HT|CAUSAL)=', l):
            ok(f'k0b {t}: the BASE runner ignores HT / CAUSAL (another argv and stdout name), the current one applies them',
               T[f'new:{t}']['argv'] != '' and T[f'old:{t}']['argv'] != '' and norm(t, 'new') != norm(t, 'old')
               and T[f'new:{t}']['name'] != T[f'old:{t}']['name'], l)
        else:
            ok(f'k0b {t} (gate or PE=1 line): BASE runner = current runner', same(t), l)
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
    try:
        t = shlex.split(a)
    except ValueError as e:
        raise Bad(f'argv not splittable: {e}')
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
        ok(f'k0c {pre}{j}: BASE parser = current parser apart from attn_causal = 0, same run folder', qn is not None and qo is not None
           and d == {'attn_causal'} and qn['attn_causal'] == 0 and 'attn_causal' not in qo and nrun(pn) == nrun(po),
           f'{l} {en or eo or sorted(d)}')
def env(l):
    """'<NAME=value> ... bash <runner> <seed>' exactly; returns ({NAME: value}, seed); any other shape -> ({'<bad>': line}, '')"""
    t = shlex.split(l)
    i = t.index('bash') if 'bash' in t else -1
    ev = t[:i] if i > 0 else []
    if i < 1 or len(t) != i + 3 or not all(re.fullmatch(r'[A-Z][A-Z0-9_]*=[^=\s]+', x) for x in ev) or not re.fullmatch(r'[1-9][0-9]*', t[-1]):
        return {'<bad>': l}, ''
    e = dict(x.split('=', 1) for x in ev)
    if len(e) != len(ev):
        return {'<bad>': l}, ''
    return e, t[-1]
def same_v(g, v):
    return type(g) is type(v) and g == v or (type(v) is float and type(g) in (int, float) and g == v)
MS = json.load(open(os.path.join(clsdir, 'qa33_shd_config_manifest.json')))
MM = json.load(open(os.path.join(clsdir, 'qa33_mitbih_config_manifest.json')))
def key_of(task, e):
    """the registered condition key of a queue line (qa33_reg SHD_NEW / MIT_NEW, or a gate)"""
    c = e['COND']
    if task == 'SHD':
        if e.get('EPOCHS') == '1':
            return 'gate' + c
        for k, (cc, pe, ht, cz) in R.SHD_NEW.items():
            if cc == c and e.get('PE', '0') == pe and e.get('HT') == ht and e.get('CAUSAL') == cz:
                return k
    else:
        if e['SUITE'] == R.MIT_GATE:
            return 'gate' + {v: k for k, v in R.MIT_GATES.items()}[c]
        for k, (cc, ht) in R.MIT_NEW.items():
            if cc == c and e.get('HT') == ht:
                return k
    return None
def want_cfg(M, key, seed):
    """the manifest's expected options of a registered condition (family base + delta), the keys the parser sets"""
    d = M['cond'][key]
    w = dict(M['base'][d['family']])
    w.update({k: v for k, v in d.items() if k != 'family'})
    w['seed'] = int(seed)
    return w
# Codex BV P1-4: exact key sets per task instead of one shared skip list
MAN_ONLY = {'SHD': {'data_info', 'device', 'cond'}, 'MIT': {'device'}}           # manifest keys the run sets (cond = the SHD condition label)
PAR_ONLY = {'tag', 'log_dir', 'num_device'}                                       # parser keys absent from the manifest, checked by value
RUNTIME = {'SHD': {'num_classes', 'num_channels', 'seq_len'}, 'MIT': {'num_classes'}}   # set from the data inside the trainer
def want_keys(task, w):
    return (set(w) - MAN_ONLY[task]) | PAR_ONLY
def mit_tag(c, ht, s):
    return [f'{c}_lr0.01_v0_wdx' + (f'_ht{ht}' if ht else ''), f'seed{s}']
ENVN = {'SHD': {'gate': {'COND', 'EPOCHS', 'SUITE'}}, 'MIT': {'gate': {'COND', 'SUITE'}}}
def want_env(task, key):
    if key.startswith('gate'):
        return ENVN[task]['gate']
    if task == 'SHD':
        cc, pe, ht, cz = R.SHD_NEW[key]
        return {'COND', 'SUITE'} | ({'PE'} if pe == '1' else set()) | ({'HT'} if ht else set()) | ({'CAUSAL'} if cz else set())
    cc, ht = R.MIT_NEW[key]
    return {'COND', 'SUITE'} | ({'HT'} if ht else set())
seen, tags, stage_of = {}, set(), {}
for st, Q in ((1, Q1), (2, Q2)):
    for j, l in enumerate(Q, 1):
        t = f'Q{st}_{j}'
        e, s = env(l)
        task = 'SHD' if l.split()[-2:-1] == [f'nsmt_flif_v1/classification/scripts/run_shd_qa30.sh'] else 'MIT'
        ok(f'k1 {t} line shape: NAME=value words, bash, the runner, a seed', '<bad>' not in e and l.split()[-2] in (
           'nsmt_flif_v1/classification/scripts/run_shd_qa30.sh', 'nsmt_flif_v1/classification/scripts/run_mitbih4.sh'), l)
        if '<bad>' in e:
            continue
        (q, _), eq_ = safe(T[f'new:{t}']['argv'])
        ok(f'k1 {t} parsed by the training parser, no conflicting repeat', q is not None, f'{l} {eq_}')
        if q is None:
            continue
        key = key_of(task, e)
        M = MS if task == 'SHD' else MM
        ok(f'k1 {t} is a registered condition of the manifest', key is not None and key in M['cond'], f'{l} -> {key}')
        if key is None or key not in M['cond']:
            continue
        ok(f'k1 {t} runner variables exactly {sorted(want_env(task, key))}', set(e) == want_env(task, key), f'{l}: {sorted(e)}')
        w = want_cfg(M, key, s)
        wk = want_keys(task, w)
        dk = {k for k in M['cond'][key] if k not in ('family', 'cond')}
        ok(f'k1 {t} parser key set = the manifest key set ({task} {key}: {len(wk)} keys)', set(q) == wk and dk <= set(q),
           f'{l}: only parser {sorted(set(q) - wk)} only manifest {sorted(wk - set(q))}')
        cmpk = sorted((set(q) & set(w)) - RUNTIME[task])
        bad = {k: (q[k], w[k]) for k in cmpk if not same_v(q[k], w[k])}
        ok(f'k1 {t} every common key has the manifest value ({len(cmpk)} keys, RUNTIME {sorted(RUNTIME[task])} excepted)',
           not bad and len(cmpk) == len((set(q) & set(w)) - RUNTIME[task]), f'{l} {dict(list(bad.items())[:5])}')
        ok(f'k1 {t} -nd 0 and log_dir', q.get('num_device') == 0 and str(q.get('log_dir', '')).endswith('/SHD' if task == 'SHD' else '/MITBIH'),
           f"{q.get('num_device')} {q.get('log_dir')}")
        if task == 'SHD':
            c = e['COND']
            tg = f"{c}_pe{e.get('PE', '0')}" + (f"_ht{e['HT']}" if 'HT' in e else '') + ('_cz' if 'CAUSAL' in e else '')
            ok(f'k1 {t} run tag', q.get('tag') == [tg, f'seed{s}'], str(q.get('tag')))
            ok(f'k1 {t} epochs: gate 1, main 50', q.get('epoch') == (1 if st == 1 else 50))
        else:
            ok(f'k1 {t} run tag (exact string)', q.get('tag') == mit_tag(e['COND'], e.get('HT'), s), str(q.get('tag')))
            ok(f'k1 {t} epochs 30', q.get('epoch') == 30)
        kk = (task, e['SUITE'], key, s)
        ok(f'k2 {t} not repeated', kk not in seen, l)
        seen[kk] = T[f'new:{t}']['name']
        stage_of[kk] = st
        tags.add((kk[0], kk[1], tuple(q.get('tag') or ())))
want1 = {('SHD', R.SHD_GATE, 'gateF', '42'), ('SHD', R.SHD_GATE, 'gateD', '42'), ('MIT', R.MIT_GATE, 'gateF', '42'), ('MIT', R.MIT_GATE, 'gateD', '42')}
want2 = {('SHD', R.SHD_MAIN, k, s) for k in R.SHD_NEW for s in R.SEEDS} | {('MIT', R.MIT_MAIN, k, s) for k in R.MIT_NEW for s in R.SEEDS}
want = want1 | want2
ok('k2 queues: 4 + 70 lines', (len(Q1), len(Q2)) == (4, 70), f'{len(Q1)} / {len(Q2)}')
ok('k2 queue = the registered table (task x suite x condition x seed)', set(seen) == want,
   f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
for st, ws in ((1, want1), (2, want2)):
    got = {k for k, v in stage_of.items() if v == st}
    ok(f'k2 stage {st} = exactly its registered lines ({len(ws)})', got == ws, f'only queue {sorted(got - ws)[:3]} only table {sorted(ws - got)[:3]}')
ok('k2 stage 2: the 40 SHD lines come first', all('run_shd_qa30.sh' in l for l in Q2[:40]) and all('run_mitbih4.sh' in l for l in Q2[40:]))
names = [(k[0], k[1], v) for k, v in seen.items()]
ok('k2 distinct stdout names within a suite', len(set(names)) == len(names) and all(v != 'NONE' for *_, v in names))
ok('k2 distinct run tags within a suite', len(tags) == len(seen))
qr = {x.split('|')[0]: x.strip().split('|')[1:] for x in open(f'{sp}/qref.txt')}
ok('k2 STAGE=3 refused, no queue file', qr['stage3'][0] != '0' and qr['stage3'][1] == 'NOFILE', str(qr['stage3']))
ok('k2 an existing queue file is refused and kept', qr['exists'][0] != '0' and qr['exists'][1] == 'SAME', str(qr['exists']))
# ---------------- k3 twins
NAMEOPT = {'tag', 'log_dir'}
ALLOW = {'hippo_T', 'attn_causal', 'ssa_pe', 'neo_key_mem'}
for j, l in enumerate(Q2, 1):
    t = f'Q2_{j}'
    e, s = env(l)
    (q, _), _ = safe(T[f'new:{t}']['argv'])
    (b, _), eb = safe(T[f'new:T2_{j}']['argv'])
    d = {k for k in set(q or {}) | set(b or {}) if (q or {}).get(k) != (b or {}).get(k)}
    exp = set()
    if 'HT' in e: exp.add('hippo_T')
    if 'CAUSAL' in e: exp.add('attn_causal')
    if e.get('PE') == '1': exp.add('ssa_pe')
    if '_nkm' in e['COND']: exp.add('neo_key_mem')
    ok(f'k3 {t} vs its default twin: only {sorted(exp)} (+ names)', q is not None and b is not None and d - NAMEOPT == exp and exp <= ALLOW
       and b.get('hippo_T') == 4 and b.get('attn_causal') == 0 and b.get('ssa_pe') == 0 and b.get('neo_key_mem') == 'none', f'{l}: {sorted(d)} {eb}')
# ---------------- kn
def rejected(a, task, key, s):
    (q, _), e = safe(a)
    if q is None:
        return True
    M = MS if task == 'SHD' else MM
    w = want_cfg(M, key, s)
    if set(q) != want_keys(task, w):
        return True
    return any(not same_v(q[k], w[k]) for k in (set(q) & set(w)) - RUNTIME[task])
picks = {}
for j, l in enumerate(Q2, 1):
    e, s = env(l); task = 'SHD' if 'run_shd_qa30.sh' in l else 'MIT'; key = key_of(task, e)
    picks.setdefault((task, key), (T[f'new:Q2_{j}']['argv'], s))
for (task, key), (a1, s1) in sorted(picks.items()):
    ok(f'kn {task} {key}: the unmutated line passes', not rejected(a1, task, key, s1), a1[:80])
    if task == 'MIT':
        muts0 = [('--seq_len 186', re.sub(r'--seq_len \d+', '--seq_len 186', a1)), ('--num_channels 2', re.sub(r'--num_channels \d+', '--num_channels 2', a1))]
        for name, m in muts0:
            ok(f'kn {task} {key} mutation {name} is rejected (no longer skipped)', m != a1 and rejected(m, task, key, s1), name)
    th = re.search(r'--hippo_T (\d)', a1).group(1)
    muts = [('--hippo_T other', re.sub(r'--hippo_T \d', f'--hippo_T {"2" if th != "2" else "1"}', a1)),
            ('--attn_causal flipped', a1 + (' --attn_causal 0' if '--attn_causal 1' in a1 else ' --attn_causal 1')),
            ('--seed 1', re.sub(r'--seed \d+', '--seed 1', a1)), ('-e 3', re.sub(r' -e \d+ ', ' -e 3 ', a1))]
    if task == 'SHD':
        muts += [('--ssa_pe flipped', a1.replace(' --ssa_pe 0', '') if '--ssa_pe 0' in a1 else a1 + ' --ssa_pe 0'),
                 ('-lr 0.002', a1.replace(' -lr 0.001 ', ' -lr 0.002 ')), ('-bs 16', a1.replace(' -bs 32 ', ' -bs 16 '))]
    else:
        muts += [('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')), ('--ssa_pe removed', a1.replace(' --ssa_pe 0', ''))]
    if '--neo_key_mem' in a1:
        muts += [('--neo_key_mem swapped', re.sub(r'--neo_key_mem (\S+)', lambda m_: '--neo_key_mem ' + ('lif' if m_.group(1) == 'graded' else 'graded'), a1)),
                 ('--neo_key_mem none', re.sub(r'--neo_key_mem \S+', '--neo_key_mem none', a1))]
    for name, m in muts:
        ok(f'kn {task} {key} mutation {name} is rejected', m != a1 and rejected(m, task, key, s1), name)
(q, _), e = safe(T['new:Q2_1']['argv'] + ' --attn_causal 2')
ok('kn the parser refuses --attn_causal 2', q is None and 'parse error' in (e or ''), str(e))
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

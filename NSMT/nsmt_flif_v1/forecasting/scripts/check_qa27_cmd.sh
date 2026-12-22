#!/usr/bin/env bash
# MODI 2026-12-23 (qa27 M_cal, qa27_driver.sh; Codex BE P1-5 / P1-6 fixes): command check, nothing trained. A fake python prints its
# arguments and fails.
#   k0 the runner gained the suffix _nmlcal. The runner of the base commit (BASE, default 6dd0070fc) and the current one must give the
#      same command line and stdout name -- or the same refusal message -- for every line of
#      (a) the MIT-BIH queues of the earlier pools (qa13, qa13tok0, qa15 stages 1 / 2, qa16 stages 1 / 2), the qa29 queues (stage 1
#          gate, stage 2 lines without _nqk; integration 2026-12-23) and the qa27 gate line; the qa29 _nqk queue lines must be refused
#          by the base runner and equal, in the current one, the same line without _nqk plus --neo_key_neo 1 (names aside);
#      (b) every case label of the runner's COND switch (non-rd conditions; mix_* in 4 forms);
#      (c) every rd_<neuron>_<readout>[_acc][<suffix>] combination: 6 neurons x 5 readouts x 2 x 24 suffixes (all suffixes the base
#          runner knows, KDW=0.1 set for the _kd ones), bias off;
#      (d) env variants of the main conditions (PE=1, VAL=1, EPOCHS=1, PATCH=16, PATCH=16 STRIDE=8 LPAD=8, BS=256, WU=0, ASM=2,
#          HWD=10, DROP=0.1, PT=2,4,8,16) and wrong env values (PE=2, WDX=2, VPE=1, BS=0).
#      New suffixes of the parallel streams (union: _nmlcal qa27, _nqk qa29, _nlr qa30 if a runner suffix is ever added) on the same
#      grid (c): the base runner must refuse every one ('bad cond'); the current runner must refuse it ('bad cond') or, only for the
#      registered combinations (rd_pop_lif_memd_nmlcal, rd_pop_lif_spk_nqk), give exactly the twin line (_nml / no suffix) plus the
#      new option (--neo_mcal 1 / --neo_key_neo 1) -- an accepted new suffix outside this table is a FAIL, not skipped.
#      The 5 qa27 lines (_nmlcal) must be refused by the base runner ('bad cond') and accepted by the current one.
#   k1 every qa27 queue line is read by the training parser (classification/config.py) with no unknown option and no destination
#      given twice with different values; each _nmlcal line differs from the same line with _nml only in neo_mcal (1 vs 0) and the
#      names (tag, log_dir); neo_memoryless is True in both; neo_key_neo (qa29) and neo_linrec (qa30) are absent or 0 in every qa27
#      line and in the gate line
#   k2 the queues are exactly the registered table: stage 1 = 1 gate line (rd_pop_lif_memd_nml, seed 42, suite flif-v1-mitbih-qa27-repro),
#      stage 2 = 5 lines (rd_pop_lif_memd_nmlcal, seeds 42 / 7 / 2026 / 123 / 1024, suite flif-v1-mitbih-qa27t); distinct stdout names
#   kn the runner refuses _nmlcal on other models / readouts (rd_lif_memd, rd_pop_lif_spk, rd_pop_lif_memd_acc, rd_pop_lif_memr,
#      rd_dh_memd) and mixed new suffixes (_nmlcal_nqk, _nqk_nmlcal, rd_pop_lif_memd_nqk, _nmlcal_nlr); the checker rejects mutated
#      qa27 lines
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa27_cmd.sh <existing scratch parent outside any git checkout>
#   (a new folder qa27cmd.XXXXXX is made under it and printed; nothing existing is deleted, only that new folder's per-line run
#   folders). Run WITHOUT the conda LD_LIBRARY_PATH in the shell (qa16 note: bash's libtinfo warning would become the runner's first
#   output line).
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
[ -d "${1:?scratch parent}" ] || { echo "scratch parent $1 does not exist"; exit 1; }
SP=$(mktemp -d "$1/qa27cmd.XXXXXX") || exit 1; mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/classification/scripts"; echo "scratch: $SP"
BASE=${BASE:-6dd0070fc}
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
git show "$BASE:NSMT/$RM" > "$SP/old/$RM" || { echo "cannot read the base runner at $BASE"; exit 1; }
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa27_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa27_driver.sh >/dev/null || exit 1
: > "$SP/legacy.txt"
for d in qa13:2 qa13tok0:2 qa15:1 qa15:2 qa16:1 qa16:2 qa29:1 qa29:2; do
  QONLY=$SP/l.txt STAGE=${d#*:} bash $FS/${d%%:*}_driver.sh >/dev/null || exit 1; grep run_mitbih4 "$SP/l.txt" >> "$SP/legacy.txt"; done
grep -E '^COND=[a-z0-9_]+_nqk ' "$SP/legacy.txt" > "$SP/q29nqk.txt"; grep -vE '^COND=[a-z0-9_]+_nqk ' "$SP/legacy.txt" > "$SP/l2.txt"
mv "$SP/l2.txt" "$SP/legacy.txt"; [ -s "$SP/q29nqk.txt" ] || { echo "no qa29 _nqk queue line"; exit 1; }
cat "$SP/q1.txt" >> "$SP/legacy.txt"
# (b) every literal case label of the COND switch (not rd_* / mix_*), (c) the rd_* grid, (d) env variants
sed -n '/^case \$COND in/,/^esac/p' "$RM" | grep -oE '^  [a-z0-9_]+\)' | tr -d ' )' | sort -u > "$SP/labels.txt"
{ while read -r c; do echo "COND=$c SUITE=x bash $RM 42"; done < "$SP/labels.txt"
  for c in mix_none_fwd mix_lif_bidir mix_pop_bidir_L2 mix_flif_fwd_L3; do echo "COND=$c SUITE=x bash $RM 42"; done
  for n in lif flif pop_lif flif7 selflif dh; do for r in spk mem memd memr spkd; do for a in "" _acc; do
    for x in "" _nml _nshuf _kd_nml _kd_nshuf _kd_ntrep _ntrep _tepsl _tepsu _bdmean _bdsum _bdbnsum _bdhalf _bdgate _ltau _nqu _lfnml _lf _npos _mtqm _mtqs _fill _hq _kd; do
      k=""; [[ $x == _kd* ]] && k="KDW=0.1 "
      echo "COND=rd_${n}_${r}${a}${x} ${k}SUITE=x bash $RM 42"
    done; done; done; done
  for c in rd_pop_lif_memd rd_pop_lif_memd_nml spkall_lif rd_pop_lif_memd_nqu; do
    for e in "PE=1" "VAL=1" "EPOCHS=1" "PATCH=16" "PATCH=16 STRIDE=8 LPAD=8" "BS=256" "WU=0" "ASM=2" "WDX=1 HWD=10" "DROP=0.1" "PT=2,4,8,16" \
             "PE=2" "WDX=2" "VPE=1" "BS=0"; do echo "COND=$c $e SUITE=x bash $RM 7"; done; done
} > "$SP/grid.txt"
for n in lif flif pop_lif flif7 selflif dh; do for r in spk mem memd memr spkd; do for a in "" _acc; do for x in _nmlcal _nqk _nlr; do
  echo "COND=rd_${n}_${r}${a}${x} SUITE=x bash $RM 42"; done; done; done; done > "$SP/newsuf.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended (the runner's 2nd argument)
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"; [ "$which" = old ] && cmd=${cmd//bash $RM/bash $SP/old/$RM}
  ( export RES=$d/res LOG=$d/log; eval "$cmd 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$n|$(head -1 "$d/runner.out" | cut -c1-120)|$a" >> "$SP/argv.txt"
  rm -rf "$d"
}
j=0; while read -r l; do j=$((j+1)); run "Q$j" new "$l"; run "q$j" old "$l"
  run "B$j" new "${l/_nmlcal /_nml }"; done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
j=0; while read -r l; do j=$((j+1)); run "K$j" new "$l"; run "k$j" old "$l"; run "KT$j" new "${l/_nqk / }"; done < "$SP/q29nqk.txt"
j=0; while read -r l; do j=$((j+1)); run "R$j" new "$l"; run "r$j" old "$l"; done < "$SP/grid.txt"
j=0; while read -r l; do j=$((j+1)); run "N$j" new "$l"; run "n$j" old "$l"
  c=${l%% *}; c=${c#COND=}; tw=""
  case $c in *_nmlcal) tw=${c%_nmlcal}_nml ;; *_nqk) tw=${c%_nqk} ;; *_nlr) tw=${c%_nlr} ;; esac
  run "T$j" new "COND=$tw SUITE=x bash $RM 42"; done < "$SP/newsuf.txt"
for c in rd_lif_memd_nmlcal rd_pop_lif_spk_nmlcal rd_pop_lif_memd_acc_nmlcal rd_pop_lif_memr_nmlcal rd_dh_memd_nmlcal \
         rd_pop_lif_memd_nmlcal_nqk rd_pop_lif_memd_nqk_nmlcal rd_pop_lif_memd_nqk rd_pop_lif_memd_nmlcal_nlr rd_pop_lif_memd_nlr_nmlcal; do
  run "X_$c" new "COND=$c SUITE=x bash $RM 42"; done
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" <<'EOF'
import argparse, re, sys
sp, clsdir = sys.argv[1:3]
sys.path.insert(0, clsdir)
import config as C                     # the training parser (classification/config.py)
_orig = argparse.ArgumentParser.parse_args
CAP = {}
def _cap(self, args=None, namespace=None):
    CAP['p'] = self
    return _orig(self, args, namespace)
argparse.ArgumentParser.parse_args = _cap
L, OUT, MSG = {}, {}, {}
for ln in open(f'{sp}/argv.txt'):
    t, n, m, a = ln.rstrip('\n').split('|', 3)
    L[t], OUT[t], MSG[t] = a, n, m
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
Q1, Q2, LG, GR, NS, QK = rd('q1.txt'), rd('q2.txt'), rd('legacy.txt'), rd('grid.txt'), rd('newsuf.txt'), rd('q29nqk.txt')
fail, CNT = [], [0, 0]
def ok(n, c, m=''):
    if not c:
        print('FAIL ' + n + (f'  {m}' if m else ''))
        fail.append(n)
    CNT[0 if c else 1] += 1
class Bad(Exception):
    pass
def opts(a):
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    argv = t[i + 1:]
    old = sys.argv
    sys.argv = ['train.py'] + argv
    try:
        ns = vars(C.parse_arguments())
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
            val = getattr(CAP['p'].parse_known_args([x] + argv[k + 1:j])[0], d)
            if d in seen and seen[d][1] != val:
                raise Bad(f'{d} given twice with different values ({seen[d][0]} {seen[d][1]}, {x} {val})')
            seen.setdefault(d, (x, val))
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    return ns
def safe(a):
    try:
        return opts(a), None
    except Bad as e:
        return None, str(e)
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/')
def same(a, b):
    if L[a] == '' and L[b] == '':                     # both refused: the same message
        return MSG[a] == MSG[b] and MSG[a] != ''
    return norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
# ---- k0
for j, l in enumerate(LG, 1):
    ok(f'k0 legacy / gate line {j}: base runner = current runner', same(f'L{j}', f'l{j}'), l)
acc_old = sum(L[f'r{j}'] != '' for j in range(1, len(GR) + 1))
for j, l in enumerate(GR, 1):
    ok(f'k0 grid line {j}: base runner = current runner (command or refusal)', same(f'R{j}', f'r{j}'), f'{l} | {MSG[f"r{j}"]} | {MSG[f"R{j}"]}')
print(f'k0: {len(LG)} legacy / gate lines, {len(GR)} grid lines ({acc_old} accepted by the base runner, {len(GR) - acc_old} refused)')
for j, l in enumerate(QK, 1):
    ok(f'k0 qa29 _nqk queue line {j}: refused by the base runner', L[f'k{j}'] == '' and MSG[f'k{j}'].startswith('bad cond'), MSG[f'k{j}'])
    q, e = safe(L[f'K{j}'])
    t, et = safe(L[f'KT{j}'])
    ok(f'k0 qa29 _nqk queue line {j}: it and its twin (no _nqk) parse in the current runner', q is not None and t is not None, f'{e} {et} {l}')
    if q is None or t is None:
        continue
    d = {k for k in set(q) | set(t) if q.get(k) != t.get(k)}
    ok(f'k0 qa29 _nqk queue line {j}: = twin + neo_key_neo 1 (names aside), neo_mcal 0', d - {'tag', 'log_dir'} == {'neo_key_neo'}
       and q['neo_key_neo'] == 1 and t['neo_key_neo'] == 0 and q.get('neo_mcal', 0) == 0 and q['seed'] == int(l.split()[-1]), str(sorted(d)))
print(f'k0: {len(QK)} qa29 _nqk queue lines')
for j, l in enumerate(Q2, 1):
    ok(f'k0 Q{j}: refused by the base runner (bad cond), accepted by the current one',
       L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('bad cond') and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
# ---- k0 new suffixes (union of the parallel streams); an accepted new suffix outside the table is a FAIL
NAME = {'tag', 'log_dir'}
NEWOK = {'rd_pop_lif_memd_nmlcal': ('neo_mcal', 1), 'rd_pop_lif_spk_nqk': ('neo_key_neo', 1)}
acc_new = []
for j, l in enumerate(NS, 1):
    c = l.split()[0][len('COND='):]
    ok(f'k0 new suffix {c}: refused by the base runner', L[f'n{j}'] == '' and MSG[f'n{j}'].startswith('bad cond'), MSG[f'n{j}'])
    if L[f'N{j}'] == '':
        ok(f'k0 new suffix {c}: refused by the current runner with bad cond', MSG[f'N{j}'].startswith('bad cond'), MSG[f'N{j}'])
        continue
    acc_new.append(c)
    if c not in NEWOK:
        ok(f'k0 new suffix {c}: accepted by the current runner but not in the registered table', False, L[f'N{j}'])
        continue
    q, e = safe(L[f'N{j}'])
    t, et = safe(L[f'T{j}'])
    ok(f'k0 new suffix {c}: it and its twin parse', q is not None and t is not None, f'{e} {et}')
    if q is None or t is None:
        continue
    d = {k for k in set(q) | set(t) if q.get(k) != t.get(k)}
    key, val = NEWOK[c]
    ok(f'k0 new suffix {c}: = twin + {key} {val} (names aside)', d - NAME == {key} and q[key] == val and t.get(key, 0) == 0
       and OUT[f'N{j}'] != OUT[f'T{j}'], str(sorted(d)))
print(f'k0: {len(NS)} new-suffix lines, accepted by the current runner: {acc_new}')
ok('k0 the qa27 combination rd_pop_lif_memd_nmlcal is accepted by the current runner', 'rd_pop_lif_memd_nmlcal' in acc_new, str(acc_new))
ok('k0 (integration) the qa29 combination rd_pop_lif_spk_nqk is accepted by the current runner', 'rd_pop_lif_spk_nqk' in acc_new, str(acc_new))
# ---- k1
for j, l in enumerate(Q2, 1):
    q, e = safe(L[f'Q{j}'])
    b, eb = safe(L[f'B{j}'])
    ok(f'k1 Q{j} parsed by the training parser, no conflicting repeat', q is not None and b is not None, f'{l} {e} {eb}')
    if q is None or b is None:
        continue
    d = {k for k in set(q) | set(b) if q.get(k) != b.get(k)}
    ok(f'k1 Q{j} vs the same line with _nml: only neo_mcal (+ names); neo_memoryless in both',
       d - NAME == {'neo_mcal'} and q['neo_mcal'] == 1 and b['neo_mcal'] == 0 and q['neo_memoryless'] is True and b['neo_memoryless'] is True
       and q['ssa_pe'] == 0 and q['epoch'] == 30 and q['seed'] == int(l.split()[-1]), str(sorted(d)))
    ok(f'k1 Q{j}: neo_key_neo / neo_linrec absent or 0', all(q.get(k, 0) in (0, False) for k in ('neo_key_neo', 'neo_linrec')),
       str({k: q.get(k) for k in ('neo_key_neo', 'neo_linrec')}))
g, eg = safe(L['L%d' % len(LG)])
ok('k1 gate line parsed, neo_mcal 0, neo_memoryless', g is not None and g['neo_mcal'] == 0 and g['neo_memoryless'] is True and g['seed'] == 42, str(eg))
ok('k1 gate line: neo_key_neo / neo_linrec absent or 0', g is not None and all(g.get(k, 0) in (0, False) for k in ('neo_key_neo', 'neo_linrec')))
# ---- k2
ok('k2 stage 1 = the gate line', Q1 == ['COND=rd_pop_lif_memd_nml SUITE=flif-v1-mitbih-qa27-repro bash nsmt_flif_v1/classification/scripts/run_mitbih4.sh 42'], str(Q1))
ok('k2 stage 2 = 5 _nmlcal lines, seeds 42 7 2026 123 1024, suite flif-v1-mitbih-qa27t',
   Q2 == [f'COND=rd_pop_lif_memd_nmlcal SUITE=flif-v1-mitbih-qa27t bash nsmt_flif_v1/classification/scripts/run_mitbih4.sh {s}'
          for s in (42, 7, 2026, 123, 1024)], str(Q2))
names = [OUT[f'Q{j}'] for j in range(1, len(Q2) + 1)]
ok('k2 distinct stdout names', len(set(names)) == len(names) and 'NONE' not in names, str(names))
ok('k2 stdout names carry the condition and seed', all(f'mitbih_rd_pop_lif_memd_nmlcal_lr0.01_v0_wdx_seed{s}_' in n
   for n, s in zip(names, (42, 7, 2026, 123, 1024))), str(names))
# ---- kn
for c in ('rd_lif_memd_nmlcal', 'rd_pop_lif_spk_nmlcal', 'rd_pop_lif_memd_acc_nmlcal', 'rd_pop_lif_memr_nmlcal', 'rd_dh_memd_nmlcal',
          'rd_pop_lif_memd_nmlcal_nqk', 'rd_pop_lif_memd_nqk_nmlcal', 'rd_pop_lif_memd_nqk', 'rd_pop_lif_memd_nmlcal_nlr',
          'rd_pop_lif_memd_nlr_nmlcal'):
    ok(f'kn runner refuses {c}', L[f'X_{c}'] == '' and MSG[f'X_{c}'].startswith('bad cond'), MSG[f'X_{c}'])
a1 = L['Q1']
def rejected(a):
    q, e = safe(a)
    if q is None:
        return True
    return not (q['neo_mcal'] == 1 and q['neo_memoryless'] is True and q['epoch'] == 30 and q['lr'] == 0.01 and q['batch_size'] == 512
                and q['ssa_pe'] == 0 and q['seed'] == 42 and q['neo_readout'] == 'memd' and q['neo_res'] == 'ms' and not q['mitbih_val']
                and q['patch_size'] == 32)
ok('kn the unmutated qa27 line passes the checker', not rejected(a1))
for name, m in (('-e 90', a1.replace(' -e 30 ', ' -e 90 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')),
                ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 ')), ('--neo_mcal 0', a1.replace('--neo_mcal 1', '--neo_mcal 0')),
                ('--neo_memoryless removed', a1.replace(' --neo_memoryless', '')), ('--ssa_pe 0 removed', a1.replace(' --ssa_pe 0', '')),
                ('--mitbih_val added', a1 + ' --mitbih_val'), ('conflict --neo_mcal 1 then 0', a1 + ' --neo_mcal 0'),
                ('--patch_size 16 added', a1 + ' --patch_size 16'), ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1)),
                ('unknown option', a1 + ' --neo_mcal_iters 3')):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF

#!/usr/bin/env bash
# MODI 2026-11-29 (same-patch fairness check + Neocortex order / memory controls, user request 11-29): command-line check of
# run_ett_mixer.sh (new env PATCH) and run_ett_dual.sh (new rd_* suffixes _nml / _nshuf), before / after. The runners are copied into a
# fake tree with a fake python that records its arguments, so nothing trains and no repository file is touched.
#   old: every COND of each runner x ETTh2 / ETTm2 x H96 / H720 x 7 env sets must give the same arguments (and the same refusals)
#   new: mixer PATCH=16 / 32 = the old arguments + '--patch_size P' after the dataset / lr flags (argparse keeps the last), tag and
#        stdout name + _p<P>; dual rd_pop_lif_memd_{nml,nshuf} (+ PATCH=32) = rd_pop_lif_memd (+ PATCH=32) + '--neo_memoryless' /
#        '--neo_shuffle', tag and stdout name with the suffix
#   invalid: mixer PATCH 5 / 50 / 0 / abc, dual rd_pop_lif_memd_nshuf_acc / rd_pop_lif_nml / rd_pop_lif_memd_nml_nshuf stop before python
# usage: bash check_p32_cmd.sh <mixer before> <mixer after> <dual before> <dual after> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; DB=${3:?}; DA=${4:?}; T=${5:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/fake/nsmt_flif_v1/classification" "$T/args"
S="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$DB" "$S/run_db.sh"; cp "$DA" "$S/run_da.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {   # run <runner> <tag> <env...> -- <args...>   -> echoes rc
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" RES="$T/res/$w" LOG="$T/log/$w" SUITE=chk bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/(log|res)/[a-z]+#X#g" "$1"; }
ENVS=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1")
compare_old() {   # compare_old <before> <after> <conds...>
  local b=$1 a=$2; shift 2
  for c in "$@"; do for ds in ETTh2 ETTm2; do for pl in 96 720; do for e in "${ENVS[@]}"; do
    n=$((n+1)); read -r -a EV <<<"$e"
    run $b o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run $a o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
    if [ ! -s "$T/args/$b.o$n" ] && [ ! -s "$T/args/$a.o$n" ]; then
      if diff -q <(norm "$T/args/$b.o$n.out") <(norm "$T/args/$a.o$n.out") > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $c $ds $pl $e"; fail=1; fi
    elif [ -s "$T/args/$b.o$n" ] && [ -s "$T/args/$a.o$n" ] && diff -q <(norm "$T/args/$b.o$n") <(norm "$T/args/$a.o$n") > /dev/null; then same=$((same+1))
    else echo "DIFF $c $ds $pl $e"; fail=1; fi
  done; done; done; done
}
MC=$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$MB" | sort -u)
DC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$DB" | sort -u) rd_lif_spk rd_lif_mem_acc rd_flif_memd rd_pop_lif_memd rd_pop_lif_memd_acc rd_pop_lif_spk rd_pop_lif_mem"
compare_old mb ma $MC; echo "mixer old conditions: $same / $n identical"; s1=$same; n1=$n
compare_old db da $DC; echo "dual old conditions: $((same - s1)) / $((n - n1)) identical"
python_check() {   # python_check <base args> <new args> <expected extra flags> <expected tag suffix> <tag base suffix>
  python3 - "$@" <<'EOF'
import re, sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); flags = sys.argv[3].split(); sfx = sys.argv[4]
ti_b, ti_a = b.index('--tag'), a.index('--tag')
okt = a[ti_a + 1] == b[ti_b + 1] + sfx
rb = [re.sub(r'/(log|res)/[a-z]+', '', x) for x in b[:ti_b] + b[ti_b + 2:]]; ra = [re.sub(r'/(log|res)/[a-z]+', '', x) for x in a[:ti_a] + a[ti_a + 2:]]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
okf = sorted(extra) == sorted(flags)
def last(lst, k):
    idx = [i for i, x in enumerate(lst) if x == k]; return lst[idx[-1] + 1] if idx else None
okl = all(last(a, flags[i]) == flags[i + 1] for i in range(len(flags)) if flags[i] == '--patch_size')
print('OK' if okt and okf and okl else f'BAD tag {okt} ({a[ti_a + 1]}) flags {okf} {extra} last {okl}')
EOF
}
k=0
for P in 16 32; do for ds in ETTh2 ETTm2; do for pl in 96 720; do for e in "X=0" "LR=0.001"; do
  k=$((k+1)); read -r -a EV <<<"$e"
  run mb p$k COND=spkall_lif "${EV[@]}" -- $ds $pl 7 0 > /dev/null; run ma p$k COND=spkall_lif PATCH=$P "${EV[@]}" -- $ds $pl 7 0 > /dev/null
  r=$(python_check "$T/args/mb.p$k" "$T/args/ma.p$k" "--patch_size $P" "_p$P"); [ "$r" = OK ] || { echo "NEW mixer PATCH=$P $ds $pl $e: $r"; fail=1; }
  lr_=""; [ "$e" = "LR=0.001" ] && lr_="_lr0.001"
  so=$(ls "$T/log/ma" | grep '\.stdout$'); [[ $so == "ett_${ds}_p${pl}_spkall_lif_p${P}${lr_}_seed7_"* ]] || { echo "STDOUT mixer $P $ds $pl $e: $so"; fail=1; }
done; done; done; done
echo "new mixer settings: $k checked"
k=0
for c in nml nshuf; do F=--neo_memoryless; [ $c = nshuf ] && F=--neo_shuffle
  for ds in ETTh2 ETTm2; do for pl in 96 720; do for e in "PATCH=32" "X=0"; do
    k=$((k+1)); read -r -a EV <<<"$e"
    run da q$k COND=rd_pop_lif_memd "${EV[@]}" -- $ds $pl 2026 0 > /dev/null; run da c$k COND=rd_pop_lif_memd_$c "${EV[@]}" -- $ds $pl 2026 0 > /dev/null
    p_=""; [ "$e" = "PATCH=32" ] && p_="_p32"
    # the tag of the control = rd_pop_lif_memd_<c><_p32>: compare to the base tag with the suffix inserted before _p32
    r=$(python3 - "$T/args/da.q$k" "$T/args/da.c$k" "$F" "_$c" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); flag, sfx = sys.argv[3], sys.argv[4]
tb, ta = b[b.index('--tag') + 1], a[a.index('--tag') + 1]
exp_tag = tb.replace('rd_pop_lif_memd', 'rd_pop_lif_memd' + sfx, 1)
rb = [x for i, x in enumerate(b) if i not in (b.index('--tag') + 1,)]; ra = [x for i, x in enumerate(a) if i not in (a.index('--tag') + 1,)]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
print('OK' if ta == exp_tag and extra == [flag] else f'BAD tag {ta} vs {exp_tag} extra {extra}')
EOF
)
    [ "$r" = OK ] || { echo "NEW dual $c $ds $pl $e: $r"; fail=1; }
    so=$(ls "$T/log/da" | grep '\.stdout$'); [[ $so == "ett_${ds}_p${pl}_rd_pop_lif_memd_${c}${p_}_seed2026_"* ]] || { echo "STDOUT dual $c $ds $pl $e: $so"; fail=1; }
  done; done; done
done
echo "new dual controls: $k checked"
nr=0
for spec in "ma spkall_lif PATCH=5" "ma spkall_lif PATCH=50" "ma spkall_lif PATCH=0" "ma spkall_lif PATCH=abc" \
            "da rd_pop_lif_memd_nshuf_acc X=0" "da rd_pop_lif_nml X=0" "da rd_pop_lif_memd_nml_nshuf X=0"; do
  read -r w c e <<<"$spec"; nr=$((nr+1))
  rc=$(run $w r$nr COND=$c $e -- ETTh2 96 42 0)
  if [ -s "$T/args/$w.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid values: $nr checked"
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

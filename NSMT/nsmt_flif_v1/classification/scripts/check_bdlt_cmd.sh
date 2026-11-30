#!/usr/bin/env bash
# MODI 2026-11-30 (bidirectional Neocortex + learnable tau, user decision 11-30): command-line check of run_mitbih4.sh and run_ett_dual.sh
# before / after the new rd_* suffixes _bd<mean|sum|bnsum|half|gate> / _ltau. Fake tree + fake python that records its arguments:
# nothing trains, no repository file is touched.
#   old: every condition of each runner (+ the rd_* family with its old suffixes) x env sets give the same arguments (and refusals)
#   new: rd_<n>_memd_bd<m> / _ltau = the same command as rd_<n>_memd + exactly '--neo_bidir_merge <m>' / '--neo_learn_tau 1',
#        the tag starts with the condition, the stdout name carries the condition
#   invalid: _bd on a spk / mem readout or with _acc, _ltau on f-LIF, _ltau with WDX=0 -> stop before python
#   queue: every line of the bdlt queue reaches python and gives a distinct stdout name and (tag, task, cell, seed)
# usage: bash check_bdlt_cmd.sh <mitbih before> <mitbih after> <ett before> <ett after> <queue file> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; EB=${3:?}; EA=${4:?}; QF=${5:?}; T=${6:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/classification/scripts" "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/args"
S="$T/fake/nsmt_flif_v1/classification/scripts"; FW="$T/fake/nsmt_flif_v1/classification"; SF="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$EB" "$SF/run_eb.sh"; cp "$EA" "$SF/run_ea.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\n[ "$1" = - ] && exit 0\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {   # run <runner> <tag> <env...> -- <args...>; prints the exit code
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$FW/log" "$FW/results" "$T/log/$w" "$T/res/$w"
  local d=$S; [[ $w == e* ]] && { d=$SF; envs+=("RES=$T/res/$w" "LOG=$T/log/$w"); }
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" bash "$d/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/fake#X#g; s#$T/(log|res)/[a-z]+#Y#g; s#_20[0-9]{6}_#_D_#g" "$1"; }
cmp_pair() {   # cmp_pair <before> <after> <n> <label>
  if [ ! -s "$T/args/$1.o$3" ] && [ ! -s "$T/args/$2.o$3" ]; then
    if diff -q <(norm "$T/args/$1.o$3.out" | grep -v '^SKIP') <(norm "$T/args/$2.o$3.out" | grep -v '^SKIP') > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $4"; fail=1; fi
  elif [ -s "$T/args/$1.o$3" ] && [ -s "$T/args/$2.o$3" ] && diff -q <(norm "$T/args/$1.o$3") <(norm "$T/args/$2.o$3") > /dev/null; then same=$((same+1))
  else echo "DIFF $4"; fail=1; fi
}
# ---- old conditions, MIT-BIH
MENV=("X=0" "LR=0.003" "VAL=1" "WDX=0" "PE=1" "BS=256 WU=2" "AUXS=1" "EPOCHS=1")
MC="$(sed -nE 's/^  ([a-z0-9_]+)\) .*/\1/p' "$MB" | sort -u)"
for n_ in lif flif pop_lif; do for r_ in spk mem memd; do for a_ in "" _acc; do for x_ in "" _nml _nshuf; do MC="$MC rd_${n_}_${r_}$a_$x_"; done; done; done; done
MC="$MC mix_pop_bidir mix_lif_fwd_L2 rd_bad_memd"
for c in $MC; do for e in "${MENV[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run mb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null; run ma o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null
  cmp_pair mb ma $n "mitbih $c $e"
done; done
nm=$n
# ---- old conditions, ETT
EENV=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=32 STRIDE=32" "EMB=32 TL=2" "PATCH=32 PT=1.463,2.417,4.395,8.385")
EC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$EB" | sort -u)"
for n_ in lif flif pop_lif; do for r_ in spk memd; do for x_ in "" _acc _nml _nshuf; do EC="$EC rd_${n_}_${r_}$x_"; done; done; done
for c in $EC; do for ds in ETTh2 ETTm2; do for pl in 96 720; do for e in "${EENV[@]}"; do
  [ "$pl" = 720 ] && [ "$e" != X=0 ] && [ "$e" != PATCH=32 ] && continue
  n=$((n+1)); read -r -a EV <<<"$e"
  run eb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run ea o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
  cmp_pair eb ea $n "ett $c $ds $pl $e"
done; done; done; done
reached=$(find "$T/args" -name '[me][ab].o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical (MIT-BIH $nm, ETT $((n - nm)); $reached / $((2 * n)) reached python)"
# ---- new suffixes
newchk() {   # newchk <before args> <after args> <extra flags, space separated> <new cond>
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); want, cond = sys.argv[3].split(), sys.argv[4]
ta = a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
ok = sorted(extra) == sorted(want) and a.count(want[0]) == 1 and ta.startswith(cond)
print('OK' if ok else f'BAD tag {ta} extra {extra}')
EOF
}
k=0
for nn in pop_lif lif; do for v in bdmean:mean bdsum:sum bdbnsum:bnsum bdhalf:half bdgate:gate ltau:1; do
  x=${v%%:*}; m=${v#*:}; [ "$x" = ltau ] && fl="--neo_learn_tau 1" || fl="--neo_bidir_merge $m"
  k=$((k+1)); c=rd_${nn}_memd
  run ma b$k "COND=$c" "SUITE=chk" -- 7 0 > /dev/null; run ma n$k "COND=${c}_$x" "SUITE=chk" -- 7 0 > /dev/null
  r=$(newchk "$T/args/ma.b$k" "$T/args/ma.n$k" "$fl" "${c}_$x"); [ "$r" = OK ] || { echo "NEW mitbih ${c}_$x: $r"; fail=1; }
  so=$(ls "$FW/log/chk" | grep '\.stdout$'); [[ $so == "mitbih_${c}_${x}_lr0.01_v0_wdx_seed7_"* ]] || { echo "STDOUT mitbih ${c}_$x: $so"; fail=1; }
  if [ $nn = pop_lif ]; then for ds in ETTh2 ETTm2; do
    k=$((k+1))
    run ea b$k "COND=$c" "SUITE=chk" PATCH=32 -- $ds 720 2026 0 > /dev/null; run ea n$k "COND=${c}_$x" "SUITE=chk" PATCH=32 -- $ds 720 2026 0 > /dev/null
    r=$(newchk "$T/args/ea.b$k" "$T/args/ea.n$k" "$fl" "${c}_$x"); [ "$r" = OK ] || { echo "NEW ett ${c}_$x $ds: $r"; fail=1; }
    so=$(ls "$T/log/ea" | grep '\.stdout$'); [[ $so == "ett_${ds}_p720_${c}_${x}_p32_seed2026_"* ]] || { echo "STDOUT ett ${c}_$x: $so"; fail=1; }
  done; fi
done; done
echo "new suffixes: $k checked"
nr=0
for spec in "ma rd_pop_lif_spk_bdmean X=0" "ma rd_pop_lif_mem_bdgate X=0" "ma rd_pop_lif_memd_acc_bdmean X=0" "ma rd_flif_memd_ltau X=0" "ma rd_pop_lif_memd_ltau WDX=0" \
            "ea rd_pop_lif_spk_bdhalf X=0" "ea rd_pop_lif_memd_acc_bdsum X=0" "ea rd_flif_memd_ltau X=0" "ea rd_lif_memd_ltau WDX=0" "ma rd_pop_lif_memd_bdmax X=0"; do
  read -r w c e <<<"$spec"; nr=$((nr+1))
  if [ "$w" = ma ]; then rc=$(run ma r$nr "COND=$c" SUITE=chk "$e" -- 42 0); else rc=$(run ea r$nr "COND=$c" SUITE=chk "$e" -- ETTh2 96 42 0); fi
  if [ -s "$T/args/$w.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid conditions: $nr checked"
# ---- queue
: > "$T/names.txt"; nq=0
while read -r line; do
  [ -z "$line" ] && continue
  read -r -a W <<<"$line"; envs=(); i=0
  while [[ ${W[$i]} == *=* ]]; do envs+=("${W[$i]/#SUITE=*/SUITE=chk}"); i=$((i+1)); done
  [ "${W[$i]}" = bash ] || { echo "QUEUE LINE FORMAT: $line"; fail=1; continue; }
  nq=$((nq+1))
  case ${W[$((i+1))]} in
    */run_mitbih4.sh) w=ma; args=("${W[$((i+2))]}" 0); key="mitbih - - ${W[$((i+2))]}"; od="$FW/log/chk" ;;
    */run_ett_dual.sh) w=ea; args=("${W[$((i+2))]}" "${W[$((i+3))]}" "${W[$((i+4))]}" 0); key="ett ${W[$((i+2))]} ${W[$((i+3))]} ${W[$((i+4))]}"; od="$T/log/ea" ;;
    *) echo "QUEUE RUNNER: $line"; fail=1; continue ;;
  esac
  run $w q$nq "${envs[@]}" -- "${args[@]}" > /dev/null
  [ -s "$T/args/$w.q$nq" ] || { echo "QUEUE LINE REFUSED: $line"; fail=1; continue; }
  so=$(ls "$od" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/$w.q$nq"); echo "$so $tg $key" >> "$T/names.txt"
done < "$QF"
u1=$(awk '{print $1}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $2, $3, $4, $5, $6, $7}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (tag, task, cell, seed): $u2"
[ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

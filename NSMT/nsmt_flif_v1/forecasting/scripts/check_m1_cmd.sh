#!/usr/bin/env bash
# MODI 2026-12-01 (m1 batch: order-blind head, pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-01): command-line check of
# run_ett_dual.sh and run_ett_mixer.sh before / after the new env HEAD. Fake tree + fake python that records its arguments: nothing trains, no repository file
# is touched (after check_taum_cmd.sh, 11-30).
#   old: every COND of the runner (+ the rd_* family used here) x ETTh1 / ETTh2 / ETTm1 / ETTm2 x H96 / H720 x 13 env sets give the same
#        arguments (and the same refusals)
#   new: HEAD=mean = the same command without HEAD + '--fc_head mean', tag + _hmean, stdout name with _hmean after the other env parts,
#        RESULT echo line carries head=
#   invalid: HEAD=flat, HEAD=x, HEAD=mean with DROP -> stop before python
#   queue: every line of the m1 queues gives a distinct stdout name and (tag, cell, seed)
# usage: bash check_m1_cmd.sh <dual before> <dual after> <mixer before> <mixer after> <queue file> <scratch dir>
set -u
DB=${1:?}; DA=${2:?}; MB=${3:?}; MA=${4:?}; QF=${5:?}; T=${6:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/fake/nsmt_flif_v1/classification" "$T/args"
S="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$DB" "$S/run_db.sh"; cp "$DA" "$S/run_da.sh"; cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" RES="$T/res/$w" LOG="$T/log/$w" SUITE=chk bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/(log|res)/[a-z]+#X#g" "$1"; }
ENVS=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=12" "PATCH=32 STRIDE=32" "EMB=32 TL=2" "PATCH=32 STRIDE=8" "PATCH=16" "PATCH=32 PT=1.463,2.417,4.395,8.385")
for RP in d m; do
[ $RP = d ] && RB="$DB" || RB="$MB"
DC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$RB" | sort -u) rd_lif_memd rd_flif_memd rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf rd_pop_lif_spk rd_pop_lif_memd_acc rd_pop_lif_memd_ltau rd_lif_memd_ltau rd_pop_lif_memd_bdmean rd_pop_lif_memd_bdhalf"
for c in $DC; do for ds in ETTh1 ETTh2 ETTm1 ETTm2; do for pl in 96 720; do for e in "${ENVS[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run ${RP}b o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run ${RP}a o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
  if [ ! -s "$T/args/${RP}b.o$n" ] && [ ! -s "$T/args/${RP}a.o$n" ]; then
    if diff -q <(norm "$T/args/${RP}b.o$n.out") <(norm "$T/args/${RP}a.o$n.out") > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $RP $c $ds $pl $e"; fail=1; fi
  elif [ -s "$T/args/${RP}b.o$n" ] && [ -s "$T/args/${RP}a.o$n" ] && diff -q <(norm "$T/args/${RP}b.o$n") <(norm "$T/args/${RP}a.o$n") > /dev/null; then same=$((same+1))
  else echo "DIFF $RP $c $ds $pl $e"; fail=1; fi
done; done; done; done
reached=$(find "$T/args" -name '[dm][ab].o*' ! -name '*.out' -size +0 | wc -l)
done
echo "old conditions: $same / $n identical ($reached / $((2 * n)) reached python)"
k=0
for c in rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf rd_lif_memd nsmt4q_pop_lif_msn spkall_lif spkall_pop_lif; do
  w=da; [[ $c == spkall_* ]] && w=ma
  for ds in ETTh1 ETTm1 ETTm2; do for pl in 96 720; do
    k=$((k+1))
    run $w b$k "COND=$c" PATCH=32 -- $ds $pl 7 0 > /dev/null; run $w n$k "COND=$c" PATCH=32 HEAD=mean -- $ds $pl 7 0 > /dev/null
    r=$(python3 - "$T/args/$w.b$k" "$T/args/$w.n$k" <<'EOF2'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n')
if len(b) < 3 or len(a) < 3: print('EMPTY'); sys.exit(0)
tb, ta = b[b.index('--tag') + 1], a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
okf = extra == ['--fc_head', 'mean'] and a.count('--fc_head') == 1 and a[a.index('--fc_head') + 1] == 'mean'
print('OK' if okf and ta == tb + '_hmean' else f'BAD tag {tb} -> {ta} extra {extra}')
EOF2
)
    [ "$r" = OK ] || { echo "NEW $c $ds $pl: $r"; fail=1; }
    so=$(ls "$T/log/$w" | grep '\.stdout$'); [[ $so == "ett_${ds}_p${pl}_${c}_p32_hmean_seed7_"* ]] || { echo "STDOUT $c: $so"; fail=1; }
  done; done
done
grep -q 'HEAD:+ head=\$HEAD' "$DA" && grep -q 'HEAD:+ head=\$HEAD' "$MA" || { echo "RESULT line has no head="; fail=1; }
echo "new HEAD settings: $k checked"
nr=0
for spec in "rd_pop_lif_memd HEAD=flat" "rd_pop_lif_memd HEAD=x" "rd_pop_lif_memd HEAD=mean DROP=0.1" "spkall_lif HEAD=Mean" "spkall_lif HEAD=flat" "spkall_lif HEAD=mean DROP=0.1"; do
  read -r c e1 e2 <<<"$spec"; nr=$((nr+1)); w=da; [[ $c == spkall_* ]] && w=ma
  rc=$(run $w r$nr COND=$c PATCH=32 $e1 ${e2:-X=0} -- ETTh2 96 42 0)
  if [ -s "$T/args/$w.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid values: $nr checked"
: > "$T/names.txt"; nq=0
while read -r line; do
  [ -z "$line" ] && continue
  read -r -a W <<<"$line"; envs=(); i=0
  while [[ ${W[$i]} == *=* ]]; do envs+=("${W[$i]}"); i=$((i+1)); done
  [ "${W[$i]}" = bash ] || { echo "QUEUE LINE FORMAT: $line"; fail=1; continue; }
  ds=${W[$((i+2))]}; pl=${W[$((i+3))]}; s=${W[$((i+4))]}
  nq=$((nq+1)); envs=("${envs[@]/#SUITE=*/X=0}")
  case ${W[$((i+1))]} in */run_ett_dual.sh) w=da ;; */run_ett_mixer.sh) w=ma ;; *) echo "QUEUE RUNNER: $line"; fail=1; continue ;; esac
  run $w q$nq "${envs[@]}" -- $ds $pl $s 0 > /dev/null
  [ -s "$T/args/$w.q$nq" ] || { echo "QUEUE LINE REFUSED: $line"; fail=1; continue; }
  so=$(ls "$T/log/$w" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/$w.q$nq"); echo "$so $tg $ds $pl $s" >> "$T/names.txt"
done < "$QF"
u1=$(awk '{print $1}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $2, $3, $4, $5, $6}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (tag, cell, seed): $u2"
[ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

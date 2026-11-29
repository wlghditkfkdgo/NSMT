#!/usr/bin/env bash
# MODI 2026-11-30 ((나) tau matched to the token step, user decision 11-30 "(나) 수행"): command-line check of run_ett_dual.sh before /
# after the new env PT. Fake tree + fake python that records its arguments: nothing trains, no repository file is touched.
#   old: every COND of the runner (+ the rd_* family used here) x ETTh2 / ETTm2 x H96 / H720 x 11 env sets give the same arguments
#        (and the same refusals)
#   new: PT set on a population condition = the same command without PT + '--pop_taus PT', tag + _pt<PT with ->, stdout name with
#        _pt<..> after _p32, RESULT echo line carries pt=
#   invalid: PT on LIF / f-LIF / Spikformer-type conditions, 3 values, a value <= 1, letters, the default 4,8,16,32 -> stop before python
#   queue: every line of the taum queue gives a distinct stdout name and (tag, cell, seed)
# usage: bash check_taum_cmd.sh <dual before> <dual after> <queue file> <scratch dir>
set -u
DB=${1:?}; DA=${2:?}; QF=${3:?}; T=${4:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/fake/nsmt_flif_v1/classification" "$T/args"
S="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$DB" "$S/run_db.sh"; cp "$DA" "$S/run_da.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" RES="$T/res/$w" LOG="$T/log/$w" SUITE=chk bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/(log|res)/[a-z]+#X#g" "$1"; }
ENVS=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=12" "PATCH=32 STRIDE=32" "EMB=32 TL=2")
DC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$DB" | sort -u) rd_lif_memd rd_flif_memd rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf rd_pop_lif_spk rd_pop_lif_memd_acc"
for c in $DC; do for ds in ETTh2 ETTm2; do for pl in 96 720; do for e in "${ENVS[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run db o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run da o$n "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
  if [ ! -s "$T/args/db.o$n" ] && [ ! -s "$T/args/da.o$n" ]; then
    if diff -q <(norm "$T/args/db.o$n.out") <(norm "$T/args/da.o$n.out") > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $c $ds $pl $e"; fail=1; fi
  elif [ -s "$T/args/db.o$n" ] && [ -s "$T/args/da.o$n" ] && diff -q <(norm "$T/args/db.o$n") <(norm "$T/args/da.o$n") > /dev/null; then same=$((same+1))
  else echo "DIFF $c $ds $pl $e"; fail=1; fi
done; done; done; done
reached=$(find "$T/args" -name 'd[ab].o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical ($reached / $((2 * n)) reached python)"
PTV=1.463,2.417,4.395,8.385; PTT=_pt1.463-2.417-4.395-8.385; k=0
for c in rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf rd_pop_lif_spk nsmt4q_pop_lif_msn nsmt4q_pop_flif_msn; do
  for ds in ETTh2 ETTm2; do for pl in 96 720; do
    k=$((k+1))
    run da b$k "COND=$c" PATCH=32 -- $ds $pl 7 0 > /dev/null; run da n$k "COND=$c" PATCH=32 "PT=$PTV" -- $ds $pl 7 0 > /dev/null
    r=$(python3 - "$T/args/da.b$k" "$T/args/da.n$k" "$PTV" "$PTT" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); pt, ptt = sys.argv[3], sys.argv[4]
tb, ta = b[b.index('--tag') + 1], a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
okf = extra == ['--pop_taus', pt] and a.count('--pop_taus') == 1 and a[a.index('--pop_taus') + 1] == pt and a.index('--pop_taus') > a.index('--patch_size')
print('OK' if okf and ta == tb + ptt else f'BAD tag {tb} -> {ta} extra {extra}')
EOF
)
    [ "$r" = OK ] || { echo "NEW $c $ds $pl: $r"; fail=1; }
    so=$(ls "$T/log/da" | grep '\.stdout$'); [[ $so == "ett_${ds}_p${pl}_${c}_p32${PTT}_seed7_"* ]] || { echo "STDOUT $c: $so"; fail=1; }
  done; done
done
grep -q 'PT:+ pt=\$PT' "$DA" || { echo "RESULT line has no pt="; fail=1; }
echo "new PT settings: $k checked"
nr=0
for spec in "rd_lif_memd PT=$PTV" "rd_flif_memd PT=$PTV" "spkall_lif PT=$PTV" "rd_pop_lif_memd PT=4,8,16" "rd_pop_lif_memd PT=1,2,4,8" \
            "rd_pop_lif_memd PT=0.5,2,4,8" "rd_pop_lif_memd PT=a,b,c,d" "rd_pop_lif_memd PT=4,8,16,32" "rd_pop_lif_memd PT=4,8,16,32,64"; do
  read -r c e1 <<<"$spec"; nr=$((nr+1))
  rc=$(run da r$nr COND=$c PATCH=32 $e1 -- ETTh2 96 42 0)
  if [ -s "$T/args/da.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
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
  run da q$nq "${envs[@]}" -- $ds $pl $s 0 > /dev/null
  [ -s "$T/args/da.q$nq" ] || { echo "QUEUE LINE REFUSED: $line"; fail=1; continue; }
  so=$(ls "$T/log/da" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/da.q$nq"); echo "$so $tg $ds $pl $s" >> "$T/names.txt"
done < "$QF"
u1=$(awk '{print $1}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $2, $3, $4, $5, $6}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (tag, cell, seed): $u2"
[ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

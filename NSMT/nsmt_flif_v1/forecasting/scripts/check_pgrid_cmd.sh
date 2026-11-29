#!/usr/bin/env bash
# MODI 2026-11-29 (patch x stride grid, user request 11-29): command-line check of run_ett_dual.sh / run_ett_mixer.sh before / after the
# new env STRIDE. Fake tree + fake python that records its arguments: nothing trains, no repository file is touched.
#   old: every COND of each runner x ETTh2 / ETTm2 x H96 / H720 x 9 env sets (incl. PATCH=12 / 32) give the same arguments (and refusals)
#   new: STRIDE=S (P = PATCH or 8; S in P/4, P) = the same command without STRIDE + '--token_step S --token_pad 1', tag + _s<S>, stdout
#        name with _s<S> after _p<P>; RESULT echo line carries stride=
#   invalid: STRIDE 0 / abc / patch / 2 / > patch stop before python
#   queue: every line of the grid queue (180) and of every possible stage-2 Spikformer(DE) line gives a distinct stdout name and tag
# usage: bash check_pgrid_cmd.sh <mixer before> <mixer after> <dual before> <dual after> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; DB=${3:?}; DA=${4:?}; T=${5:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/fake/nsmt_flif_v1/classification" "$T/args"
S="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$DB" "$S/run_db.sh"; cp "$DA" "$S/run_da.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" RES="$T/res/$w" LOG="$T/log/$w" SUITE=chk bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/(log|res)/[a-z]+#X#g" "$1"; }
ENVS=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=12")
compare_old() {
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
DC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$DB" | sort -u) rd_lif_spk rd_lif_mem_acc rd_flif_memd rd_pop_lif_memd rd_pop_lif_memd_acc rd_pop_lif_spk rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf"
compare_old mb ma $MC; echo "mixer old conditions: $same / $n identical"; s1=$same; n1=$n
compare_old db da $DC; echo "dual old conditions: $((same - s1)) / $((n - n1)) identical"
reached=$(find "$T/args" -name '*.o*' ! -name '*.out' -size +0 | wc -l); echo "old comparisons that reached python: $reached / $((2 * n))"
k=0
for w in a; do for pair in "mb ma spkall_lif" "db da rd_pop_lif_memd"; do read -r b a c <<<"$pair"
  for P in 8 12 16 24 32 48; do for Sx in $((P / 4)) $P; do for ds in ETTh2 ETTm2; do for pl in 96 720; do
    k=$((k+1)); PE_=("PATCH=$P"); [ $P = 8 ] && [ $((k % 2)) = 0 ] && PE_=("X=0")      # P 8 also without PATCH (the dataset value)
    run $a b$k "COND=$c" "${PE_[@]}" -- $ds $pl 7 0 > /dev/null; run $a n$k "COND=$c" "${PE_[@]}" STRIDE=$Sx -- $ds $pl 7 0 > /dev/null
    r=$(python3 - "$T/args/$a.b$k" "$T/args/$a.n$k" "$Sx" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); s = sys.argv[3]
tb, ta = b[b.index('--tag') + 1], a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
okf = (sorted(extra) == sorted(['--token_step', s, '--token_pad', '1']) and a.count('--token_step') == 1 and a.count('--token_pad') == 1
       and a[a.index('--token_step') + 1] == s and a[a.index('--token_pad') + 1] == '1')
okt = ta == tb + '_s' + s
print('OK' if okf and okt else f'BAD tag {tb} -> {ta} extra {extra}')
EOF
)
    [ "$r" = OK ] || { echo "NEW $c P$P S$Sx $ds $pl: $r"; fail=1; }
    p_="_p$P"; [ "${PE_[0]}" = X=0 ] && p_=""
    so=$(ls "$T/log/$a" | grep '\.stdout$'); [[ $so == "ett_${ds}_p${pl}_${c}${p_}_s${Sx}_seed7_"* ]] || { echo "STDOUT $c P$P S$Sx: $so"; fail=1; }
    grep -q 'stride=\$STRIDE' "$S/run_$a.sh" || { echo "RESULT line of run_$a.sh has no stride="; fail=1; }
  done; done; done; done
done; done
echo "new STRIDE settings: $k checked"
nr=0
for spec in "ma spkall_lif PATCH=32 STRIDE=16" "ma spkall_lif STRIDE=4" "ma spkall_lif PATCH=8 STRIDE=9" "ma spkall_lif STRIDE=0" "ma spkall_lif STRIDE=abc" \
            "da rd_pop_lif_memd PATCH=32 STRIDE=16" "da rd_pop_lif_memd STRIDE=4" "da rd_pop_lif_memd PATCH=12 STRIDE=13" "da rd_pop_lif_memd PATCH=24 STRIDE=-6"; do
  read -r w c e1 e2 <<<"$spec"; nr=$((nr+1))
  rc=$(run $w r$nr COND=$c $e1 ${e2:+$e2} -- ETTh2 96 42 0)
  if [ -s "$T/args/$w.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid values: $nr checked"
# the full grid queue + every possible stage-2 Spikformer(DE) line: distinct stdout names and tags
: > "$T/names.txt"; nq=0
grid() { for P in 8 12 16 24 32 48; do for Sx in $((P / 4)) $((P / 2)) $P; do
  case "$P/$Sx" in 8/4|16/8|32/16) continue ;; esac; echo "$P $Sx"; done; done; }
while read -r P Sx; do for ds in ETTm2 ETTh2; do for pl in 96 720; do for s in 42 7 2026; do
  for w in da ma; do c=rd_pop_lif_memd; [ $w = ma ] && c=spkall_lif
    st=(); [ $((Sx * 2)) -ne $P ] && st=("STRIDE=$Sx")
    nq=$((nq+1)); run $w q$nq "COND=$c" "PATCH=$P" "${st[@]}" -- $ds $pl $s 0 > /dev/null
    [ -s "$T/args/$w.q$nq" ] || { echo "QUEUE LINE REFUSED $w P$P S$Sx"; fail=1; continue; }
    so=$(ls "$T/log/$w" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/$w.q$nq"); echo "$w $so $tg $ds $pl $s" >> "$T/names.txt"
  done
done; done; done; done < <(grid)
u1=$(awk '{print $2}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $1, $3, $4, $5, $6}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (runner, tag, cell, seed): $u2"
[ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

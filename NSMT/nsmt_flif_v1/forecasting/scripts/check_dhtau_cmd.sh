#!/usr/bin/env bash
# MODI 2026-12-02 (dhtau, user decision 12-02 "2. (나)"): command-line check of run_ett_dual.sh before / after the envs DHTAU / DHLR.
# Fake tree + fake python that records its arguments: nothing trains, no repository file is touched.
#   old: every ETT condition (+ the rd_* family with every old suffix, rd_dh_memd) x env sets give the same arguments (and refusals)
#   new: rd_dh_memd DHTAU=<br4-32|taum> = + exactly '--dh_tau_init <v>', DHLR=0.01 = + '--dh_lr 0.01', both = both; the tag starts with
#        the condition; the stdout name carries _dti<v> / _dlr0.01 after _p32
#   invalid: DHTAU official / unknown / on a non-DH condition; DHLR 0 / -1 / abc / on a non-DH condition -> stop before python
#   queue: every line of the given queue reaches python and gives a distinct stdout name and (tag, cell, seed)
# usage: bash check_dhtau_cmd.sh <ett before> <ett after> <queue file> <scratch dir>
set -u
EB=${1:?}; EA=${2:?}; QF=${3:?}; T=${4:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/classification" "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/args"
SF="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$EB" "$SF/run_eb.sh"; cp "$EA" "$SF/run_ea.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\n[ "$1" = - ] && exit 0\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {   # run <runner> <tag> <env...> -- <args...>; prints the exit code
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" RES="$T/res/$w" LOG="$T/log/$w" PY="$FP" ARGS_OUT="$T/args/$w.$tg" bash "$SF/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/fake#X#g; s#$T/(log|res)/[a-z]+#Y#g; s#_20[0-9]{6}_#_D_#g" "$1"; }
cmp_pair() {   # cmp_pair <n> <label>
  if [ ! -s "$T/args/eb.o$1" ] && [ ! -s "$T/args/ea.o$1" ]; then
    if diff -q <(norm "$T/args/eb.o$1.out" | grep -v '^SKIP') <(norm "$T/args/ea.o$1.out" | grep -v '^SKIP') > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $2"; fail=1; fi
  elif [ -s "$T/args/eb.o$1" ] && [ -s "$T/args/ea.o$1" ] && diff -q <(norm "$T/args/eb.o$1") <(norm "$T/args/ea.o$1") > /dev/null; then same=$((same+1))
  else echo "DIFF $2"; fail=1; fi
}
# ---- old conditions
EENV=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=32 STRIDE=32" "EMB=32 TL=2"
      "PATCH=32 PT=1.463,2.417,4.395,8.385" "PATCH=32 HEAD=mean" "PATCH=32 TAULR=0.02")
EC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$EB" | sort -u)"
for n_ in lif flif pop_lif; do for r_ in spk memd; do for x_ in "" _acc _nml _nshuf _ltau _bdmean _bdhalf; do EC="$EC rd_${n_}_${r_}$x_"; done; done; done
EC="$EC rd_dh_memd rd_dh_spk rd_selflif_memd rd_flif7_memd"
for c in $EC; do for ds in ETTh1 ETTm1; do for pl in 96 720; do for e in "${EENV[@]}"; do
  [ "$pl" = 720 ] && [ "$e" != X=0 ] && [ "$e" != PATCH=32 ] && continue
  n=$((n+1)); read -r -a EV <<<"$e"
  run eb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run ea o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
  cmp_pair $n "ett $c $ds $pl $e"
done; done; done; done
reached=$(find "$T/args" -name 'e[ab].o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical ($reached / $((2 * n)) reached python)"
# ---- new envs
k=0
spec_new() {   # spec_new <env for new> <extra flags> <stdout prefix>
  local en=$1 ex=$2 sp=$3; k=$((k+1))
  run ea b$k COND=rd_dh_memd SUITE=chk PATCH=32 -- ETTm1 720 7 0 > /dev/null
  local so0; so0=$(ls "$T/log/ea" | grep '\.stdout$')
  read -r -a EV <<<"$en"
  run ea n$k COND=rd_dh_memd SUITE=chk PATCH=32 "${EV[@]}" -- ETTm1 720 7 0 > /dev/null
  [ -s "$T/args/ea.n$k" ] || { echo "NEW ($en): refused: $(tail -1 "$T/args/ea.n$k.out")"; fail=1; return; }
  r=$(python3 - "$T/args/ea.b$k" "$T/args/ea.n$k" "$ex" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); want = sys.argv[3].split()
ta = a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
print('OK' if sorted(extra) == sorted(want) and ta.startswith('rd_dh_memd_p32') else f'BAD tag {ta} extra {extra}')
EOF
)
  [ "$r" = OK ] || { echo "NEW ($en): $r"; fail=1; }
  so=$(ls "$T/log/ea" | grep '\.stdout$'); [[ $so == $sp* ]] || { echo "STDOUT ($en): $so (want $sp*)"; fail=1; }
  [ "$so" != "$so0" ] || { echo "STDOUT ($en) = the official run's"; fail=1; }
}
spec_new "DHTAU=br4-32" "--dh_tau_init br4-32" ett_ETTm1_p720_rd_dh_memd_p32_dtibr4-32_seed7_
spec_new "DHTAU=taum" "--dh_tau_init taum" ett_ETTm1_p720_rd_dh_memd_p32_dtitaum_seed7_
spec_new "DHLR=0.01" "--dh_lr 0.01" ett_ETTm1_p720_rd_dh_memd_p32_dlr0.01_seed7_
spec_new "DHTAU=taum DHLR=0.01" "--dh_tau_init taum --dh_lr 0.01" ett_ETTm1_p720_rd_dh_memd_p32_dtitaum_dlr0.01_seed7_
spec_new "DHTAU=br4-32 DHLR=0.01" "--dh_tau_init br4-32 --dh_lr 0.01" ett_ETTm1_p720_rd_dh_memd_p32_dtibr4-32_dlr0.01_seed7_
echo "new envs: $k checked"
nr=0
for spec in "rd_dh_memd DHTAU=official" "rd_dh_memd DHTAU=foo" "rd_pop_lif_memd DHTAU=taum" "rd_pop_lif_memd_ltau TAULR=0.02_DHTAU=taum" \
            "rd_dh_memd DHLR=0" "rd_dh_memd DHLR=-1" "rd_dh_memd DHLR=abc" "rd_pop_lif_memd DHLR=0.01" "spkall_lif DHLR=0.01" "spkall_lif DHTAU=br4-32"; do
  read -r c e <<<"$spec"; nr=$((nr+1)); e=${e//_/ }; read -r -a EV <<<"$e"
  rc=$(run ea r$nr "COND=$c" SUITE=chk PATCH=32 "${EV[@]}" -- ETTh1 96 42 0)
  if [ -s "$T/args/ea.r$nr" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid: $nr checked"
# ---- queue
: > "$T/names.txt"; nq=0
while read -r line; do
  [ -z "$line" ] && continue
  read -r -a W <<<"$line"; envs=(); i=0
  while [[ ${W[$i]} == *=* ]]; do envs+=("${W[$i]/#SUITE=*/SUITE=chk}"); i=$((i+1)); done
  [ "${W[$i]}" = bash ] && [[ ${W[$((i+1))]} == */run_ett_dual.sh ]] || { echo "QUEUE LINE FORMAT: $line"; fail=1; continue; }
  nq=$((nq+1))
  run ea q$nq "${envs[@]}" -- "${W[$((i+2))]}" "${W[$((i+3))]}" "${W[$((i+4))]}" 0 > /dev/null
  [ -s "$T/args/ea.q$nq" ] || { echo "QUEUE LINE REFUSED: $line"; fail=1; continue; }
  so=$(ls "$T/log/ea" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/ea.q$nq")
  echo "$so $tg ${W[$((i+2))]} ${W[$((i+3))]} ${W[$((i+4))]}" >> "$T/names.txt"
done < "$QF"
u1=$(awk '{print $1}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $2, $3, $4, $5}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (tag, cell, seed): $u2"
[ "$nq" -gt 0 ] && [ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

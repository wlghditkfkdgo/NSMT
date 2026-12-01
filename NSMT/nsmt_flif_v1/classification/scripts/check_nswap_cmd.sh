#!/usr/bin/env bash
# MODI 2026-12-02 (Neocortex neuron swap, plan 1-snuggly-galaxy.md): command-line check of run_mitbih4.sh and run_ett_dual.sh before /
# after the new rd_* neurons (dh / selflif / flif7) and the envs TAULR (both) and PATCH / STRIDE (MIT-BIH). Fake tree + fake python that
# records its arguments: nothing trains, no repository file is touched.
#   old: every condition of each runner (+ the rd_* family with every old suffix) x env sets give the same arguments (and refusals)
#   new: rd_dh_memd = rd_pop_lif_memd + exactly '--neo_dh 1 --tau_lr 0.02'; rd_flif7_memd = rd_flif_memd with '--neo_alpha 0.7';
#        rd_selflif_memd = rd_flif_memd with '--neo_neuron sel_flif', '--neo_alpha 0.7' + '--neo_sel_q 0.5 --neo_sel_stat pearson
#        --neo_sel_axis shared'; TAULR=0.02 on _ltau = + '--tau_lr 0.02'; MIT-BIH PATCH=8 = + '--patch_size 8', STRIDE=8 =
#        + '--token_step 8 --token_pad 1'; the tag starts with the condition, the stdout name carries the condition and the env parts
#   invalid: rd_dh with a spk / mem readout, _acc, _ltau, _nml, _nshuf; selflif / flif7 with _ltau; TAULR without _ltau, 0 or not a
#        number; WDX=0 with dh or TAULR; MIT-BIH PATCH odd / > 48, STRIDE = patch / 2 or > patch -> stop before python
#   queue: every line of the nswap queue reaches python and gives a distinct stdout name and (tag, task, cell, seed)
# usage: bash check_nswap_cmd.sh <mitbih before> <mitbih after> <ett before> <ett after> <ett mixer runner> <queue file> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; EB=${3:?}; EA=${4:?}; EX=${5:?}; QF=${6:?}; T=${7:?}
rm -rf "$T/fake" "$T/args" "$T/log" "$T/res"; mkdir -p "$T/fake/nsmt_flif_v1/classification/scripts" "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/args"
S="$T/fake/nsmt_flif_v1/classification/scripts"; FW="$T/fake/nsmt_flif_v1/classification"; SF="$T/fake/nsmt_flif_v1/forecasting/scripts"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$EB" "$SF/run_eb.sh"; cp "$EA" "$SF/run_ea.sh"; cp "$EX" "$SF/run_ex.sh"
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
for n_ in lif flif pop_lif; do for r_ in spk mem memd; do for a_ in "" _acc; do for x_ in "" _nml _nshuf _ltau _bdmean _bdgate; do MC="$MC rd_${n_}_${r_}$a_$x_"; done; done; done; done
MC="$MC mix_pop_bidir mix_lif_fwd_L2 rd_bad_memd"
for c in $MC; do for e in "${MENV[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run mb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null; run ma o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null
  cmp_pair mb ma $n "mitbih $c $e"
done; done
nm=$n
# ---- old conditions, ETT
EENV=("X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1" "PATCH=32" "PATCH=32 STRIDE=32" "EMB=32 TL=2" "PATCH=32 PT=1.463,2.417,4.395,8.385" "PATCH=32 HEAD=mean")
EC="$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$EB" | sort -u)"
for n_ in lif flif pop_lif; do for r_ in spk memd; do for x_ in "" _acc _nml _nshuf _ltau _bdmean _bdhalf; do EC="$EC rd_${n_}_${r_}$x_"; done; done; done
for c in $EC; do for ds in ETTh1 ETTm2; do for pl in 96 720; do for e in "${EENV[@]}"; do
  [ "$pl" = 720 ] && [ "$e" != X=0 ] && [ "$e" != PATCH=32 ] && continue
  n=$((n+1)); read -r -a EV <<<"$e"
  run eb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run ea o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
  cmp_pair eb ea $n "ett $c $ds $pl $e"
done; done; done; done
reached=$(find "$T/args" -name '[me][ab].o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical (MIT-BIH $nm, ETT $((n - nm)); $reached / $((2 * n)) reached python)"
# ---- new conditions / envs
newchk() {   # newchk <before args> <after args> <"old>new" substitutions, space separated> <extra flags> <tag prefix>
  python3 - "$1" "$2" "$3" "$4" "$5" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); subs, want, cond = sys.argv[3].split(), sys.argv[4].split(), sys.argv[5]
ta = a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
for sb in subs:
    o, n = sb.split('>')
    if rb.count(o) != 1: print('SUB NOT UNIQUE', o); sys.exit(0)
    rb[rb.index(o)] = n
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
ok = sorted(extra) == sorted(want) and ta.startswith(cond)
print('OK' if ok else f'BAD tag {ta} extra {extra}')
EOF
}
k=0
spec_new() {   # spec_new <runner ma|ea> <base cond> <new cond> <subs> <extra> <env for new, or -> <stdout prefix>
  local w=$1 cb=$2 cn=$3 sb=$4 ex=$5 en=$6 sp=$7; k=$((k+1)); local a=(42 0); local od="$FW/log/chk"
  [ $w = ea ] && { a=(ETTh1 720 2026 0); od="$T/log/ea"; }
  local eb=(SUITE=chk); [ $w = ea ] && eb+=(PATCH=32); local enn=("${eb[@]}"); [ "$en" != - ] && enn+=($en)
  run $w b$k "COND=$cb" "${eb[@]}" -- "${a[@]}" > /dev/null; run $w n$k "COND=$cn" "${enn[@]}" -- "${a[@]}" > /dev/null
  [ -s "$T/args/$w.n$k" ] || { echo "NEW $w $cn ($en): refused: $(tail -1 "$T/args/$w.n$k.out")"; fail=1; return; }
  r=$(newchk "$T/args/$w.b$k" "$T/args/$w.n$k" "$sb" "$ex" "$cn"); [ "$r" = OK ] || { echo "NEW $w $cn ($en): $r"; fail=1; }
  so=$(ls "$od" | grep '\.stdout$'); [[ $so == $sp* ]] || { echo "STDOUT $w $cn ($en): $so (want $sp*)"; fail=1; }
}
spec_new ma rd_pop_lif_memd rd_dh_memd "" "--neo_dh 1 --tau_lr 0.02" - mitbih_rd_dh_memd_lr0.01_v0_wdx_seed42_
spec_new ea rd_pop_lif_memd rd_dh_memd "" "--neo_dh 1 --tau_lr 0.02" - ett_ETTh1_p720_rd_dh_memd_p32_seed2026_
spec_new ma rd_flif_memd rd_flif7_memd "0.5>0.7" "" - mitbih_rd_flif7_memd_lr0.01_v0_wdx_seed42_
spec_new ea rd_flif_memd rd_flif7_memd "0.5>0.7" "" - ett_ETTh1_p720_rd_flif7_memd_p32_seed2026_
spec_new ma rd_flif_memd rd_selflif_memd "flif>sel_flif 0.5>0.7" "--neo_sel_q 0.5 --neo_sel_stat pearson --neo_sel_axis shared" - mitbih_rd_selflif_memd_lr0.01_v0_wdx_seed42_
spec_new ea rd_flif_memd rd_selflif_memd "flif>sel_flif 0.5>0.7" "--neo_sel_q 0.5 --neo_sel_stat pearson --neo_sel_axis shared" - ett_ETTh1_p720_rd_selflif_memd_p32_seed2026_
spec_new ma rd_pop_lif_memd_ltau rd_pop_lif_memd_ltau "" "--tau_lr 0.02" TAULR=0.02 mitbih_rd_pop_lif_memd_ltau_lr0.01_v0_wdx_tlr0.02_seed42_
spec_new ea rd_pop_lif_memd_ltau rd_pop_lif_memd_ltau "" "--tau_lr 0.02" TAULR=0.02 ett_ETTh1_p720_rd_pop_lif_memd_ltau_p32_tlr0.02_seed2026_
for c in rd_selflif_memd rd_flif7_memd rd_pop_lif_memd spkall_lif rd_dh_memd; do for p in 8 16; do
  spec_new ma $c $c "" "--patch_size $p" PATCH=$p mitbih_${c}_lr0.01_v0_wdx_p${p}_seed42_
done; done
spec_new ma rd_pop_lif_memd rd_pop_lif_memd "" "--patch_size 8 --token_step 8 --token_pad 1" "PATCH=8 STRIDE=8" mitbih_rd_pop_lif_memd_lr0.01_v0_wdx_p8_s8_seed42_
spec_new ma rd_pop_lif_memd rd_pop_lif_memd "" "--token_step 32 --token_pad 1" "STRIDE=32" mitbih_rd_pop_lif_memd_lr0.01_v0_wdx_s32_seed42_
echo "new conditions / envs: $k checked"
nr=0
for spec in "ma rd_dh_spk X=0" "ma rd_dh_mem X=0" "ma rd_dh_memd_acc X=0" "ma rd_dh_memd_ltau X=0" "ma rd_dh_memd_nml X=0" "ma rd_dh_memd_nshuf X=0" \
            "ma rd_dh_memd WDX=0" "ma rd_selflif_memd_ltau X=0" "ma rd_flif7_memd_ltau X=0" "ma rd_pop_lif_memd TAULR=0.02" \
            "ma rd_pop_lif_memd_ltau TAULR=0" "ma rd_pop_lif_memd_ltau TAULR=abc" "ma rd_pop_lif_memd_ltau WDX=0_TAULR=0.02" \
            "ma rd_pop_lif_memd PATCH=7" "ma rd_pop_lif_memd PATCH=50" "ma rd_pop_lif_memd STRIDE=16" "ma rd_pop_lif_memd PATCH=8_STRIDE=9" \
            "ea rd_dh_spk X=0" "ea rd_dh_memd_acc X=0" "ea rd_dh_memd_ltau X=0" "ea rd_dh_memd_bdmean X=0" "ea rd_dh_memd WDX=0" \
            "ea rd_selflif_memd_ltau X=0" "ea rd_pop_lif_memd TAULR=0.02" "ea rd_pop_lif_memd_ltau TAULR=-1" "ea rd_pop_lif_memd_ltau WDX=0_TAULR=0.02"; do
  read -r w c e <<<"$spec"; nr=$((nr+1)); e=${e//_/ }; read -r -a EV <<<"$e"
  if [ "$w" = ma ]; then rc=$(run ma r$nr "COND=$c" SUITE=chk "${EV[@]}" -- 42 0); else rc=$(run ea r$nr "COND=$c" SUITE=chk "${EV[@]}" -- ETTh1 96 42 0); fi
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
    */run_ett_mixer.sh) w=ex; args=("${W[$((i+2))]}" "${W[$((i+3))]}" "${W[$((i+4))]}" 0); key="ett ${W[$((i+2))]} ${W[$((i+3))]} ${W[$((i+4))]}"; od="$T/log/ex" ;;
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

#!/usr/bin/env bash
# MODI 2026-11-30 (Neocortex memory / order controls of pop LIF (na) on MIT-BIH and Sleep-EDF, user decision 11-30 "진행"): command-line
# check of run_mitbih4.sh and run_sleep.sh before / after the new suffixes. Fake tree + fake python that records its arguments: nothing
# trains, no repository file is touched.
#   old: every condition of each runner (+ the rd_* / q_* suffix families) x env sets give the same arguments (and the same refusals)
#   new: rd_<..>_nml / _nshuf (MIT-BIH) and q_<..>_nshuf (Sleep) = the same command as without the suffix + exactly one extra
#        '--neo_memoryless' / '--neo_shuffle', the tag = the condition name, the stdout name carries the condition
#   invalid: _nshuf on a non-query Sleep condition, rd_ with an unknown neuron -> stop before python
#   queue: every line of the ctl queue reaches python and gives a distinct stdout name and (tag, seed / fold)
# usage: bash check_ctl_cmd.sh <mitbih before> <mitbih after> <sleep before> <sleep after> <queue file> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; SB=${3:?}; SA=${4:?}; QF=${5:?}; T=${6:?}
rm -rf "$T/fake" "$T/args"; mkdir -p "$T/fake/nsmt_flif_v1/classification/scripts" "$T/args"
S="$T/fake/nsmt_flif_v1/classification/scripts"; FW="$T/fake/nsmt_flif_v1/classification"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$SB" "$S/run_sb.sh"; cp "$SA" "$S/run_sa.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\n[ "$1" = - ] && exit 0\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {   # run <runner> <tag> <env...> -- <args...>; prints the exit code
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$FW/log" "$FW/results"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/fake#X#g; s#_20[0-9]{6}_#_D_#g" "$1"; }
cmp_pair() {   # cmp_pair <before> <after> <n> <label>
  if [ ! -s "$T/args/$1.o$3" ] && [ ! -s "$T/args/$2.o$3" ]; then
    if diff -q <(norm "$T/args/$1.o$3.out" | grep -v '^SKIP') <(norm "$T/args/$2.o$3.out" | grep -v '^SKIP') > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $4"; fail=1; fi
  elif [ -s "$T/args/$1.o$3" ] && [ -s "$T/args/$2.o$3" ] && diff -q <(norm "$T/args/$1.o$3") <(norm "$T/args/$2.o$3") > /dev/null; then same=$((same+1))
  else echo "DIFF $4"; fail=1; fi
}
# ---- old conditions, MIT-BIH
MENV=("X=0" "LR=0.003" "VAL=1" "WDX=0" "PE=1" "BS=256 WU=2" "AUXS=1" "EPOCHS=1")
MC="$(sed -nE 's/^  ([a-z0-9_]+)\) .*/\1/p' "$MB" | sort -u)"
for n_ in lif flif pop_lif; do for r_ in spk mem memd; do for a_ in "" _acc; do MC="$MC rd_${n_}_${r_}$a_"; done; done; done
MC="$MC mix_pop_bidir mix_lif_fwd_L2 rd_bad_memd"
for c in $MC; do for e in "${MENV[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run mb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null; run ma o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null
  cmp_pair mb ma $n "mitbih $c $e"
done; done
nm=$n
# ---- old conditions, Sleep
SENV=("LR=0.003" "LR=0.001 SEED=7" "LR=0.003 EPOCHS=1 BS=32")
SC="$(sed -nE 's/^  ([a-z0-9_]+)\) +CF=.*/\1/p' "$SB" | sort -u)"
for b in q_pop_lif q_pop_flif q_lif q_flif; do for x in _cshuf _nml _acc _mem _memd _memd_acc _memd_nml _mem_acc _acc_nml; do SC="$SC $b$x"; done; done
SC="$SC kv_pop_lif_nml spkall_lif_memd"
for c in $SC; do for e in "${SENV[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run sb o$n "SUITE=chk" "${EV[@]}" -- $c 2 0 > /dev/null; run sa o$n "SUITE=chk" "${EV[@]}" -- $c 2 0 > /dev/null
  cmp_pair sb sa $n "sleep $c $e"
done; done
reached=$(find "$T/args" -name 'm[ab].o*' ! -name '*.out' -size +0 -o -name 's[ab].o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical (MIT-BIH $nm, Sleep $((n - nm)); $reached / $((2 * n)) reached python)"
# ---- new suffixes
newchk() {   # newchk <before args> <after args> <flag> <new cond>
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); flag, cond = sys.argv[3], sys.argv[4]
tb, ta = b[b.index('--tag') + 1], a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
other = '--neo_shuffle' if flag == '--neo_memoryless' else '--neo_memoryless'
ok = extra == [flag] and a.count(flag) == 1 and other not in a and ta.startswith(cond)
print('OK' if ok else f'BAD tag {tb} -> {ta} extra {extra}')
EOF
}
k=0
for c in rd_pop_lif_memd rd_pop_lif_spk rd_lif_memd rd_flif_mem_acc; do for sfx in _nml:--neo_memoryless _nshuf:--neo_shuffle; do
  k=$((k+1)); x=${sfx%%:*}; f=${sfx#*:}
  run ma b$k "COND=$c" "SUITE=chk" -- 7 0 > /dev/null; run ma n$k "COND=$c$x" "SUITE=chk" -- 7 0 > /dev/null
  r=$(newchk "$T/args/ma.b$k" "$T/args/ma.n$k" "$f" "$c$x"); [ "$r" = OK ] || { echo "NEW mitbih $c$x: $r"; fail=1; }
  so=$(ls "$FW/log/chk" | grep '\.stdout$'); [[ $so == "mitbih_${c}${x}_lr0.01_v0_wdx_seed7_"* ]] || { echo "STDOUT mitbih $c$x: $so"; fail=1; }
done; done
for c in q_pop_lif_memd q_pop_lif q_lif_memd q_flif_memd_acc; do
  k=$((k+1))
  run sa b$k LR=0.003 SUITE=chk -- $c 3 0 > /dev/null; run sa n$k LR=0.003 SUITE=chk -- ${c}_nshuf 3 0 > /dev/null
  r=$(newchk "$T/args/sa.b$k" "$T/args/sa.n$k" --neo_shuffle "${c}_nshuf"); [ "$r" = OK ] || { echo "NEW sleep ${c}_nshuf: $r"; fail=1; }
  so=$(ls "$FW/log/chk" | grep '\.stdout$'); [[ $so == "SLEEPEDF_${c}_nshuf_f3_seed42_lr0.003_ep30_bs64_"* ]] || { echo "STDOUT sleep ${c}_nshuf: $so"; fail=1; }
done
echo "new suffixes: $k checked"
nr=0
for spec in "sa kv_pop_lif_nshuf" "sa spkall_lif_nshuf" "ma rd_bad_memd_nml" "ma rd_pop_lif_xyz_nshuf"; do
  read -r w c <<<"$spec"; nr=$((nr+1))
  if [ "$w" = sa ]; then rc=$(run sa r$nr LR=0.003 SUITE=chk -- $c 0 0); else rc=$(run ma r$nr "COND=$c" SUITE=chk -- 42 0); fi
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
    */run_mitbih4.sh) w=ma; args=("${W[$((i+2))]}" 0); key="mitbih ${W[$((i+2))]}" ;;
    */run_sleep.sh)   w=sa; args=("${W[$((i+2))]}" "${W[$((i+3))]}" 0); key="sleep ${W[$((i+3))]}" ;;
    *) echo "QUEUE RUNNER: $line"; fail=1; continue ;;
  esac
  run $w q$nq "${envs[@]}" -- "${args[@]}" > /dev/null
  [ -s "$T/args/$w.q$nq" ] || { echo "QUEUE LINE REFUSED: $line"; fail=1; continue; }
  so=$(ls "$FW/log/chk" | grep '\.stdout$'); tg=$(sed -n '/^--tag$/{n;p}' "$T/args/$w.q$nq"); echo "$so $tg $key" >> "$T/names.txt"
done < "$QF"
u1=$(awk '{print $1}' "$T/names.txt" | sort | uniq -d | wc -l); u2=$(awk '{print $2, $3, $4}' "$T/names.txt" | sort | uniq -d | wc -l)
echo "queue lines checked: $nq, duplicate stdout names: $u1, duplicate (tag, task, seed / fold): $u2"
[ "$u1" = 0 ] && [ "$u2" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

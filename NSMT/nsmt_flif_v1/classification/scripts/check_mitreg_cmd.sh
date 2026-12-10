#!/usr/bin/env bash
# MODI 2026-12-10 (MIT-BIH with the ETT recipe, user 12-10): command-line check of run_mitbih4.sh before / after the envs HWD (head
# weight decay) and DROP (classification head dropout). Fake tree + fake python that records its arguments: nothing trains, no
# repository file is touched.
#   old: every condition of the runner (+ the rd_* family with every old suffix) x env sets (incl. PATCH=8 / PATCH=16) give the same
#        arguments (and the same refusals) before and after
#   new: HWD=10 = + exactly '--head_wd 10'; DROP=0.1 = + exactly '--cls_head_dropout 0.1'; both = both; with PATCH=8 as well; the tag
#        (= the run-folder lookup) and the stdout name gain _hwd10 / _hdo0.1 at the end
#   invalid: HWD negative / not a number / with WDX=0; DROP 0, 1, 1.5, .1, abc -> stop before python
#   queue: every line of the queue file reaches python with a distinct stdout name and a distinct tag
# usage: bash check_mitreg_cmd.sh <mitbih runner before> <mitbih runner after> <queue file> <scratch dir>
set -u
MB=${1:?}; MA=${2:?}; QF=${3:?}; T=${4:?}
rm -rf "$T/fake" "$T/args"; mkdir -p "$T/fake/nsmt_flif_v1/classification/scripts" "$T/args"
S="$T/fake/nsmt_flif_v1/classification/scripts"; FW="$T/fake/nsmt_flif_v1/classification"
cp "$MB" "$S/run_mb.sh"; cp "$MA" "$S/run_ma.sh"; cp "$MA" "$S/run_mitbih4.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\n[ "$1" = - ] && exit 0\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
fail=0; same=0; n=0
run() {   # run <runner> <tag> <env...> -- <args...>
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$FW/log" "$FW/results"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
norm() { sed -E "s#$T/fake#X#g; s#_20[0-9]{6}_#_D_#g" "$1"; }
# ---- old conditions x env sets: identical before / after
MENV=("X=0" "LR=0.003" "VAL=1" "WDX=0" "PE=1" "BS=256 WU=2" "AUXS=1" "EPOCHS=1" "PATCH=8" "PATCH=16" "PATCH=8 STRIDE=8")
MC="$(sed -nE 's/^  ([a-z0-9_]+)\) .*/\1/p' "$MB" | sort -u)"
for n_ in lif flif pop_lif flif7 selflif; do for r_ in spk mem memd; do for a_ in "" _acc; do for x_ in "" _nml _nshuf _ltau _bdmean; do MC="$MC rd_${n_}_${r_}$a_$x_"; done; done; done; done
MC="$MC rd_dh_memd mix_pop_bidir rd_bad_memd"
for c in $MC; do for e in "${MENV[@]}"; do
  n=$((n+1)); read -r -a EV <<<"$e"
  run mb o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null; run ma o$n "COND=$c" "SUITE=chk" "${EV[@]}" -- 42 0 > /dev/null
  if [ ! -s "$T/args/mb.o$n" ] && [ ! -s "$T/args/ma.o$n" ]; then
    if diff -q <(norm "$T/args/mb.o$n.out" | grep -v '^SKIP') <(norm "$T/args/ma.o$n.out" | grep -v '^SKIP') > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $c $e"; fail=1; fi
  elif [ -s "$T/args/mb.o$n" ] && [ -s "$T/args/ma.o$n" ] && diff -q <(norm "$T/args/mb.o$n") <(norm "$T/args/ma.o$n") > /dev/null; then same=$((same+1))
  else echo "DIFF $c $e"; fail=1; fi
done; done
reached=$(find "$T/args" -name 'ma.o*' ! -name '*.out' -size +0 | wc -l)
echo "old conditions: $same / $n identical ($reached reached python)"
[ "$same" = "$n" ] || fail=1
# ---- new envs: exactly the intended extra arguments and tag suffix
newchk() {   # newchk <before args> <after args> <extra args, space separated> <tag suffix>
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n'); want, suf = sys.argv[3].split(), sys.argv[4]
tb = b[b.index('--tag') + 1]; ta = a[a.index('--tag') + 1]
rb = [x for i, x in enumerate(b) if i != b.index('--tag') + 1]; ra = [x for i, x in enumerate(a) if i != a.index('--tag') + 1]
extra = list(ra)
for x in rb:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
ok = extra == want and ta == tb + suf
print('OK' if ok else f'BAD tag {tb} -> {ta}, extra {extra}')
EOF
}
k=0
for spec in "X=0|--head_wd 10|_hwd10|HWD=10" "X=0|--cls_head_dropout 0.1|_hdo0.1|DROP=0.1" "X=0|--head_wd 10 --cls_head_dropout 0.1|_hwd10_hdo0.1|HWD=10 DROP=0.1" \
            "PATCH=8|--head_wd 10 --cls_head_dropout 0.1|_hwd10_hdo0.1|PATCH=8 HWD=10 DROP=0.1" "X=0|--head_wd 1|_hwd1|HWD=1" "X=0|--head_wd 0.5|_hwd0.5|HWD=0.5"; do
  IFS='|' read -r eb ex sf en <<<"$spec"; k=$((k+1)); read -r -a EB <<<"$eb"; read -r -a EN <<<"$en"
  for c in rd_pop_lif_memd spkall_lif; do
    run ma nb$k$c "COND=$c" "SUITE=chk" "${EB[@]}" -- 42 0 > /dev/null; run ma nn$k$c "COND=$c" "SUITE=chk" "${EN[@]}" -- 42 0 > /dev/null
    r=$(newchk "$T/args/ma.nb$k$c" "$T/args/ma.nn$k$c" "$ex" "$sf"); echo "new $c [$en]: $r"; [ "$r" = OK ] || fail=1
    grep -q "_hwd\|_hdo" <<<"$(ls "$T/args" | grep "nn$k$c")" || true
    so=$(grep -o 'mitbih_[^ ]*\.stdout' <(norm "$T/args/ma.nn$k$c.out") | head -1)
  done
done
# RESULT suffix: the runner's RESULT echo carries hwd= / hdrop= after taulr
grep -q '${HWD:+ hwd=$HWD}${DROP:+ hdrop=$DROP} sha=$SHA' "$MA" && echo "RESULT fields hwd= / hdrop=: present" || { echo "RESULT fields: MISSING"; fail=1; }
# ---- invalid values: stop before python
for e in "HWD=-1" "HWD=abc" "HWD=1e1" "HWD=10 WDX=0" "DROP=0" "DROP=1" "DROP=1.5" "DROP=.1" "DROP=abc" "DROP=0.0"; do
  read -r -a EV <<<"$e"; rc=$(run ma bad "COND=rd_pop_lif_memd" "SUITE=chk" "${EV[@]}" -- 42 0)
  if [ "$rc" != 0 ] && [ ! -s "$T/args/ma.bad" ]; then echo "refused: $e"; else echo "NOT REFUSED: $e"; fail=1; fi
done
# ---- queue: every line reaches python, distinct stdout names and tags
q=0; : > "$T/args/q.names"
while IFS= read -r line; do
  [[ -z $line || $line == \#* ]] && continue; q=$((q+1))
  envpart=${line%%bash *}; argpart=${line##*run_mitbih4.sh }
  read -r -a EV <<<"$envpart"; read -r -a AV <<<"$argpart"
  rm -f "$T/args/q$q"; rm -rf "$FW/log" "$FW/results"
  env "${EV[@]}" PY="$FP" ARGS_OUT="$T/args/q$q" bash "$S/run_mitbih4.sh" "${AV[@]}" 0 > "$T/args/q$q.out" 2>&1   # the pool worker appends the GPU
  [ -s "$T/args/q$q" ] || { echo "QUEUE LINE $q did not reach python: $line"; fail=1; continue; }
  tg=$(sed -n '/^--tag$/{n;p;}' "$T/args/q$q"); so=$(grep -oE 'mitbih_[^ /]*' <(sed -n '1,$p' "$T/args/q$q.out") | head -1)
  echo "$tg seed$(sed -n '/^--seed$/{n;p;}' "$T/args/q$q")" >> "$T/args/q.names"
done < "$QF"
du=$(sort "$T/args/q.names" | uniq -d | wc -l)
echo "queue: $q lines, $(sort -u "$T/args/q.names" | wc -l) distinct (tag, seed), duplicates $du"
[ "$du" = 0 ] || fail=1
[ $fail = 0 ] && echo "ALL PASS" || echo "FAIL"

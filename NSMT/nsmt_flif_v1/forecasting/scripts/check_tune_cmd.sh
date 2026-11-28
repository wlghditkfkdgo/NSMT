#!/usr/bin/env bash
# MODI 2026-11-29 (ETT tuning, plan 1-snuggly-galaxy.md step 5.1): command-line check of run_ett_dual.sh before / after the EMB /
# PATCH / TL overrides. Both runners are copied into a fake tree (nsmt_flif_v1/{forecasting/scripts, classification}) with a fake
# python that records its arguments, so nothing trains and no repository file is touched. Old conditions (every COND of the case
# statement x ETTh2 / ETTm2 x H96 / H720 x the existing env options) must give the same arguments; new settings must append the
# intended flags last and carry the tag suffix; invalid values must stop before python. Fail closed.
# usage: bash check_tune_cmd.sh <runner before> <runner after> <scratch dir>
set -u
B=${1:?before}; A=${2:?after}; T=${3:?scratch}
rm -rf "$T/fake"; mkdir -p "$T/fake/nsmt_flif_v1/forecasting/scripts" "$T/fake/nsmt_flif_v1/classification" "$T/args"
cp "$B" "$T/fake/nsmt_flif_v1/forecasting/scripts/run_before.sh"; cp "$A" "$T/fake/nsmt_flif_v1/forecasting/scripts/run_after.sh"
FP="$T/fakepy.sh"; printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$ARGS_OUT"\nexit 0\n' > "$FP"; chmod +x "$FP"
S="$T/fake/nsmt_flif_v1/forecasting/scripts"; fail=0; same=0; n_new=0; n_ref=0
run() {   # run <which> <tag> <env...> -- <args...>
  local w=$1 tg=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  rm -f "$T/args/$w.$tg"; rm -rf "$T/log/$w" "$T/res/$w"
  env "${envs[@]}" PY="$FP" ARGS_OUT="$T/args/$w.$tg" RES="$T/res/$w" LOG="$T/log/$w" SUITE=chk bash "$S/run_$w.sh" "$@" > "$T/args/$w.$tg.out" 2>&1
  echo $?
}
strip() { sed -E "s#$T/log/(before|after)#LOG#g" "$1"; }
CONDS=$(sed -nE 's/^  ([a-z0-9_]+)\) *CF=.*/\1/p' "$B" | sort -u)
CONDS="$CONDS rd_lif_spk rd_lif_mem_acc rd_flif_memd rd_pop_lif_memd rd_pop_lif_memd_acc rd_pop_lif_spk"
i=0
for c in $CONDS; do for ds in ETTh2 ETTm2; do for pl in 96 720; do
  for e in "X=0" "LR=0.001" "BS=32 WU=1" "WDX=0 VPE=1" "PE=1" "SEQ=336" "WD=0.1 DROP=0.1"; do
    [[ $c == *_auxf ]] || [[ $e != AUXS* ]] || continue
    i=$((i+1)); read -r -a EV <<<"$e"
    run before o$i "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null; run after o$i "COND=$c" "${EV[@]}" -- $ds $pl 42 0 > /dev/null
    if [ ! -s "$T/args/before.o$i" ] && [ ! -s "$T/args/after.o$i" ]; then
      if diff -q <(sed -E "s#$T/(res|log)/(before|after)#X#g" "$T/args/before.o$i.out") <(sed -E "s#$T/(res|log)/(before|after)#X#g" "$T/args/after.o$i.out") > /dev/null; then same=$((same+1)); else echo "DIFF (refusal) $c $ds $pl $e"; fail=1; fi
    elif diff -q <(strip "$T/args/before.o$i") <(strip "$T/args/after.o$i") > /dev/null; then same=$((same+1)); else echo "DIFF $c $ds $pl $e"; fail=1; fi
  done; done; done; done
echo "old conditions: $same / $i identical"
# new settings: after-runner arguments = before-runner arguments + the flags at the end of the dataset block, tag gains the suffix
for spec in "ETTh2 EMB=32" "ETTh2 EMB=128" "ETTh2 EMB=256" "ETTm2 EMB=32" "ETTm2 EMB=128" "ETTm2 EMB=256" "ETTh2 PATCH=2" "ETTh2 PATCH=4" \
            "ETTh2 PATCH=16" "ETTh2 PATCH=32" "ETTm2 PATCH=4" "ETTm2 PATCH=16" "ETTh2 TL=2" "ETTh2 TL=3" "ETTh2 TL=4" "ETTm2 TL=1" "ETTm2 TL=3" \
            "ETTm2 TL=4" "ETTh2 LR=0.00025" "ETTm2 LR=0.001" "ETTh2 LR=0.000125" "ETTm2 LR=0.002" "ETTm2 EMB=128 PATCH=16 TL=3 LR=0.00025"; do
  read -r ds rest <<<"$spec"; read -r -a EV <<<"$rest"; n_new=$((n_new+1)); tg=n$n_new
  for pl in 96 720; do
    run before $tg.$pl COND=rd_pop_lif_memd "${EV[@]}" -- $ds $pl 7 0 > /dev/null; run after $tg.$pl COND=rd_pop_lif_memd "${EV[@]}" -- $ds $pl 7 0 > /dev/null
    exp_flags=(); sfx=""
    for kv in "${EV[@]}"; do k=${kv%%=*}; v=${kv#*=}
      case $k in EMB) exp_flags+=(-emb "$v"); sfx="$sfx|_e$v" ;; PATCH) exp_flags+=(--patch_size "$v"); sfx="$sfx|_p$v" ;;
        TL) exp_flags+=(--time_layers "$v"); sfx="$sfx|_tl$v" ;; LR) ;; esac; done
    ok=$(python3 - "$T/args/before.$tg.$pl" "$T/args/after.$tg.$pl" "${exp_flags[*]}" "$sfx" <<'EOF'
import sys
b = open(sys.argv[1]).read().split('\n'); a = open(sys.argv[2]).read().split('\n')
flags = sys.argv[3].split(); sfx = ''.join(x for x in sys.argv[4].split('|') if x)
# before: ... -lr X [flags missing] ... ; after must equal before with the flags inserted right after the dataset / lr block
ti_b, ti_a = b.index('--tag'), a.index('--tag')
okt = a[ti_a + 1] == b[ti_b + 1] + sfx
rest_b = b[:ti_b] + b[ti_b + 2:]; rest_a = a[:ti_a] + a[ti_a + 2:]
import re
rest_b = [re.sub(r'/(before|after)', '', x) for x in rest_b]; rest_a = [re.sub(r'/(before|after)', '', x) for x in rest_a]
extra = list(rest_a)
for x in rest_b:
    if x in extra: extra.remove(x)
    else: print('MISSING', x); sys.exit(0)
okf = extra == flags
# argparse keeps the last: the appended flag must come after the dataset's own value
def last(lst, k):
    idx = [i for i, x in enumerate(lst) if x == k]; return lst[idx[-1] + 1] if idx else None
okl = all(last(a, flags[i]) == flags[i + 1] for i in range(0, len(flags), 2))
print('OK' if okt and okf and okl else f'BAD tag {okt} flags {okf} {extra} last {okl}')
EOF
)
    [ "$ok" = OK ] || { echo "NEW $spec H$pl: $ok"; fail=1; }
    # the stdout name the runner wrote = the formula of test_memdtune.py t9 (_e, _p, _tl in this order, then _lr)
    e_=""; p_=""; t_=""; l_=""
    for kv in "${EV[@]}"; do k=${kv%%=*}; v=${kv#*=}; case $k in EMB) e_="_e$v" ;; PATCH) p_="_p$v" ;; TL) t_="_tl$v" ;; LR) l_="_lr$v" ;; esac; done
    so=$(ls "$T/log/after" 2>/dev/null | grep '\.stdout$')
    [[ $so == "ett_${ds}_p${pl}_rd_pop_lif_memd${e_}${p_}${t_}${l_}_seed7_"* ]] || { echo "STDOUT NAME $spec H$pl: $so"; fail=1; }
  done
done
echo "new settings: $n_new x 2 horizons checked"
# refusals: python must not be called
for spec in "ETTm2 EMB=40" "ETTh2 EMB=4" "ETTh2 PATCH=5" "ETTh2 PATCH=50" "ETTh2 PATCH=0" "ETTh2 TL=0" "ETTh2 TL=7" "ETTh2 EMB=abc"; do
  read -r ds rest <<<"$spec"; n_ref=$((n_ref+1))
  rc=$(run after r$n_ref COND=rd_pop_lif_memd $rest -- $ds 96 42 0)
  if [ -s "$T/args/after.r$n_ref" ] || [ "$rc" = 0 ]; then echo "NOT REFUSED $spec (rc $rc)"; fail=1; fi
done
echo "invalid values: $n_ref checked"
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }

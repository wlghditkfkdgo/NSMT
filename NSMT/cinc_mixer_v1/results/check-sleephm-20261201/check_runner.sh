#!/usr/bin/env bash
# check_runner.sh (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Sleep-EDF SpkMixer order test (가) + ETT token-mean
# head (나)"): runner command checks with a stub python (prints its arguments, exits 1; nothing is trained).
#   r1  run_fc_spk.sh before the change (HEAD copy) vs now: the 240 Exchange commands of suites flif-v1-fc-exchange (192) and
#       flif-v1-fc-exchange-nsmt (48) give string-identical training arguments (paths normalised); count must be 240.
#   r2  the 146 queue lines of sleephm_driver.sh: training arguments carry the expected flags, every stdout name and --log_dir /
#       --tag pair is distinct (146).
#   r3  refusals: run_fc_spk.sh ETTh1 without HP=nsmt, HP=nsmt with the other dataset's lr, HEAD=bad; run_sleep_spk.sh LR 0.01,
#       arm bad, fold 5.
# usage (from NSMT/): bash cinc_mixer_v1/results/check-sleephm-20261201/check_runner.sh <tmp dir>
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; C="$N/cinc_mixer_v1"
T=$(cd "${1:?tmp dir}" && pwd)
mkdir -p "$T/stub" "$T/old/scripts"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\nexit 1\n' > "$T/stub/py"; chmod +x "$T/stub/py"   # v3 used echo, which ate "-e"
(cd "$N/.." && git show HEAD:NSMT/cinc_mixer_v1/scripts/run_fc_spk.sh) > "$T/old/scripts/run_fc_spk.sh"
fails=0; pass() { echo "PASS $*"; }; fail() { echo "FAIL $*"; fails=$((fails + 1)); }
K=0
args_of() {   # $1 = runner path, $2 = log dir, $3 = res dir, $4 = env assignments, $5 = runner args -> training arguments (normalised)
  mkdir -p "$2"; local rn=$1 lg; lg=$(mktemp -d "$2/c.XXXXXX"); local rs=$3   # a fresh log dir per call (runs in a subshell, so
                                                              # no counter; v1 used one and read the same file 386 times)
  env PY="$T/stub/py" LOG="$lg" RES="$rs" $4 bash "$rn" $5 >/dev/null 2>&1   # v2 put the runner args before 'bash' (env ran them)
  local f; f=$(ls "$lg"/*.stdout 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "NO-STDOUT"; return; }
  echo "$(basename "$f" | sed -E 's/_[0-9]{8}_[0-9a-f]*\.stdout$//')"
  sed -e "s#$T/old#W#g" -e "s#$C#W#g" -e "s#$lg#LOG#g" "$f"
}
# r1 ------------------------------------------------------------------------------------------------------------
n=0; bad=0
lines() {
  for lr in 0.0001 0.00025 0.0005 0.001; do for pl in 720 336 192 96; do for s in 42 7 2026; do
    echo "SUITE=flif-v1-fc-exchange COND=spkmx_lif_muxlin_iand LR=$lr|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange COND=spkmx_lif_muxlin_iand LR=$lr TMEM=off|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange COND=spk_ssa LR=$lr|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange COND=spk_ssa LR=$lr SSAPE=0|Exchange $pl $s"
  done; done; done
  for pl in 720 336 192 96; do for s in 42 7 2026; do
    echo "SUITE=flif-v1-fc-exchange-nsmt COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange-nsmt COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt TMEM=off|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange-nsmt COND=spk_ssa LR=0.0005 HP=nsmt|Exchange $pl $s"
    echo "SUITE=flif-v1-fc-exchange-nsmt COND=spk_ssa LR=0.0005 HP=nsmt SSAPE=0|Exchange $pl $s"
  done; done
}
while IFS='|' read -r envs rargs; do
  n=$((n + 1))
  o=$(args_of "$T/old/scripts/run_fc_spk.sh" "$T/lo" "$T/ro" "$envs" "$rargs 0")
  w=$(args_of "$C/scripts/run_fc_spk.sh" "$T/ln" "$T/rn" "$envs" "$rargs 0")
  if [ "$o" != "$w" ] || [ "$o" = "NO-STDOUT" ] || ! echo "$o" | grep -q -- '--pred_len'; then bad=$((bad + 1)); [ $bad -le 3 ] && diff <(echo "$o") <(echo "$w") | head -5; fi
done < <(lines)
[ $n -eq 240 ] && [ $bad -eq 0 ] && pass "r1 240 / 240 Exchange commands string-identical to the runner before the change" || fail "r1 $bad of $n differ"
# r2 ------------------------------------------------------------------------------------------------------------
Q="$T/q.txt"; : > "$Q"
for lr in 0.003 0.001; do for f in 0 1 2 3 4; do for arm in base memoryless cshuf sfde sfde_pe0; do
  echo "SUITE=flif-v1-sleep-spk LR=$lr|S|$arm $f" >> "$Q"; done; done; done
for ds in ETTm1 ETTh1; do [ $ds = ETTh1 ] && lr=0.0005 || lr=0.001
  for pl in 720 96; do for s in 42 7 2026; do for hd in mean flat; do
    echo "SUITE=flif-v1-ett-hmean COND=spkmx_lif_muxlin_iand LR=$lr HP=nsmt HEAD=$hd|F|$ds $pl $s" >> "$Q"
    echo "SUITE=flif-v1-ett-hmean COND=spkmx_lif_muxlin_iand LR=$lr HP=nsmt HEAD=$hd TMEM=off|F|$ds $pl $s" >> "$Q"
    echo "SUITE=flif-v1-ett-hmean COND=spk_ssa LR=$lr HP=nsmt HEAD=$hd|F|$ds $pl $s" >> "$Q"
    echo "SUITE=flif-v1-ett-hmean COND=spk_ssa LR=$lr HP=nsmt HEAD=$hd SSAPE=0|F|$ds $pl $s" >> "$Q"
  done; done; done; done
: > "$T/names.txt"; : > "$T/dirs.txt"; bad=0; n=0
while IFS='|' read -r envs kind rargs; do
  n=$((n + 1))
  if [ $kind = S ]; then rn="$C/scripts/run_sleep_spk.sh"; else rn="$C/scripts/run_fc_spk.sh"; fi
  o=$(args_of "$rn" "$T/l2" "$T/r2" "$envs SEED=42" "$rargs 0")
  nm=$(echo "$o" | head -1); body=$(echo "$o" | tail -n +2 | tr '\n' ' ')
  ld=$(echo "$o" | grep -A1 -- '--log_dir' | tail -1); tg=$(echo "$o" | grep -A3 -- '--tag' | tail -3 | tr '\n' ' ')
  fo=$(echo "$o" | grep -A1 -x -- '--fold' | tail -1)          # Sleep: the fold names the run folder (_f<fold>), not the tag
  echo "$nm" >> "$T/names.txt"; echo "$ld $tg fold=$fo" >> "$T/dirs.txt"
  want=""
  if [ $kind = S ]; then
    want="--data SLEEPEDF --ctx_epochs 16 --patch_size 1 --token_step 1 --cls_read last -lr ${envs##*LR=} -e 30 -bs 64"
    case $rargs in base*) want="$want --model spkMixer --mixer lif --mixer_comb muxlin --connect_f IAND --hippo_T 4" ;;
      memoryless*) want="$want --model spkMixer --token_memory off" ;; cshuf*) want="$want --model spkMixer --ctx_shuffle" ;;
      sfde_pe0*) want="$want --model myModel --hippo_ssa --neuron_all lif --ssa_pe 0" ;; sfde*) want="$want --model myModel --hippo_ssa --neuron_all lif" ;; esac
  else
    case $rargs in ETTh1*) want="--data ETTh1 --patch_size 8 -emb 32 -nh 2 -lr 0.0005 --keep_ratio 0.25 --alpha 0.8" ;;
      ETTm1*) want="--data ETTm1 --patch_size 8 -emb 64 -nh 8 -lr 0.001 --keep_ratio 0.2 --alpha 0.5" ;; esac
    want="$want --patience 3 --mlp_ratios 1 --time_layers 2 -e 50"
    case $envs in *HEAD=mean*) want="$want --fc_head mean" ;; esac
    case $envs in *TMEM=off*) want="$want --token_memory off" ;; esac
    case $envs in *SSAPE=0*) want="$want --ssa_pe 0" ;; esac
  fi
  miss=""
  set -- $want; while [ $# -gt 0 ]; do
    if [ $# -ge 2 ] && [ "${2#-}" = "$2" ]; then echo " $body " | grep -q -- " $1 $2 " || miss="$miss $1 $2"; shift 2
    else echo " $body " | grep -q -- " $1 " || miss="$miss $1"; shift; fi
  done
  if [ $kind = F ] && ! echo "$envs" | grep -q 'HEAD=mean' && echo " $body " | grep -q -- ' --fc_head '; then miss="$miss (unexpected --fc_head)"; fi
  [ -n "$miss" ] && { bad=$((bad + 1)); [ $bad -le 3 ] && echo "  $envs $rargs: missing$miss"; }
done < "$Q"
nn=$(sort -u "$T/names.txt" | grep -c .); nd=$(sort -u "$T/dirs.txt" | grep -c .)
[ $n -eq 146 ] && [ $bad -eq 0 ] && pass "r2 146 / 146 new commands carry the expected flags" || fail "r2 $bad of $n lack flags"
[ "$nn" -eq 146 ] && [ "$nd" -eq 146 ] && pass "r2 146 distinct stdout names and 146 distinct (log_dir, tag, fold) keys" || fail "r2 names $nn dirs $nd (want 146)"
# r3 ------------------------------------------------------------------------------------------------------------
ref() { K=$((K + 1)); mkdir -p "$T/l3/$K"; env PY="$T/stub/py" LOG="$T/l3/$K" RES="$T/r3" "$@" > "$T/r3.out" 2>&1; local rc=$?
  [ $rc -ne 0 ] && ! ls "$T/l3/$K"/*.stdout >/dev/null 2>&1; }
ref SUITE=x COND=spkmx_lif_muxlin_iand LR=0.0005 bash "$C/scripts/run_fc_spk.sh" ETTh1 96 42 0 && pass "r3 ETTh1 without HP=nsmt refused: $(head -1 "$T/r3.out")" || fail "r3 ETTh1 own HP"
ref SUITE=x COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt bash "$C/scripts/run_fc_spk.sh" ETTm1 96 42 0 && pass "r3 ETTm1 with lr 5e-4 refused: $(head -1 "$T/r3.out")" || fail "r3 ETTm1 lr"
ref SUITE=x COND=spkmx_lif_muxlin_iand LR=0.001 HP=nsmt HEAD=bad bash "$C/scripts/run_fc_spk.sh" ETTm1 96 42 0 && pass "r3 HEAD=bad refused: $(head -1 "$T/r3.out")" || fail "r3 HEAD"
ref SUITE=x LR=0.01 bash "$C/scripts/run_sleep_spk.sh" base 0 0 && pass "r3 Sleep LR 0.01 refused: $(head -1 "$T/r3.out")" || fail "r3 sleep lr"
ref SUITE=x LR=0.001 bash "$C/scripts/run_sleep_spk.sh" bad 0 0 && pass "r3 Sleep arm bad refused: $(head -1 "$T/r3.out")" || fail "r3 sleep arm"
ref SUITE=x LR=0.001 bash "$C/scripts/run_sleep_spk.sh" base 5 0 && pass "r3 Sleep fold 5 refused: $(head -1 "$T/r3.out")" || fail "r3 sleep fold"
[ $fails -eq 0 ] && echo "ALL RUNNER CHECKS PASSED" || { echo "$fails FAILED"; exit 2; }

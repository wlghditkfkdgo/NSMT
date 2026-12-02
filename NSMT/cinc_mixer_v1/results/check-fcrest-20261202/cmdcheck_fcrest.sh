#!/usr/bin/env bash
# cmdcheck_fcrest.sh (2026-12-02, exp/f-lif-pop-v3; pre-registration "remaining NSMT forecasting datasets"): command-line check of
# scripts/run_fc_spk.sh without training. A fake python (bin/python in a temp dir) writes its arguments to the run's stdout file and
# exits 1, so the runner stops with SKIP after building the command. Checks:
#   (a) every old command (DS Exchange / ETTh1 / ETTm1 x every COND / env option the runner accepted before x PL x seed) is identical
#       between the HEAD runner (git show HEAD:...) and the working-tree runner (ignoring the temp paths);
#   (b) the 36 new commands (Weather / Electricity / Traffic x PL x seed, COND spkmx_lif_muxlin_iand HP=nsmt) carry the NSMT script
#       values (patch, emb, heads, mlp, time_layers, batch, lr, patience, keep_ratio, alpha, data path) and are pairwise distinct, and
#       their stdout names and log folders are distinct;
#   (c) refusals: new datasets without HP=nsmt, PATIENCE set with HP=nsmt, BS / NPAT from the environment do not change anything.
# usage (from NSMT/): bash cinc_mixer_v1/results/check-fcrest-20261202/cmdcheck_fcrest.sh > cinc_mixer_v1/results/check-fcrest-20261202/cmdcheck_fcrest.txt
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; C="$N/cinc_mixer_v1"
T=$(mktemp -d); mkdir -p "$T/env/bin" "$T/old" "$T/new"
printf '#!/usr/bin/env bash\necho "ARGS: $*"\nexit 1\n' > "$T/env/bin/python"; chmod +x "$T/env/bin/python"
(cd "$N" && git show HEAD:NSMT/cinc_mixer_v1/scripts/run_fc_spk.sh) > "$C/scripts/.run_fc_spk_HEAD.sh"
ok=0; bad=0
pass() { echo "PASS $*"; ok=$((ok+1)); }; fail() { echo "FAIL $*"; bad=$((bad+1)); }
run() {   # $1 runner, $2 out dir, rest: env assignments then args
  local rn=$1 od=$2; shift 2
  env PY="$T/env/bin/python" RES="$od/res" LOG="$od/log" "$@" > /dev/null 2>&1
}
args_of() { grep -h '^ARGS:' "$1"/log/*.stdout 2>/dev/null | sed "s#$1#<T>#g"; }
n_old=0; n_same=0
for spec in "COND=spkmx_lif_muxlin_iand" "COND=spkmx_lif_muxlin_iand TMEM=off" "COND=spk_ssa" "COND=spk_ssa SSAPE=0" \
            "COND=spkmx_lif_muxlin_iand HP=nsmt" "COND=spkmx_lif_muxlin_iand HP=nsmt TMEM=off" "COND=spk_ssa HP=nsmt" "COND=spk_ssa HP=nsmt SSAPE=0" \
            "COND=spkmx_lif_muxlin_iand HP=nsmt HEAD=mean" "COND=spk_ssa HP=nsmt HEAD=mean" "COND=spkmx_lif_muxlin_iand LR=0.001 PATIENCE=5 EPOCHS=7"; do
  for ds in Exchange ETTh1 ETTm1; do
    case "$spec" in *HP=nsmt*) ;; *) [ $ds = Exchange ] || continue ;; esac
    lr=0.0005; [ $ds = ETTm1 ] && case "$spec" in *HP=nsmt*) lr=0.001 ;; esac
    for pl in 96 720; do for s in 42 2026; do
      for side in old new; do
        d="$T/$side/$n_old"; mkdir -p "$d"
        rn="$C/scripts/run_fc_spk.sh"; [ $side = old ] && rn="$C/scripts/.run_fc_spk_HEAD.sh"
        sp="$spec"; case "$sp" in *LR=*) ;; *) sp="$sp LR=$lr" ;; esac
        (cd "$N" && env PY="$T/env/bin/python" RES="$d/res" LOG="$d/log" SUITE=chk $sp bash "$rn" $ds $pl $s 0 > /dev/null 2>&1)
      done
      a=$(args_of "$T/old/$n_old" | sed "s#$T/old/$n_old#<T>#g"); b=$(args_of "$T/new/$n_old" | sed "s#$T/new/$n_old#<T>#g")
      n_old=$((n_old+1)); [ -n "$a" ] && [ "$a" = "$b" ] && n_same=$((n_same+1)) || echo "  differs: $spec $ds $pl $s"
      # same check with BS / NPAT in the environment (must not change the new runner's command)
      d="$T/new/env$n_old"; mkdir -p "$d"
      (cd "$N" && env PY="$T/env/bin/python" RES="$d/res" LOG="$d/log" SUITE=chk BS=7 NPAT=9 $sp bash "$C/scripts/run_fc_spk.sh" $ds $pl $s 0 > /dev/null 2>&1)
      c=$(args_of "$d" | sed "s#$d#<T>#g"); [ "$c" = "$a" ] || echo "  env BS/NPAT changed: $spec $ds $pl $s"
      [ "$c" = "$a" ] && n_same=$((n_same+0)) || n_same=$((n_same-1000))
    done; done
  done
done
[ $n_old -gt 0 ] && [ $n_same -eq $n_old ] && pass "(a) old commands identical HEAD vs new, and with BS / NPAT in the environment: $n_same / $n_old" || fail "(a) $n_same / $n_old"
# (b) new commands
declare -A W=( [Weather]="--patch_size 8 -emb 128 -nh 8 --mlp_ratios 6 --time_layers 1 -lr 0.0005 -bs 32" \
               [Electricity]="--patch_size 24 -emb 512 -nh 16 --mlp_ratios 1.5 --time_layers 3 -lr 0.0005 -bs 8" \
               [Traffic]="--patch_size 32 -emb 512 -nh 8 --mlp_ratios 2 --time_layers 2 -lr 0.0005 -bs 4" )
declare -A X=( [Weather]="--keep_ratio 0.15 --alpha 0.1" [Electricity]="--keep_ratio 0.25 --alpha 0.1" [Traffic]="--keep_ratio 0.25 --alpha 0.5" )
declare -A P=( [Weather]="weather/weather.csv" [Electricity]="electricity/electricity.csv" [Traffic]="traffic/traffic.csv" )
nn=0; nv=0; d="$T/newds"; mkdir -p "$d"
for ds in Weather Electricity Traffic; do for pl in 96 192 336 720; do for s in 42 7 2026; do
  (cd "$N" && env PY="$T/env/bin/python" RES="$d/res" LOG="$d/log" SUITE=chk COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt bash "$C/scripts/run_fc_spk.sh" $ds $pl $s 0 > /dev/null 2>&1)
  f=$(ls "$d"/log/fc_${ds}_p${pl}_*seed${s}_*.stdout 2>/dev/null | head -1); a=$(grep -h '^ARGS:' "$f" 2>/dev/null)
  nn=$((nn+1))
  root=$(echo "$a" | grep -oE -- '--root_path [^ ]+' | cut -d' ' -f2); dp=$(echo "$a" | grep -oE -- '--data_path [^ ]+' | cut -d' ' -f2)
  if echo "$a" | grep -qF -- "${W[$ds]}" && echo "$a" | grep -qF -- "${X[$ds]}" && echo "$a" | grep -qF -- "--patience 2" \
     && echo "$a" | grep -qF -- "-e 50" && echo "$a" | grep -qF -- "--pred_len $pl" && echo "$a" | grep -qF -- "--seed $s" \
     && echo "$a" | grep -qF -- "--data custom" && [ -s "$root/$dp" ] && [ "$(basename "$root")/$dp" = "${P[$ds]}" ]; then nv=$((nv+1)); else echo "  bad: $ds $pl $s: $a"; fi
done; done; done
[ $nn -eq 36 ] && [ $nv -eq 36 ] && pass "(b) 36 new commands carry the NSMT script values and an existing data file" || fail "(b) $nv / $nn"
na=$(grep -h '^ARGS:' "$d"/log/*.stdout | sort -u | grep -c .); nf=$(ls "$d"/log/*.stdout | sort -u | grep -c .)
nl=$(grep -h '^ARGS:' "$d"/log/*.stdout | grep -oE -- '--log_dir [^ ]+ --seed [0-9]+ .*--pred_len [0-9]+' | sort -u | grep -c .)
[ $na -eq 36 ] && [ $nf -eq 36 ] && [ $nl -eq 36 ] && pass "(b) distinct: commands $na, stdout files $nf, (log dir, seed, horizon) $nl" || fail "(b) distinct $na / $nf / $nl"
# (c) refusals
r1=$(cd "$N" && env PY="$T/env/bin/python" RES="$T/r/res" LOG="$T/r/log" SUITE=chk COND=spkmx_lif_muxlin_iand LR=0.0005 bash "$C/scripts/run_fc_spk.sh" Weather 96 42 0 2>&1; echo "rc=$?")
r2=$(cd "$N" && env PY="$T/env/bin/python" RES="$T/r/res" LOG="$T/r/log" SUITE=chk COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt PATIENCE=5 bash "$C/scripts/run_fc_spk.sh" Traffic 96 42 0 2>&1; echo "rc=$?")
r3=$(cd "$N" && env PY="$T/env/bin/python" RES="$T/r/res" LOG="$T/r/log" SUITE=chk COND=spkmx_lif_muxlin_iand LR=0.001 HP=nsmt bash "$C/scripts/run_fc_spk.sh" Electricity 96 42 0 2>&1; echo "rc=$?")
echo "$r1" | grep -q 'HP=nsmt only' && echo "$r2" | grep -q 'fixes patience 2' && echo "$r3" | grep -q 'LR must be 0.0005' \
  && pass "(c) refusals: no HP=nsmt / PATIENCE with HP=nsmt / wrong LR" || fail "(c) refusals: $r1 | $r2 | $r3"
rm -f "$C/scripts/.run_fc_spk_HEAD.sh"; rm -rf "$T"
echo "$ok passed, $bad failed"
[ $bad -eq 0 ]

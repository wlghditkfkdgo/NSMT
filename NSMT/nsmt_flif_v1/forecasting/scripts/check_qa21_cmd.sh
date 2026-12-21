#!/usr/bin/env bash
# MODI 2026-12-21 (qa21_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   e0 the two ETT runners are unchanged since BASE (110cd32ce, qa20): git diff is empty
#   e1 every qa21 ETT line (72): its python argv = the argv of the same line without 'PATIENCE=<P> VPE=1' (rule (a) settings) except
#      --patience (10 -> 3 for ETTh1 / ETTm1, 2 for ETTh2 / ETTm2), --val_per_epoch (4 -> absent = 1) and the --tag / --log_dir
#      names; its stdout name = that line's name with _pat<P> before _seed; -e is 50 / 100 / 50 / 50
#   a0 the AD runner with LASTW unset: the same python argv (checkout path normalized) and stdout name (date / sha removed) as the
#      BASE runner for 4 conditions x 4 datasets x 3 env sets (48 lines)
#   a1 every qa21 AD line (24): argv = the argv of the same line without LASTW=1 plus ' --test_last 1' before ' --tag', and the tag
#      with _lw (…_pt3 -> …_pt3_lw); stdout name with _lw
#   a2 LASTW=0 / 2 / yes / 01 are refused before python
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa21_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}
if [ -e "$SP" ]; then [ -f "$SP/.check_qa21_cmd" ] || { echo "refused: $SP exists and is not an earlier scratch dir of this checker"; exit 2; }; rm -rf "$SP"; fi
mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/anomaly_detection/scripts" "$SP/data"/{SMD,MSL,SMAP,PSM}; touch "$SP/.check_qa21_cmd"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-110cd32ce}
printf '#!/usr/bin/env bash\nfor a in "$@"; do case "$a" in *[[:space:]]*) echo "ARGWS $a";; esac; done\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RA=nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh
git show "$BASE:NSMT/$RA" > "$SP/old/$RA" || { echo "cannot read $RA at $BASE"; exit 1; }
# the old runner resolves the classification folder relative to itself
ln -s "$PWD/nsmt_flif_v1/classification" "$SP/old/nsmt_flif_v1/classification"
export PY=$SP/fakebin/python DATA_ROOT=$SP/data
P=0; X=0
pass() { P=$((P+1)); }
fail() { X=$((X+1)); echo "FAIL: $*"; }
run() {   # run <tag> <command>: own RES / LOG; GPU 0 appended; prints "<stdout name>|<first runner line>|<argv>"
  local d=$SP/run/$1; shift; mkdir -p "$d/res" "$d/log"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9]{8}_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$n|$(head -1 "$d/runner.out" | cut -c1-90)|$a"
}
norm() { sed -E "s#$SP/run/[A-Za-z0-9_]+/log#LOG#g; s#$SP/old/nsmt_flif_v1#V1#g; s#$PWD/nsmt_flif_v1#V1#g"; }
# e0
git diff --quiet "$BASE" -- $FS/run_ett_dual.sh $FS/run_ett_mixer.sh && pass || fail "e0 ETT runners changed since $BASE"
# e1
QONLY=$SP/qe.txt STAGE=ett bash $FS/qa21_driver.sh >/dev/null || { echo "queue ett failed"; exit 1; }
QONLY=$SP/qa.txt STAGE=ad bash $FS/qa21_driver.sh >/dev/null || { echo "queue ad failed"; exit 1; }
j=0
while read -r l; do j=$((j+1))
  ds=$(awk '{print $(NF-2)}' <<<"$l"); pp=$(sed -E 's/.*PATIENCE=([0-9]+).*/\1/' <<<"$l")
  case $ds in ETTh1|ETTm1) wp=3; we=50 ;; ETTh2) wp=2; we=100 ;; ETTm2) wp=2; we=50 ;; esac
  [ "$pp" = "$wp" ] || fail "e1 $l: PATIENCE $pp (want $wp)"
  u=${l/ PATIENCE=$pp VPE=1 / }
  rn=$(run "E$j" "$l"); ru=$(run "U$j" "$u")
  an=${rn#*|}; an=${an#*|}; au=${ru#*|}; au=${au#*|}
  nn=${rn%%|*}; nu=${ru%%|*}
  [[ $an == *" --patience $wp "* ]] && [[ $an != *"--val_per_epoch"* ]] && [[ $an == *" -e $we "* ]] || { fail "e1 $j argv: patience / vpe / epochs: $an"; continue; }
  [[ $au == *" --patience 10 "* ]] && [[ $au == *" --val_per_epoch 4"* ]] || { fail "e1 $j rule (a) argv: $au"; continue; }
  sn=$(sed -E "s/ --patience [0-9]+//; s/ --val_per_epoch [0-9]+//; s/ --tag [^ ]+//; s/ --log_dir [^ ]+//" <<<"$an" | norm)
  su=$(sed -E "s/ --patience [0-9]+//; s/ --val_per_epoch [0-9]+//; s/ --tag [^ ]+//; s/ --log_dir [^ ]+//" <<<"$au" | norm)
  [ "$sn" = "$su" ] || { fail "e1 $j: argv differs beyond patience / vpe / names"; continue; }
  [ "$nn" = "$(sed -E "s/_seed/_pat${wp}_seed/" <<<"$nu")" ] || { fail "e1 $j stdout name $nn vs $nu"; continue; }
  pass
done < "$SP/qe.txt"
[ "$j" -eq 72 ] && pass || fail "e1: $j ETT lines (want 72)"
# a0
j=0
for c in rd_pop_lif_memd rd_pop_lif_memd_acc spkall_lif rd_pop_lif_memd_nsaux; do
  for ds in SMD MSL SMAP PSM; do
    for e in "" "EPOCHS=100 PATIENCE=3" "HWD=10 DROP=0.1"; do j=$((j+1))
      l="COND=$c $e SUITE=x bash $RA $ds 42"
      rn=$(run "A$j" "$l"); ro=$(run "O$j" "${l/bash $RA/bash $SP/old/$RA}")
      # stdout name and argv only (the old copy runs outside git, so its first runner line is a git message)
      kn="${rn%%|*}|${rn##*|}"; ko="${ro%%|*}|${ro##*|}"
      [ "$(norm <<<"$kn")" = "$(norm <<<"$ko")" ] && [ -n "${rn##*|}" ] && pass || fail "a0 $l: $(norm <<<"$kn") vs $(norm <<<"$ko")"
    done
  done
done
# a1
j=0
while read -r l; do j=$((j+1))
  u=${l/ LASTW=1 / }
  rn=$(run "B$j" "$l"); ru=$(run "V$j" "$u")
  an=${rn##*|}; au=${ru##*|}; nn=${rn%%|*}; nu=${ru%%|*}
  w=$(sed -E 's/ --tag ([^ ]+)/ --test_last 1 --tag \1_lw/' <<<"$au")
  [ "$(norm <<<"$an")" = "$(norm <<<"$w")" ] || { fail "a1 $j argv: $(norm <<<"$an") vs $(norm <<<"$w")"; continue; }
  [ "$nn" = "$(sed -E 's/_pt3_seed/_pt3_lw_seed/' <<<"$nu")" ] || { fail "a1 $j stdout name $nn vs $nu"; continue; }
  pass
done < "$SP/qa.txt"
[ "$j" -eq 24 ] && pass || fail "a1: $j AD lines (want 24)"
# a2
for v in 0 2 yes 01; do
  r=$(run "N$v" "COND=rd_pop_lif_memd LASTW=$v SUITE=x bash $RA SMD 42")
  [ "${r%%|*}" = NONE ] && [[ $r == *"LASTW: 1 or unset"* ]] && pass || fail "a2 LASTW=$v not refused: $r"
done
echo "$P PASS, $X FAIL"
[ "$X" -eq 0 ]

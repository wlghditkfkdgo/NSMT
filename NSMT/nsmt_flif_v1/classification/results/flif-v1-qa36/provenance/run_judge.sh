#!/usr/bin/env bash
# qa36 / E38 blind certification and first judgement (untracked launcher), docs/MODI_PROJECT_LOG.md 2026-12-28 00:37 section 2 (6) and 7.
#   run_judge.sh check : once, after 69 + 24 jobs are decided and the re-evaluation is finished -> check_only_judge.txt / check_only_recompute.txt
#   run_judge.sh judge : once, after the check outputs were read -> results/flif-v1-qa36/{decision.json,summary.txt,recompute_qa36_out.txt}
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT || exit 1
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
R3=/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT
Q=$R3/scripts/queues/qa36v3
O=$R3/nsmt_flif_v1/classification/results/flif-v1-qa36
S=nsmt_flif_v1/classification/scripts
[ "$(git rev-parse HEAD)" = "5e58784d28c63507b45aee6cca1b459021b028a1" ] || { echo "run3 is not at the correction 3 commit"; exit 90; }
M=$Q/manifest.json; SRC=$Q/sources.json
E1=/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36
E2=/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2/NSMT/scripts/queues/qa36e
n1=$(ls $E1/jobs/mit-*/DONE $E1/jobs/mit-*/FAILED 2>/dev/null | wc -l); n2=$(ls $E2/jobs/ett-*/DONE $E2/jobs/ett-*/FAILED 2>/dev/null | wc -l)
[ "$n1" = 69 ] && [ "$n2" = 24 ] || { echo "decided jobs $n1 / 69, $n2 / 24"; exit 91; }
grep -q "^reeval exit " $R3/scripts/queues/qa36r/manager.out || { echo "the re-evaluation has not finished"; exit 92; }
case "$1" in
check)
  for f in check_only_judge.txt check_only_recompute.txt; do [ -e $Q/$f ] && { echo "$f exists"; exit 93; }; done
  date '+check start %F %T'
  $PYB $S/summarize_qa36.py --manifest $M --sources $SRC --check_only 1 > $Q/check_only_judge.txt 2> $Q/check_only_judge.err; echo "judge --check_only exit $?"
  $PYB $S/recompute_qa36.py --manifest $M --sources $SRC --check_only > $Q/check_only_recompute.txt 2> $Q/check_only_recompute.err; echo "recompute --check_only exit $?"
  date '+check end %F %T' ;;
judge)
  [ -s $Q/check_only_judge.txt ] && [ -s $Q/check_only_recompute.txt ] || { echo "run the blind check first"; exit 94; }
  [ -e $O/decision.json ] && { echo "decision.json exists"; exit 95; }
  date '+judge start %F %T'
  $PYB $S/summarize_qa36.py --manifest $M --sources $SRC --out $O > $Q/judge.out 2> $Q/judge.err; rc=$?; echo "judge exit $rc"
  [ $rc = 0 ] || exit $rc
  $PYB $S/recompute_qa36.py --manifest $M --sources $SRC --decision $O/decision.json --out $O/recompute_qa36_out.txt > $Q/recompute.out 2> $Q/recompute.err; echo "recompute exit $?"
  date '+judge end %F %T' ;;
*) echo "check | judge"; exit 2 ;;
esac

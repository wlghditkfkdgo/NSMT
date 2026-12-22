#!/bin/bash
# MODI 2026-12-23 (qa28 X+; revised after the Codex plan audit AY P1-6): the registered X+ runs and their evaluation. Stage 0: the code
#   must be the registered commit (xplus_eval.py --require_registered: HEAD = the registration tag, the X+ files clean) and the execution
#   lock (atomic mkdir under NSMT/scripts/queues) must be free. Stage 1: analytic controls on the registered test pairs (data seed 1);
#   STOP unless the protocol is valid (POS detected with acc >= 0.95 and pair acc >= 0.90, NEG_ROT / NEG_ROTP not detected, NEG_ANTI
#   directed away, NEG_BLIND no change). Stage 2: F / M / L x seeds 42 / 7 / 2026 / 123 / 1024 (15 runs, J in parallel on one GPU;
#   every job's exit status is checked). Stage 3: one evaluation row per run (xplus_eval.py --ckpt, full 2048 pairs; exit 2 = a failed
#   gate). Stage 4: the judge (xplus_eval.py --summarize analytic.json raw.txt rows; exit 3 = STOP). Any failure exits non-zero.
#   usage: GPU=3 J=4 bash scripts/qa28_xplus_driver.sh
set -u -o pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-"env LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib /home/yschoi/.conda/envs/snn_recall/bin/python -B"}
GPU=${GPU:-3}; J=${J:-4}; SUITE=flif-v1-xplus-qa28
[[ $J =~ ^[1-8]$ ]] || { echo "J: 1-8 parallel jobs"; exit 1; }
[[ $GPU =~ ^[0-9]$ ]] || { echo "GPU: one device index 0-9"; exit 1; }
Q=${QDIR:-$(cd "$W/../.." && pwd)/scripts/queues}; LOCK=$Q/qa28_xplus.lock
mkdir -p "$Q" && mkdir "$LOCK" 2>/dev/null || { echo "STOP: lock $LOCK is held (another execution)"; exit 1; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
cd "$W" || exit 1
$PY xplus_eval.py --require_registered || { echo "STOP: not the registered code"; exit 1; }
RES=${RES:-$W/results/$SUITE}
[ -e "$RES" ] && { echo "STOP: $RES exists (one registered execution only)"; exit 1; }
mkdir -p "$RES/rows" || exit 1
CUDA_VISIBLE_DEVICES=$GPU $PY xplus_eval.py --analytic --data_seed 1 --out "$RES/analytic.json" > "$RES/analytic.stdout" 2>&1
rc=$?; [ $rc -eq 0 ] || { echo "STOP: analytic (exit $rc; 3 = the controls do not validate the protocol)"; exit 1; }
pids=(); tags=()
waitall() {
  local k bad=0
  for k in "${!pids[@]}"; do wait "${pids[$k]}" || { echo "STOP: run ${tags[$k]} failed"; bad=1; }; done
  pids=(); tags=(); [ $bad -eq 0 ]
}
for S in 42 7 2026 123 1024; do for C in F M L; do
  COND=$C S=$S GPU=$GPU SUITE=$SUITE RES=$RES bash "$W/scripts/run_xplus.sh" > /dev/null &
  pids+=($!); tags+=("$C/$S")
  if [ ${#pids[@]} -eq "$J" ]; then waitall || exit 1; fi
done; done
waitall || exit 1
[ "$(grep -c '^RESULT ' "$RES/raw.txt")" = 15 ] && [ "$(wc -l < "$RES/raw.txt")" = 15 ] || { echo "STOP: raw.txt is not 15 RESULT rows"; exit 1; }
grep -o "dir='[^']*'" "$RES/raw.txt" | sed "s/^dir='//; s/'$//" > "$RES/dirs.txt" || exit 1
[ "$(sort -u "$RES/dirs.txt" | wc -l)" = 15 ] || { echo "STOP: run folders are not 15 distinct"; exit 1; }
i=0; ROWS=()
while read -r D; do i=$((i + 1))
  CUDA_VISIBLE_DEVICES=$GPU $PY xplus_eval.py --ckpt "$D" --out "$RES/rows/row$i.json" > "$RES/rows/row$i.stdout" 2>&1
  rc=$?; [ $rc -eq 0 ] || { echo "STOP: eval $D (exit $rc; 2 = a failed gate, the row is kept)"; exit 1; }
  [ -s "$RES/rows/row$i.json" ] || { echo "STOP: eval $D wrote no row"; exit 1; }
  ROWS+=("$RES/rows/row$i.json")
done < "$RES/dirs.txt"
[ ${#ROWS[@]} -eq 15 ] || { echo "STOP: ${#ROWS[@]} evaluation rows"; exit 1; }
$PY xplus_eval.py --summarize "$RES/analytic.json" "$RES/raw.txt" "${ROWS[@]}" --out "$RES/judge.json" | tee "$RES/judge.stdout"
rc=$?; [ $rc -eq 0 ] || { echo "STOP: judge (exit $rc; 3 = STOP verdict)"; exit 1; }
echo "DONE: $RES/judge.json"

#!/usr/bin/env bash
# MODI 2026-12-16 (user request 12-15 22:45 items 3 and 4; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-16; Codex plan audit W).
#   E18  ETTh2 H96, input 336 = prefix 240 + recent 96 (PE=1, HWD=10, DROP=0.1): attention / query / head see the 24 recent tokens only;
#        the prefix (59 tokens) reaches the model only through the Neocortex state (PUSE=neo) or not at all (PUSE=none); Spikformer(DE)
#        with the same 24 tokens (PUSE=none) and with all 83 tokens in attention (PUSE=all). Stage A = D83 vs D24 (does this dataset /
#        horizon reward the longer input?), stage B = the Neocortex conditions (does the state carry useful history the window does not see?)
#   P32  patch 32 / stride 32 (no overlap): ETT input 96 (3 tokens + 1 end-pad token) F and D x ETTh2 / ETTm2 x H96 / H720, plus D at the
#        final recipe P8 / S4 H96 (not stored); MIT-BIH validation stage (VAL=1, 6 tokens) F bias off / on, D bias on, and the 11-token F
#        bias on and D bias on (11-token F bias off = stored flif-v1-mitbih-tok)
#   precheck  summarize_qa17.py --precheck: the stored rows the judge reuses load (seeds, sha, content hash), the config manifest is
#             well-formed, the code at HEAD differs from f8edac271 (the qa16 results commit) only in the registered change
#   stage 1   reproduction gates, seed 42 (4 runs; each row = its stored row in every field but time_s / sha / dir, else nothing else runs):
#             flif-v1-ett-qa17-repro  F ETTh2 H96 (stored flif-v1-ett-hdrop0.1h96), F ETTh2 H720 (flif-v1-ett-hdrop0.1),
#                                     D ETTh2 H720 (flif-v1-ett-hd01-wo96)
#             flif-v1-mitbih-qa17-repro  F VAL=1, 11 tokens, bias off (stored flif-v1-mitbih-tok)
#   stage 2   75 runs, one pool, seeds 42 / 7 / 2026 (longest first):
#             flif-v1-ett-qa17e18   30  10 conditions x 3 seeds
#             flif-v1-ett-qa17p32   30  F / D P32 x 2 datasets x 2 horizons x 3 seeds (24) + D P8 H96 x 2 datasets x 3 seeds (6)
#             flif-v1-mitbih-qa17v   3  F P32 / S32 bias off
#             flif-v1-mitbih-qa17vb 12  F / D x (P32 / S32, the 11-token default) bias on
#   judge     summarize_qa17.py --sha HEAD -> forecasting/results/flif-v1-qa17/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa17 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa17_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa17_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa17-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
# 16 slots (4 per GPU) in stage 2: see the pre-registration entry for the 1-epoch smoke peak memory with 4 jobs on one GPU; stage 1
# (the 4 gates) runs one job per GPU (the distinct GPUs of the list; Codex W P3-16)
GPUS=${1:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RD=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh; RX=nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa17-pool.log
GE=flif-v1-ett-qa17-repro; GM=flif-v1-mitbih-qa17-repro
SE=flif-v1-ett-qa17e18; SP=flif-v1-ett-qa17p32; MV=flif-v1-mitbih-qa17v; MVB=flif-v1-mitbih-qa17vb
TAG=exp/nsmt-flif-neo-20261216-qa17-prereg
B=rd_pop_lif_memd; D=spkall_lif
FR="HWD=10 DROP=0.1"; PF="HWD=10 DROP=0.1 PE=1 SEQ=336 PREFIX=240"
queue() {   # queue <stage> <file>
  : > "$2"
  local s c ds pl
  if [ "$1" = 1 ]; then
    { echo "COND=$B $FR SUITE=$GE bash $RD ETTh2 96 42"
      echo "COND=$B $FR SUITE=$GE bash $RD ETTh2 720 42"
      echo "COND=$D $FR SUITE=$GE bash $RX ETTh2 720 42"
      echo "COND=$B VAL=1 SUITE=$GM bash $RM 42"; } >> "$2"
    return
  fi
  for s in 42 7 2026; do                                  # ETTm2 (longest), MIT-BIH, E18, then ETTh2
    for pl in 720 96; do
      echo "COND=$B $FR PATCH=32 STRIDE=32 SUITE=$SP bash $RD ETTm2 $pl $s"
      echo "COND=$D $FR PATCH=32 STRIDE=32 SUITE=$SP bash $RX ETTm2 $pl $s"
    done
    echo "COND=$D $FR SUITE=$SP bash $RX ETTm2 96 $s"
  done >> "$2"
  for s in 42 7 2026; do
    echo "COND=$B VAL=1 PATCH=32 STRIDE=32 SUITE=$MV bash $RM $s"
    echo "COND=$B PE=1 VAL=1 PATCH=32 STRIDE=32 SUITE=$MVB bash $RM $s"
    echo "COND=$B PE=1 VAL=1 SUITE=$MVB bash $RM $s"
    echo "COND=$D PE=1 VAL=1 PATCH=32 STRIDE=32 SUITE=$MVB bash $RM $s"
    echo "COND=$D PE=1 VAL=1 SUITE=$MVB bash $RM $s"
  done >> "$2"
  for s in 42 7 2026; do
    echo "COND=$B $PF PUSE=neo SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=$B $PF PUSE=neo PMODE=blank SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=$B $PF PUSE=neo PMODE=shuffle SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=${B}_lf $PF PUSE=neo SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=$D $PF PUSE=all SUITE=$SE bash $RX ETTh2 96 $s"
    echo "COND=$B $PF PUSE=none SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=${B}_lf $PF PUSE=none SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=${B}_nml $PF PUSE=none SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=${B}_npos $PF PUSE=none SUITE=$SE bash $RD ETTh2 96 $s"
    echo "COND=$D $PF PUSE=none SUITE=$SE bash $RX ETTh2 96 $s"
  done >> "$2"
  for s in 42 7 2026; do
    for pl in 720 96; do
      echo "COND=$B $FR PATCH=32 STRIDE=32 SUITE=$SP bash $RD ETTh2 $pl $s"
      echo "COND=$D $FR PATCH=32 STRIDE=32 SUITE=$SP bash $RX ETTh2 $pl $s"
    done
    echo "COND=$D $FR SUITE=$SP bash $RX ETTh2 96 $s"
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$(cd "$(git rev-parse --git-common-dir)/.." && pwd)/NSMT/nsmt_base/classification/ECG/data}   # the main checkout (= the manifest root_path)
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
# 12-16 (Codex W P2-14): DATA must be the MIT-BIH folder the manifest registers (else the gate would fail only after stage 1)
MR=$("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1]))["cells"]; print(*sorted({c["config"]["root_path"] for k, c in m.items() if k.split(":")[0] == "MIT" or k.startswith("G:MIT:")}), sep="\n")' "$F/qa17_config_manifest.json") || { echo "STOP: cannot read the manifest"; exit 1; }
[ "$(echo "$MR" | grep -c .)" = 1 ] && [ "$(realpath "$MR")" = "$(realpath "$DATA")" ] && [ "$MR" = "$DATA" ] || { echo "STOP: DATA $DATA is not the manifest's MIT-BIH folder ($(echo $MR))"; exit 1; }
G1=$(echo "$GPUS" | tr ',' '\n' | awk 'NF && !s[$0]++' | paste -sd,)   # stage 1: one job per GPU (Codex W P3-16)
[ -s "$F/dataset/ETT-small/ETTh2.csv" ] && [ -s "$F/dataset/ETT-small/ETTm2.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/ETTh2.csv / ETTm2.csv missing"; exit 1; }
say() { echo "[qa17 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <task folder> <suite> <prefix>
mkdir -p "$QD" "$F/results"
for x in "$F:$GE" "$F:$SE" "$F:$SP" "$C:$GM" "$C:$MV" "$C:$MVB"; do r=${x%%:*}; s=${x##*:}
  [ -e "$r/results/$s/raw.txt" ] && { say "STOP: $r/results/$s/raw.txt exists"; exit 1; }
  [ -e "$r/log/$s" ] && { say "STOP: $r/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa17" ] && { say "STOP: forecasting/results/flif-v1-qa17 exists"; exit 1; }
clean() { local t u   # 12-16 (Codex W P2-14): a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ') $(cd "$F/dataset/ETT-small" && sha256sum ETTh2.csv ETTm2.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa17.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa17-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 4 ;; 2) echo 75 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  GS=$([ $st = 1 ] && echo "$G1" || echo "$GPUS")
  say "stage $st start: $N jobs, gpus $GS, sha $SHA, DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GS" 2>&1 | tee -a "$PL"
  prc=${PIPESTATUS[0]}
  clean
  ok=1
  nf=$(grep -c 'DONE(rc=[1-9]' "$PL"); say "pool rc $prc, jobs with nonzero rc so far: $nf"   # Codex W P2-14
  [ "$prc" -eq 0 ] && [ "$nf" -eq 0 ] || ok=0
  if [ $st = 1 ]; then L="$F:$GE:3 $C:$GM:1"; else L="$F:$SE:30 $F:$SP:30 $C:$MV:3 $C:$MVB:12"; fi
  for x in $L; do r=${x%%:*}; y=${x#*:}; su=${y%%:*}; w=${y##*:}
    n=$(cnt "$r" "$su" RESULT); k=$(cnt "$r" "$su" SKIP); say "$su: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa17.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -B summarize_qa17.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"

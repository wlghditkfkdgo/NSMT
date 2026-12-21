#!/usr/bin/env bash
# MODI 2026-12-21 (qa21 / E23; user request 12-21 "2. ETT 남은 12칸과 AD를 (b)로 재학습해줘. (아직 (b)가 확정은 아님. 결과를 보고 다시
#   논의)"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-21). Rule (b) = the original NSMT stop / test procedure (per-dataset
#   patience, one validation per epoch, test on the weights where training stopped). Nothing is adopted by this batch.
#   precheck  summarize_qa21.py --precheck (stored rows by file hash); code at HEAD = BASE + the registered files only; data sha256
#   stage 1   ETT reproduction gates, 2 runs (suite flif-v1-ett-qa21-repro): G1 F8 rule (b) ETTh2 H96 seed 42 (= stored qa20orig
#             row), G2 F8 rule (a) ETTh1 H96 seed 42 (= stored flif-v1-ett-hdrop0.1h96 row); else nothing else runs
#   stage 2   two pools at once: AD 24 runs (rd_pop_lif_memd / spkall_lif x SMD / MSL / SMAP / PSM x 42 / 7 / 2026, NSMT caps,
#             PATIENCE 3, LASTW=1; suite flif-v1-ad-qa21orig; pop LIF (na) first, longest first) on AD slots, and ETT 72 runs (F8 / D8
#             x the 12 cells not in qa20 x 42 / 7 / 2026, HWD=10 DROP=0.1 VPE=1 PATIENCE=<ds>; suite flif-v1-ett-qa21orig) on ETT slots
#   judge     summarize_qa21.py --sha HEAD -> forecasting/results/flif-v1-qa21/
# Run from NSMT/ of a clean detached worktree at the pre-registration tag, DATA_ROOT = the AD dataset folder:
#   tmux new-session -d -s flif_qa21 "DATA_ROOT=<.../NSMT/anomaly_detection/dataset> bash nsmt_flif_v1/forecasting/scripts/qa21_driver.sh"
# env AD_GPUS (16 slots) / ETT_GPUS (8 slots) override the slot lists. QONLY=<file> STAGE=1|ad|ett: write that queue and exit.
# Every line goes to forecasting/results/flif-v1-qa21-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LASTW LAYERS LOG LPAD LR LRF M MEM ML N \
      NEO_TAU PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RELIANCE RES RX S SEQ SHA STRIDE SUITE SYNC T TAULR TG \
      THREADS TL TS TX VAL VPE WD WDX WU
AD_GPUS=${AD_GPUS:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; ETT_GPUS=${ETT_GPUS:-0,1,2,3,0,1,2,3}
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; A=$PWD/nsmt_flif_v1/anomaly_detection; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RD=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh; RX=nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh
RA=nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh
PL=$F/results/flif-v1-qa21-pool.log
GE=flif-v1-ett-qa21-repro; SB=flif-v1-ett-qa21orig; SA=flif-v1-ad-qa21orig
TAG=exp/nsmt-flif-neo-20261221-qa21-prereg
BASE=110cd32ce
B=rd_pop_lif_memd; D=spkall_lif
FR="HWD=10 DROP=0.1"
pat() { case $1 in ETTh1|ETTm1) echo 3 ;; ETTh2|ETTm2) echo 2 ;; esac; }   # nsmt_base/forecasting/scripts/run_ett.sh
ade() { case $1 in SMAP) echo 50 ;; *) echo 100 ;; esac; }                  # NSMT AD scripts' epoch caps
queue() {   # queue <1|ad|ett> <file>
  : > "$2"
  local s ds pl c
  case $1 in
    1) { echo "COND=$B $FR PATIENCE=2 VPE=1 SUITE=$GE bash $RD ETTh2 96 42"
         echo "COND=$B $FR SUITE=$GE bash $RD ETTh1 96 42"; } >> "$2" ;;
    ad) for c in $B $D; do
          for ds in SMAP PSM MSL SMD; do
            for s in 42 7 2026; do echo "COND=$c SUITE=$SA EPOCHS=$(ade $ds) PATIENCE=3 LASTW=1 bash $RA $ds $s"; done
          done
        done >> "$2" ;;
    ett) for x in ETTm1:720 ETTm1:336 ETTm2:336 ETTh1:720 ETTm1:192 ETTm2:192 ETTh2:336 ETTh1:336 ETTm1:96 ETTh2:192 ETTh1:192 ETTh1:96; do
           ds=${x%%:*}; pl=${x##*:}
           for s in 42 7 2026; do
             echo "COND=$B $FR PATIENCE=$(pat $ds) VPE=1 SUITE=$SB bash $RD $ds $pl $s"
             echo "COND=$D $FR PATIENCE=$(pat $ds) VPE=1 SUITE=$SB bash $RX $ds $pl $s"
           done
         done >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|ad|ett}" "$QONLY"; exit 0; fi
G1=$(echo "$ETT_GPUS" | tr ',' '\n' | awk 'NF && !s[$0]++' | head -2 | paste -sd,)
for x in ETTh1 ETTh2 ETTm1 ETTm2; do [ -s "$F/dataset/ETT-small/$x.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/$x.csv missing"; exit 1; }; done
[ -n "${DATA_ROOT:-}" ] && for x in SMD MSL SMAP PSM; do [ -d "$DATA_ROOT/$x" ] || { echo "STOP: DATA_ROOT/$x missing"; exit 1; }; done
[ -n "${DATA_ROOT:-}" ] || { echo "STOP: DATA_ROOT not set"; exit 1; }
say() { echo "[qa21 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <task dir> <suite> <prefix>
mkdir -p "$QD" "$F/results" "$A/results"
for x in "$F:$GE" "$F:$SB" "$A:$SA"; do r=${x%%:*}; s=${x##*:}
  [ -e "$r/results/$s/raw.txt" ] && { say "STOP: $r/results/$s/raw.txt exists"; exit 1; }
  [ -e "$r/log/$s" ] && { say "STOP: $r/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa21" ] && { say "STOP: forecasting/results/flif-v1-qa21 exists"; exit 1; }
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
CH=$(git diff --name-only "$BASE" HEAD -- '*.py' '*.sh') || { say "STOP: git diff failed"; exit 1; }
ALLOW="NSMT/nsmt_flif_v1/classification/train_ad.py NSMT/nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh NSMT/nsmt_flif_v1/forecasting/scripts/qa21_driver.sh NSMT/nsmt_flif_v1/forecasting/scripts/check_qa21_cmd.sh NSMT/nsmt_flif_v1/forecasting/summarize_qa21.py NSMT/nsmt_flif_v1/forecasting/test_summarize_qa21.py"
for f in $CH; do case " $ALLOW " in *" $f "*) ;; *) say "STOP: $f changed since $BASE (not a registered file)"; exit 1 ;; esac; done
say "code: $BASE + $(echo $CH | wc -w) registered files ($(echo $CH))"
say "data sha256: $(cd "$F/dataset/ETT-small" && sha256sum ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv | tr '\n' ' ')"
say "AD data: DATA_ROOT $DATA_ROOT; $(cd "$DATA_ROOT" && find SMD MSL SMAP PSM -maxdepth 1 -type f \( -name '*.npy' -o -name '*.csv' \) | sort | xargs sha256sum | sha256sum | cut -c1-16) (sha256 of the file hashes)"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -I -B summarize_qa21.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
export DATA_ROOT
Q1=$QD/qa21-s1-$TS.txt; QA=$QD/qa21-ad-$TS.txt; QE=$QD/qa21-ett-$TS.txt
for q in "$Q1" "$QA" "$QE"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
queue 1 "$Q1"; queue ad "$QA"; queue ett "$QE"
for x in "$Q1:2" "$QA:24" "$QE:72"; do q=${x%%:*}; w=${x##*:}; n=$(grep -c . "$q"); [ "$n" -eq "$w" ] || { say "STOP: queue $q has $n lines (want $w)"; exit 1; }; done
clean
say "stage 1 start: 2 jobs, gpus $G1, sha $SHA"
bash scripts/gpu_pool2.sh "$Q1" "$G1" 2>&1 | tee -a "$PL"
prc=${PIPESTATUS[0]}; clean
n=$(cnt "$F" $GE RESULT); k=$(cnt "$F" $GE SKIP); say "stage 1: pool rc $prc, $GE RESULT $n / 2, SKIP $k"
[ "$prc" -eq 0 ] && [ "$n" -eq 2 ] && [ "$k" -eq 0 ] || { say "STOP: stage 1 incomplete"; exit 1; }
(cd "$F" && "$PY" -I -B summarize_qa21.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: AD 24 jobs on slots $AD_GPUS, ETT 72 jobs on slots $ETT_GPUS, sha $SHA"
( bash scripts/gpu_pool2.sh "$QA" "$AD_GPUS" 2>&1 | sed -u 's/^\[pool/[AD pool/' | tee -a "$PL" >/dev/null; echo "${PIPESTATUS[0]}" > "$QA.rc" ) &
APID=$!
bash scripts/gpu_pool2.sh "$QE" "$ETT_GPUS" 2>&1 | sed -u 's/^\[pool/[ETT pool/' | tee -a "$PL"
erc=${PIPESTATUS[0]}
n=$(cnt "$F" $SB RESULT); k=$(cnt "$F" $SB SKIP); say "ETT pool done: rc $erc, $SB RESULT $n / 72, SKIP $k (AD pool still running: waiting for pid $APID)"
wait "$APID"
arc=$(cat "$QA.rc" 2>/dev/null || echo 1)
clean
ok=1
nf=$(grep -c 'DONE(rc=[1-9]' "$PL"); say "pools: AD rc $arc, ETT rc $erc, jobs with nonzero rc: $nf"
[ "$arc" -eq 0 ] && [ "$erc" -eq 0 ] && [ "$nf" -eq 0 ] || ok=0
for x in "$F:$SB:72" "$A:$SA:24"; do r=${x%%:*}; y=${x#*:}; s=${y%%:*}; w=${y##*:}
  n=$(cnt "$r" "$s" RESULT); k=$(cnt "$r" "$s" SKIP); say "$s: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
[ $ok = 1 ] || { say "STOP: stage 2 incomplete"; exit 1; }
(cd "$F" && "$PY" -I -B summarize_qa21.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / checks failed"; exit 1; }
say "ALL DONE"

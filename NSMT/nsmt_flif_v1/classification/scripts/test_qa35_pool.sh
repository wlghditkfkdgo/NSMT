#!/usr/bin/env bash
# MODI 2026-12-24 (qa35 / E37; Codex BX-17, BX2-03 / BX2-04 / BX2-16): mock tests of qa35_driver.sh's functions, taken from the driver
# file itself (sed between "<name>() {" and the next line "}"), nothing trained, no GPU used, no git of this checkout (head_ok runs in a
# scratch git repository under the mktemp folder; Codex BX3-05):
#   pool        registered jobs run once each with their exit codes in the status file (a failing job is recorded, the worker goes on);
#               a dequeued line that is not in <queue>.registered is not run and its worker stops (pool returns non-zero); an existing
#               status file is refused; a MIT-BIH line whose run-end hashes fail counts as failed (rc 86)
#   res_ok      a failing or unparsable nvidia-smi query returns 2 (a query error, never read as a shortage); too little free GPU memory
#               returns 1 (a shortage)
#   post_job    (BX2-04) the run-end hashes of a MIT-BIH run: the 5 judged files of the run folder its RESULT line names, appended to the
#               run-end list; refused: no / two RESULT lines, a run folder outside log/<suite>/MITBIH, a missing file; SHD lines: nothing
#   eff_next    (BX2-03) the next attempt number: none -> 1, a1 a2 -> 3; refused: a gap (a1 a3), a name a01, a symlink, an official attempt
#   eff_attempt (BX2-03 / BX2-05 / BX2-16) the whole EFF flow with a fake python (qa35_efficiency.py --host-training / measurement /
#               --verify) and mock clean / head_ok: success (the complete 4-line marker, the announcing log line last, exit 0), a re-call
#               after it refused; a measurement that is not registered (rc 3) or interrupted (rc 143), a --verify failure, a training
#               process before (nothing reserved) or after the measurement: no marker, the attempt kept, a re-call takes the next number;
#               the final log write failing (the log path made a folder): exit 1, no marker; the marker write failing (attempt folder not
#               writable) or a marker already there: exit 1, the existing marker unchanged, no temporary file left; a numbering gap: STOP
#               before anything is reserved
#   Codex BX3   eff_attempt without the qa35 training's ALL DONE line of this sha (missing log, another sha, two lines): STOP before
#               anything is reserved (BX3-01); DRIVER_STATUS with the stage and rc of every non-zero attempt end, none on success (BX3-07);
#               eff_next with an unreadable / unsearchable attempt folder or an unreadable results folder, a failing numbering pipeline:
#               refused (BX3-02 / BX3-04); eff_mark with a failing date, an OFFICIAL folder in the way: no marker, no temporary file
#               (BX3-04); the real driver outside RUNWT (this checkout): STOP in both modes, nothing created (BX3-09; the lock
#               acquisition itself and the RUNWT entry with a real tag are not tested here)
#   head_ok     (BX3-05) the real function in a scratch repository: detached at the tag -> pass; at the tag on a branch, detached
#               elsewhere -> STOP
# usage: bash nsmt_flif_v1/classification/scripts/test_qa35_pool.sh   (a mktemp folder under TMPDIR, removed at the end)
set -u
D=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/qa35pool.XXXXXX") || exit 1
trap 'chmod -R u+w "$T" 2>/dev/null; rm -rf "$T"' EXIT
P=0; F=0
ok() { if [ "$2" = "$3" ]; then P=$((P + 1)); echo "PASS $1"; else F=$((F + 1)); echo "FAIL $1: got [$2] want [$3]"; fi; }
for fn in pool res_ok post_job present eff_next eff_mark eff_status eff_attempt say; do
  body=$(sed -n "/^$fn() {/,/^}/p" "$D/qa35_driver.sh")
  [ -n "$body" ] || { echo "FAIL $fn() not found in qa35_driver.sh"; exit 1; }
  eval "$body"
done
cat > "$T/job.sh" <<'X'
#!/usr/bin/env bash
# job.sh <name> <rc> <gpu>: records "<name> <gpu>" and exits with <rc>
echo "$1 $3" >> "$(dirname "$0")/out.txt"
exit "$2"
X
C=$T/cls; QD=$T/queues; mkdir -p "$C/results" "$QD"; RE=$C/results/runend.sha256; RM=$T/run_mitbih_fake.sh
# ---- pool: three registered jobs (one fails), two slots
Q=$T/q1.txt
printf '%s\n' "bash $T/job.sh A 0" "bash $T/job.sh B 3" "bash $T/job.sh C 0" > "$Q"; cp "$Q" "$Q.registered"
pool "$Q" "$T/st1.txt" "0,1" > "$T/pool1.log" 2>&1; rc=$?
ok 'pool: registered jobs -> pool rc 0' "$rc" 0
ok 'pool: 3 status lines' "$(grep -c . "$T/st1.txt")" 3
ok 'pool: the failing job recorded with rc 3' "$(grep -c "^3 bash $T/job.sh B 3\$" "$T/st1.txt")" 1
ok 'pool: each job ran once' "$(cut -d' ' -f1 "$T/out.txt" | sort | tr '\n' ' ')" 'A B C '
ok 'pool: the queue is empty afterwards' "$(grep -c . "$Q")" 0
ok 'pool: the GPU index of the slot is appended' "$(cut -d' ' -f2 "$T/out.txt" | sort -u | tr '\n' ' ' | sed 's/ $//' | grep -cE '^(0|1|0 1)$')" 1
ok 'pool: non-MIT-BIH lines write no run-end hashes' "$([ -e "$RE" ] && echo yes || echo no)" no
# ---- pool: a line that is not registered is not run, its worker stops
: > "$T/out.txt"
Q=$T/q2.txt
printf '%s\n' "bash $T/job.sh X 0" > "$Q"; printf '%s\n' "bash $T/job.sh A 0" > "$Q.registered"
pool "$Q" "$T/st2.txt" "0" > "$T/pool2.log" 2>&1; rc=$?
ok 'pool: an unregistered line -> pool rc non-zero' "$([ "$rc" -ne 0 ] && echo nonzero || echo 0)" nonzero
ok 'pool: the unregistered line is not run' "$(grep -c . "$T/out.txt")" 0
ok 'pool: no status line for it' "$(grep -c . "$T/st2.txt")" 0
ok 'pool: the worker says why' "$(grep -c 'NOT A REGISTERED LINE' "$T/pool2.log")" 1
# ---- pool: a registered line after an unregistered one is not reached by that worker
: > "$T/out.txt"
Q=$T/q2b.txt
printf '%s\n' "bash $T/job.sh A 0 # spaced" "bash $T/job.sh A 0" > "$Q"; printf '%s\n' "bash $T/job.sh A 0" > "$Q.registered"
pool "$Q" "$T/st2b.txt" "0" > "$T/pool2b.log" 2>&1; rc=$?
ok 'pool: a modified registered line (a trailing comment) is refused' "$([ "$rc" -ne 0 ] && echo nonzero || echo 0) $(grep -c . "$T/out.txt")" 'nonzero 0'
# ---- pool: an existing status file is refused
Q=$T/q3.txt
printf '%s\n' "bash $T/job.sh A 0" > "$Q"; cp "$Q" "$Q.registered"; : > "$T/st3.txt"
pool "$Q" "$T/st3.txt" "0" > "$T/pool3.log" 2>&1; rc=$?
ok 'pool: an existing status file -> rc non-zero, nothing run' "$([ "$rc" -ne 0 ] && echo nonzero || echo 0) $(grep -c . "$T/out.txt")" 'nonzero 0'
# ---- res_ok on a fake nvidia-smi
mkdir "$T/bin"
fake() { printf '#!/usr/bin/env bash\n%s\n' "$1" > "$T/bin/nvidia-smi"; chmod +x "$T/bin/nvidia-smi"; }
CS=$C; C=$T
fake 'exit 9'
m=$(PATH="$T/bin:$PATH" res_ok "0,1"); rc=$?
ok "res_ok: nvidia-smi fails -> 2 (query error: $m)" "$rc" 2
fake 'echo "[N/A]"'
m=$(PATH="$T/bin:$PATH" res_ok "0"); rc=$?
ok "res_ok: unparsable free memory -> 2 ($m)" "$rc" 2
fake 'echo ""'
m=$(PATH="$T/bin:$PATH" res_ok "0"); rc=$?
ok "res_ok: empty answer -> 2 ($m)" "$rc" 2
fake 'echo 7000'
m=$(PATH="$T/bin:$PATH" res_ok "0,1,0"); rc=$?
ok "res_ok: 7,000 MiB free for 2 slots on GPU 0 -> 1 (shortage: $m)" "$rc" 1
C=$CS
# ---- post_job (Codex BX2-04): a fake MIT-BIH runner writes its RESULT line and the run folder
cat > "$RM" <<'X'
#!/usr/bin/env bash
# run_mitbih_fake.sh <seed> <gpu>: a run folder below $C/log/$SUITE/MITBIH with the 5 judged files and a RESULT line in results/$SUITE/raw.txt
d=$C/log/$SUITE/MITBIH/261224/261224+${COND}_x+seed$1+model+y/seed$1_z; mkdir -p "$d/log" "$d/model_state" "$C/results/$SUITE"
for f in log/best_log_0.csv log/final+result.csv log/neuron_energy.csv model_state/best+model.pt model_state/config.pt; do echo "$COND $1 $f" > "$d/$f"; done
[ -n "${DIROVERRIDE:-}" ] && d=$DIROVERRIDE
echo "RESULT exp=nsmt_flif_v1_cls cond=$COND dataset=MITBIH seed=$1 lr=0.01 val=0 f1=0.9 sha=abc alpha=0.0 aux=0.0 dir=$d" >> "$C/results/$SUITE/raw.txt"
[ -n "${TWICE:-}" ] && echo "RESULT exp=nsmt_flif_v1_cls cond=$COND dataset=MITBIH seed=$1 lr=0.01 val=0 dir=$d" >> "$C/results/$SUITE/raw.txt"
exit 0
X
chmod +x "$RM"; export C
J="COND=rd_pop_lif_memd_dend SUITE=su1 bash $RM 42"
(cd "$T" && eval "$J 0"); post_job "$J" > "$T/pj1.log" 2>&1; rc=$?
ok 'post_job: a MIT-BIH run -> 5 run-end lines (rc 0)' "$rc $(grep -c . "$RE")" '0 5'
ok 'post_job: the lines = sha256sum of the 5 files, paths relative to the classification folder' \
   "$(cd "$C" && sha256sum --strict --quiet -c "$RE" && echo ok) $(cut -c67- "$RE" | grep -c '^log/su1/MITBIH/')" 'ok 5'
ok 'post_job: an SHD line writes nothing' "$(post_job "COND=S2 SUITE=flif-v1-shd-qa35 bash nsmt/run_shd_qa30.sh 7"; echo "$? $(grep -c . "$RE")")" '0 5'
post_job "COND=rd_pop_lif_memd_dendq SUITE=su1 bash $RM 7" > "$T/pj2.log" 2>&1; rc=$?
ok 'post_job: no RESULT line for the job -> 1' "$rc $(grep -c . "$RE")" '1 5'
J2="COND=rd_pop_lif_memd_dendq SUITE=su2 bash $RM 7"
(cd "$T" && TWICE=1 eval "$J2 0"); post_job "$J2" > "$T/pj3.log" 2>&1; rc=$?
ok 'post_job: two RESULT lines for the job -> 1' "$rc" 1
J3="COND=rd_pop_lif_memd SUITE=su3 bash $RM 42"
(cd "$T" && DIROVERRIDE=$T/elsewhere eval "$J3 0"); mkdir -p "$T/elsewhere"; post_job "$J3" > "$T/pj4.log" 2>&1; rc=$?
ok 'post_job: a run folder outside log/<suite>/MITBIH -> 1' "$rc" 1
J4="COND=rd_pop_lif_memd SUITE=su4 bash $RM 2026"
(cd "$T" && eval "$J4 0"); rm "$C"/log/su4/MITBIH/*/*/*/log/neuron_energy.csv; post_job "$J4" > "$T/pj5.log" 2>&1; rc=$?
ok 'post_job: a missing judged file -> 1' "$rc" 1
# ---- pool with MIT-BIH lines: the hook runs after rc 0; its failure counts the job as failed (rc 86)
rm -f "$RE"; Q=$T/q4.txt
printf '%s\n' "COND=rd_pop_lif_memd_dend SUITE=su5 bash $RM 42" "COND=rd_pop_lif_memd_dend SUITE=su5 bash $RM 7" > "$Q"; cp "$Q" "$Q.registered"
pool "$Q" "$T/st4.txt" "0,1" > "$T/pool4.log" 2>&1; rc=$?
ok 'pool: two MIT-BIH jobs -> rc 0, both status 0, 10 run-end lines' "$rc $(awk '$1 == 0' "$T/st4.txt" | wc -l) $(grep -c . "$RE")" '0 2 10'
Q=$T/q5.txt
printf '%s\n' "COND=rd_pop_lif_memd_dend SUITE=su6 bash $RM 42" > "$Q"; cp "$Q" "$Q.registered"
pool_env() { DIROVERRIDE=$T/elsewhere pool "$@"; }
pool_env "$Q" "$T/st5.txt" "0" > "$T/pool5.log" 2>&1; rc=$?
ok 'pool: a MIT-BIH job whose run-end hashes fail -> status 86, said in the log' "$(cut -d' ' -f1 "$T/st5.txt") $(grep -c 'RUN-END HASHES FAILED' "$T/pool5.log")" '86 1'
# ---- eff_next (Codex BX2-03)
R=$T/effres; mkdir -p "$R"
ok 'eff_next: no attempt -> 1' "$(eff_next "$R")" 1
mkdir "$R/flif-v1-qa35-eff-a1" "$R/flif-v1-qa35-eff-a2"; : > "$R/flif-v1-qa35-eff.log"
ok 'eff_next: a1 a2 (and the eff log file) -> 3' "$(eff_next "$R")" 3
mkdir "$R/flif-v1-qa35-eff-a4"
ok 'eff_next: a1 a2 a4 (a gap) -> refused' "$(eff_next "$R" >/dev/null; echo $?)" 1
rmdir "$R/flif-v1-qa35-eff-a4"; mkdir "$R/flif-v1-qa35-eff-a03"
ok 'eff_next: a name a03 -> refused' "$(eff_next "$R" >/dev/null; echo $?)" 1
rmdir "$R/flif-v1-qa35-eff-a03"; ln -s "$R/flif-v1-qa35-eff-a1" "$R/flif-v1-qa35-eff-a3"
ok 'eff_next: a symlinked attempt -> refused' "$(eff_next "$R" >/dev/null; echo $?)" 1
rm "$R/flif-v1-qa35-eff-a3"
# Codex BX3-02 / BX3-04: only ENOENT is absent; the numbering pipeline is checked
chmod 000 "$R/flif-v1-qa35-eff-a2"
ok 'eff_next: an attempt folder that cannot be read (mode 000) -> refused (BX3-02)' "$(eff_next "$R" >/dev/null; echo $?)" 1
chmod 600 "$R/flif-v1-qa35-eff-a2"
ok 'eff_next: an attempt folder readable but not searchable (mode 600; its marker cannot be checked) -> refused (BX3-02)' "$(eff_next "$R" >/dev/null; echo $?)" 1
chmod 700 "$R/flif-v1-qa35-eff-a2"; chmod 300 "$R"
ok 'eff_next: the results folder cannot be listed (mode 300) -> refused (BX3-02)' "$(eff_next "$R" >/dev/null; echo $?)" 1
chmod 700 "$R"
ok 'present: a missing file -> 0, an existing one -> 1' "$(present "$R/none") $(present "$R/flif-v1-qa35-eff-a2")" '0 1'
ok 'eff_next: a failing sort in the numbering -> refused (BX3-04)' "$( sort() { return 1; }; eff_next "$R" >/dev/null; echo $?)" 1
: > "$R/flif-v1-qa35-eff-a2/OFFICIAL"
ok 'eff_next: an official attempt -> refused' "$(eff_next "$R" >/dev/null; echo $?)" 1
# Codex BX3-04: eff_mark
MK=$T/mk; mkdir -p "$MK/a"; QD=$T/queues
ok 'eff_mark: date fails -> no marker, no temporary file' "$( date() { return 1; }; eff_mark "$MK/a" 1 abc1234; echo $?) $([ -e "$MK/a/OFFICIAL" ] && echo marker || echo nomarker) $(ls -A "$QD" | grep -c '^.qa35-official')" '1 nomarker 0'
ok 'eff_mark: a malformed date -> no marker' "$( date() { echo 'Thu Dec 24'; }; eff_mark "$MK/a" 1 abc1234; echo $?) $([ -e "$MK/a/OFFICIAL" ] && echo marker || echo nomarker)" '1 nomarker'
mkdir "$MK/a/OFFICIAL"
ok 'eff_mark: OFFICIAL is a folder -> no link inside it (ln -T), no temporary file' "$(eff_mark "$MK/a" 1 abc1234 2>/dev/null; echo $?) $(ls -A "$MK/a/OFFICIAL" | wc -l) $(ls -A "$QD" | grep -c '^.qa35-official')" '1 0 0'
rmdir "$MK/a/OFFICIAL"
ok 'eff_mark: a bad attempt number or sha -> refused' "$(eff_mark "$MK/a" 01 abc1234; echo $?) $(eff_mark "$MK/a" 1 'x y'; echo $?)" '1 1'
ok 'eff_mark: success -> the 4-line marker' "$(eff_mark "$MK/a" 2 abc1234; echo $?) $(grep -c . "$MK/a/OFFICIAL") $(sed -n 2p "$MK/a/OFFICIAL")" '0 4 attempt 2'
# ---- eff_attempt (Codex BX2-03 / BX2-05 / BX2-16): the whole flow with a fake python
cat > "$T/fakepy" <<'X'
#!/usr/bin/env bash
# fake python: -I -B qa35_efficiency.py <mode ...>; behaviour from FAKE_* (host-training answers from FAKE_HOST, one word per call)
shift 3
case "$1" in
  --host-training) n=$(($(cat "$FAKE_DIR/hostcalls" 2>/dev/null || echo 0) + 1)); echo $n > "$FAKE_DIR/hostcalls"
                   r=$(echo "${FAKE_HOST:-0 0 0 0}" | cut -d' ' -f$n); [ "${r:-0}" = 0 ] && echo 'no training process alive' || echo '701 python ./train.py'
                   exit "${r:-0}" ;;
  --sha) echo measured > "$4/qa35-efficiency.json"; echo "measured $4"; exit "${FAKE_MEAS_RC:-0}" ;;
  --verify) eval "${FAKE_VERIFY_HOOK:-:}"; echo "VERIFIED: $2"; exit "${FAKE_VERIFY_RC:-0}" ;;
esac
exit 9
X
chmod +x "$T/fakepy"
fake 'echo "NVIDIA RTX A6000, GPU-aaa"'
clean() { :; }; head_ok() { :; }
effrun() {   # effrun <name> [VAR=value ...]: a fresh call of eff_attempt in a subshell -> rc (log in $T/<name>.out)
  local n=$1; shift
  : > "$T/fd/hostcalls"
  ( for kv in "$@"; do export "$kv"; done; PATH="$T/bin:$PATH" eff_attempt ) > "$T/$n.out" 2>&1
}
mkdir -p "$T/fd"; export FAKE_DIR=$T/fd
OM=flif-v1-qa35-mitbih; SM=flif-v1-shd-qa35; OJ=flif-v1-qa35
alldone() { echo "[qa35 2026-12-25 10:00:00] ALL DONE sha ${2:-abc1234} (official reading: results/$OM, results/$SM, results/$OJ)" >> "$1/results/flif-v1-qa35-pool.log"; }
st() { [ -f "$1/DRIVER_STATUS" ] && echo "$(sed -n 1p "$1/DRIVER_STATUS") $(sed -n 2p "$1/DRIVER_STATUS")" || echo nostatus; }
C=$T/e0; mkdir -p "$C/results"; PY=$T/fakepy; PL=$T/e0.log; SHA=abc1234; TAG=exp/x; EG=3; ENV=env; DATA=data
effrun nd0; rc=$?
ok 'eff (BX3-01): no qa35 pool log -> STOP (exit 1), nothing reserved' "$rc $(ls "$C/results" | grep -c eff-a)" '1 0'
alldone "$C" fff0000
effrun nd1; rc=$?
ok 'eff (BX3-01): an ALL DONE line of another sha only -> STOP (exit 1), nothing reserved' "$rc $(ls "$C/results" | grep -c eff-a)" '1 0'
alldone "$C"; alldone "$C"
effrun nd2; rc=$?
ok 'eff (BX3-01): two ALL DONE lines of this sha -> STOP (exit 1), nothing reserved' "$rc $(ls "$C/results" | grep -c eff-a)" '1 0'
C=$T/e1; mkdir -p "$C/results"; PL=$T/e1.log; alldone "$C"
effrun ok1; rc=$?
M=$C/results/flif-v1-qa35-eff-a1/OFFICIAL
ok 'eff: success -> exit 0, attempt a1 with the complete 4-line marker' "$rc $(sed -n 1p "$M") $(sed -n 2p "$M") $(sed -n 3p "$M" | cut -d" " -f1) $(sed -n 4p "$M") $(grep -c . "$M")" \
   '0 sha abc1234 attempt 1 verified end 4'
ok 'eff: the last log line announces the marker (nothing logged after it)' "$(tail -1 "$PL" | grep -c 'the OFFICIAL marker is the last step')" 1
ok 'eff: no temporary marker file left' "$(ls -A "$QD" | grep -c '^.qa35-official')" 0
ok 'eff (BX3-07): no DRIVER_STATUS after success' "$(st "$C/results/flif-v1-qa35-eff-a1")" nostatus
effrun ok2; rc=$?
ok 'eff: a re-call after the official attempt -> STOP (exit 1), no a2' "$rc $([ -e "$C/results/flif-v1-qa35-eff-a2" ] && echo a2 || echo none)" '1 none'
C=$T/e2; mkdir -p "$C/results"; PL=$T/e2.log; alldone "$C"
effrun nr FAKE_MEAS_RC=3; rc=$?
ok 'eff: measurement not registered (rc 3) -> exit 3, attempt a1 kept, no marker, DRIVER_STATUS stage measure rc 3' "$rc $([ -d "$C/results/flif-v1-qa35-eff-a1" ] && echo kept) $([ -e "$C/results/flif-v1-qa35-eff-a1/OFFICIAL" ] && echo marker || echo nomarker) $(st "$C/results/flif-v1-qa35-eff-a1")" '3 kept nomarker stage measure rc 3'
effrun int FAKE_MEAS_RC=143; rc=$?
ok 'eff: an interrupted measurement (rc 143) -> exit 143, a re-call took a2, no marker' "$rc $([ -d "$C/results/flif-v1-qa35-eff-a2" ] && echo a2) $([ -e "$C/results/flif-v1-qa35-eff-a2/OFFICIAL" ] && echo marker || echo nomarker)" '143 a2 nomarker'
ok 'eff (BX3-07): the interrupted attempt -> DRIVER_STATUS stage measure rc 143' "$(st "$C/results/flif-v1-qa35-eff-a2")" 'stage measure rc 143'
effrun vf FAKE_VERIFY_RC=2; rc=$?
ok 'eff: --verify fails -> exit 3, a3 kept, no marker, DRIVER_STATUS stage verify rc 3' "$rc $([ -e "$C/results/flif-v1-qa35-eff-a3/OFFICIAL" ] && echo marker || echo nomarker) $(st "$C/results/flif-v1-qa35-eff-a3")" '3 nomarker stage verify rc 3'
effrun hb "FAKE_HOST=1"; rc=$?
ok 'eff: a training process before -> STOP (exit 1), nothing reserved (no a4)' "$rc $([ -e "$C/results/flif-v1-qa35-eff-a4" ] && echo a4 || echo none)" '1 none'
effrun ha "FAKE_HOST=0 1"; rc=$?
ok 'eff: a training process after the measurement -> exit 3, a4 kept, no marker' "$rc $([ -d "$C/results/flif-v1-qa35-eff-a4" ] && echo kept) $([ -e "$C/results/flif-v1-qa35-eff-a4/OFFICIAL" ] && echo marker || echo nomarker)" '3 kept nomarker'
ok 'eff (BX3-07): training after the measurement -> DRIVER_STATUS stage host-after rc 3' "$(st "$C/results/flif-v1-qa35-eff-a4")" 'stage host-after rc 3'
effrun lf "FAKE_VERIFY_HOOK=rm -f $T/e2.log; mkdir $T/e2.log"; rc=$?
ok 'eff: the final log write fails -> exit 1 before the marker (a5 kept, no marker)' "$rc $([ -e "$C/results/flif-v1-qa35-eff-a5/OFFICIAL" ] && echo marker || echo nomarker)" '1 nomarker'
ok 'eff (BX3-07): the final log write fails -> DRIVER_STATUS stage final-log rc 1' "$(st "$C/results/flif-v1-qa35-eff-a5")" 'stage final-log rc 1'
rmdir "$T/e2.log"
effrun mf 'FAKE_VERIFY_HOOK=chmod a-w "$2"'; rc=$?
ok 'eff: the marker cannot be written (attempt folder not writable) -> exit 1, no marker, no temporary file' \
   "$rc $([ -e "$C/results/flif-v1-qa35-eff-a6/OFFICIAL" ] && echo marker || echo nomarker) $(ls -A "$QD" | grep -c '^.qa35-official')" '1 nomarker 0'
chmod u+w "$C/results/flif-v1-qa35-eff-a6"
effrun mx 'FAKE_VERIFY_HOOK=echo other > "$2/OFFICIAL"'; rc=$?
ok 'eff: a marker already in the attempt -> exit 1, never overwritten, DRIVER_STATUS stage marker rc 1' "$rc $(cat "$C/results/flif-v1-qa35-eff-a7/OFFICIAL") $(st "$C/results/flif-v1-qa35-eff-a7")" '1 other stage marker rc 1'
C=$T/e3; mkdir -p "$C/results/flif-v1-qa35-eff-a1" "$C/results/flif-v1-qa35-eff-a3"; PL=$T/e3.log; alldone "$C"
effrun gap; rc=$?
ok 'eff: attempts a1 a3 (a gap) -> STOP (exit 1), nothing reserved (no a2 / a4)' \
   "$rc $(ls "$C/results" | grep eff-a | tr '\n' ' ')" '1 flif-v1-qa35-eff-a1 flif-v1-qa35-eff-a3 '
# ---- Codex BX3-05: the real head_ok() in a scratch git repository: HEAD = the tag and detached -> pass; on a branch, or HEAD not the tag -> STOP
HB=$(sed -n "/^head_ok() {/,/^}/p" "$D/qa35_driver.sh")
G=$T/git; mkdir -p "$G" && (cd "$G" && git init -q && echo a > f && git add f && git -c user.name=t -c user.email=t@invalid commit -qm a \
  && git -c user.name=t -c user.email=t@invalid tag -a exp/x -m x && echo b > f && git -c user.name=t -c user.email=t@invalid commit -qam b) >/dev/null 2>&1
hk() { (cd "$G" && TAG=exp/x && eval "$HB" && head_ok && echo pass) 2>&1 | tail -1; }
(cd "$G" && git checkout -q --detach exp/x) >/dev/null 2>&1
ok 'head_ok (BX3-05): HEAD detached at the tag -> pass' "$(hk)" pass
(cd "$G" && git checkout -q -B onbranch exp/x) >/dev/null 2>&1
ok 'head_ok (BX3-05): HEAD at the tag but on a branch -> STOP' "$(hk | grep -c 'STOP: HEAD is not detached at exp/x (git symbolic-ref rc 0)')" 1
(cd "$G" && git checkout -q --detach "$(git rev-list -n1 --all --not exp/x)") >/dev/null 2>&1
ok 'head_ok (BX3-05): HEAD detached but not the tag -> STOP' "$(hk | grep -c 'STOP: HEAD [0-9a-f]* is not exp/x (')" 1
# ---- Codex BX3-09: the real driver outside RUNWT (this checkout): STOP in both modes before anything is created
NS=$(cd "$D/../../.." && pwd -P)
if [ "$NS" != /dev/shm/claude_scratch_29521dc8/wt-qa35run/NSMT ]; then
  b4=$(ls -A "$NS/nsmt_flif_v1/classification/results" "$NS/nsmt_flif_v1/classification/scripts" 2>&1 | md5sum)
  for mode in "eff 3" "0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3"; do
    out=$(cd "$NS" && env -u LD_LIBRARY_PATH bash "$NS/nsmt_flif_v1/classification/scripts/qa35_driver.sh" $mode 2>&1); rc=$?
    ok "driver ($mode) outside RUNWT: STOP exit 1" "$rc $(echo "$out" | grep -c '^STOP: run from the registered worktree')" '1 1'
  done
  ok 'driver outside RUNWT: results and scripts folders unchanged' "$(ls -A "$NS/nsmt_flif_v1/classification/results" "$NS/nsmt_flif_v1/classification/scripts" 2>&1 | md5sum)" "$b4"
fi
echo "$P PASS, $F FAIL"
[ "$F" -eq 0 ]

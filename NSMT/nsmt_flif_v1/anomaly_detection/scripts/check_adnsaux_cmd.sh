#!/usr/bin/env bash
# MODI 2026-12-09: command check for adnsaux_driver.sh (Spikformer(DE) at NSMT caps + pop LIF (나) + NSMT aux). Writes both queues
# (QONLY, nothing trained), runs every queue line through this tree's run_ad_dual.sh and reference lines through the UNMODIFIED runner of
# a reference tree (<ref NSMT dir>, e.g. the main worktree at 6a4e891da) with a fake python that prints its arguments and fails, and
# prints, per queue line, the options that differ from its reference (--log_dir / --root_path ignored). Expected: both gate lines
# identical to the unmodified runner's (pop LIF (나) and Spikformer(DE), SMD 42 cap 10); Spikformer(DE) lines differ only in dataset /
# seed / tag / epochs / dataset HP; NSMT-aux lines differ only in those plus --nsmt_aux_w / --keep_ratio with NSMT's per-dataset values.
# Also: every queue line gets its own stdout file; bad inputs to the new condition are refused.
# usage (from NSMT/ of this tree): bash nsmt_flif_v1/anomaly_detection/scripts/check_adnsaux_cmd.sh <scratch dir> <ref NSMT dir>
set -u
SP=${1:?scratch dir}; REF=${2:?reference NSMT dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
[ -f "$REF/nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh" ] || { echo "no reference runner under $REF"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
QONLY=$SP/q.txt bash nsmt_flif_v1/anomaly_detection/scripts/adnsaux_driver.sh >/dev/null || exit 1
export PY=$SP/fakebin/python
export DATA_ROOT=$REF/anomaly_detection/dataset     # this tree has no dataset folder (the pool uses the same DATA_ROOT)
: > "$SP/argv.txt"
run() {   # run <tag> <dir to run from> <queue line>: own RES / LOG per line so stdout names can be compared
  local tag=$1 wd=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d"
  ( cd "$wd" && export RES=$d/res LOG=$d/log; eval "$* 0" ) >/dev/null 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  echo "$tag $(basename "$f") $(grep '^ARGV' "$f" | sed 's/^ARGV //')" >> "$SP/argv.txt"
}
SFX=nsmt_flif_v1/anomaly_detection/scripts
for ds in SMD MSL SMAP PSM; do
  run "REF_POP_$ds" "$REF" "COND=rd_pop_lif_memd SUITE=x EPOCHS=100 PATIENCE=3 bash $SFX/run_ad_dual.sh $ds 42"
  run "REF_SF_$ds" "$REF" "COND=spkall_lif SUITE=x EPOCHS=100 PATIENCE=3 bash $SFX/run_ad_dual.sh $ds 42"
done
run REF_POP10 "$REF" "COND=rd_pop_lif_memd SUITE=x bash $SFX/run_ad_dual.sh SMD 42"
run REF_SF10 "$REF" "COND=spkall_lif SUITE=x bash $SFX/run_ad_dual.sh SMD 42"
i=0; while read -r l; do i=$((i+1)); run "Q$i" "$PWD" "$l"; done < "$SP/q.txt"
# refusals of the new condition (this tree's runner): bad dataset, bad seed, RELIANCE for Spikformer(DE) unchanged
for x in "COND=rd_pop_lif_memd_nsaux SUITE=x bash $SFX/run_ad_dual.sh SWaT 42" "COND=rd_pop_lif_memd_nsaux SUITE=x bash $SFX/run_ad_dual.sh SMD x7" \
         "COND=spkall_lif RELIANCE=1 SUITE=x bash $SFX/run_ad_dual.sh SMD 42" "COND=rd_pop_lif_memd_nsaux SUITE=x EPOCHS=0 bash $SFX/run_ad_dual.sh SMD 42"; do
  o=$( (export RES=$SP/refuse LOG=$SP/refuse; eval "$x 0") 2>&1 ); rc=$?
  if [ $rc -ne 0 ] && [ ! -e "$SP/refuse" -o -z "$(ls "$SP/refuse" 2>/dev/null)" ]; then echo "REFUSE PASS: $x -> $o"; else echo "REFUSE FAIL: $x (rc $rc) -> $o"; fi
done | tee "$SP/refuse.txt"
python3 - "$SP" <<'EOF'
import re, sys
sp = sys.argv[1]
L, OUT = {}, {}
for ln in open(f'{sp}/argv.txt'):
    tag, out, rest = ln.rstrip('\n').split(' ', 2)
    L[tag], OUT[tag] = rest, out
Q = [ln.strip() for ln in open(f'{sp}/q.txt') if ln.strip()]
def opts(s):
    t, out, i = s.split(), {}, 1
    while i < len(t):
        if t[i].startswith('-') and not re.match(r'^-?\d', t[i]):
            j = i + 1; v = []
            while j < len(t) and not (t[j].startswith('-') and not re.match(r'^-?\d', t[j])):
                v.append(t[j]); j += 1
            out[t[i]] = ' '.join(v); i = j
        else:
            i += 1
    return out
def diff(a, b):
    A, B = opts(L[a]), opts(L[b])
    return {k: (A.get(k), B.get(k)) for k in sorted(set(A) | set(B)) if A.get(k) != B.get(k) and k not in ('--log_dir', '--root_path')}
fails = 0
if len(Q) != 17:
    print(f'FAIL: {len(Q)} queue lines, want 17 (2 gates + 15)'); fails += 1
NSPAR = {'SMD': ('0.2', '0'), 'MSL': ('0.5', '0.25'), 'SMAP': ('0.1', '0.1'), 'PSM': ('0.9', '0.25')}
CAP = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}
for i, q in enumerate(Q, 1):
    tag = f'Q{i}'
    ds = q.split()[-2]; seed = q.split()[-1]
    if i <= 2:
        ref = 'REF_POP10' if 'COND=rd_pop_lif_memd ' in q else 'REF_SF10'
        d = diff(tag, ref)
        bad = bool(d) or not L[tag]
    else:
        nsa = 'COND=rd_pop_lif_memd_nsaux ' in q
        ref = f'REF_POP_{ds}' if nsa else f'REF_SF_{ds}'
        d = diff(tag, ref)
        allowed = {'--seed', '--tag', '-e'} | ({'--nsmt_aux_w', '--keep_ratio'} if nsa else set())
        o = opts(L[tag])
        bad = bool(set(d) - allowed) or o.get('-e') != CAP[ds] or not o.get('--tag', '').endswith(f'seed{seed}')
        if nsa:
            bad = bad or (o.get('--nsmt_aux_w'), o.get('--keep_ratio')) != NSPAR[ds]
        else:
            bad = bad or '--nsmt_aux_w' in o
    fails += bool(bad)
    print(('FAIL ' if bad else 'PASS ') + f'{tag} vs {ref}: {d}  | {q}')
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
dup = len(outs) - len(set(outs))
print(('FAIL ' if dup else 'PASS ') + f'{len(outs)} queue lines, {len(set(outs))} distinct (stdout name, suite) pairs')
fails += bool(dup)
rf = [ln for ln in open(f'{sp}/refuse.txt')]
nf = sum(ln.startswith('REFUSE FAIL') for ln in rf)
print(('FAIL ' if nf or len(rf) != 4 else 'PASS ') + f'{len(rf) - nf} / 4 bad inputs refused')
fails += bool(nf or len(rf) != 4)
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
EOF

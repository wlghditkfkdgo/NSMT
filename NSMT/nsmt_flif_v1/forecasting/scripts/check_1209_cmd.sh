#!/usr/bin/env bash
# MODI 2026-12-09: command check for adaux_driver.sh (AD aux + recipe) and abl336b_driver.sh (ETT input-336 ablation, ETTh2 / ETTm2).
# Writes both queues (QONLY, nothing trained), runs every queue line and four reference lines (the stored configurations) through the
# runners with a fake python that prints its arguments and fails, and prints, per line, the options that differ from its reference
# (--log_dir ignored). Expected: gate lines identical to their references; new lines differ only in dataset / seed / tag / the intended
# option (aux, recipe). Also checks that every queue line gets its own stdout file and run-folder tag.
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_1209_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
QONLY=$SP/adaux_q.txt bash nsmt_flif_v1/anomaly_detection/scripts/adaux_driver.sh >/dev/null || exit 1
QONLY=$SP/abl_q.txt bash nsmt_flif_v1/forecasting/scripts/abl336b_driver.sh >/dev/null || exit 1
export PY=$SP/fakebin/python
: > "$SP/argv.txt"
run() {   # run <tag> <queue line>: own RES / LOG per line so stdout names can be compared
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) >/dev/null 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  echo "$tag $(basename "$f") $(grep '^ARGV' "$f" | sed 's/^ARGV //')" >> "$SP/argv.txt"
}
run REF_ETT_POP "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 SEQ=336 bash nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh ETTh1 720 42"
run REF_ETT_WO "COND=spkall_lif SUITE=x HWD=10 DROP=0.1 SEQ=336 bash nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh ETTh1 720 42"
run REF_AD_AUX10 "COND=rd_pop_lif_memd_acc SUITE=x bash nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh SMD 42"
run REF_AD_POPREC_PSM "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 EPOCHS=100 PATIENCE=3 bash nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh PSM 42"
i=0; while read -r l; do i=$((i+1)); run "Q$i" "$l"; done < <(cat "$SP/adaux_q.txt" "$SP/abl_q.txt")
python3 - "$SP" <<'EOF'
import re, sys
sp = sys.argv[1]
L, OUT = {}, {}
for ln in open(f'{sp}/argv.txt'):
    tag, out, rest = ln.rstrip('\n').split(' ', 2)
    L[tag], OUT[tag] = rest, out
Q = [ln.strip() for f in ('adaux_q.txt', 'abl_q.txt') for ln in open(f'{sp}/{f}') if ln.strip()]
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
if len(Q) != 24:
    sys.exit(f'FAIL: {len(Q)} queue lines, want 24 (AD 1 + 9, ETT 2 + 12)')
ref = {1: 'REF_AD_AUX10', 11: 'REF_ETT_POP', 12: 'REF_ETT_WO'}
for i in range(2, 11): ref[i] = 'REF_AD_POPREC_PSM'
for i in range(13, 25): ref[i] = 'REF_ETT_POP' if 'run_ett_dual.sh' in Q[i - 1] else 'REF_ETT_WO'
fails = 0
allowed = {'--seed', '--tag', '--data', '--data_path', '-emb', '-nh', '--mlp_ratios', '--time_layers', '-e', '--anomaly_ratio', '--patch_size', '-bs', '-lr',
           '--aux_past', '--past_aux_w', '--head_wd', '--head_dropout'}
for i in range(1, len(Q) + 1):
    q = f'Q{i}'
    d = diff(q, ref[i])
    gate = i in (1, 11, 12)
    bad = (gate and d) or (not gate and set(d) - allowed)
    if 'COND=rd_pop_lif_memd_acc' in Q[i - 1] and ('--aux_past', ('rand', None)) not in d.items() and ref[i] != 'REF_AD_AUX10':
        bad = True
    want_rec = 'HWD=10 DROP=0.1' in Q[i - 1]
    has_rec = opts(L[q]).get('--head_wd') == '10' and opts(L[q]).get('--head_dropout') == '0.1'
    if want_rec != has_rec:
        bad = True
    fails += bool(bad)
    print(('FAIL ' if bad else 'PASS ') + f'{q} vs {ref[i]}: {d}  | {Q[i - 1]}')
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
dup = len(outs) - len(set(outs))
print(('FAIL ' if dup else 'PASS ') + f'{len(outs)} queue lines, {len(set(outs))} distinct (stdout name, suite) pairs')
fails += bool(dup)
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
EOF

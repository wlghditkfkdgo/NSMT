#!/usr/bin/env bash
# MODI 2026-12-09: command check for ordctl_driver.sh (order / memory controls of the final forecasting recipe, ETTh1 / ETTm1).
# Writes the queues (QONLY, nothing trained), runs every queue line and two reference lines (the stored configurations: pop LIF (나)
# recipe ETTh1 H96 42 = flif-v1-ett-hdrop0.1h96, Spikformer(DE) recipe ETTh1 H720 42 = flif-v1-ett-hd01-wo96) through the runners with
# a fake python that prints its arguments and fails, and prints, per line, the options that differ from its reference (--log_dir /
# --root_path ignored). Expected: the two gate lines identical to their references; new lines differ only in dataset hyperparameters /
# horizon / seed / tag and the intended control option (--neo_shuffle for _nshuf, --neo_memoryless for _nml, nothing for spkall_lif);
# every line carries --head_wd 10 --head_dropout 0.1; every queue line gets its own (stdout name, suite) pair.
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_ordctl_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
QONLY=$SP/q.txt bash nsmt_flif_v1/forecasting/scripts/ordctl_driver.sh >/dev/null || exit 1
export PY=$SP/fakebin/python
: > "$SP/argv.txt"
run() {   # run <tag> <queue line>: own RES / LOG per line so stdout names can be compared
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) >/dev/null 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  echo "$tag $(basename "$f") $(grep '^ARGV' "$f" | sed 's/^ARGV //')" >> "$SP/argv.txt"
}
run REF_POP "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 bash nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh ETTh1 96 42"
run REF_SF "COND=spkall_lif SUITE=x HWD=10 DROP=0.1 bash nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh ETTh1 720 42"
i=0; while read -r l; do i=$((i+1)); run "Q$i" "$l"; done < "$SP/q.txt"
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
if len(Q) != 32:
    print(f'FAIL: {len(Q)} queue lines, want 32 (2 gate + 30)'); fails += 1
if any(not L.get(t) for t in ['REF_POP', 'REF_SF'] + [f'Q{i}' for i in range(1, len(Q) + 1)]):
    print('FAIL: a line produced no python call'); fails += 1
data_hp = {'--seed', '--tag', '--data', '--data_path', '-emb', '-nh', '--mlp_ratios', '--time_layers', '-e', '--patch_size', '-bs', '-lr',
           '--pred_len'}
for i in range(1, len(Q) + 1):
    q, line = f'Q{i}', Q[i - 1]
    ref = 'REF_SF' if 'run_ett_mixer.sh' in line else 'REF_POP'
    d = diff(q, ref)
    gate = 'SUITE=flif-v1-ett-ordctl-repro ' in line
    o = opts(L[q])
    ctl = {'--neo_shuffle'} if 'COND=rd_pop_lif_memd_nshuf ' in line else {'--neo_memoryless'} if 'COND=rd_pop_lif_memd_nml ' in line else set()
    bad = bool(d) if gate else bool(set(d) - data_hp - ctl) or not all(k in o for k in ctl)
    if o.get('--head_wd') != '10' or o.get('--head_dropout') != '0.1':
        bad = True
    if gate and i > 2:
        bad = True
    fails += bad
    print(('FAIL ' if bad else 'PASS ') + f'{q} vs {ref}: {d}  | {line}')
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
tags = [opts(L[f'Q{i}']).get('--tag', '') + '|' + Q[i - 1].split('SUITE=')[1].split()[0] + '|' + opts(L[f'Q{i}']).get('--data', '')
        + '|' + opts(L[f'Q{i}']).get('--pred_len', '') for i in range(1, len(Q) + 1)]
for nm, xs in (('(stdout name, suite)', outs), ('(tag, suite, data, horizon)', tags)):
    dup = len(xs) - len(set(xs))
    print(('FAIL ' if dup else 'PASS ') + f'{len(xs)} queue lines, {len(set(xs))} distinct {nm} pairs')
    fails += bool(dup)
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
EOF

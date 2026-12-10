#!/usr/bin/env bash
# MODI 2026-12-10 (condition U, nqu_driver.sh): command check. Writes both queues (QONLY, nothing trained), runs every queue line and
# four reference lines (the stored configurations, built with the same runners: F ETTh1 H720 42 input 96 = flif-v1-ett-hdrop0.1,
# D ETTh1 H720 42 input 96 = flif-v1-ett-hd01-wo96, MIT-BIH F 42 = flif-v1-mitbih-rd, MIT-BIH D 42 = flif-v1-mitbih-r1) through the
# runners with a fake python that prints its arguments and fails (plus two memoryless references: M ETTh1 H720 42 input 96 =
# flif-v1-ett-ordctl, MIT-BIH M 42 = flif-v1-mitbih-ctl), and checks per line the options that differ from its reference
# (--log_dir / --root_path ignored):
#   - the 8 gate lines: identical to their reference (F, D or M), except --seq_len 336 (G2 / G4);
#   - U lines (_nqu): differ only in dataset hyperparameters / horizon / seed / tag / --seq_len and carry --neo_query_u0 1;
#   - M lines (_nml): the same with --neo_memoryless; no line other than _nqu carries --neo_query_u0, no line other than _nml carries
#     --neo_memoryless;
#   - every ETT line carries --head_wd 10 --head_dropout 0.1 and --pred_len 720; no MIT-BIH line carries --head_wd / --cls_head_dropout;
#   - every queue line gets its own (stdout name, suite) and (tag, suite, data, horizon, seq_len) pair;
#   - the runners refuse _nqu outside rd_pop_lif_memd (rd_lif_memd_nqu, rd_pop_lif_spk_nqu, rd_pop_lif_memd_acc_nqu).
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_nqu_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
D=nsmt_flif_v1/forecasting/scripts/nqu_driver.sh
QONLY=$SP/q1.txt STAGE=1 bash $D >/dev/null || exit 1
QONLY=$SP/q2.txt STAGE=2 bash $D >/dev/null || exit 1
cat "$SP/q1.txt" "$SP/q2.txt" > "$SP/q.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
: > "$SP/argv.txt"
run() {   # run <tag> <queue line>: own RES / LOG per line so stdout names can be compared
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  echo "$tag $( [ -n "$f" ] && basename "$f" || echo NONE) $( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')" >> "$SP/argv.txt"
}
S=nsmt_flif_v1/forecasting/scripts; M=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
run REF_F "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_dual.sh ETTh1 720 42"
run REF_D "COND=spkall_lif SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_mixer.sh ETTh1 720 42"
run REF_MF "COND=rd_pop_lif_memd SUITE=x bash $M 42"
run REF_MD "COND=spkall_lif SUITE=x bash $M 42"
run REF_N "COND=rd_pop_lif_memd_nml SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_dual.sh ETTh1 720 42"
run REF_MN "COND=rd_pop_lif_memd_nml SUITE=x bash $M 42"
i=0; while read -r l; do i=$((i+1)); run "Q$i" "$l"; done < "$SP/q.txt"
# refusals: these must stop before python (no stdout file with ARGV)
j=0; for l in "COND=rd_lif_memd_nqu SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_dual.sh ETTh1 720 42" \
              "COND=rd_pop_lif_spk_nqu SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_dual.sh ETTh1 720 42" \
              "COND=rd_pop_lif_memd_acc_nqu SUITE=x HWD=10 DROP=0.1 bash $S/run_ett_dual.sh ETTh1 720 42" \
              "COND=rd_lif_memd_nqu SUITE=x bash $M 42" "COND=rd_pop_lif_spk_nqu SUITE=x bash $M 42" \
              "COND=rd_pop_lif_memd_acc_nqu SUITE=x bash $M 42"; do j=$((j+1)); run "X$j" "$l"; done
python3 - "$SP" <<'EOF'
import re, sys
sp = sys.argv[1]
L, OUT = {}, {}
for ln in open(f'{sp}/argv.txt'):
    p = ln.rstrip('\n').split(' ', 2)
    L[p[0]], OUT[p[0]] = (p[2] if len(p) > 2 else ''), p[1]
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
if len(Q) != 53:
    print(f'FAIL: {len(Q)} queue lines, want 53 (8 gate + 45)'); fails += 1
for t in ['REF_F', 'REF_D', 'REF_MF', 'REF_MD', 'REF_N', 'REF_MN'] + [f'Q{i}' for i in range(1, len(Q) + 1)]:
    if not L.get(t):
        print(f'FAIL: {t} produced no python call'); fails += 1
data_hp = {'--seed', '--tag', '--data', '--data_path', '-emb', '-nh', '--mlp_ratios', '--time_layers', '-e', '--patch_size', '-bs', '-lr',
           '--pred_len', '--seq_len'}
for i in range(1, len(Q) + 1):
    q, line = f'Q{i}', Q[i - 1]
    if not L.get(q):
        continue
    mit = 'run_mitbih4.sh' in line
    D = 'COND=spkall_lif ' in line
    ref = ('REF_MD' if D else 'REF_MF') if mit else ('REF_D' if D else 'REF_F')
    d, o = diff(q, ref), opts(L[q])
    gate = 'nqu-repro' in line
    if gate and '_nml ' in line:
        ref = 'REF_MN' if mit else 'REF_N'
        d = diff(q, ref)
    ctl = {'--neo_query_u0'} if '_nqu ' in line else {'--neo_memoryless'} if '_nml ' in line else set()
    seq = re.search(r'SEQ=(\d+)', line)
    bad = []
    if gate:
        allowed = {'--seq_len'} if seq else set()
        if set(d) - allowed: bad.append(f'gate differs {sorted(set(d) - allowed)}')
        if i > 8: bad.append('gate line after the first 8')
    else:
        if set(d) - data_hp - ctl: bad.append(f'unexpected options {sorted(set(d) - data_hp - ctl)}')
        if i <= 8: bad.append('non-gate line among the first 8')
    if '_nqu ' in line and o.get('--neo_query_u0') != '1': bad.append('no --neo_query_u0 1')
    if '_nqu ' not in line and '--neo_query_u0' in o: bad.append('--neo_query_u0 on a non-_nqu line')
    if '_nml ' in line and '--neo_memoryless' not in o: bad.append('no --neo_memoryless')
    if '_nml ' not in line and '--neo_memoryless' in o: bad.append('--neo_memoryless on a non-_nml line')
    if mit:
        if '--head_wd' in o or '--cls_head_dropout' in o: bad.append('MIT-BIH line with head regularisation')
    else:
        if o.get('--head_wd') != '10' or o.get('--head_dropout') != '0.1': bad.append('recipe missing')
        if o.get('--pred_len') != '720': bad.append(f'pred_len {o.get("--pred_len")}')
        if o.get('--seq_len', '96') != (seq.group(1) if seq else '96'): bad.append(f'seq_len {o.get("--seq_len")}')
    if not re.search(r'COND=\S+ ', line) or o.get('--seed') != line.split()[-1]: bad.append(f'seed {o.get("--seed")}')
    fails += bool(bad)
    print(('FAIL ' if bad else 'PASS ') + f'{q} vs {ref}: {d} {bad if bad else ""} | {line}')
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
tags = [opts(L[f'Q{i}']).get('--tag', '') + '|' + Q[i - 1].split('SUITE=')[1].split()[0] + '|' + opts(L[f'Q{i}']).get('--data', '')
        + '|' + opts(L[f'Q{i}']).get('--pred_len', '') + '|' + opts(L[f'Q{i}']).get('--seq_len', '') + '|' + opts(L[f'Q{i}']).get('--seed', '')
        for i in range(1, len(Q) + 1)]
for nm, xs in (('(stdout name, suite)', outs), ('(tag, suite, data, horizon, seq_len, seed)', tags)):
    dup = len(xs) - len(set(xs))
    print(('FAIL ' if dup else 'PASS ') + f'{len(xs)} queue lines, {len(set(xs))} distinct {nm} pairs')
    fails += bool(dup)
for j in range(1, 7):
    r = L.get(f'X{j}', '')
    bad = bool(r) or OUT.get(f'X{j}') != 'NONE'
    print(('FAIL ' if bad else 'PASS ') + f'refusal X{j}: ' + ('reached python' if bad else 'stopped before python'))
    fails += bad
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
EOF

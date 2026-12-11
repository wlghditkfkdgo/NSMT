#!/usr/bin/env bash
# MODI 2026-12-11 (fabk_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   c1 old runner = new runner (argv and stdout name) for existing conditions: the runners at HEAD (git show HEAD:...) are copied next
#      to the new ones for the check (hidden names, removed on exit) so that both derive the same paths;
#   c2 every stage-1 / stage-2 queue line vs its own base line (the same line with COND=rd_pop_lif_memd, no KDW / PT, SUITE=x): the
#      options differ only in --tag / --log_dir and the change's own option (fill --neo_init first, hq --neo_from_hippo 1, kd
#      --neo_kd_w <the dataset's KDW>, spt --pop_taus <PTS>); stage-1 lines differ in nothing; ETT lines carry --head_wd 10
#      --head_dropout 0.1 --pred_len 720 and no --seq_len other than 96; MIT-BIH lines carry no head regularisation;
#   c3 every queue line (stages 1-3) gets its own stdout name per suite and its own (tag, suite, data, horizon, seed);
#   c4 refusals stop before python (wrong neuron / readout / aux for _fill / _hq / _kd, KDW missing / 0 / not a number / on a
#      non-_kd condition, _kd with WDX=0, PT the default / <= 1 / 3 values / on a non-population condition, run_cvp.sh bad args).
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_fabk_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
S=nsmt_flif_v1/forecasting/scripts; M=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RC=nsmt_flif_v1/classification/scripts/run_cvp.sh
OE=$S/.old_run_ett_dual.sh; OM=nsmt_flif_v1/classification/scripts/.old_run_mitbih4.sh
trap 'rm -f "$OE" "$OM"' EXIT
git show HEAD:NSMT/$S/run_ett_dual.sh > "$OE" && git show HEAD:NSMT/$M > "$OM" || { echo "FAIL: git show"; exit 1; }
D=$S/fabk_driver.sh
for st in 1 2 3; do QONLY=$SP/q$st.txt STAGE=$st bash $D >/dev/null || exit 1; done
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
: > "$SP/argv.txt"
run() {   # run <tag> <command>: own RES / LOG per line so stdout names can be compared
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  [ -z "$a" ] && a=$(grep '^ARGV' "$d/runner.out" | sed 's/^ARGV //')
  echo "$tag $( [ -n "$f" ] && basename "$f" || echo NONE) $a" >> "$SP/argv.txt"
}
# c1: existing conditions, old vs new runner
i=0
for c in "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 bash @E ETTh1 720 42" "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 bash @E ETTh2 720 7" \
         "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 PT=2,4,8,16 bash @E ETTm1 720 2026" \
         "COND=rd_pop_lif_memd_nml SUITE=x HWD=10 DROP=0.1 bash @E ETTm2 720 42" "COND=rd_pop_lif_memd_nqu SUITE=x HWD=10 DROP=0.1 SEQ=336 bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_ltau SUITE=x bash @E ETTh1 96 42" "COND=rd_lif_memd SUITE=x bash @E ETTm1 96 7" "COND=rd_pop_lif_spk_acc SUITE=x bash @E ETTh1 96 42" \
         "COND=rd_pop_lif_memd SUITE=x bash @M 42" "COND=rd_pop_lif_memd_nml SUITE=x bash @M 7" "COND=rd_pop_lif_memd_nqu SUITE=x bash @M 2026" \
         "COND=rd_pop_lif_memd_ltau SUITE=x bash @M 42" "COND=rd_flif_memd SUITE=x bash @M 42" "COND=rd_lif_spk SUITE=x bash @M 7" \
         "COND=spkall_lif SUITE=x bash @M 42" "COND=rd_pop_lif_memd SUITE=x PATCH=8 bash @M 42" "COND=rd_pop_lif_memd SUITE=x HWD=1 DROP=0.1 bash @M 42"; do
  i=$((i+1)); n=${c//@E/$S/run_ett_dual.sh}; n=${n//@M/$M}; o=${c//@E/$OE}; o=${o//@M/$OM}
  run "N$i" "$n"; run "O$i" "$o"; done
NC1=$i
# c2: queue lines and their base lines
cat "$SP/q1.txt" "$SP/q2.txt" > "$SP/q.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" "$l"
  b=$(sed -E 's/COND=[^ ]+/COND=rd_pop_lif_memd/; s/ KDW=[^ ]+//; s/ PT=[^ ]+//; s/SUITE=[^ ]+/SUITE=x/' <<<"$l"); run "B$j" "$b"; done < "$SP/q.txt"
k=0; while read -r l; do k=$((k+1)); run "V$k" "$l"; done < "$SP/q3.txt"
# c4: refusals
r=0
for l in "COND=rd_lif_memd_fill SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_spk_hq SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_acc_kd KDW=1 SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_memd_kd SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_kd KDW=0 SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_memd_kd KDW=abc SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd KDW=1 SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_memd_kd KDW=1 WDX=0 SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_lif_memd_fill SUITE=x bash @M 42" "COND=rd_pop_lif_spk_hq SUITE=x bash @M 42" "COND=rd_pop_lif_memd_acc_kd KDW=1 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd_kd SUITE=x bash @M 42" "COND=rd_pop_lif_memd_kd KDW=0 SUITE=x bash @M 42" "COND=rd_pop_lif_memd KDW=5 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd_kd KDW=5 WDX=0 SUITE=x bash @M 42" "COND=rd_pop_lif_memd PT=4,8,16,32 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd PT=0.5,1,2,4 SUITE=x bash @M 42" "COND=rd_pop_lif_memd PT=2,4,8 SUITE=x bash @M 42" "COND=rd_lif_memd PT=2,4,8,16 SUITE=x bash @M 42" \
         "bash $RC mb base 3 3" "bash $RC xx base 0 1" "bash $RC mb other 0 1"; do
  r=$((r+1)); l2=${l//@E/$S/run_ett_dual.sh}; run "X$r" "${l2//@M/$M}"; done
python3 - "$SP" "$NC1" <<'EOF'
import re, sys
sp, nc1 = sys.argv[1], int(sys.argv[2])
L, OUT = {}, {}
for ln in open(f'{sp}/argv.txt'):
    p = ln.rstrip('\n').split(' ', 2)
    L[p[0]], OUT[p[0]] = (p[2] if len(p) > 2 else ''), p[1]
Q = [ln.strip() for ln in open(f'{sp}/q.txt') if ln.strip()]
V = [ln.strip() for ln in open(f'{sp}/q3.txt') if ln.strip()]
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
def res(name, bad, msg=''):
    global fails
    fails += bool(bad)
    print(('FAIL ' if bad else 'PASS ') + name + (f'  {msg}' if msg else ''))
for i in range(1, nc1 + 1):
    n, o = f'N{i}', f'O{i}'
    same = bool(L.get(n)) and bool(L.get(o)) and not diff(n, o) and OUT.get(n) == OUT.get(o) and OUT.get(n) != 'NONE'
    res(f'c1 existing condition {i}: new runner = old runner (argv but --log_dir, stdout name {OUT.get(n)})', not same,
        '' if same else f'{diff(n, o) if L.get(n) and L.get(o) else "no python call"}')
if len(Q) != 62:
    res(f'queue lines {len(Q)} (want 2 + 60)', True)
KDW = {'ETTh1': '2', 'ETTh2': '1', 'ETTm1': '1', 'ETTm2': '0.9'}
PTS = '1.156518,1.581977,2.541494,4.520812'
for i, line in enumerate(Q, 1):
    q, b = f'Q{i}', f'B{i}'
    if not L.get(q) or not L.get(b):
        res(f'c2 {q}: no python call', True, line); continue
    d, o = diff(q, b), opts(L[q])
    mit = 'run_mitbih4.sh' in line
    ds = 'MITBIH' if mit else line.split()[-3]
    c = re.search(r'COND=(\S+)', line).group(1)
    want = {}
    if c.endswith('_fill'): want = {'--neo_init': 'first'}
    elif c.endswith('_hq'): want = {'--neo_from_hippo': '1'}
    elif c.endswith('_kd'): want = {'--neo_kd_w': '5' if mit else KDW[ds]}
    elif 'PT=' in line: want = {'--pop_taus': PTS}
    bad = []
    gate = i <= 2
    if gate and (d or 'repro' not in line): bad.append(f'gate line differs {d}')
    if not gate:
        if set(d) - {'--tag'} - set(want): bad.append(f'unexpected options {sorted(set(d) - {"--tag"} - set(want))}')
        for k, v in want.items():
            if o.get(k) != v: bad.append(f'{k} {o.get(k)} (want {v})')
        if '--tag' not in d: bad.append('same --tag as the base line')
    for k in ('--neo_init', '--neo_from_hippo', '--neo_kd_w', '--pop_taus'):
        if k in o and k not in want: bad.append(f'{k} on a line without that change')
    if mit:
        if '--head_wd' in o or '--cls_head_dropout' in o: bad.append('MIT-BIH line with head regularisation')
        if c.endswith('_kd') and 'KDW=5' not in line: bad.append('MIT-BIH KDW')
    else:
        if o.get('--head_wd') != '10' or o.get('--head_dropout') != '0.1': bad.append('recipe missing')
        if o.get('--pred_len') != '720': bad.append(f'pred_len {o.get("--pred_len")}')
        if o.get('--seq_len', '96') != '96': bad.append(f'seq_len {o.get("--seq_len")}')
    if o.get('--seed') != line.split()[-1]: bad.append(f'seed {o.get("--seed")}')
    res(f'c2 {q} vs its base line: {d}', bool(bad), f'{bad} | {line}')
for i, line in enumerate(V, 1):
    o = opts('x ' + L.get(f'V{i}', ''))
    t = line.split()
    bad = L.get(f'V{i}', '') == '' or o.get('--task') != t[2] or o.get('--model') != t[3] or o.get('--shard') != t[4] or o.get('--nshard') != t[5]
    res(f'c2 stage-3 line V{i}: cvp_eval.py --task {t[2]} --model {t[3]} --shard {t[4]} --nshard {t[5]}', bad, L.get(f'V{i}', '')[:160])
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
tags = [opts(L[f'Q{i}']).get('--tag', '') + '|' + Q[i - 1].split('SUITE=')[1].split()[0] + '|' + opts(L[f'Q{i}']).get('--data', '')
        + '|' + opts(L[f'Q{i}']).get('--pred_len', '') + '|' + opts(L[f'Q{i}']).get('--seed', '') for i in range(1, len(Q) + 1)]
cv = [' '.join(x.split()[2:6]) for x in V]
for nm, xs in (('(stdout name, suite)', outs), ('(tag, suite, data, horizon, seed)', tags), ('stage-3 (task, model, shard, nshard)', cv)):
    dup = len(xs) - len(set(xs))
    res(f'c3 {len(xs)} lines, {len(set(xs))} distinct {nm}', dup > 0)
x = 1
while f'X{x}' in L:
    bad = bool(L[f'X{x}']) or OUT.get(f'X{x}') != 'NONE'
    res(f'c4 refusal X{x}: ' + ('reached python' if bad else 'stopped before python'), bad)
    x += 1
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
raise SystemExit(1 if fails else 0)   # Codex implementation audit 2026-12-11: a FAIL must give a non-zero exit
EOF
rc=$?; exit $rc

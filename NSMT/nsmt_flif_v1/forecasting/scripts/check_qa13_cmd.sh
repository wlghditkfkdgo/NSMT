#!/usr/bin/env bash
# MODI 2026-12-13 (qa13_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   c1 old runner = new runner (argv and stdout name) for existing conditions: the runners at the base commit BASE (git show
#      BASE:...; BASE = 3f5d6ffe4, the commit this batch starts from, pinned so the check stays valid after the change is committed;
#      Codex implementation audit 2026-12-13 P2-6) are copied next
#      to the new ones for the check (hidden names, removed on exit) so that both derive the same paths;
#   c2 every stage-1 / stage-2 queue line vs its own base line (the same line with COND=rd_pop_lif_memd -- spkall_lif for the
#      Spikformer(DE) lines -- and no KDW / PT / PE / ASM / LPAD / PATCH / STRIDE / EPOCHS / WU / VAL, SUITE=x): the options differ
#      only in --tag / --log_dir and the line's own options (pre-registered list per change); stage-1 lines differ in nothing; ETT
#      lines carry --head_wd 10 --head_dropout 0.1 --pred_len 720 and no --seq_len other than 96; MIT-BIH lines carry no head
#      regularisation; KDW = the stored idea-B value of the dataset;
#   c3 every queue line gets its own stdout name per suite and its own (tag, suite, data, horizon, seed);
#   c4 refusals stop before python.
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa13_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
S=nsmt_flif_v1/forecasting/scripts; M=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
OE=$S/.old_run_ett_dual.sh; OM=nsmt_flif_v1/classification/scripts/.old_run_mitbih4.sh
trap 'rm -f "$OE" "$OM"' EXIT
BASE=3f5d6ffe4
git show $BASE:NSMT/$S/run_ett_dual.sh > "$OE" && git show $BASE:NSMT/$M > "$OM" || { echo "FAIL: git show"; exit 1; }
D=$S/qa13_driver.sh
for st in 1 2; do QONLY=$SP/q$st.txt STAGE=$st bash $D >/dev/null || exit 1; done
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
         "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 PT=2,4,8,16 bash @E ETTm1 720 2026" "COND=rd_pop_lif_memd SUITE=x HWD=10 DROP=0.1 PE=1 bash @E ETTm2 720 42" \
         "COND=rd_pop_lif_memd_nml SUITE=x HWD=10 DROP=0.1 bash @E ETTm2 720 42" "COND=rd_pop_lif_memd_nqu SUITE=x HWD=10 DROP=0.1 PE=1 bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_nshuf SUITE=x HWD=10 DROP=0.1 bash @E ETTh2 720 42" "COND=rd_pop_lif_memd_kd KDW=1 SUITE=x HWD=10 DROP=0.1 bash @E ETTm1 720 42" \
         "COND=rd_pop_lif_memd_ltau SUITE=x bash @E ETTh1 96 42" "COND=rd_lif_memd SUITE=x bash @E ETTm1 96 7" "COND=rd_pop_lif_spk_acc SUITE=x bash @E ETTh1 96 42" \
         "COND=rd_pop_lif_memd SUITE=x bash @M 42" "COND=rd_pop_lif_memd_nml SUITE=x bash @M 7" "COND=rd_pop_lif_memd_nqu SUITE=x PE=1 bash @M 2026" \
         "COND=rd_pop_lif_memd_nshuf SUITE=x bash @M 42" "COND=rd_pop_lif_memd_kd KDW=5 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd_ltau SUITE=x bash @M 42" "COND=rd_flif_memd SUITE=x bash @M 42" "COND=rd_lif_spk SUITE=x bash @M 7" \
         "COND=spkall_lif SUITE=x bash @M 42" "COND=spkall_lif SUITE=x PE=1 bash @M 42" "COND=rd_pop_lif_memd SUITE=x PATCH=8 bash @M 42" \
         "COND=rd_pop_lif_memd SUITE=x PATCH=8 VAL=1 bash @M 42" "COND=rd_pop_lif_memd SUITE=x PATCH=32 STRIDE=4 bash @M 42" \
         "COND=rd_pop_lif_memd SUITE=x VAL=1 WU=6 bash @M 42" "COND=rd_pop_lif_memd SUITE=x HWD=1 DROP=0.1 bash @M 42" \
         "COND=rd_pop_lif_memd SUITE=x PT=2,4,8,16 bash @M 42"; do
  i=$((i+1)); n=${c//@E/$S/run_ett_dual.sh}; n=${n//@M/$M}; o=${c//@E/$OE}; o=${o//@M/$OM}
  run "N$i" "$n"; run "O$i" "$o"; done
NC1=$i
# c2: queue lines and their base lines
cat "$SP/q1.txt" "$SP/q2.txt" > "$SP/q.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" "$l"
  b=$(sed -E 's/COND=rd_[^ ]+/COND=rd_pop_lif_memd/; s/ (KDW|PT|PE|ASM|LPAD|PATCH|STRIDE|EPOCHS|WU|VAL)=[^ ]+//g; s/^(KDW|PT|PE|ASM|LPAD|PATCH|STRIDE|EPOCHS|WU|VAL)=[^ ]+ //g; s/SUITE=[^ ]+/SUITE=x/' <<<"$l")
  run "B$j" "$b"; done < "$SP/q.txt"
# c4: refusals
r=0
for l in "COND=rd_lif_memd_ntrep SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_spk_ntrep SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_tepsl WDX=0 SUITE=x bash @E ETTh1 720 42" "COND=rd_lif_memd_tepsl SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_kd_nml SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_memd_kd_nshuf KDW=0 SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memd_kd_ntrep KDW=1 WDX=0 SUITE=x bash @E ETTh1 720 42" "COND=rd_pop_lif_memd_nml KDW=1 SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_pop_lif_memr SUITE=x bash @E ETTh1 720 42" \
         "COND=rd_lif_memd_ntrep SUITE=x bash @M 42" "COND=rd_pop_lif_spk_ntrep SUITE=x bash @M 42" "COND=rd_pop_lif_memd_tepsu WDX=0 SUITE=x bash @M 42" \
         "COND=rd_lif_memr SUITE=x bash @M 42" "COND=rd_pop_lif_memr_nml SUITE=x bash @M 42" "COND=rd_pop_lif_spkd_acc SUITE=x bash @M 42" \
         "COND=rd_flif_spkd SUITE=x bash @M 42" "COND=rd_pop_lif_memd_kd_nml SUITE=x bash @M 42" "COND=rd_pop_lif_memd_kd_ntrep KDW=abc SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd ASM=1 SUITE=x bash @M 42" "COND=rd_pop_lif_memd ASM=0 SUITE=x bash @M 42" "COND=rd_pop_lif_memd ASM=-0.5 SUITE=x bash @M 42" \
         "COND=spkall_lif ASM=0.5 SUITE=x bash @M 42" "COND=rd_pop_lif_memd LPAD=24 SUITE=x bash @M 42" "COND=rd_pop_lif_memd PATCH=32 LPAD=24 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd PATCH=8 STRIDE=2 LPAD=8 SUITE=x bash @M 42" "COND=rd_pop_lif_memd PATCH=32 STRIDE=4 LPAD=0 SUITE=x bash @M 42" \
         "COND=rd_pop_lif_memd PATCH=32 STRIDE=4 LPAD=x SUITE=x bash @M 42"; do
  r=$((r+1)); l2=${l//@E/$S/run_ett_dual.sh}; run "X$r" "${l2//@M/$M}"; done
python3 - "$SP" "$NC1" <<'EOF'
import re, sys
sp, nc1 = sys.argv[1], int(sys.argv[2])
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
def res(name, bad, msg=''):
    global fails
    fails += bool(bad)
    print(('FAIL ' if bad else 'PASS ') + name + (f'  {msg}' if msg else ''))
for i in range(1, nc1 + 1):
    n, o = f'N{i}', f'O{i}'
    same = bool(L.get(n)) and bool(L.get(o)) and not diff(n, o) and OUT.get(n) == OUT.get(o) and OUT.get(n) != 'NONE'
    res(f'c1 existing condition {i}: new runner = old runner (argv but --log_dir, stdout name {OUT.get(n)})', not same,
        '' if same else f'{diff(n, o) if L.get(n) and L.get(o) else "no python call"}')
if len(Q) != 191:
    res(f'queue lines {len(Q)} (want 2 + 189)', True)
KDW = {'ETTh1': '2', 'ETTh2': '1', 'ETTm1': '1', 'ETTm2': '0.9', 'MITBIH': '5'}
HT = '2,4,8,16'
CTL = {'nml': {'--neo_memoryless': ''}, 'nshuf': {'--neo_shuffle': ''}, 'ntrep': {'--neo_trep': '4'}, 'nqu': {'--neo_query_u0': '1'}}
def env(line, k):
    m = re.search(r'(?:^| )' + k + r'=(\S+)', line)
    return m.group(1) if m else None
def want_of(line, mit, ds):
    """the line's own options vs its base line (value '' = a flag without value; None = the option must be absent on this line
    but present on the base line)"""
    c = env(line, 'COND')
    w = {}
    if c == 'spkall_lif':
        return {'--ssa_pe': None} if env(line, 'PE') == '1' else {}
    rest = c[len('rd_pop_lif_'):]
    if rest in ('memr', 'spkd'):
        w['--neo_readout'] = rest
    else:
        assert rest.startswith('memd'), c
        sfx = rest[len('memd'):].lstrip('_')
        if sfx.startswith('kd_'):
            w['--neo_kd_w'] = KDW[ds]; sfx = sfx[3:]
        if sfx in CTL:
            w.update(CTL[sfx])
        elif sfx == 'tepsl':
            w['--neo_tau_eps'] = 'layer'
        elif sfx:
            raise AssertionError(c)
    if env(line, 'PT'):
        w['--pop_taus'] = env(line, 'PT')
    if env(line, 'PE') == '1':
        w['--ssa_pe'] = None
    if mit:
        if env(line, 'VAL') == '1':
            w['--mitbih_val'] = ''
        p, st, lp, asm, ep, wu = (env(line, k) for k in ('PATCH', 'STRIDE', 'LPAD', 'ASM', 'EPOCHS', 'WU'))
        if p:
            w['--patch_size'] = p
        if st:
            w['--token_step'] = st; w['--token_pad'] = '1'
        if lp:
            w['--token_lpad'] = lp
        if asm:
            w['--attn_scale_mult'] = asm
        if ep:
            w['-e'] = ep
        if wu:
            w['--lr_warmup'] = wu
    return w
for i, line in enumerate(Q, 1):
    q, b = f'Q{i}', f'B{i}'
    if not L.get(q) or not L.get(b):
        res(f'c2 {q}: no python call', True, line); continue
    d, o, ob = diff(q, b), opts(L[q]), opts(L[b])
    mit = 'run_mitbih4.sh' in line
    ds = 'MITBIH' if mit else line.split()[-3]
    bad = []
    gate = i <= 2
    if gate:
        if d or 'repro' not in line: bad.append(f'gate line differs {d}')
    else:
        try:
            w = want_of(line, mit, ds)
        except AssertionError as e:
            bad.append(f'unknown condition {e}'); w = {}
        extra = set(d) - {'--tag'} - set(w)
        if extra: bad.append(f'unexpected options {sorted(extra)}')
        for k, v in w.items():
            if v is None:
                if k in o or k not in ob: bad.append(f'{k} should be absent here and present on the base line')
            elif o.get(k) != v: bad.append(f'{k} {o.get(k)} (want {v!r})')
        if '--tag' not in d and set(w) != {'--ssa_pe'}: bad.append('same --tag as the base line')   # PE=1 only: own suite (c3 checks the paths)
    if mit:
        if '--head_wd' in o or '--cls_head_dropout' in o: bad.append('MIT-BIH line with head regularisation')
        if env(line, 'COND').startswith('rd_pop_lif_memd_kd') and env(line, 'KDW') != '5': bad.append('MIT-BIH KDW')
        tok = 'flif-v1-mitbih-tok' in line
        if tok != (env(line, 'VAL') == '1'): bad.append('VAL=1 exactly on the item-6 suite')
    else:
        if o.get('--head_wd') != '10' or o.get('--head_dropout') != '0.1': bad.append('recipe missing')
        if o.get('--pred_len') != '720': bad.append(f'pred_len {o.get("--pred_len")}')
        if o.get('--seq_len', '96') != '96': bad.append(f'seq_len {o.get("--seq_len")}')
        if '_kd' in env(line, 'COND') and env(line, 'KDW') != KDW[ds]: bad.append(f'KDW {env(line, "KDW")} (want {KDW[ds]})')
    if o.get('--seed') != line.split()[-1]: bad.append(f'seed {o.get("--seed")}')
    res(f'c2 {q} vs its base line: {d}', bool(bad), f'{bad} | {line}')
outs = [OUT[f'Q{i}'] + '|' + Q[i - 1].split('SUITE=')[1].split()[0] for i in range(1, len(Q) + 1)]
tags = [opts(L[f'Q{i}']).get('--tag', '') + '|' + Q[i - 1].split('SUITE=')[1].split()[0] + '|' + opts(L[f'Q{i}']).get('--data', '')
        + '|' + opts(L[f'Q{i}']).get('--pred_len', '') + '|' + opts(L[f'Q{i}']).get('--seed', '') for i in range(1, len(Q) + 1)]
for nm, xs in (('(stdout name, suite)', outs), ('(tag, suite, data, horizon, seed)', tags)):
    dup = len(xs) - len(set(xs))
    res(f'c3 {len(xs)} lines, {len(set(xs))} distinct {nm}', dup > 0)
miss = [i for i in range(1, len(Q) + 1) if OUT.get(f'Q{i}') in (None, 'NONE')]   # Codex audit 12-13 P3-13: the raw stdout name, not 'NONE|suite'
res(f'c3 every queue line wrote a stdout file ({len(Q) - len(miss)} / {len(Q)})', bool(miss), f'missing {miss[:8]}')
x = 1
while f'X{x}' in L:
    bad = bool(L[f'X{x}']) or OUT.get(f'X{x}') != 'NONE'
    res(f'c4 refusal X{x}: ' + ('reached python' if bad else 'stopped before python'), bad)
    x += 1
print('ALL PASS' if fails == 0 else f'{fails} FAIL')
raise SystemExit(1 if fails else 0)
EOF
rc=$?; exit $rc

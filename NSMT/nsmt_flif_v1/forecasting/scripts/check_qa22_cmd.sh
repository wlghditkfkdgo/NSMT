#!/usr/bin/env bash
# MODI 2026-12-21 (qa22_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the three runners gained the suffixes _mtqm / _mtqs (run_mitbih4.sh, run_ett_dual.sh) and the conditions rd_pop_lif_memd_mtqm /
#      _mtqs (run_ad_dual.sh). The runners of the base commit (BASE, default 4f5a644cb) and the current ones must give the same command
#      line and stdout name for every line both accept: the 2 gate lines, the qa22 F lines, and the lines of the earlier pools (qa15 /
#      qa16 MIT-BIH, qa17 / qa18 / qa20 / qa21 ETT, qa21 AD). The 36 MQ lines of stage 2 must be refused by the base runners
#      ('bad cond') and accepted by the current ones.
#   k1 every queue line is read by the training parser (classification/config.py) without unknown options or conflicting repeats
#   k2 the queue is exactly the registered table (summarize_qa22.queue_table): suite x condition x setting x seed, 2 + 41; stdout
#      names and run tags distinct
#   k3 twins: an MQ line and the same line with COND=rd_pop_lif_memd differ only in neo_mtq (member / soma vs none) and names; a
#      bias-on MIT-BIH line and its bias-off twin only in ssa_pe; the AD conditions _mtqm / _mtqs (not queued here) differ from
#      rd_pop_lif_memd only in neo_mtq
#   kn the runners refuse the new suffixes on other models; the parser refuses a bad --neo_mtq value
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa22_cmd.sh <existing scratch parent outside any git checkout>
#   (a new folder qa22cmd.XXXXXX is made under it and printed; nothing existing is deleted -- Codex AK P2-9)
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
[ -d "${1:?scratch parent}" ] || { echo "scratch parent $1 does not exist"; exit 1; }
SP=$(mktemp -d "$1/qa22cmd.XXXXXX") || exit 1; mkdir -p "$SP/fakebin"; echo "scratch: $SP"
BASE=4f5a644cb
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RD=$FS/run_ett_dual.sh; RA=nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh
for f in $RM $RD $RA; do mkdir -p "$SP/old/$(dirname $f)"; git show "$BASE:NSMT/$f" > "$SP/old/$f" || { echo "cannot read $f at $BASE"; exit 1; }; done
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa22_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa22_driver.sh >/dev/null || exit 1
: > "$SP/legacy.txt"
for x in qa15:1 qa15:2 qa16:1 qa16:2 qa17:1 qa17:2 qa18:1 qa18:2 qa20:1 qa20:2 qa21:1 qa21:ad qa21:ett; do d=${x%%:*}; st=${x##*:}
  QONLY=$SP/l_${d}_${st}.txt STAGE=$st bash $FS/${d}_driver.sh >/dev/null 2>&1 || { echo "cannot write the $d stage $st queue"; exit 1; }
  grep -E "run_mitbih4.sh|run_ett_dual.sh|run_ad_dual.sh" "$SP/l_${d}_${st}.txt" >> "$SP/legacy.txt"; done
export PY=$SP/fakebin/python DATA=${DATA:-/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_base/classification/ECG/data}
export DATA_ROOT=${DATA_ROOT:-/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/anomaly_detection/dataset}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended (the runners' last argument)
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"
  if [ "$which" = old ]; then cmd=${cmd//bash $RM/bash $SP/old/$RM}; cmd=${cmd//bash $RD/bash $SP/old/$RD}; cmd=${cmd//bash $RA/bash $SP/old/$RA}; fi
  ( export RES=$d/res LOG=$d/log; eval "$cmd 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$n|$(grep -v libtinfo "$d/runner.out" | head -1 | cut -c1-80 | tr '|' '/')|$a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "G$j" new "$l"; run "g$j" old "$l"; done < "$SP/q1.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" new "$l"; run "q$j" old "$l"
  c=$(sed -E 's/.*COND=([^ ]+).*/\1/' <<<"$l")
  [ "$c" != rd_pop_lif_memd ] && run "B$j" new "${l/COND=$c /COND=rd_pop_lif_memd }"        # the F twin
  [[ $l == *" PE=1 "* ]] && run "P$j" new "${l/ PE=1/}"                                       # the bias-off twin
done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
for c in rd_pop_lif_memd rd_pop_lif_memd_mtqm rd_pop_lif_memd_mtqs; do
  for ds in SMD MSL SMAP PSM; do run "A_${c}_$ds" new "COND=$c SUITE=x EPOCHS=10 PATIENCE=3 LASTW=1 bash $RA $ds 42"; done
  run "a_${c}" old "COND=$c SUITE=x EPOCHS=10 PATIENCE=3 LASTW=1 bash $RA SMD 42"; done
run X1 new "COND=rd_lif_memd_mtqm SUITE=x bash $RM 42"
run X2 new "COND=rd_pop_lif_spk_mtqs SUITE=x bash $RM 42"
run X3 new "COND=rd_pop_lif_memd_acc_mtqm SUITE=x bash $RM 42"
run X4 new "COND=rd_pop_lif_memr_mtqm SUITE=x bash $RM 42"
run X5 new "COND=rd_flif_memd_mtqs HWD=10 DROP=0.1 SUITE=x bash $RD ETTh1 96 42"
run X6 new "COND=rd_pop_lif_mem_mtqm HWD=10 DROP=0.1 SUITE=x bash $RD ETTh1 96 42"
run X7 new "COND=rd_pop_lif_memd_acc_mtqs SUITE=x bash $RA SMD 42"
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" "$PWD" <<'EOF'
import argparse, re, sys
sp, clsdir, fdir, nsmt = sys.argv[1:5]
sys.path.insert(0, fdir); sys.path.insert(0, clsdir)   # 'config' must be the classification parser (the forecasting folder has one too)
_orig_pa, _orig_pka = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args
CAP = []
def _pa(self, args=None, namespace=None):
    CAP.append(self); return _orig_pa(self, args, namespace)
def _pka(self, args=None, namespace=None):
    CAP.append(self); return _orig_pka(self, args, namespace)
argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = _pa, _pka
import config as C                     # the training parser (classification/config.py)
import train_forecast as TF            # split_args (forecasting options) + config
import train_ad as TA                  # split_args (AD options) + config
import summarize_qa22 as J
L, OUT, MSG = {}, {}, {}
for ln in open(f'{sp}/argv.txt'):
    t, n, m, a = ln.rstrip('\n').split('|', 3)
    L[t], OUT[t], MSG[t] = a, n, m
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
Q1, Q2, LG = rd('q1.txt'), rd('q2.txt'), rd('legacy.txt')
fail = []
CNT = [0, 0]
def ok(n, c, m=''):
    if not c:
        print('FAIL ' + n + (f'  {m}' if m else ''))
    CNT[0 if c else 1] += 1
    if not c: fail.append(n)
class Bad(Exception):
    pass
REPEAT = {'ett': {'patch_size'}}   # run_ett_dual: PATCH appends --patch_size after the dataset HP (argparse keeps the last)
def opts(a):
    """effective options of an argv (train.py: config.py; train_forecast.py / train_ad.py: their split_args + config.py), with
    unknown options and repeated options of different values refused"""
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    task = {'./train.py': 'mit', './train_forecast.py': 'ett', './train_ad.py': 'ad'}.get(t[i])
    if task is None:
        raise Bad(f'unknown entry point {t[i]}')
    argv = t[i + 1:]
    old = sys.argv
    del CAP[:]
    try:
        sys.argv = ['x.py'] + argv
        if task == 'mit':
            ns = vars(C.parse_arguments())
        else:
            fc = (TF if task == 'ett' else TA).split_args()
            ns = vars(C.parse_arguments()); ns.update(vars(fc))
    except SystemExit as e:
        raise Bad(f'parse error {e}')
    finally:
        sys.argv = old
    acts = {}
    for p in CAP:
        for s_, act in p._option_string_actions.items():
            acts.setdefault(s_, (p, act))
    isopt = lambda x: x.startswith('-') and not re.fullmatch(r'-\d.*', x)
    seen = {}
    for k, x in enumerate(argv):
        if isopt(x) and x in acts:
            p, act = acts[x]
            j = k + 1
            while j < len(argv) and not isopt(argv[j]):
                j += 1
            req = [(a_, a_.required) for a_ in p._actions]          # this option alone: the parser's required options off
            try:
                for a_, _ in req:
                    a_.required = False
                val = getattr(_orig_pka(p, [x] + argv[k + 1:j])[0], act.dest)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            finally:
                for a_, r_ in req:
                    a_.required = r_
            if act.dest in seen and seen[act.dest][1] != val and act.dest not in REPEAT.get(task, ()):
                raise Bad(f'{act.dest} given twice with different values ({seen[act.dest][0]} {seen[act.dest][1]}, {x} {val})')
            seen[act.dest] = (x, val)
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    for d_, (x_, v_) in seen.items():                                  # the last value is the effective one (argparse)
        if d_ in ns and ns[d_] != v_:
            raise Bad(f'{d_}: effective {ns[d_]!r} != last given {x_} {v_!r}')
    return ns
def safe(a):
    try:
        return opts(a), None
    except Bad as e:
        return None, str(e)
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/').replace(f'{sp}/old/nsmt_flif_v1/', f'{nsmt}/nsmt_flif_v1/')   # own RES / LOG per
# line; the base runner copies sit under <scratch>/old, so their own task root (run_ett_dual.sh: --root_path "$W/dataset/...") is
# mapped back to this tree
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: base runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
nmq = 0
for j, l in enumerate(Q2, 1):
    if 'COND=rd_pop_lif_memd ' in l:
        ok(f'k0 Q{j} (F): base runner = current runner', same(f'Q{j}', f'q{j}'), l)
    else:
        nmq += 1
        ok(f'k0 Q{j}: refused by the base runner (bad cond), accepted by the current one',
           L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('bad cond') and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
ok('k0 stage 2: 36 MQ lines (12 MIT-BIH + 24 ETT) and 5 F lines (MIT-BIH)', nmq == 36 and len(Q2) - nmq == 5, f'{nmq} / {len(Q2) - nmq}')
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: base runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: every earlier queue line of the three runners (> 300)', len(LG) > 300, str(len(LG)))
print(f'legacy lines {len(LG)}')
ok('k0 AD rd_pop_lif_memd: base runner = current runner (SMD)', same('A_rd_pop_lif_memd_SMD', 'a_rd_pop_lif_memd'))
for c in ('rd_pop_lif_memd_mtqm', 'rd_pop_lif_memd_mtqs'):
    ok(f'k0 AD {c}: refused by the base runner, accepted by the current one', L[f'a_{c}'] == '' and MSG[f'a_{c}'].startswith('bad cond')
       and all(L[f'A_{c}_{ds}'] != '' for ds in ('SMD', 'MSL', 'SMAP', 'PSM')), MSG[f'a_{c}'])
# ---- k1 / k2
ok('k2 queues: 2 + 41 lines', len(Q1) == 2 and len(Q2) == 41, f'{len(Q1)} / {len(Q2)}')
seen, tags = {}, set()
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        q, eq = safe(L[f'{pre}{j}'])
        ok(f'k1 {pre}{j} parsed by the training parser, no unknown option, no conflicting repeat', q is not None, f'{l} {eq or ""}')
        key = J.line_key(l)
        ok(f'k2 {pre}{j} not repeated', key not in seen, l)
        seen[key] = OUT[f'{pre}{j}']
        if q is not None:
            tg = (key[0], key[2], tuple(q['tag']) if isinstance(q.get('tag'), list) else q.get('tag'))   # ETT folders also split by ds / pl
            ok(f'k2 {pre}{j} run tag distinct within its suite', tg not in tags, str(tg))
            tags.add(tg)
            m = {'rd_pop_lif_memd': 'none', 'rd_pop_lif_memd_mtqm': 'member', 'rd_pop_lif_memd_mtqs': 'soma'}[key[1]]
            ok(f'k1 {pre}{j} neo_mtq = {m}', q.get('neo_mtq') == m, str(q.get('neo_mtq')))
want = set(J.queue_table())
ok('k2 queue = the registered table (suite x condition x setting x seed)', set(seen) == want,
   f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
names = [(k[0], v) for k, v in seen.items()]
ok('k2 distinct stdout names within a suite', len(set(names)) == len(names) and all(v != 'NONE' for _, v in names))
# ---- k3
NAMEOPT = {'tag', 'log_dir'}
def diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
for j, l in enumerate(Q2, 1):
    q, _ = safe(L[f'Q{j}'])
    if q is None:
        continue
    if f'B{j}' in L:
        b, _ = safe(L[f'B{j}'])
        d = diff(q, b or {})
        ok(f'k3 Q{j} vs its F twin: only neo_mtq (+ names)', b is not None and d - NAMEOPT == {'neo_mtq'} and b['neo_mtq'] == 'none'
           and q['neo_mtq'] in ('member', 'soma'), f'{sorted(d)} | {l}')
    if f'P{j}' in L:
        p, _ = safe(L[f'P{j}'])
        d = diff(q, p or {})
        ok(f'k3 Q{j} vs its bias-off twin: only ssa_pe (+ names)', p is not None and d - NAMEOPT == {'ssa_pe'} and q['ssa_pe'] == 1
           and p['ssa_pe'] == 0, str(sorted(d)))
for ds in ('SMD', 'MSL', 'SMAP', 'PSM'):
    f, _ = safe(L[f'A_rd_pop_lif_memd_{ds}'])
    for c, m in (('rd_pop_lif_memd_mtqm', 'member'), ('rd_pop_lif_memd_mtqs', 'soma')):
        a, ea = safe(L[f'A_{c}_{ds}'])
        d = diff(a or {}, f or {})
        ok(f'k3 AD {ds} {c} vs rd_pop_lif_memd: only neo_mtq (+ names)', a is not None and f is not None and d - NAMEOPT == {'neo_mtq'}
           and a['neo_mtq'] == m, f'{sorted(d)} {ea}')
# ---- kn
for t, c in (('X1', 'rd_lif_memd_mtqm'), ('X2', 'rd_pop_lif_spk_mtqs'), ('X3', 'rd_pop_lif_memd_acc_mtqm'), ('X4', 'rd_pop_lif_memr_mtqm'),
             ('X5', 'rd_flif_memd_mtqs (ETT)'), ('X6', 'rd_pop_lif_mem_mtqm (ETT)'), ('X7', 'rd_pop_lif_memd_acc_mtqs (AD)')):
    ok(f'kn runner refuses {c}', L[t] == '' and MSG[t].startswith('bad cond'), MSG[t])
j0 = next(j for j, l in enumerate(Q2, 1) if '_mtqm ' in l and 'run_mitbih4' in l)
a1 = L[f'Q{j0}']
ok('kn the unmutated line parses', safe(a1)[0] is not None)
for name, m in (('--neo_mtq both', a1.replace('--neo_mtq member', '--neo_mtq both')), ('conflict --neo_mtq member then soma', a1 + ' --neo_mtq soma')):
    ok(f'kn mutation {name} is rejected', m != a1 and safe(m)[0] is None)
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF

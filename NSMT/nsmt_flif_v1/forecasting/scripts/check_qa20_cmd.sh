#!/usr/bin/env bash
# MODI 2026-12-17 (qa20_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the ETT runners gained PATIENCE recording (a positive integer is checked; name part _pat<P>; RESULT patience= and the last-weight
#      energy fields). With PATIENCE unset, the runners of BASE (default d863521f3) and the current ones give the same python argv
#      (run folder and checkout paths normalized) and the same stdout name (date / sha suffix removed) for every distinct ETT line of
#      the earlier drivers (hd01 ... qa17, qa18 stages 1 / 2) and the 2 qa20 gate lines (941 lines on 2026-12-17). This compares what
#      the runner hands to python and the log name, not the RESULT line it prints (that part is kv)
#   k1 every qa20 stage-2 line is read by the training parsers (train_forecast.split_args + classification/config.py; unknown options
#      and an option given twice with different values fail) and its effective options are the registered ones: patience 2,
#      val_per_epoch 1, step_loss 1 / 0 (SYNC), head_wd 10, head_dropout 0.1, seq_len 96, patch_size 8, ssa_pe 0, wd_exclude_1d 1,
#      epoch 100 (ETTh2) / 50 (ETTm2), data / pred_len / seed of the cell; and the model / common options of the condition (Codex AH
#      P2-4; F8: pop_lif Neocortex, memd readout, membrane shortcut ms, query cross-attention, no token self-attention; D8: sj_lif,
#      token self-attention, no cross-attention; both: lr 5e-4, batch 64, width 64, no warm-up; ETTh2 8 heads, 1 time layer, MLP
#      ratio 0.5; ETTm2 16 heads, 2 time layers, MLP ratio 1), with valid-but-wrong
#      mutations of a D8 and an F8y line rejected
#   k2 the stage-2 queue is exactly the registered table (F8 / F8y / D8 / D8y x ETTh2 / ETTm2 x 96 / 720 x 42 / 7 / 2026 / 123 / 1024 =
#      80 lines) and stage 1 = the 2 gates; stdout names are distinct within a suite
#   k3 each stage-2 line differs from the same line without 'PATIENCE=2 VPE=1' (= the qa18 settings, PATIENCE 10, VPE 4) only in
#      patience (10 -> 2) and val_per_epoch (4 -> 1) (+ tag / log_dir names); its stdout name = that line's name with _pat2 before _seed;
#      F8y / D8y without 'PATIENCE=2 VPE=1' = the qa18 SY line of the cell (suite aside), F8 / D8 = the qa18 gate line form
#   kv the RESULT value snippet of both runners: without PATIENCE the same output as the BASE snippet; with PATIENCE it appends
#      last_syn_energy_uJ / last_total_fft_uJ / last_total_direct_uJ / last_syops_firing_rate from the last-weights csv
#   kn PATIENCE=0 / abc / -1 / 02 / 2.0 are refused by both runners before python
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa20_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}
if [ -e "$SP" ]; then [ -f "$SP/.check_qa20_cmd" ] || { echo "refused: $SP exists and is not an earlier scratch dir of this checker"; exit 2; }; rm -rf "$SP"; fi
mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/forecasting/scripts" "$SP/leg"; touch "$SP/.check_qa20_cmd"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-d863521f3}
printf '#!/usr/bin/env bash\nfor a in "$@"; do case "$a" in *[[:space:]]*) echo "ARGWS $a";; esac; done\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RD=$FS/run_ett_dual.sh; RX=$FS/run_ett_mixer.sh
for f in $RD $RX; do git show "$BASE:NSMT/$f" > "$SP/old/$f" || { echo "cannot read $f at $BASE"; exit 1; }; done
ln -s "$PWD/nsmt_flif_v1/forecasting/dataset" "$SP/old/nsmt_flif_v1/forecasting/dataset"
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa20_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa20_driver.sh >/dev/null || exit 1
for f in hd01 hdrop8 ordctl abl336b lenp8 nswap lowrank dhtau hwd5 hdrop hwd; do QONLY=$SP/leg/$f.txt bash $FS/${f}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
for f in nqu-1 nqu-2 qa13-1 qa13-2 fabk-1 fabk-2 fabk-3 qa17-1 qa17-2 qa18-1 qa18-2; do QONLY=$SP/leg/$f.txt STAGE=${f##*-} bash $FS/${f%-*}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
cat "$SP"/leg/*.txt "$SP/q1.txt" | grep -E 'run_ett_(dual|mixer)\.sh' | sed -E 's/[[:space:]]+$//' | sort -u > "$SP/legacy.txt"
export PY=$SP/fakebin/python
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"
  if [ "$which" = old ]; then cmd=${cmd//bash $RD/bash $SP/old/$RD}; cmd=${cmd//bash $RX/bash $SP/old/$RX}; fi
  ( export RES=$d/res LOG=$d/log; eval "$cmd 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9]{8}_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$n|$(head -1 "$d/runner.out" | cut -c1-90)|$a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
j=0; while read -r l; do j=$((j+1)); run "G$j" new "$l"; done < "$SP/q1.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" new "$l"; run "U$j" new "${l/ PATIENCE=2 VPE=1 / }"; done < "$SP/q2.txt"
# qa18 lines of the same cells (suite renamed) for k3
QONLY=$SP/q18g.txt STAGE=1 bash $FS/qa18_driver.sh >/dev/null && QONLY=$SP/q18.txt STAGE=2 bash $FS/qa18_driver.sh >/dev/null || exit 1
j=0; for p in X0 X1 X2 X3 X4; do j=$((j+1)); v=$p; case $p in X0) e="";; X1) e="PATIENCE=0";; X2) e="PATIENCE=abc";; X3) e="PATIENCE=-1";; X4) e="PATIENCE=02";; esac
  run "N${j}d" new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 $e SUITE=x bash $RD ETTh2 96 42"; run "N${j}x" new "COND=spkall_lif HWD=10 DROP=0.1 $e SUITE=x bash $RX ETTh2 96 42"; done
run N6d new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 PATIENCE=2.0 SUITE=x bash $RD ETTh2 96 42"; run N6x new "COND=spkall_lif HWD=10 DROP=0.1 PATIENCE=2.0 SUITE=x bash $RX ETTh2 96 42"
# kv: the value snippet of each runner on fake best / last csv files
mkdir -p "$SP/kv"
printf 'weights,mse,mae,val_loss_best,n,syn_energy_uJ,total_fft_uJ,total_direct_uJ,syops_firing_rate\nbest,0.1,0.2,0.3,7,1.5,2.5,3.5,0.4\n' > "$SP/kv/b.csv"
printf 'weights,mse,mae,val_loss_best,n,syn_energy_uJ,total_fft_uJ,total_direct_uJ,syops_firing_rate\nlast,0.11,0.21,0.3,7,1.6,2.6,3.6,0.41\n' > "$SP/kv/l.csv"
snip() { sed -n "/^VALS=\$(\$PY - \"\$CSV\" \"\$LCSV\"/,/^EOF\$/p" "$1" | sed '1d;$d'; }
for r in $RD $RX; do b=$(basename $r .sh)
  snip "$SP/old/$r" > "$SP/kv/$b.old.py"; snip "$r" > "$SP/kv/$b.new.py"
  "$RP" -I -B "$SP/kv/$b.old.py" "$SP/kv/b.csv" "$SP/kv/l.csv" > "$SP/kv/$b.old.out" 2>&1
  "$RP" -I -B "$SP/kv/$b.new.py" "$SP/kv/b.csv" "$SP/kv/l.csv" > "$SP/kv/$b.new.out" 2>&1
  "$RP" -I -B "$SP/kv/$b.new.py" "$SP/kv/b.csv" "$SP/kv/l.csv" energy > "$SP/kv/$b.newe.out" 2>&1
  grep -c 'PATIENCE:+ patience=\$PATIENCE} pe=\$PE sha=\$SHA dir=\$D"' $r > "$SP/kv/$b.echo"
  grep -c 'VALS=\$(\$PY - "\$CSV" "\$LCSV" \${PATIENCE:+energy} <<' $r > "$SP/kv/$b.call"
done
WS=$(cat "$SP"/run/*/log/*.stdout 2>/dev/null | grep -c '^ARGWS')
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" "$PWD" "$WS" <<'EOF'
import argparse, re, sys
sp, clsdir, fdir, nsmt, nws = sys.argv[1:6]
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
import summarize_qa20 as J
L, OUT, MSG = {}, {}, {}
for ln in open(f'{sp}/argv.txt'):
    t, n, m, a = ln.rstrip('\n').split('|', 3)
    L[t], OUT[t], MSG[t] = a, n, m
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
Q1, Q2, LG, Q18G, Q18 = rd('q1.txt'), rd('q2.txt'), rd('legacy.txt'), rd('q18g.txt'), rd('q18.txt')
fail, CNT = [], [0, 0]
def ok(n, c, m=''):
    if not c:
        print('FAIL ' + n + (f'  {m}' if m else ''))
        fail.append(n)
    else:
        print('PASS ' + n)
    CNT[0 if c else 1] += 1
def same(a, b):
    return type(a) is type(b) and a == b
class Bad(Exception):
    pass
def env(l):
    e = dict(x.split('=', 1) for x in l.split() if re.fullmatch(r'[A-Z]+=\S+', x))
    t = l.split()
    i = next(k for k, x in enumerate(t) if x.endswith('.sh'))
    return e, t[i], t[i + 1:]
def parse(a):
    """effective options of an argv: forecasting options (split_args) + config.py; unknown options and conflicting repeats fail"""
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    argv = t[i + 1:]
    old = sys.argv
    del CAP[:]
    try:
        sys.argv = ['x.py'] + argv
        fc = TF.split_args()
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
            req = [(a_, a_.required) for a_ in p._actions]
            try:
                for a_, _ in req:
                    a_.required = False
                val = getattr(_orig_pka(p, [x] + argv[k + 1:j])[0], act.dest)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            finally:
                for a_, r_ in req:
                    a_.required = r_
            if act.dest in seen and not same(seen[act.dest][1], val):
                raise Bad(f'{act.dest} given twice with different values ({seen[act.dest][0]} {seen[act.dest][1]}, {x} {val})')
            seen[act.dest] = (x, val)
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    for d_, (x_, v_) in seen.items():
        if d_ in ns and not same(ns[d_], v_):
            raise Bad(f'{d_}: effective {ns[d_]!r} != last given {x_} {v_!r}')
    return ns
def safe(a):
    try:
        return parse(a), None
    except Bad as e:
        return None, str(e)
COND = {('rd_pop_lif_memd', None): 'F8', ('rd_pop_lif_memd', '1'): 'F8y', ('spkall_lif', None): 'D8', ('spkall_lif', '1'): 'D8y'}
def cell_of(l):
    e, sc, args = env(l)
    name = COND.get((e.get('COND'), e.get('SYNC')))
    okenv = set(e) == {'COND', 'HWD', 'DROP', 'PATIENCE', 'VPE', 'SUITE'} | ({'SYNC'} if e.get('SYNC') else set()) \
        and (e['HWD'], e['DROP'], e['PATIENCE'], e['VPE'], e['SUITE']) == ('10', '0.1', '2', '1', J.SB)
    want_sc = 'run_ett_dual.sh' if e.get('COND') == 'rd_pop_lif_memd' else 'run_ett_mixer.sh'
    return name, args[0], args[1], args[2], okenv and sc.endswith(want_sc) and len(args) == 3
# model and common options (Codex AH P2-4), written by hand as the strings logargs.txt prints (str of the parsed value); copied from
# the smoke runs' logargs (qa20smoke 2026-12-17) except lr_warmup, whose '-' merges into the logargs dashes (parsed value -1.0 here)
MODEL = {'F8': dict(model='myModel', neo_neuron='pop_lif', neo_where='both', hippo_ssa='False', hippo_T='4', hippo_xattn='True',
                    hippo_xattn_mode='query', res_mode='iand', neo_res='ms', neuron_all='lif', pop_soma_init='0.5', neo_readout='memd'),
         'D8': dict(model='myModel', neo_neuron='sj_lif', neo_where='both', hippo_ssa='True', hippo_T='4', hippo_xattn='False',
                    hippo_xattn_mode='replace', res_mode='iand', neo_res='none', neuron_all='lif', pop_soma_init='None', neo_readout='spike')}
COMMON = dict(batch_size='64', lr='0.0005', scheduler='reduce', weight_decay='0.06', embed_dim='64', token_step='0',
              aux_alpha='0.0', prefix_len='0', lr_warmup='-1.0', patch_size='8', ssa_pe='0', wd_exclude_1d='1')
DSA = {'ETTh2': dict(num_heads='8', time_num_layers='1', mlp_ratios='0.5'), 'ETTm2': dict(num_heads='16', time_num_layers='2', mlp_ratios='1.0')}
def expect(name, ds, pl, s):
    w = dict(patience=2, val_per_epoch=1, step_loss=1 if name.endswith('y') else 0, head_wd=10.0, head_dropout=0.1, seq_len=96,
             patch_size=8, ssa_pe=0, wd_exclude_1d=1, epoch=J.EPOCHS[ds], data=ds, data_path=f'{ds}.csv', pred_len=int(pl), seed=int(s))
    return w
def model_bad(q, name, ds):
    return {k: (str(q.get(k, '<absent>')), v) for k, v in {**COMMON, **DSA[ds], **MODEL[name[:2]]}.items() if str(q.get(k, '<absent>')) != v}
ok('k1 judge logargs expectations agree with this checker (model and common)',
   all(MODEL['F8'][k] == v for k, v in J.LOGARGS_MODEL['rd_pop_lif_memd'].items())
   and all(MODEL['D8'][k] == v for k, v in J.LOGARGS_MODEL['spkall_lif'].items())
   and all(COMMON.get(k) == v for k, v in J.LOGARGS_COMMON.items())
   and all(DSA[d][k] == v for d in J.LOGARGS_DS for k, v in J.LOGARGS_DS[d].items()) and set(J.LOGARGS_DS) == set(DSA), '')
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/').replace(f'{sp}/old/', '<NSMT>/').replace(f'{nsmt}/', '<NSMT>/')
same_line = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: BASE runner = current runner (PATIENCE unset)', same_line(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: at least 700 distinct ETT lines (incl. qa18 147 and the 2 qa20 gates)', len(LG) >= 700, str(len(LG)))
ok('k0 the 2 qa20 gate lines are among the legacy lines', all(x in LG for x in Q1), str(Q1))
# ---- k2 stage 1
ok('k2 stage 1 = the 2 gates (F8y, D8y ETTh2 96 seed 42, qa18 settings)', Q1 == [
    f'COND=rd_pop_lif_memd HWD=10 DROP=0.1 SYNC=1 SUITE={J.GE} bash nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh ETTh2 96 42',
    f'COND=spkall_lif HWD=10 DROP=0.1 SYNC=1 SUITE={J.GE} bash nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh ETTh2 96 42'], str(Q1))
for j, l in enumerate(Q1, 1):
    g = l.replace(f'SUITE={J.GE}', 'SUITE=flif-v1-ett-qa18sync')
    ok(f'k2 gate {j} = a qa18 SY line of ETTh2 96 seed 42 (suite aside)', g in Q18, g)
# ---- k1 / k2 stage 2 / k3
ok('k2 stage 2: 80 lines', len(Q2) == 80, str(len(Q2)))
seen, names, PQ = {}, set(), {}
for j, l in enumerate(Q2, 1):
    name, ds, pl, s, envok = cell_of(l)
    ok(f'k2 Q{j} is one registered condition, the registered runner variables only', name is not None and envok, l)
    if name is None:
        continue
    q, eq = safe(L[f'Q{j}'])
    ok(f'k1 Q{j} parsed by the training parsers, no unknown option, no conflicting repeat', q is not None, f'{l} {eq or ""}')
    if q is None:
        continue
    w = expect(name, ds, pl, s)
    bad = {k: (q.get(k, '<absent>'), v) for k, v in w.items() if not same(q.get(k), v)}
    ok(f'k1 Q{j} effective options = registered ({name} {ds} {pl} {s})', not bad, f'{l} {bad}')
    mb = model_bad(q, name, ds)
    ok(f'k1 Q{j} model and common options = registered ({name})', not mb, f'{l} {mb}')
    key = (name, ds, pl, s)
    ok(f'k2 Q{j} not repeated', key not in seen, l)
    seen[key] = j
    ok(f'k2 Q{j} distinct stdout name', OUT[f'Q{j}'] not in names and OUT[f'Q{j}'] != 'NONE', OUT[f'Q{j}'])
    names.add(OUT[f'Q{j}'])
    u, eu = safe(L[f'U{j}'])
    if u is None:
        ok(f'k3 Q{j} unset form parses', False, eu)
        continue
    d = {k for k in set(q) | set(u) if not same(q.get(k), u.get(k))} - {'tag', 'log_dir'}
    ok(f'k3 Q{j} vs the same line without PATIENCE=2 VPE=1: only patience 10 -> 2 and val_per_epoch 4 -> 1',
       d == {'patience', 'val_per_epoch'} and (u['patience'], u['val_per_epoch'], q['patience'], q['val_per_epoch']) == (10, 4, 2, 1), str(d))
    on, un = OUT[f'Q{j}'], OUT[f'U{j}']
    ok(f'k3 Q{j} stdout name = unset name with _pat2 before _seed', on == un.replace(f'_seed{s}', f'_pat2_seed{s}', 1) and on != un, f'{on} {un}')
    ok(f'k3 Q{j} tag = unset tag with _pat2 on its first word', isinstance(q['tag'], list) and len(q['tag']) == len(u['tag']) == 2
       and q['tag'][0] == u['tag'][0] + '_pat2' and q['tag'][1:] == u['tag'][1:] == [f'seed{s}'], f"{q['tag']} {u['tag']}")
    # the unset form = the qa18 line of the cell (SY for F8y / D8y; the gate line form for F8 / D8), suite renamed
    ul = l.replace(' PATIENCE=2 VPE=1 ', ' ')
    if name.endswith('y'):   # qa18 has seeds 42 / 7 / 2026: seeds 123 / 1024 are compared in the form of the seed-42 line
        q18 = ul.replace(f'SUITE={J.SB}', 'SUITE=flif-v1-ett-qa18sync')
        if s in ('123', '1024'):
            q18 = re.sub(r' \d+$', ' 42', q18)
        ok(f'k3 Q{j} unset form = the qa18 SY line of the cell (seed 42 form for 123 / 1024)', q18 in Q18, q18)
    else:
        q18 = re.sub(r' (ETTh2|ETTm2) (96|720) (\d+)$', ' ETTh2 96 42', ul.replace(f'SUITE={J.SB}', 'SUITE=flif-v1-ett-qa18-repro'))
        ok(f'k3 Q{j} unset form has the qa18 gate line form', q18 in Q18G, q18)
want = {(n, ds, pl, s) for n in ('F8', 'F8y', 'D8', 'D8y') for ds in J.DSS for pl in J.PLS for s in J.SEEDS}
ok('k2 stage 2 queue = the registered table', set(seen) == want, f'{sorted(want - set(seen))[:3]} {sorted(set(seen) - want)[:3]}')
# ---- kn mutations of a real stage-2 line are rejected by k1
j0 = next(j for j, l in enumerate(Q2, 1) if 'SYNC=1 ' in l and 'COND=rd_pop_lif_memd ' in l and ' ETTh2 96 42' in l)
a1 = L[f'Q{j0}']
def rejected(a, key=('F8y', 'ETTh2', '96', '42')):
    q, e = safe(a)
    return q is None or any(not same(q.get(k), v) for k, v in expect(*key).items()) or bool(model_bad(q, key[0], key[1]))
ok('kn the unmutated F8y ETTh2 96 42 line passes', not rejected(a1), a1[:80])
j1 = next(j for j, l in enumerate(Q2, 1) if 'SYNC=' not in l and 'COND=spkall_lif ' in l and ' ETTh2 96 42' in l)
a2 = L[f'Q{j1}']
k2 = ('D8', 'ETTh2', '96', '42')
ok('kn the unmutated D8 ETTh2 96 42 line passes', not rejected(a2, k2), a2[:80])
for name, m in (('D8 --hippo_ssa removed', a2.replace(' --hippo_ssa ', ' ')), ('D8 --neuron_all sj_lif', a2.replace('--neuron_all lif', '--neuron_all sj_lif')),
                ('D8 --neo_neuron pop_lif added', a2 + ' --neo_neuron pop_lif'), ('D8 --hippo_xattn added', a2 + ' --hippo_xattn'),
                ('D8 -lr 0.001', a2.replace('-lr 0.0005', '-lr 0.001')), ('D8 --lr_warmup 3 added', a2 + ' --lr_warmup 3'),
                ('D8 -bs 32', a2.replace('-bs 64', '-bs 32')), ('D8 -nh 16 on ETTh2', a2.replace('-nh 8 ', '-nh 16 ')),
                ('D8 --time_layers 2 on ETTh2', a2.replace('--time_layers 1 ', '--time_layers 2 '))):
    ok(f'kn mutation {name} is rejected', m != a2 and rejected(m, k2), name)
j3 = next(j for j, l in enumerate(Q2, 1) if 'SYNC=' not in l and 'COND=rd_pop_lif_memd ' in l and ' ETTm2 720 42' in l)
a3 = L[f'Q{j3}']; k3_ = ('F8', 'ETTm2', '720', '42')
ok('kn the unmutated F8 ETTm2 720 42 line passes (16 heads, 2 time layers, mlp ratio 1)', not rejected(a3, k3_), a3[:80])
for name, m in (('F8 ETTm2 -nh 8', a3.replace('-nh 16 ', '-nh 8 ')), ('F8 ETTm2 --mlp_ratios 0.5', a3.replace('--mlp_ratios 1 ', '--mlp_ratios 0.5 '))):
    ok(f'kn mutation {name} is rejected', m != a3 and rejected(m, k3_), name)
for name, m in (('F8y --hippo_xattn removed', a1.replace(' --hippo_xattn ', ' ')), ('F8y --neo_readout spike', a1.replace('--neo_readout memd', '--neo_readout spike')),
                ('F8y --pop_soma_init 0.4', a1.replace('--pop_soma_init 0.5', '--pop_soma_init 0.4')),
                ('F8y --neo_res none', a1.replace('--neo_res ms', '--neo_res none')), ('F8y --res_mode ms added', a1 + ' --res_mode ms'),
                ('F8y -emb 32', a1.replace('-emb 64', '-emb 32')), ('F8y --hippo_xattn_mode cat', a1.replace('--hippo_xattn_mode query', '--hippo_xattn_mode cat'))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m), name)
for name, m in (('--patience 10', a1.replace('--patience 2 ', '--patience 10 ')), ('--val_per_epoch 4 added', a1 + ' --val_per_epoch 4'),
                ('--step_loss 0', a1.replace('--step_loss 1', '--step_loss 0')), ('-e 50', a1.replace(' -e 100 ', ' -e 50 ')),
                ('--head_wd 5', a1.replace('--head_wd 10', '--head_wd 5')), ('conflict --patience 2 then 3', a1 + ' --patience 3'),
                ('unknown option', a1 + ' --no_such_option 1'), ('--seed 7', a1.replace('--seed 42', '--seed 7')),
                ('--patch_size 16', a1.replace('--patch_size 8', '--patch_size 16'))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m), name)
ok('k1 no runner argument contains whitespace', nws == '0', nws)
# ---- kn runner refusals
for j in (2, 3, 4, 5, 6):
    for r in 'dx':
        t = f'N{j}{r}'
        ok(f'kn runner {r} refuses PATIENCE case {j}', L[t] == '' and MSG[t].startswith('PATIENCE: a positive integer'), MSG[t])
ok('kn PATIENCE unset still runs (fake python reached)', L['N1d'] != '' and L['N1x'] != '', '')
# ---- kv
for b in ('run_ett_dual', 'run_ett_mixer'):
    o = open(f'{sp}/kv/{b}.old.out').read(); n = open(f'{sp}/kv/{b}.new.out').read(); e = open(f'{sp}/kv/{b}.newe.out').read()
    ok(f'kv {b}: without PATIENCE the snippet output = BASE', o == n and o.startswith('mse=0.1 mae=0.2 ') and o.rstrip().endswith('last_mse=0.11 last_mae=0.21'), f'{o!r} {n!r}')
    ok(f'kv {b}: with PATIENCE the last-weight energy fields are appended', e.rstrip() == o.rstrip() +
       ' last_syn_energy_uJ=1.6 last_total_fft_uJ=2.6 last_total_direct_uJ=3.6 last_syops_firing_rate=0.41', repr(e))
    ok(f'kv {b}: RESULT echo has patience= right before pe= (once), the snippet call passes energy (once)',
       open(f'{sp}/kv/{b}.echo').read().strip() == '1' and open(f'{sp}/kv/{b}.call').read().strip() == '1', '')
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF

"""MODI 2026-11-30: checks of the 1-epoch smoke runs of the Neocortex controls (suites smoke-ctl-mitbih-20261130 / smoke-ctl-sleep-20261130).
Fail closed.
  - RESULT 2 per suite, SKIP 0: the _nml and _nshuf control of pop LIF (나) (MIT-BIH seed 42, Sleep-EDF fold 0)
  - logargs: neo_memoryless / neo_shuffle as the suffix says (the other one False), neo_neuron pop_lif, neo_readout memd, ssa_pe 0
  - run folder ends with the _nomem / _nshuf component, the stdout file exists and prints the token count (MIT-BIH 11, Sleep 16)
  - energy, macro-F1 and rho_neo finite
usage (classification folder): python check_ctl_smoke.py
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SU = {'mitbih': 'smoke-ctl-mitbih-20261130', 'sleep': 'smoke-ctl-sleep-20261130'}
NTOK = {'mitbih': 11, 'sleep': 16}
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main():
    for task, su in SU.items():
        raw = open(os.path.join(HERE, 'results', su, 'raw.txt')).read().splitlines()
        ok(f'{task}: no SKIP lines', not any(l.startswith('SKIP') for l in raw))
        rows = [kv(l) for l in raw if l.startswith('RESULT')]
        ok(f'{task}: 2 RESULT lines', len(rows) == 2 and {r['cond'].rsplit('_', 1)[1] for r in rows} == {'nml', 'nshuf'}, str(len(rows)))
        for r in rows:
            sfx = r['cond'].rsplit('_', 1)[1]
            tag = f"{task} {r['cond']}"
            la = logargs(r['dir'])
            want = {'neo_memoryless': str(sfx == 'nml'), 'neo_shuffle': str(sfx == 'nshuf'), 'neo_neuron': 'pop_lif', 'neo_readout': 'memd',
                    'ssa_pe': '0'}
            got = {k: la.get(k) for k in want}
            ok(f'{tag}: logargs', got == want, str(got))
            ok(f'{tag}: run folder component', ('_nomem_' if sfx == 'nml' else '_nshuf_') in os.path.basename(r['dir']), os.path.basename(r['dir']))
            so = [f for f in os.listdir(os.path.join(HERE, 'log', su)) if f.endswith('.stdout') and f'_{r["cond"]}_' in f]
            ok(f'{tag}: one stdout file', len(so) == 1, str(so))
            if len(so) == 1:
                txt = open(os.path.join(HERE, 'log', su, so[0])).read()
                nt = re.findall(r'tokens (\d+)', txt) if task == 'sleep' else re.findall(r'len of tokens in sequence >> (\d+)', txt)
                ok(f'{tag}: {NTOK[task]} tokens', bool(nt) and all(int(x) == NTOK[task] for x in nt), str(nt[:2]))
            f1 = r['f1'] if task == 'mitbih' else r['macro_f1']
            ok(f'{tag}: finite values', all(math.isfinite(float(x)) for x in (f1, r['syn_energy_uJ'], r['rho_neo'])))
            print(f"  info {tag}: macro-F1 {100 * float(f1):.2f}, energy {float(r['syn_energy_uJ']):.2f} uJ, rho_neo {float(r['rho_neo']):.4f}, "
                  f"time {r['time_s']} s")
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()

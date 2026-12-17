"""MODI 2026-12-17 (qa20): exploratory, not registered. Seed spread of test MSE per condition and cell, seeds 42 / 7 / 2026, protocol (b)
(last weights, this run) vs protocol (a) (best weights = the qa18 registered values). Relative spread = (max - min) / mean.
usage: python -I -B spread_qa20.py <forecasting dir of the run worktree>"""
import importlib.util
import os
import statistics
import sys
F = sys.argv[1]
N = {('rd_pop_lif_memd', False): 'F8', ('rd_pop_lif_memd', True): 'F8y', ('spkall_lif', False): 'D8', ('spkall_lif', True): 'D8y'}
B = {}
for ln in open(os.path.join(F, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')):
    if ln.startswith('RESULT '):
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        B[(N[(d['cond'], d.get('sync') == '1')], d['ds'], d['pl'], d['seed'])] = d
spec = importlib.util.spec_from_file_location('q18', os.path.join(F, 'summarize_qa18.py'))
Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
A = {}
CELLS = [(ds, pl) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720')]
for n in ('F8', 'D8'):
    for ds, pl in CELLS:
        r = Q.load_stored(f'{n}:{ds}:{pl}')
        for s in ('42', '7', '2026'):
            A[(n, ds, pl, s)] = r[s]
for ln in open(os.path.join(F, 'results', 'flif-v1-ett-qa18sync', 'raw.txt')):
    if ln.startswith('RESULT '):
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        A[(N[(d['cond'], True)], d['ds'], d['pl'], d['seed'])] = d
wa = wb = 0
for n in ('F8', 'F8y', 'D8', 'D8y'):
    row = []
    for ds, pl in CELLS:
        sa = [float(A[(n, ds, pl, s)]['mse']) for s in ('42', '7', '2026')]
        sb = [float(B[(n, ds, pl, s)]['last_mse']) for s in ('42', '7', '2026')]
        ra = (max(sa) - min(sa)) / statistics.mean(sa)
        rb = (max(sb) - min(sb)) / statistics.mean(sb)
        wb += rb > ra
        wa += ra > rb
        row.append(f'{ds} H{pl} (a) {100 * ra:.2f} % (b) {100 * rb:.2f} %')
    print(f'{n}: ' + '; '.join(row))
print(f'cells where (b) spread is larger: {wb} / 16; (a) larger: {wa} / 16')

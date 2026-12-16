import sys, runpy
sys.argv = ['x', sys.argv[1], sys.argv[2]]
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path(sys.argv[0] if False else __import__('os').path.join(__import__('os').path.dirname(__file__), 'recompute_qa18.py'), run_name='m')
arm, CELLS, SEEDS = g['arm'], g['CELLS'], g['SEEDS']
def R_(A, B, f):
    a, b = arm(A), arm(B); keys = [(d, p, s) for d, p in CELLS for s in SEEDS]
    if any(f not in a[k] or f not in b[k] for k in keys): return None
    r = [float(a[k][f]) / float(b[k][f]) - 1 for k in keys]
    return 100 * sum(r) / 12, sum(1 for x in r if x < 0), sum(1 for x in r if x > 0)
print('| comparison | R best-val % (lower/higher) | R last-epoch % (lower/higher) |')
print('|---|---|---|')
for name, A, B in [(f'T1 S{s}', f'F32s{s}', 'F8') for s in ('16','8','4','2','1')] + [(f'T2 S{s}', f'F32s{s}', f'D32s{s}') for s in ('16','8','4','2','1')] + [('SY S1', 'F8y', 'F8'), ('SY S2', 'D8y', 'D8')]:
    b = R_(A, B, 'mse'); l = R_(A, B, 'last_mse')
    fmt = lambda t: 'n/a' if t is None else f'{t[0]:+.3f} ({t[1]}/{t[2]})'
    print(f'| {name} | {fmt(b)} | {fmt(l)} |')

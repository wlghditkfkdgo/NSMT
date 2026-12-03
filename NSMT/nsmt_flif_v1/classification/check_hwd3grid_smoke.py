"""smoke for head_refit_grid.py: 6 runs (biggest feature size, default / explicit strides, P4, P48, a Spikformer(DE) pgrid run), time and
peak GPU memory; run from the classification folder: python <this> <out dir>"""
import json, os, sys
import torch
outd = sys.argv[1]
sys.path.insert(0, os.getcwd())
import head_refit_grid as G  # noqa: E402
import head_refit as HR  # noqa: E402
todo = G.runs()
want = [('pop_p32_s16', 'ETTh2', 96, 42), ('pop_p4_s2', 'ETTh2', 96, 42), ('pop_p12_s6', 'ETTh2', 96, 42), ('pop_p48_s48', 'ETTh2', 96, 42),
        ('sf_p32_s8', 'ETTm2', 96, 42), ('pop_p8_s2', 'ETTm2', 720, 42)]
for w in want:
    t = [x for x in todo if x[:4] == w][0]
    torch.cuda.reset_peak_memory_stats()
    r = HR.one(*t[:4], t[5])
    b3 = [x for x in r['l1_rows'] if x['beta'] == 3.0][0]
    r.update(group=w[0], suite=t[4])
    json.dump(r, open(os.path.join(outd, 'run_%s_%s_%d_%d.json' % w), 'w'), indent=1)
    print(w, 'feat', r['feat_dim'], 'head', ['%.6f' % v for v in r['head']['test']], 'logged', r['logged'], 'wd3', ['%.5f' % v for v in b3['test']],
          'time %.0fs' % r['time_s'], 'peak %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)

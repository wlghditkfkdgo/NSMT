"""Post-hoc descriptive (not registered, no verdict): validation (speaker 9, 827) trajectories, diag at the selected epoch,
and the P position-table norm read from the selected checkpoint. No test values are computed here.
usage: python -I -B traj_qa30.py <log root .../log/flif-v1-shd-qa30/SHD/261223>"""
import sys, os, glob, csv
import torch
ROOT = sys.argv[1]
SEEDS = ['42', '7', '2026', '123', '1024']; CONDS = ['F', 'M', 'S', 'P', 'L', 'D']
def run_dir(c, s):
    g = glob.glob(os.path.join(ROOT, f'261223+{c}_pe0+seed{s}+*', f'seed{s}_*'))
    assert len(g) == 1, (c, s, g); return g[0]
def rd(p):
    with open(p) as f: return list(csv.DictReader(f))
out = {}
print('cond seed | val max (first epoch) | val@49 | mean val 45-49 | train_ce@best | train_ce@49 | q_norm@best | silent neo emb / Mem0 / Mem1 @best')
for c in CONDS:
    for s in SEEDS:
        d = run_dir(c, s)
        bl = rd(os.path.join(d, 'log', 'best_log_0.csv')); assert [int(r['epoch']) for r in bl] == list(range(50))
        va = [float(r['val_acc']) for r in bl]; ce = [float(r['train_ce']) for r in bl]
        m = max(va); be = va.index(m)
        assert int(open(os.path.join(d, 'log', 'best_epoch.txt')).read().split()[0]) == be, (c, s)
        dg = {int(r['epoch']): r for r in rd(os.path.join(d, 'log', 'diag.csv'))}
        db = dg[be]
        sil = [db.get(k, '') for k in ('silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron', 'silent:time_block.Mem.1.lif.neuron')]
        row = dict(vmax=m, be=be, v49=va[49], vlast5=sum(va[45:]) / 5, ce_be=ce[be], ce49=ce[49], q=db.get('q_norm', ''), sil=sil)
        if c == 'P':
            sd = torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu')
            sd = sd.get('model', sd.get('state_dict', sd)) if isinstance(sd, dict) else sd
            ks = [k for k, v in sd.items() if hasattr(v, 'shape') and tuple(v.shape) == (100, 1, 1, 128)]
            assert len(ks) == 1, ks
            t = sd[ks[0]].double()
            row['pos_key'] = ks[0]; row['pos_fro'] = float(t.norm()); row['pos_tok_mean'] = float(t.reshape(100, -1).norm(dim=1).mean())
        out[(c, s)] = row
        print(f"{c} {s:>4} | {100*m:6.2f} ({be:2d}) | {100*va[49]:6.2f} | {100*row['vlast5']:6.2f} | {ce[be]:.4f} | {ce[49]:.4f} | {row['q']} | {' / '.join(sil)}"
              + (f" | pos table {row['pos_key']} fro {row['pos_fro']:.4f}, per-token mean {row['pos_tok_mean']:.4f}" if c == 'P' else ''))
print('\n5-seed means (validation %, descriptive)')
for c in CONDS:
    r = [out[(c, s)] for s in SEEDS]
    print(f"{c}: val max {sum(100*x['vmax'] for x in r)/5:.2f}, val@49 {sum(100*x['v49'] for x in r)/5:.2f}, mean 45-49 {sum(100*x['vlast5'] for x in r)/5:.2f}, "
          f"drop max->49 {sum(100*(x['vmax']-x['v49']) for x in r)/5:.2f}, train_ce@49 {sum(x['ce49'] for x in r)/5:.4f}, best epochs {[x['be'] for x in r]}")

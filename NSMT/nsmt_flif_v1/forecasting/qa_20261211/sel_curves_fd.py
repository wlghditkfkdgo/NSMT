import re, os, csv, sys, glob
R='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/'
W='/home/yschoi/CLS_spiking_transformer/wt-nsmt-nqu/NSMT/nsmt_flif_v1/forecasting/results/'
suites=[('F 96',R+'flif-v1-ett-hdrop0.1','rd_pop_lif_memd','96'),('D 96',R+'flif-v1-ett-hd01-wo96','spkall_lif','96'),
        ('F 336',R+'flif-v1-ett-hd01-full336','rd_pop_lif_memd','336'),('F 336',R+'flif-v1-ett-abl336b-full','rd_pop_lif_memd','336'),
        ('D 336',R+'flif-v1-ett-hd01-wo336','spkall_lif','336'),('D 336',R+'flif-v1-ett-abl336b-wo','spkall_lif','336')]
def kv(line):
    return dict(t.split('=',1) for t in line.split()[1:] if '=' in t)
rows=[]
for name,s,cond,seq in suites:
    for l in open(s+'/raw.txt'):
        if not l.startswith('RESULT'): continue
        d=kv(l.strip().split(' dir=')[0]); d['dir']=l.strip().split(' dir=')[1]
        if d.get('pl')!='720' or d.get('cond')!=cond or d.get('seq_len','96')!=seq: continue
        if d.get('hwd')!='10' or d.get('drop')!='0.1': continue
        rows.append((name,d))
print(len(rows))
import collections
agg=collections.defaultdict(list)
print('model ds seed | params_M lr | first_val best_val(ep:step) last_val | n_checks | train_ep0 train_last | test_sel test_last')
for name,d in sorted(rows,key=lambda r:(r[0],r[1]['ds'],int(r[1]['seed']))):
    vi=list(csv.DictReader(open(d['dir']+'/log/val_inner.csv')))
    bl=list(csv.DictReader(open(d['dir']+'/log/best_log_0.csv')))
    v=[float(x['val_loss']) for x in vi]
    ib=min(range(len(v)),key=lambda i:v[i])
    lr=re.search(r'lr\+([0-9.e-]+)',d['dir']).group(1)
    frac=(int(vi[ib]['epoch'])+int(vi[ib]['step'])/int(vi[ib]['steps_per_epoch']))
    print(name,d['ds'],d['seed'],'|',d['params_M'][:5],lr,'|',f"{v[0]:.4f} {v[ib]:.4f}({frac:.2f} ep) {v[-1]:.4f}",'|',len(v),'|',f"{float(bl[0]['train_loss']):.4f} {float(bl[-1]['train_loss']):.4f}",'|',d['mse'],d['last_mse'], '| steps/ep',vi[0]['steps_per_epoch'])
    agg[(name,d['ds'])].append((frac, v[0]/v[ib]-1, v[-1]/v[ib]-1, float(bl[0]['train_loss']), float(bl[-1]['train_loss']), float(d['mse']), float(d['last_mse']), max(v)/v[ib]-1))
print('\nmodel ds | mean best point (epochs) | first check above best % | last above best % | worst above best % | train L1 ep0 -> last | test sel -> last')
for k in sorted(agg):
    a=agg[k]; m=lambda i: sum(x[i] for x in a)/len(a)
    print(k[0],k[1],'|',f"{m(0):.2f} | {100*m(1):+.2f} | {100*m(2):+.2f} | {100*m(7):+.2f} | {m(3):.4f} -> {m(4):.4f} | {m(5):.4f} -> {m(6):.4f}  n={len(a)}")

# Post hoc (2026-12-11): input 336, H720 -- when the validation minimum falls vs the test MSE of the selected checkpoint.
import csv, collections, numpy as np
from scipy.stats import spearmanr
R='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/'
W='/home/yschoi/CLS_spiking_transformer/wt-nsmt-nqu/NSMT/nsmt_flif_v1/forecasting/results/'
suites=[('F',R+'flif-v1-ett-hd01-full336'),('F',R+'flif-v1-ett-abl336b-full'),('D',R+'flif-v1-ett-hd01-wo336'),('D',R+'flif-v1-ett-abl336b-wo'),('M',W+'flif-v1-ett-nml336'),('U',W+'flif-v1-ett-nqu336')]
rows=collections.defaultdict(list)
for name,s in suites:
    for l in open(s+'/raw.txt'):
        if not l.startswith('RESULT'): continue
        d=dict(t.split('=',1) for t in l.strip().split(' dir=')[0].split()[1:] if '=' in t); dr=l.strip().split(' dir=')[1]
        if d['pl']!='720' or d.get('seq_len')!='336' or d.get('hwd')!='10': continue
        vi=list(csv.DictReader(open(dr+'/log/val_inner.csv'))); v=[float(x['val_loss']) for x in vi]; ib=int(np.argmin(v))
        frac=int(vi[ib]['epoch'])+int(vi[ib]['step'])/int(vi[ib]['steps_per_epoch'])
        rows[d['ds']].append((name,int(d['seed']),frac,float(d['mse']),float(d['last_mse']),v[ib]))
for ds in ('ETTh1','ETTm1','ETTh2','ETTm2'):
    r=rows[ds]; fr=[x[2] for x in r]; te=[x[3] for x in r]; va=[x[5] for x in r]
    print(ds,len(r),'spearman(select time, test MSE)=%.2f p=%.3f'%spearmanr(fr,te),'| spearman(val best, test MSE)=%.2f p=%.3f'%spearmanr(va,te))
    early=[x[3] for x in r if x[2]<=1.0]; late=[x[3] for x in r if x[2]>1.0]
    print('   selected within 1 epoch: n=%d mean test %.4f | later: n=%d mean test %.4f | last-epoch mean %.4f'%(len(early),np.mean(early) if early else float('nan'),len(late),np.mean(late) if late else float('nan'),np.mean([x[4] for x in r])))
    for m in 'FMUD':
        rr=[x for x in r if x[0]==m]; o=lambda x:{42:0,7:1,2026:2}[x[1]]
        print('    ',m,'(seed 42 / 7 / 2026)',' '.join('%.2fep:%.4f'%(x[2],x[3]) for x in sorted(rr,key=o)), '| last', ' '.join('%.4f'%x[4] for x in sorted(rr,key=o)))

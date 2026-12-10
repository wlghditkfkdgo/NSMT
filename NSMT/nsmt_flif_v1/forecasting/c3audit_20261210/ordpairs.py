import re,statistics as st
R='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/'
rows={}
def load(suite,force=None):
    for line in open(R+suite+'/raw.txt'):
        if not line.startswith('RESULT'): continue
        d=dict(re.findall(r'(\S+?)=(\S+)',line))
        if d['ds'] not in ('ETTh1','ETTm1'): continue
        if int(d.get('seq_len','96'))!=96: continue
        c=d['cond']
        m={'rd_pop_lif_memd':'F','rd_pop_lif_memd_nml':'M','rd_pop_lif_memd_nshuf':'S','spkall_lif':'D'}[c]
        be=d['best_epoch_val_epochs'].split(':')
        key=(m,d['ds'],d['pl'],d['seed'])
        if key in rows: print('dup',key,suite)
        rows[key]=dict(mse=float(d['mse']),mae=float(d['mae']),val=float(d['val_loss_best']),be=int(be[0]),E=float(d['syn_energy_uJ']),suite=suite)
load('flif-v1-ett-hdrop0.1h96'); load('flif-v1-ett-hdrop0.1'); load('flif-v1-ett-ordctl'); load('flif-v1-ett-hd01-wo96')
print(len(rows))
from collections import Counter
print(Counter((k[0],k[2]) for k in rows))
seeds=['42','7','2026']
def cmp(a,b,dss=('ETTh1','ETTm1'),pls=('96','720'),fld='mse'):
    rs=[];low=0;A=[];B=[];Am=[];Bm=[]
    for ds in dss:
        for pl in pls:
            for s in seeds:
                x=rows.get((a,ds,pl,s));y=rows.get((b,ds,pl,s))
                if x is None or y is None: print('missing',a,b,ds,pl,s); continue
                rs.append(x[fld]/y[fld]-1); low+=x[fld]<y[fld]; A.append(x['mse']);B.append(y['mse']);Am.append(x['mae']);Bm.append(y['mae'])
    return 100*st.mean(rs),low,len(rs),st.mean(B)-st.mean(A),st.mean(Bm)-st.mean(Am)
for a,b in (('F','D'),('M','D'),('S','D'),('F','M'),('F','S'),('S','M')):
    for dss in (('ETTh1','ETTm1'),('ETTh1',),('ETTm1',)):
        r,low,n,mm,ma=cmp(a,b,dss)
        rv,lv,nv,_,_=cmp(a,b,dss,fld='val')
        print('%s-%s %-14s R=%+.2f%% lower %d/%d margin %+.5f/%+.5f | val R=%+.3f%% lower %d/%d'%(a,b,'/'.join(dss),r,low,n,mm,ma,rv,lv,nv))

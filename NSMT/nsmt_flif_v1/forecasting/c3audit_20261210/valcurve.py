import csv,glob,re,statistics as st,os
LOG='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/log/'
suites={('full',336):['flif-v1-ett-hd01-full336','flif-v1-ett-abl336b-full'],('wo',336):['flif-v1-ett-hd01-wo336','flif-v1-ett-abl336b-wo'],('full',96):['flif-v1-ett-hdrop0.1'],('wo',96):['flif-v1-ett-hd01-wo96']}
data={}
for (m,L),ss in suites.items():
    for s in ss:
        for f in glob.glob(LOG+s+'/*/p720/*/*/*/log/val_inner.csv'):
            ds=f.split(s+'/')[1].split('/')[0]
            seed=re.search(r'\+seed(\d+)\+',f).group(1)
            rows=list(csv.DictReader(open(f)))
            data[(m,L,ds,seed)]=[(int(r['epoch']),int(r['step']),float(r['val_mse']),float(r['val_loss'])) for r in rows]
print(len(data))
for L in (96,336):
  for k in (0,1,3,7):  # k-th validation point (0 = after 1/4 epoch)
    rs=[];low=0;n=0
    for ds in ('ETTh1','ETTh2','ETTm1','ETTm2'):
        for s in ('42','7','2026'):
            a=data.get(('full',L,ds,s));b=data.get(('wo',L,ds,s))
            if not a or not b or len(a)<=k or len(b)<=k: continue
            r=a[k][2]/b[k][2]-1; rs.append(100*r); low+=r<0; n+=1
    print('L=%d val point %d (epoch %.2f): val MSE R full/wo = %+.2f%% full lower %d/%d'%(L,k,(k+1)/4,st.mean(rs),low,n))
  # min val mse
  rs=[];low=0;n=0
  for ds in ('ETTh1','ETTh2','ETTm1','ETTm2'):
    for s in ('42','7','2026'):
        a=data.get(('full',L,ds,s));b=data.get(('wo',L,ds,s))
        if not a or not b: continue
        r=min(x[2] for x in a)/min(x[2] for x in b)-1; rs.append(100*r); low+=r<0;n+=1
  print('L=%d min val MSE R = %+.2f%% full lower %d/%d'%(L,st.mean(rs),low,n))

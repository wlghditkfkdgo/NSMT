import json, numpy as np, pandas as pd, glob, os
D='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/'
cands=glob.glob(D+'**/ETTh1.csv',recursive=True)[:1]+glob.glob(D+'**/ETTm1.csv',recursive=True)[:1]
print(cands)
for p,ntr in zip(cands,(12*30*24, 12*30*24*4)):
    df=pd.read_csv(p); x=df.iloc[:ntr,1:].values.astype(float)
    x=(x-x.mean(0))/x.std(0)
    name=os.path.basename(p)
    def acf(l): return np.mean([np.corrcoef(x[:-l,c],x[l:,c])[0,1] for c in range(x.shape[1])])
    print(name,'mean ACF over 7 variables at lag (steps):',{l:round(acf(l),3) for l in (4,8,12,16,24,48,96)})
    # token-level: patch 8 stride 4 inside a 96 window (replication pad 4): correlation of patch means d tokens apart, and
    # linear predictability R2 of token t-d (8 values) from token t (8 values), per variable, pooled
    from numpy.linalg import lstsq
    P,Sd=8,4
    res={}
    for d in (1,2,3,4,6):
        r2=[]
        for c in range(x.shape[1]):
            s=x[:,c]
            idx=np.arange(d*Sd, len(s)-P, 7)   # token starts
            A=np.stack([s[i:i+P] for i in idx]); B=np.stack([s[i-d*Sd:i-d*Sd+P] for i in idx])
            A1=np.c_[A,np.ones(len(A))]; w=lstsq(A1,B,rcond=None)[0]; pred=A1@w
            r2.append(1-((B-pred)**2).sum()/((B-B.mean(0))**2).sum())
        res[d]=round(float(np.mean(r2)),3)
    print(name,'R2 of token t-d from token t alone (global standardisation, linear):',res)

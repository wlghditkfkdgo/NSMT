import json,os,statistics as st,itertools,math
rows={tuple(k.split('|')):v for k,v in json.load(open(os.path.dirname(os.path.abspath(__file__))+'/rows.json')).items()}
seeds=['42','7','2026']
def rs(L,dss,fld='mse'):
    out=[]
    for ds in dss:
        for s in seeds:
            f=rows.get(('full',str(L),ds,s));w=rows.get(('wo',str(L),ds,s))
            if f and w: out.append(100*(f[fld]/w[fld]-1))
    return out
def signflip(x):
    n=len(x);obs=abs(sum(x));c=0;t=0
    for signs in itertools.product((1,-1),repeat=n):
        t+=1;c+= abs(sum(a*b for a,b in zip(signs,x)))>=obs-1e-12
    return c/t
def binom2(k,n):
    p=sum(math.comb(n,i) for i in range(n+1) if min(i,n-i)<=min(k,n-k))/2**n
    return min(1,p)
tq={5:2.571,11:2.201,2:4.303}
for L,dss,lab in ((96,['ETTh1','ETTh2','ETTm1','ETTm2'],'96 4ds'),(96,['ETTh1','ETTm1'],'96 h1m1'),(96,['ETTh2','ETTm2'],'96 h2m2'),(336,['ETTh1','ETTh2','ETTm1','ETTm2'],'336 4ds'),(336,['ETTh1','ETTm1'],'336 h1m1'),(336,['ETTh2','ETTm2'],'336 h2m2'),(720,['ETTh1','ETTm1'],'720 h1m1')):
    for fld in ('mse','mae'):
        x=rs(L,dss,fld); n=len(x); m=st.mean(x); sd=st.stdev(x); se=sd/math.sqrt(n)
        neg=sum(v<0 for v in x)
        print('%-9s %s n=%d mean r=%+.3f%% sd=%.3f 95%%CI(t)=[%+.2f,%+.2f] signflip p=%.3f  neg=%d sign-test p=%.3f'%(lab,fld,n,m,sd,m-tq[n-1]*se,m+tq[n-1]*se,signflip(x),neg,binom2(neg,n)))
# G(336): r336-r96 per pair 4ds
g=[a-b for a,b in zip(rs(336,['ETTh1','ETTh2','ETTm1','ETTm2']),rs(96,['ETTh1','ETTh2','ETTm1','ETTm2']))]
print('G336 4ds mean %+.3f sd %.3f CI [%+.2f,%+.2f] signflip p=%.3f neg %d/12'%(st.mean(g),st.stdev(g),st.mean(g)-2.201*st.stdev(g)/12**.5,st.mean(g)+2.201*st.stdev(g)/12**.5,signflip(g),sum(v<0 for v in g)))

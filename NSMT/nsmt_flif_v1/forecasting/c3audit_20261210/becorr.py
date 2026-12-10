import json,os,statistics as st
rows={tuple(k.split('|')):v for k,v in json.load(open(os.path.dirname(os.path.abspath(__file__))+'/rows.json')).items()}
def rank(x):
    s=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x)
    i=0
    while i<len(s):
        j=i
        while j+1<len(s) and x[s[j+1]]==x[s[i]]: j+=1
        for k in range(i,j+1): r[s[k]]=(i+j)/2
        i=j+1
    return r
def spearman(a,b):
    ra,rb=rank(a),rank(b); ma,mb=st.mean(ra),st.mean(rb)
    num=sum((x-ma)*(y-mb) for x,y in zip(ra,rb)); den=(sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb))**.5
    return num/den
pts=[]
for (m,L,ds,s),f in rows.items():
    if m!='full': continue
    w=rows.get(('wo',L,ds,s))
    if not w: continue
    pts.append((int(L),ds,s,100*(f['mse']/w['mse']-1),w['be']-f['be'],100*(f['val']/w['val']-1)))
pts.sort()
for p in pts: print('L=%d %s %s r_test=%+.2f%% dBE(wo-full)=%+d r_val=%+.2f%%'%p)
for sel,lab in ((lambda p:True,'all 30'),(lambda p:p[0]==336,'336'),(lambda p:p[0]!=720,'96+336')):
    q=[p for p in pts if sel(p)]
    print(lab,'n=%d spearman(r_test, dBE)=%+.2f  spearman(r_test,r_val)=%+.2f'%(len(q),spearman([p[3] for p in q],[p[4] for p in q]),spearman([p[3] for p in q],[p[5] for p in q])))
# mean r_test grouped by dBE>0 vs <=0
for L in (96,336,720):
    a=[p[3] for p in pts if p[0]==L and p[4]>0]; b=[p[3] for p in pts if p[0]==L and p[4]<=0]
    print(L,'wo trained longer: n=%d mean r=%s ; not: n=%d mean r=%s'%(len(a),('%+.2f'%st.mean(a)) if a else '-',len(b),('%+.2f'%st.mean(b)) if b else '-'))

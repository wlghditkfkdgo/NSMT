import json,os,statistics as st
rows={tuple(k.split('|')):v for k,v in json.load(open(os.path.dirname(os.path.abspath(__file__))+'/rows.json')).items()}
def get(m,L,ds,s): return rows.get((m,str(L),ds,s))
seeds=['42','7','2026']
def comp(L,dss,field,label):
    rs=[];low=0;n=0;fm=[];wm=[]
    for ds in dss:
        for s in seeds:
            f=get('full',L,ds,s);w=get('wo',L,ds,s)
            if f is None or w is None: continue
            r=f[field]/w[field]-1; rs.append(r); n+=1; low+= (f[field]<w[field]); fm.append(f[field]); wm.append(w[field])
    if not rs: return
    print('%-6s L=%d %-22s n=%d R=%+.3f%% full_lower=%d/%d full=%.5f wo=%.5f margin(wo-full)=%+.5f'%(field,L,label,n,100*st.mean(rs),low,n,st.mean(fm),st.mean(wm),st.mean(wm)-st.mean(fm)))
A=['ETTh1','ETTm1'];B=['ETTh2','ETTm2'];ALL=['ETTh1','ETTh2','ETTm1','ETTm2']
for L in (96,336,720):
    for dss,lab in ((ALL,'4ds'),(A,'h1m1'),(B,'h2m2'),(['ETTh1'],'ETTh1'),(['ETTm1'],'ETTm1'),(['ETTh2'],'ETTh2'),(['ETTm2'],'ETTm2')):
        for fld in ('mse','mae','val','last','lastmae','be'):
            if fld=='be':
                bf=[get('full',L,ds,s)['be'] for ds in dss for s in seeds if get('full',L,ds,s) and get('wo',L,ds,s)]
                bw=[get('wo',L,ds,s)['be'] for ds in dss for s in seeds if get('full',L,ds,s) and get('wo',L,ds,s)]
                if bf: print('be     L=%d %-22s full mean %.2f (zeros %d/%d) wo mean %.2f (zeros %d/%d)'%(L,lab,st.mean(bf),bf.count(0),len(bf),st.mean(bw),bw.count(0),len(bw)))
            else:
                comp(L,dss,fld,lab)
    print()

import re,sys,glob,os,statistics as st
R='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/'
suites={'full96':'flif-v1-ett-hdrop0.1','wo96':'flif-v1-ett-hd01-wo96','full336a':'flif-v1-ett-hd01-full336','wo336a':'flif-v1-ett-hd01-wo336','full720':'flif-v1-ett-hd01-full720','wo720':'flif-v1-ett-hd01-wo720','full336b':'flif-v1-ett-abl336b-full','wo336b':'flif-v1-ett-abl336b-wo'}
rows={}
for k,s in suites.items():
    for line in open(R+s+'/raw.txt'):
        if not line.startswith('RESULT'): continue
        d=dict(re.findall(r'(\S+?)=(\S+)',line))
        if d.get('pl')!='720': continue
        be=d['best_epoch_val_epochs'].split(':')
        m='full' if k.startswith('full') else 'wo'
        L=int(d.get('seq_len','96'))
        rows[(m,L,d['ds'],d['seed'])]=dict(mse=float(d['mse']),mae=float(d['mae']),val=float(d['val_loss_best']),be=int(be[0]),ep=int(be[2]),last=float(d['last_mse']),lastmae=float(d['last_mae']),rho=d.get('rho_neo'),params=d.get('params'),cond=d['cond'],seq=d.get('seq_len'))
import json
print(len(rows))
for key in sorted(rows):
    r=rows[key]
    print(key, 'mse %.4f mae %.4f val %.4f be %d ep %d last %.4f lastmae %.4f rho %s params %s seq %s cond %s'%(r['mse'],r['mae'],r['val'],r['be'],r['ep'],r['last'],r['lastmae'],r['rho'],r['params'],r['seq'],r['cond']))
json.dump({'|'.join(map(str,k)):v for k,v in rows.items()},open(os.path.dirname(os.path.abspath(__file__))+'/rows.json','w'))

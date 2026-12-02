import csv, re, sys
rows = []
for line in open(sys.argv[1]):
    if not line.startswith('RESULT'):
        continue
    kv = dict(re.findall(r'(\w+)=(\S+)', line))
    d = kv['dir']
    neo = {r['module']: float(r['rho']) for r in csv.DictReader(open(d + '/log/neuron_energy.csv')) if r['path'] == 'neo'}
    rows.append((kv['ds'], kv.get('dhtau', 'official'), kv.get('dhlr', '-'), neo['encoding_neo.layer'] * 100, neo['time_block.Mem.0'] * 100,
                 neo['time_block.Mem.1'] * 100, float(kv['rho_neo']) * 100, kv['best_epoch_val_epochs']))
rows.sort()
print('| data | tau init | DH weight lr | input layer % | layer 0 % | layer 1 % | rho_neo % | best epoch:val:epochs |')
print('|---|---|---|---|---|---|---|---|')
for r in rows:
    print(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} | {r[7]} |')

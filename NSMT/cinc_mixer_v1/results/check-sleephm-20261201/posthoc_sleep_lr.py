"""posthoc_sleep_lr.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 results entry §7, POST HOC, not a pre-registered decision):
apply the pre-registered Sleep D1 / D2 rules to the base at lr 0.003 (validation chose 0.001) from posthoc_order_base_lr0.003.json
and order_sfde.json (sfde selected lr 0.003), and print test macro-F1 of both base lr values from raw.txt."""
import json
rho = lambda f: {r['fold']: -r['d_pp'] for r in json.load(open(f))['runs']}
for name, f in (('base lr 0.001 (selected)', 'order_base.json'), ('base lr 0.003 (post hoc)', 'posthoc_order_base_lr0.003.json'),
                ('sfde lr 0.003 (selected)', 'order_sfde.json')):
    r = rho(f); v = [r[k] for k in '01234']
    print(f'{name}: rho ' + ' / '.join(f'{x:+.2f}' for x in v) + f' | mean {sum(v) / 5:+.3f} %p | folds drop {sum(x > 0 for x in v)} / 5 | '
          + ('order used' if sum(v) / 5 >= 1.0 and sum(x > 0 for x in v) >= 4 else 'no evidence'))
b, s = rho('posthoc_order_base_lr0.003.json'), rho('order_sfde.json')
d = [b[k] - s[k] for k in '01234']; m = sum(d) / 5
lab = ('SpkMixer depends more' if m >= 1 and sum(x > 0 for x in d) >= 4 else 'SF-de depends more' if m <= -1 and sum(x < 0 for x in d) >= 4
       else 'no difference')
print('D2 post hoc rho_base(lr 0.003) - rho_sfde: ' + ' / '.join(f'{x:+.2f}' for x in d) + f' | mean {m:+.3f} %p | larger '
      f'{sum(x > 0 for x in d)} / smaller {sum(x < 0 for x in d)} -> {lab}')
rows = [dict(kv.split('=', 1) for kv in l.split()[1:] if '=' in kv) for l in open('../flif-v1-sleep-spk/raw.txt') if l.startswith('RESULT ')]
for lr in ('0.001', '0.003'):
    v = [float(r['macro_f1']) * 100 for k in '01234' for r in rows if r['arm'] == 'base' and r['lr'] == lr and r['fold'] == k]
    assert len(v) == 5
    print(f'base lr {lr} test macro-F1 ' + ' / '.join(f'{x:.2f}' for x in v) + f' | mean {sum(v) / 5:.3f}')

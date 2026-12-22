"""Independent recomputation of the qa28 (X+ / E29) registered verdict.

Written by the coordinator from the registered text (log 2026-12-23 01:36, sections 6-7),
not from xplus_eval.py. Reads rows/row*.json, raw.txt, analytic.json; recomputes labels,
learned, verdict, reference readings, and scores the registered predictions.
"""
import json, os, re, sys, statistics as st

RES = sys.argv[1]
SEEDS = [42, 7, 2026, 123, 1024]


def rand_mean(p, key):
    vals = [p['rand%d' % i][key] for i in range(3)]
    if any(v is None for v in vals):
        return None
    return sum(vals) / 3.0


def label(p, n_diff, absv=False):
    nc = p['nc']; E = p['E']
    fG = nc['fG_abs'] if absv else nc['fG']
    fS = nc['fS_abs'] if absv else nc['fS']
    fGr = rand_mean(p, 'fG_abs' if absv else 'fG')
    nz = nc['n_zero_abs'] if absv else nc['n_zero']
    nGz = nc['nG_zero_abs'] if absv else nc['nG_zero']
    # no change: every delta, G, dm exactly zero
    # dm is defined on hetero-value events only (n_diff events = 2 x hetero pairs)
    if nz == E and nGz == E and nc['dm_zero'] == n_diff:
        return 'no change'
    r1 = fG >= 0.90 and (fG - fGr) >= 0.20 and fS >= 0.90
    conv = nc['conv']; convr = rand_mean(p, 'conv')
    hetero_pairs = n_diff / 2  # n_diff counts events (both directions)
    r2 = (p['n_conv_pairs'] >= 0.50 * hetero_pairs and conv is not None and convr is not None
          and conv >= 0.50 and (conv - convr) >= 0.20)
    if r1 and r2:
        return 'detected'
    if fG <= 0.10 and (E - nGz) >= 0.90 * E:
        return 'directed away'
    return 'not detected'


def main():
    rows = []
    for f in sorted(os.listdir(os.path.join(RES, 'rows'))):
        if f.endswith('.json'):
            rows.append(json.load(open(os.path.join(RES, 'rows', f))))
    assert len(rows) == 15, len(rows)
    keys = sorted((r['cond'], r['seed']) for r in rows)
    assert keys == sorted((c, s) for c in 'FLM' for s in SEEDS), keys
    # raw.txt RESULT lines
    raw = {}
    for line in open(os.path.join(RES, 'raw.txt')):
        if line.startswith('RESULT'):
            c = re.search(r"cond='(\w)'", line).group(1)
            s = int(re.search(r' seed=(\d+)', line).group(1))
            acc = float(re.search(r' acc=([0-9.e-]+)', line).group(1))
            pa = float(re.search(r' pair_acc=([0-9.e-]+)', line).group(1))
            assert (c, s) not in raw
            raw[(c, s)] = (acc, pa, line)
    assert len(raw) == 15
    out = {}
    mism = []
    for r in rows:
        k = (r['cond'], r['seed']); p = r['proto']
        a_raw, pa_raw, line = raw[k]
        if not (a_raw == r['acc'] and pa_raw == r['pair_acc']):
            mism.append(('raw', k))
        # pooled rand reproduces the stored pooled value
        for key in ('fG', 'fS', 'fG_abs', 'fS_abs'):
            m = rand_mean(p, key)
            if abs(m - p['rand'][key]) > 1e-12:
                mism.append(('pooled', k, key))
        learned = r['pair_acc'] >= 0.50 and r['acc'] >= 0.725
        lab = label(p, p['n_diff']); laba = label(p, p['n_diff'], True)
        if lab != r['label']: mism.append(('label', k, lab, r['label']))
        if laba != r['label_abs'].replace(' (abs)', ''): mism.append(('label_abs', k, laba, r['label_abs']))
        if learned != r['learned']: mism.append(('learned', k))
        out[k] = dict(learned=learned, label=lab, label_abs=laba, label_v1=r['label_v1'],
                      label_v2=r['label_v2'], acc=r['acc'], pair_acc=r['pair_acc'],
                      ceiling=r['cue_blind_ceiling'], n_diff=p['n_diff'],
                      n_conv=p['n_conv_pairs'],
                      fG=p['nc']['fG'], fGr=rand_mean(p, 'fG'), fS=p['nc']['fS'],
                      fSr=rand_mean(p, 'fS'), conv=p['nc']['conv'], convr=rand_mean(p, 'conv'),
                      fG_abs=p['nc']['fG_abs'], fGr_abs=rand_mean(p, 'fG_abs'),
                      joint3=p['nc']['joint3'], joint3r=p['rand']['joint3'],
                      f_new_up=p['nc']['f_new_up'], agreement=p['nc']['agreement'],
                      mean_d_new=p['nc']['mean_d_new'], mean_d_old=p['nc']['mean_d_old'],
                      mean_d_oth=p['nc']['mean_d_oth'], r=p['nc']['r'],
                      fG_head=p['nc']['fG_head'], boot_dfG=p['boot']['dfG'],
                      boot_dconv=p['boot']['dconv'], gates_pass=r['gates_pass'],
                      replay=r['gates']['replay_acc'], nc_dir_deg=p['err']['nc_dir_deg'],
                      nc_norm=p['err']['nc_norm'])
    F = [out[('F', s)] for s in SEEDS]
    k = sum(1 for o in F if o['learned'] and o['label'] == 'detected')
    n = sum(1 for o in F if o['learned'] and o['label_abs'] == 'detected')
    nl = sum(1 for o in F if o['learned'])
    if nl < 4:
        verdict = 'not verifiable on trained models'
    elif k >= 4:
        verdict = 'detected in %d/5 registered F seeds (learned and detected); abs %d/5' % (k, n)
    elif n >= 4:
        verdict = 'magnitude only (signed %d/5, abs %d/5)' % (k, n)
    else:
        verdict = 'learned but composite directional criterion not met (signed %d/5, abs %d/5)' % (k, n)
    struct_ok = all(out[(c, s)]['label'] == 'no change' for c in 'ML' for s in SEEDS)
    # F - L acc (pp), 5-seed rule
    d = [100 * (out[('F', s)]['acc'] - out[('L', s)]['acc']) for s in SEEDS]
    mean_d = sum(d) / 5
    same = sum(1 for x in d if (x > 0) == (mean_d > 0) and x != 0)
    rule = ('better' if mean_d > 0 else 'worse') if abs(mean_d) >= 0.5 and same >= 4 else 'no clear difference'
    dpa = [out[('F', s)]['pair_acc'] - out[('L', s)]['pair_acc'] for s in SEEDS]
    print('VERDICT', verdict, '| F learned %d/5 | M,L all no change:' % nl, struct_ok)
    print('F-L acc pp by seed', [round(x, 4) for x in d], 'mean %.4f' % mean_d, 'same-sign', same, '->', rule)
    print('F-L pair acc by seed', [round(x, 4) for x in dpa], 'mean %.4f' % (sum(dpa) / 5))
    print('MISMATCHES', mism if mism else 'none')
    hdr = 'cond seed learned label label_abs v1 v2 acc pair ceil n_diff n_conv fG fGr fS fSr conv convr fG_abs fGr_abs joint3 joint3r f_new_up agree'
    print(hdr)
    for c in 'FLM':
        for s in SEEDS:
            o = out[(c, s)]
            f = lambda x: 'None' if x is None else ('%.4f' % x)
            print(c, s, o['learned'], '|', o['label'], '|', o['label_abs'], '|', o['label_v1'], '|', o['label_v2'], '|',
                  f(o['acc']), f(o['pair_acc']), f(o['ceiling']), o['n_diff'], o['n_conv'],
                  f(o['fG']), f(o['fGr']), f(o['fS']), f(o['fSr']), f(o['conv']), f(o['convr']),
                  f(o['fG_abs']), f(o['fGr_abs']), f(o['joint3']), f(o['joint3r']), f(o['f_new_up']), f(o['agreement']))
    print('F extra (mean_d_new, mean_d_old, mean_d_oth, r, boot_dfG, boot_dconv, fG_head min/max, nc_dir_deg, nc_norm, gates, replay)')
    for s in SEEDS:
        o = out[('F', s)]
        print(s, '%.4g %.4g %.4g' % (o['mean_d_new'], o['mean_d_old'], o['mean_d_oth']), o['r'],
              o['boot_dfG'], o['boot_dconv'], '%.3f/%.3f' % (min(o['fG_head']), max(o['fG_head'])),
              o['nc_dir_deg'], o['nc_norm'], o['gates_pass'], o['replay'])
    # analytic references
    a = json.load(open(os.path.join(RES, 'analytic.json')))
    want = {'POS': 'detected', 'NEG_ROT': 'not detected', 'NEG_ROTP': 'not detected',
            'NEG_ANTI': 'directed away', 'NEG_BLIND': 'no change'}
    print('ANALYTIC data_seed', a['data_seed'], 'npairs', a['npairs'], 'protocol_valid', a['protocol_valid'])
    ok_all = True
    for ref, w in want.items():
        R = a['refs'][ref]
        p = R['proto'] if 'proto' in R else R
        lab = label(p, p['n_diff'])
        ok = lab == w
        ok_all &= ok
        acc = p.get('acc0', R.get('acc')); pa = R.get('pair_acc')
        print(ref, 'recomputed', lab, 'stored', R.get('label'), 'want', w, 'OK' if ok else 'FAIL',
              '| acc', acc, 'pair', pa, '| n_conv', p['n_conv_pairs'], '/ n_diff', p['n_diff'],
              '(%.3f of hetero pairs)' % (p['n_conv_pairs'] / (p['n_diff'] / 2)), '| fG nc %.3f rand %.3f' % (p['nc']['fG'], rand_mean(p, 'fG')))
    print('ANALYTIC all as expected (recomputed):', ok_all)


if __name__ == '__main__':
    main()

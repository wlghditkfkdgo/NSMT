"""MODI 2026-12-09: planted-answer test of probe_recall.readings() (K_mem / K_dyn rule and the memory horizon from lag 2).
usage (classification folder): python test_probe_readings.py"""
import sys

import order_eval_ordctl as OC
import order_eval_p32 as OE
import probe_recall as PR

KEYS = [(ds, pl, s) for ds, pl in OC.CELLS for s in OE.SEEDS]


def rows(fv, mv, fm):
    out = []
    for k in KEYS:
        for m, v in (('F', fv), ('M', mv)):
            r = {'model': m, 'ds': k[0], 'pl': k[1], 'seed': k[2],
                 'r2': {m: {str(d): v(d, k) for d in PR.LAGS}, 'input': {str(d): 0.1 for d in PR.LAGS}}}
            if m == 'F':
                r['r2']['Fmemoff'] = {str(d): fm(d, k) for d in PR.LAGS}
            out.append(r)
    return out


def main():
    fails = 0

    def chk(name, ok):
        nonlocal fails
        fails += not ok
        print(('PASS ' if ok else 'FAIL ') + name)

    res, hz, _ = PR.readings(rows(lambda d, k: 0.3 if 2 <= d <= 6 else (0.11 if d >= 8 else 0.05), lambda d, k: 0.2 if d < 8 else 0.1,
                                  lambda d, k: 0.2))
    chk('horizon 6; d = 1 negative ignored; d = 8 not shown', hz == 6 and res['1']['mem'] == 'not shown' and res['2']['mem'] == 'shown'
        and res['8']['mem'] == 'not shown')
    res, hz, _ = PR.readings(rows(lambda d, k: 0.4 if KEYS.index(k) < 9 else 0.15, lambda d, k: 0.2, lambda d, k: 0.2))
    chk('9 / 12 positive -> not shown, horizon 0', res['2']['mem'] == 'not shown' and hz == 0)
    res, hz, _ = PR.readings(rows(lambda d, k: 0.25, lambda d, k: 0.2, lambda d, k: 0.25))
    chk('boundary mean 0.05 shown; K_dyn 0 not shown; horizon 20', res['2']['mem'] == 'shown' and res['2']['dyn'] == 'not shown' and hz == 20)
    res, hz, _ = PR.readings(rows(lambda d, k: 0.249, lambda d, k: 0.2, lambda d, k: 0.2))
    chk('mean 0.049 not shown', res['2']['mem'] == 'not shown' and hz == 0)
    res, hz, _ = PR.readings(rows(lambda d, k: 0.3 if d in (2, 3, 6) else 0.2, lambda d, k: 0.2, lambda d, k: 0.2))
    chk('gap at d = 4 ends the horizon at 3', hz == 3)
    try:
        PR.readings(rows(lambda d, k: 0.25, lambda d, k: 0.2, lambda d, k: 0.2)[:-1])
        chk('missing row stops', False)
    except RuntimeError as e:
        chk('missing row stops', 'want 12' in str(e))
    print('ALL PASS' if fails == 0 else f'{fails} FAIL')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())

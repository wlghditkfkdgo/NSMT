"""Exchange rerun with the NSMT script's hyperparameters (2026-12-01, exp/f-lif-pop-v3): predicted early stopping, written BEFORE
the rerun. Training is bit-reproducible and the check k3 showed that the NSMT-only arguments (--keep_ratio 0.2 --alpha 0.9) leave
epoch 0 string-identical for all four arms, so a patience-3 run should be the stored patience-10 lr-5e-4 run (suite
flif-v1-fc-exchange) stopped earlier. From each stored run's per-epoch validation L1 (log/best_log_0.csv, 6 decimals) this script
replays the early-stopping rule of train_forecast.py (improve iff val < best; stop when 3 epochs in a row do not improve) and
predicts best epoch, best validation L1 and epochs run. A predicted best epoch equal to the stored run's best epoch means the same
checkpoint, so the rerun's test MSE / MAE should equal the stored ones exactly ('same checkpoint'); otherwise an earlier checkpoint.
Ties at 6 decimals are flagged 'ambiguous' (the code compares full-precision floats).
  --stage predict  writes predicted_stop.json (48 runs) and prints the table
  --stage check    compares the rerun's RESULT rows (suite flif-v1-fc-exchange-nsmt) with the prediction; report only, never stops
usage (from cinc_mixer_v1/): python -B results/check-exnsmt-20261201/predict_exnsmt.py --stage predict|check
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument('--stage', choices=['predict', 'check'], required=True)
a = ap.parse_args()
OLD = {'base': 'spkmx_lif_muxlin_iand_lr0.0005_L2', 'memoryless': 'spkmx_lif_muxlin_iand_lr0.0005_L2_tmoff',
       'sfde': 'spk_ssa_lr0.0005_L2_nalif', 'sfde_pe0': 'spk_ssa_lr0.0005_L2_nalif_pe0'}
PLS, SEEDS, PAT = ('96', '192', '336', '720'), ('42', '7', '2026'), 3
P = os.path.join(HERE, 'predicted_stop.json')


def rows(suite):
    return [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(C, 'results', suite, 'raw.txt')) if l.startswith('RESULT')]


if a.stage == 'predict':
    X = {(r['tag'], r['pl'], r['seed']): r for r in rows('flif-v1-fc-exchange')}
    out = []
    for arm, tag in OLD.items():
        for pl in PLS:
            for s in SEEDS:
                r = X[(tag, pl, s)]
                ep = list(csv.DictReader(open(os.path.join(r['dir'], 'log', 'best_log_0.csv'))))
                best, be, wait, amb, stop = float('inf'), -1, 0, False, None
                for e in ep:
                    v = float(e['val_loss'])
                    if v == best:
                        amb = True
                    if v < best:
                        best, be, wait = v, int(e['epoch']), 0
                    else:
                        wait += 1
                    if wait >= PAT:
                        stop = int(e['epoch'])
                        break
                ob, ov, oe = r['best_epoch_val_epochs'].split(':')
                if stop is None:                                    # the stored run ended (epoch limit) before 3 non-improvements
                    stop = int(ep[-1]['epoch'])
                out.append(dict(arm=arm, pl=pl, seed=s, old_tag=tag, pred_best_epoch=be, pred_best_val=best, pred_epochs=stop + 1,
                                old_best_epoch=int(ob), old_epochs=int(oe), old_mse=float(r['mse']), old_mae=float(r['mae']),
                                same_checkpoint=(be == int(ob)), ambiguous=amb))
    json.dump(out, open(P, 'w'), indent=1)
    for x in out:
        print(f'{x["arm"]:10s} H{x["pl"]:>3s} seed {x["seed"]:>4s}: predicted best epoch {x["pred_best_epoch"]:2d} (val {x["pred_best_val"]:.6f}), '
              f'{x["pred_epochs"]:2d} epochs | stored best {x["old_best_epoch"]:2d} of {x["old_epochs"]:2d} -> '
              f'{"same checkpoint" if x["same_checkpoint"] else "earlier checkpoint"}{" AMBIGUOUS" if x["ambiguous"] else ""}')
    n = sum(x['same_checkpoint'] for x in out)
    print(f'same checkpoint (test MSE / MAE should equal the stored run): {n} / {len(out)}; ambiguous ties: {sum(x["ambiguous"] for x in out)}')
    for arm in OLD:
        print(f'  {arm}: same {sum(x["same_checkpoint"] for x in out if x["arm"] == arm)} / 12')
else:
    pred = json.load(open(P))
    X = {(r['tag'], r['pl'], r['seed']): r for r in rows('flif-v1-fc-exchange-nsmt')}
    ok_stop = ok_same = n_same = 0
    for x in pred:
        r = X.get((x['old_tag'] + '_nsmt', x['pl'], x['seed']))
        if r is None:
            print(f'MISSING {x["arm"]} H{x["pl"]} seed {x["seed"]}')
            continue
        be, bv, ne = r['best_epoch_val_epochs'].split(':')
        m1 = int(be) == x['pred_best_epoch'] and int(ne) == x['pred_epochs'] and abs(float(bv) - x['pred_best_val']) <= 1e-6
        ok_stop += m1
        if x['same_checkpoint']:
            n_same += 1
            m2 = float(r['mse']) == x['old_mse'] and float(r['mae']) == x['old_mae']
            ok_same += m2
        else:
            m2 = None
        print(f'{x["arm"]:10s} H{x["pl"]:>3s} seed {x["seed"]:>4s}: rerun {be}:{bv}:{ne} vs predicted {x["pred_best_epoch"]}:{x["pred_best_val"]:.6f}:{x["pred_epochs"]} '
              f'{"MATCH" if m1 else "DIFF"}' + ('' if m2 is None else f' | test MSE / MAE = stored: {"yes" if m2 else "NO"}'))
    print(f'stopping predicted exactly: {ok_stop} / {len(pred)}; same-checkpoint runs with identical test MSE / MAE: {ok_same} / {n_same}')

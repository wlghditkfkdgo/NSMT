"""MODI 2026-12-21 (qa21 / E23; Codex AJ plan audit P2-3): independent re-evaluation of a finished qa21 AD run. Nothing trained.

A fresh process builds the model exactly as train_ad.py main() does (same argv as the run, read from the runner through a capturing
python; --log_dir replaced by a scratch folder), loads model_state/<last|best>+model.pt of the run, sets best_epoch / val_mse_best /
epochs_run from the run's log/best_epoch.txt and calls train_ad.final_test (the 'last' test without the test-time Neocortex variants, as
in the run; the 'best' test with them when the run had --reliance 1). Every column of the new final+result.csv is compared with the
run's log/last/final+result.csv or log/final+result.csv. In the run the last test comes first after training and the best test
second (after loading best+model.pt), so equality checks (i) that the saved last weights reproduce the in-memory last test and (ii)
that the best test is not affected by the last test run before it in the same process.

usage (from nsmt_flif_v1/classification/, as the runner): CUDA_VISIBLE_DEVICES=<g> python -I -B reeval_ad_qa21.py <run dir> <last|best>
       <out dir> <argv file>   (argv file: one line, the run's train_ad.py arguments)
"""
import csv
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    run, w, out, argf = sys.argv[1:5]
    if w not in ('last', 'best'):
        raise SystemExit('weights: last or best')
    if os.path.exists(out):
        raise SystemExit(f'{out} exists')
    argv = shlex.split(open(argf).read().strip())
    i = argv.index('--log_dir')
    argv[i + 1] = os.path.join(out, 'cfg')                     # the Config run folder goes to scratch, not to the run's log
    sys.argv = ['train_ad.py'] + argv
    import torch
    from torch.utils.data import DataLoader
    from spikingjelly.clock_driven import functional
    import train_ad as T
    fc = T.split_args()
    cfg = T.parse_arguments()
    args = T.Config(); args.set_args(cfg)
    for k, v in vars(fc).items():
        setattr(args, k, v)
    args.num_classes, args.num_channels = 1, 1
    T.set_random_seed(args.seed)
    da = T.data_args(args, fc)
    train_set, _ = T.data_provider(da, 'train')
    _, test_dl = T.data_provider(da, 'test')
    train_score_dl = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=fc.num_workers, drop_last=False)
    model = T.Forecaster(T.LOAD_MODEL[args.model](args, True), args.embed_dim, args.seq_len, bias=args.bias,
                         seq_len=args.seq_len, head_dropout=fc.head_dropout).to(args.device)
    functional.reset_net(model)
    model.load_state_dict(torch.load(os.path.join(run, 'model_state', f'{w}+model.pt'), map_location=args.device))
    b, v, e = open(os.path.join(run, 'log', 'best_epoch.txt')).read().split()
    args.best_epoch, args.best_val_loss, args.epochs_run = int(b), float(v), int(e)
    T.final_test(args, fc, model, train_score_dl, test_dl, os.path.join(out, 'test'), weights=w,
                 reliance=0 if w == 'last' else None)
    ref = os.path.join(run, 'log', 'last' if w == 'last' else '', 'final+result.csv')
    a = list(csv.reader(open(ref)))
    n = list(csv.reader(open(os.path.join(out, 'test', 'final+result.csv'))))
    diff = [(h, x, y) for h, x, y in zip(a[0], a[1], n[1]) if x != y] if a[0] == n[0] else [('header', a[0], n[0])]
    print(f'REEVAL {w} {run}: {len(a[0])} columns, {len(diff)} differ' + ''.join(f'\n  {h}: run {x} vs re-eval {y}' for h, x, y in diff))
    return 1 if diff else 0


if __name__ == '__main__':
    sys.exit(main())

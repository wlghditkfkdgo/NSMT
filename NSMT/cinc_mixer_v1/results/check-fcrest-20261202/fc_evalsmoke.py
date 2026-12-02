"""(copied 12-02 from the scratchpad into check-fcrest-20261202) eval-path smoke (no training kept): untrained model -> one validation pass (timed) + train_forecast.final_test on the test split."""
import os, sys, time
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fc_timing.py')).read().split("torch.cuda.reset_peak_memory_stats()")[0])
_, val_dl = tf.data_provider(tf.data_args(args, fc), 'val')
_, test_dl = tf.data_provider(tf.data_args(args, fc), 'test')
torch.cuda.reset_peak_memory_stats()
t = time.time(); v = tf.evaluate(model, val_dl, H, args.device); tv = time.time() - t
t = time.time(); m = tf.final_test(args, model, test_dl, os.path.join(LOGD, f'smoke_{DS}_{PL}'), H, 'smoke'); tt = time.time() - t
print(f'{DS} H{PL}: val pass {tv / 60:.1f} min ({len(val_dl)} batches), final_test {tt / 60:.1f} min ({len(test_dl)} batches), '
      f'test mse {m["mse"]:.4f}, peak mem {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB', flush=True)

"""Original settings of the five DNN baselines for reconstruction anomaly detection (2026-11-29, exp/f-lif-pop-v3; user 11-29:
"각 모델을 튜닝할 필요는 없어. 원 논문에서 명시하고 있는 setting 값을 그대로 유지하자").
Where the values come from (TSLib commit 2665a31, the code the cited tables were produced with):
  * The papers do not list per-model AD settings. TimesNet (ICLR 2023) App.: "All the baselines that we reproduced are implemented
    based on configurations of the original paper or official code" (TSLib); One Fits All cites its baselines from TimesNet and
    gives no PatchTST AD setting. So the concrete values are TSLib's run.py defaults + its scripts/anomaly_detection/<DS>/<Model>.sh.
  * A script exists for 6 of the 15 (dataset, model) cells: MSL Autoformer / ETSformer / FEDformer / Informer, SMAP Autoformer,
    PSM Autoformer. The other 9 cells (SMAP / PSM ETSformer, FEDformer, Informer; PatchTST everywhere) have no script; they get the
    values every Transformer-family script of that dataset uses (d_model 128, d_ff 128, e_layers 3, batch 128, anomaly ratio 1,
    epochs MSL 10 / SMAP 3 / PSM 3; identical in Autoformer.sh and Transformer.sh of each dataset) plus the model's own extra keys
    from its MSL script (ETSformer: pred_len 100, d_layers 3, needed by its e_layers == d_layers assertion). PatchTST keeps the
    model-file defaults patch_len 16, stride 8.
check_dnn_copy.py compares RUN_DEFAULTS with the AST of run.py and every scripted cell with its .sh file.
Training values used by cinc_mixer_v1/train_ad.py (learning_rate, batch_size, train_epochs, patience, anomaly_ratio, seq_len) are
checked against these by check_training() before a DNN run starts (fails closed).
"""
from types import SimpleNamespace

TSLIB_REPO = 'https://github.com/thuml/Time-Series-Library'
TSLIB_COMMIT = '2665a3143dae12d1cbcc31ddd396bbff48773bce'
MODEL_NAMES = ('ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer')
DATASETS = ('MSL', 'SMAP', 'PSM')

# argparse defaults of run.py at TSLIB_COMMIT (checked against its AST by check_dnn_copy.py)
RUN_DEFAULTS = {
    'task_name': 'long_term_forecast', 'is_training': 1, 'model_id': 'test', 'model': 'Autoformer', 'data': 'ETTm1',
    'root_path': './data/ETT/', 'data_path': 'ETTh1.csv', 'features': 'M', 'target': 'OT', 'freq': 'h',
    'checkpoints': './checkpoints/', 'seq_len': 96, 'label_len': 48, 'pred_len': 96, 'seasonal_patterns': 'Monthly',
    'mask_rate': 0.25, 'anomaly_ratio': 0.25, 'top_k': 5, 'num_kernels': 6, 'enc_in': 7, 'dec_in': 7, 'c_out': 7,
    'd_model': 512, 'n_heads': 8, 'e_layers': 2, 'd_layers': 1, 'd_ff': 2048, 'moving_avg': 25, 'factor': 1, 'distil': True,
    'dropout': 0.1, 'embed': 'timeF', 'activation': 'gelu', 'output_attention': False, 'num_workers': 10, 'itr': 1,
    'train_epochs': 10, 'batch_size': 32, 'patience': 3, 'learning_rate': 0.0001, 'des': 'test', 'loss': 'MSE',
    'lradj': 'type1', 'use_amp': False, 'use_gpu': True, 'gpu': 0, 'use_multi_gpu': False, 'devices': '0,1,2,3',
    'p_hidden_dims': [128, 128], 'p_hidden_layers': 2}

# the keys every Transformer-family AD script of TSLib sets (scripts/anomaly_detection/<DS>/{Autoformer,Transformer,...}.sh)
COMMON = dict(task_name='anomaly_detection', is_training=1, features='M', seq_len=100, pred_len=0, d_model=128, d_ff=128,
              e_layers=3, anomaly_ratio=1, batch_size=128)
DATASET = {'MSL': dict(enc_in=55, c_out=55, train_epochs=10),
           'SMAP': dict(enc_in=25, c_out=25, train_epochs=3),
           'PSM': dict(enc_in=25, c_out=25, train_epochs=3)}
MODEL_EXTRA = {'ETSformer': dict(pred_len=100, d_layers=3)}                 # scripts/anomaly_detection/MSL/ETSformer.sh
SCRIPTED = {('MSL', 'Autoformer'), ('MSL', 'ETSformer'), ('MSL', 'FEDformer'), ('MSL', 'Informer'), ('SMAP', 'Autoformer'),
            ('PSM', 'Autoformer')}


def configs(model, ds):
    """the TSLib `args` namespace run.py would build for this (model, dataset)."""
    if model not in MODEL_NAMES or ds not in DATASETS:
        raise ValueError(f'unknown model / dataset {model} / {ds}')
    c = dict(RUN_DEFAULTS)
    c.update(COMMON)
    c.update(DATASET[ds])
    c.update(MODEL_EXTRA.get(model, {}))
    c.update(model=model, data=ds, model_id=ds, root_path=f'./dataset/{ds}')
    return SimpleNamespace(**c)


def source(model, ds):
    if (ds, model) in SCRIPTED:
        return f'TSLib scripts/anomaly_detection/{ds}/{model}.sh'
    extra = ' + MSL/ETSformer.sh extra keys' if model in MODEL_EXTRA else ''
    return f'no TSLib script: the {ds} Transformer-family script values{extra}'


def check_training(model, ds, lr, batch_size, epochs, patience, anomaly_ratio, seq_len, weight_decay):
    """fail closed if the training values of a run differ from the original setting (Adam = AdamW with weight decay 0)."""
    c = configs(model, ds)
    want = dict(lr=c.learning_rate, batch_size=c.batch_size, epochs=c.train_epochs, patience=c.patience,
                anomaly_ratio=float(c.anomaly_ratio), seq_len=c.seq_len, weight_decay=0.0)
    got = dict(lr=lr, batch_size=batch_size, epochs=epochs, patience=patience, anomaly_ratio=float(anomaly_ratio), seq_len=seq_len,
               weight_decay=float(weight_decay))
    bad = {k: (got[k], want[k]) for k in want if (abs(got[k] - want[k]) > 1e-12 if isinstance(want[k], float) else got[k] != want[k])}
    if bad:
        raise SystemExit(f'STOP: {model} {ds} training values differ from the original setting (got, want): {bad}')
    return c

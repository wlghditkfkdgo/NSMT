# DNN_baseline: TSLib AD baselines in the SpkMixer pipeline

Added 2026-11-29 on `exp/f-lif-pop-v3` (log: `docs/PROJECT_LOG.md`, entry "DNN baselines in our AD pipeline").

The user's request (2026-11-29): put the five DNN rows of the AD table into this folder. Copy only the model implementation files
from GitHub and adapt them to our environment. Then train and evaluate them with the code our model uses, and compare AUC. Keep
the settings of the original papers, with no tuning.

## What is here

| path | content |
|---|---|
| `models/{ETSformer,PatchTST,Informer,Autoformer,FEDformer}.py` | TSLib model files, unchanged except for the import lines |
| `layers/*.py`, `utils/masking.py` | the TSLib layer files these models import, unchanged except for the import lines |
| `LICENSE_TSLib` | TSLib's MIT licence |
| `MANIFEST.json` | md5 of every original and copy, and every changed line |
| `vendor_tslib.py` | makes the copy from a TSLib checkout (refuses any other commit) |
| `settings.py` | the original settings per (model, dataset), with their sources |
| `__init__.py` | `DNNReconstructor(name, ds, n_channels)` calls `Model(configs)` as `model(x, None, None, None)` |
| `check_dnn_copy.py` | the checks below |

## Source

- Repository: https://github.com/thuml/Time-Series-Library, commit `2665a3143dae12d1cbcc31ddd396bbff48773bce` (2023-03-31).
- Why this commit: it is the last commit before the TimesNet arXiv version (2023-04-12), whose Table 15 we cite for ETSformer,
  Informer, Autoformer and FEDformer. It also predates TSLib's 2024-06-03 change of the PatchTST normalisation, so it is the
  code generation behind One Fits All Table 27, which we cite for PatchTST.
- The only edit: `from layers.X` became `from ..layers.X`, and `from utils.masking` became `from ..utils.masking` (17 lines).
  The reason is that `cinc_mixer_v1/` has its own top-level `layers.py` and `utils.py`.

## Settings

The papers do not list per-model AD settings. The values below therefore come from TSLib `run.py` and its anomaly-detection scripts.
- TSLib has a script for 6 of the 15 cells: MSL Autoformer, ETSformer, FEDformer and Informer; SMAP Autoformer; PSM Autoformer.
- The other 9 cells use the values that every Transformer-family script of the same dataset uses. The summary row is: d_model 128,
  d_ff 128, e_layers 3, batch 128, lr 1e-4, anomaly ratio 1, window 100, 10 epochs on MSL and 3 on SMAP and PSM, patience 3.
- ETSformer also takes pred_len 100 and d_layers 3 from `MSL/ETSformer.sh`.
- PatchTST keeps its model-file defaults: patch 16, stride 8.

## Training and evaluation

`cinc_mixer_v1/train_ad.py --dnn <name>`, run through `cinc_mixer_v1/scripts/run_ad_dnn.sh`.

Same as our model:
- loaders: TSLib-style, with validation on the last 20 % of the training file
- AdamW with weight decay 0, which equals TSLib's Adam
- ReduceLROnPlateau
- early stopping on the validation MSE
- testing with the best-validation weights
- the same scores, threshold (top 1 % of train + test scores) and metrics

Differences from TSLib's own `exp_anomaly_detection` at this commit:

| item | TSLib at this commit | our pipeline |
|---|---|---|
| validation data | the test set | the last 20 % of the training file |
| learning rate | halved every epoch (`lradj type1`) | ReduceLROnPlateau |
| incomplete last batch | dropped (`drop_last`) | kept |
| seed | 2021 | 42 / 7 / 2026 |

Normalisation: each model keeps its own. PatchTST normalises the window inside its `anomaly_detection`; the other four do not.
Nothing is added outside the model.

Energy is syops over the test loader, as for our rows. syops counts module operations only. The attention and
auto-correlation products, the FFTs and the series decomposition are not counted, so the DNN energy is a lower bound.

## Checks (`check_dnn_copy.py`, results in `cinc_mixer_v1/results/check-addnn-20261129/`)

- c1: every copied file is byte-identical to the original apart from the import lines listed in the manifest.
- c2: `settings.RUN_DEFAULTS` equals the argparse defaults of `run.py`.
- c3: in all 15 cells, `configs()` equals what TSLib's own parser builds from the cell's script, or from the dataset's pattern
  where there is no script.
- c4: in all 15 cells, with the same seed, the parameters and the eval- and train-mode outputs are bit-identical to the original
  model imported from the checkout.

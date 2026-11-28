# AD normalisation in published code (2026-11-29 03:56 KST, exp/f-lif-pop-v3; code reading only, no training)

Question (user, 11-29): is the per-window normalisation of our AD Reconstructor (`ad_wrap.Reconstructor.norm`, mode `window`)
the usual practice? Answered from the public GitHub code, read at the commits below (raw files, not executed).

Our modes: `window` = per input window (100 steps) and per channel, subtract the mean and divide by the std (no learned
parameters, both detached), add them back on the output; `mean` = subtract the mean only; `none` = nothing. Before that,
the TSLib loader standardises the whole dataset with a StandardScaler fit on the training file (always on).

## A. Per-window normalisation inside the model

| code (commit) | model | per-window normalisation in AD | de-normalised output |
|---|---|---|---|
| thuml/Time-Series-Library 4e938a17 | TimesNet, PatchTST, iTransformer, Nonstationary_Transformer, FiLM, MSGNet | yes: mean / std over the window ("Normalization from Non-stationary Transformer"), same code as ours | yes |
| same | TimeMixer | yes: RevIN with learned affine (Normalize, affine=True, use_norm default 1) | yes |
| same | Informer, Autoformer, FEDformer, ETSformer, Transformer, Reformer, Pyraformer, DLinear, LightTS, MICN, Crossformer, SegRNN, KANAD | **no** (dataset standardisation only) | - |
| same, oldest version of each file (e08ddc00 / c4439e75, 2023-02) | Informer, Autoformer, FEDformer, ETSformer: no; TimesNet: yes | same as today | |
| DAMO-DI-ML/NeurIPS2023-One-Fits-All 9f3875db | GPT4TS (OFA) | yes, but per 25-step segment (the whole-window version is commented out) | yes |
| decisionintelligence/CATCH 3647c69b | CATCH | yes: RevIN, affine 0, subtract_last 0 (= ours) | yes |
| DAMO-DI-ML/KDD2023-DCdetector 9d107cae | DCdetector | yes: RevIN created in forward (affine weights fixed 1 / 0) | no (not a reconstruction model) |
| thuml/Anomaly-Transformer b0ee470c | Anomaly Transformer | **no** | - |
| gunny97/MEMTO 5a328710 | MEMTO | **no** | - |
| imperial-qore/TranAD 7ffb98d0 | TranAD | **no** | - |
| NetManAIOps/OmniAnomaly 7fb0e0ac, manigalati/usad e25af45c | OmniAnomaly, USAD | **no** | - |
| this repo origin/main 191f366c6, anomaly_detection/model.py | NSMT (AD) | yes, same code as ours | yes |

Mean-only (our `mean`) was not found in any of these files.

## B. Dataset-level scaling (before windows)

| code | scaling |
|---|---|
| TSLib, Anomaly Transformer, DCdetector, MEMTO, CATCH, NSMT | StandardScaler fit on the training data, applied to train and test (PSM: nan_to_num first) |
| TranAD (SMAP / MSL) | per-channel min-max fit on train, applied to test |
| USAD | MinMaxScaler fit on the normal (training) data, applied to the attack (test) data |
| OmniAnomaly | MinMaxScaler fit separately on train and on test |

## Reading

- Per-window normalisation is common in the TSLib-family AD code and in recent models, but it is not universal: 4 of the 5
  DNN rows we compare against (Informer, Autoformer, FEDformer, ETSformer; NSMT Table 9 / TimesNet table) ran without it
  in TSLib, from the first version of the files. Only PatchTST used it. The dedicated AD models Anomaly Transformer, MEMTO,
  TranAD, OmniAnomaly and USAD do not use it.
- So `none` (stage-1 choice for SMAP / PSM) is the setting of Anomaly Transformer and of most of our DNN rows; `window`
  (kept for MSL) is the setting of TimesNet / PatchTST / NSMT.
- Not checked: whether the published numbers were produced by exactly these file versions (only the oldest TSLib commit of
  five files was read), other AD repositories, and any paper text.

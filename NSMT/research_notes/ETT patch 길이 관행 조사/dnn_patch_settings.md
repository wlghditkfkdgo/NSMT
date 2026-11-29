# Patch length / stride settings of non-spiking patch-based forecasters on ETT (focus: ETTh2 / ETTm2, input 96)

Researched 2026-11-29. Method: shallow clones of each official GitHub repo (commit hashes below), grep of the actual run scripts and model code; arXiv PDFs converted with `pdftotext` and searched; two figures (PatchTST Fig. 4, PITS Fig. I.1) inspected as rendered page images. OpenReview is blocked from this server (HTTP 403), so the Crossformer paper itself was not read.

Conventions used below:
- **L** = input (look-back) length, **P** = patch / segment length, **S** = stride, **N** = number of temporal tokens per variable.
- "Paper" = stated in the paper text or tables. "Official script" = value in the authors' own repo. "TSLib" = thuml Time-Series-Library re-implementation (third party for every model except TimesNet / iTransformer / TimeXer / TimeMixer, which are thuml's own).
- Token counts marked "(computed)" are my arithmetic using the formula in the cited code line; they are not printed by the source.
- PatchTST-style "end" padding (ReplicationPad1d by S, then unfold) gives N = floor((L−P)/S) + 2. For the setting under review, P = 32, S = 16, L = 96: N = 4 + 2 = **6** with end padding, **5** without (computed).

Repos and commits read (all default branch, `git clone --depth 1`):

| Repo | Commit | Branch / date |
|---|---|---|
| yuqinie98/PatchTST | 204c21efe0b39603ad6e2ca640ef5896646ab1a9 | main, 2023-08-11 |
| thuml/Time-Series-Library | 4e938a1767106324dd753b2a44832bf870a0252e | main, 2026-04-18 |
| thuml/TimeXer | 76011909357972bd55a27adba2e1be994d81b327 | main, 2024-11-27 |
| Thinklab-SJTU/Crossformer | c10c8eadb153d1dd9798250967747ca3ebb81383 | master, 2023-12-01 |
| lss-1138/SegRNN | 8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f | main, 2026-02-23 |
| lss-1138/SparseTSF | 956823c43739ffd95f89d0c2b3c73897a37a1c07 | main, 2026-10-22 |
| decisionintelligence/pathformer | ea85d82932215e171357da47b3bc82d502344758 | main, 2024-08-14 |
| networkslab/MTST | d52b6b52cf47f6c07c121bd3e2b6d851c3af00bc | main, 2024-07-01 |
| seunghan96/pits | a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1 | main, 2024-05-03 |
| wxie9/CARD | ca6d34bcf26355bfdb6fc05f49c66e7601817f66 | main, 2024-02-21 |
| Zeying-Gong/PatchMixer | cfc6c1386e7fe1633f92ef4b258ff1a4649008b4 | main, 2024-06-27 |
| stitsyuk/xPatch | d12eecaa11409109582f5e2ffdebcc2cffd47b3e | main, 2025-04-15 |
| hqh0728/HDMixer | da17f94b63b869633556b6bf65a5c68e3f322e2b | master, 2023-12-16 |
| KimMeen/Time-LLM | b13e881f86cd0475ce1b72c17110430663334955 | main, 2025-10-15 |
| DAMO-DI-ML/NeurIPS2023-One-Fits-All (GPT4TS / OFA) | 9f3875dbba9f52ee534ac0902572502746f3b29d | main, 2024-01-08 |

## Q1. PatchTST (Nie et al., ICLR 2023): official ETTh2 / ETTm2 settings and the patch-length appendix

### Takeaway
The official supervised ETTh2 and ETTm2 scripts use only L = 336, P = 16, S = 8 with end padding, which gives N = 42 ("PatchTST/42"). There is no official supervised L = 512 script. The appendix varies P from 2 to 40 at L = 336, H = 96, with non-overlapping patches, on Weather, Electricity and Traffic only, not on ETT. The authors conclude the model is robust to P, "benefits from increased patch length", and that "P between {8, 16} seems to be general good numbers".

### Cited Findings
- Official supervised ETTh2 script: `seq_len=336` (line 8), `--patch_len 16` and `--stride 8` (lines 38–39), e_layers 3, n_heads 4, d_model 16, fc_dropout 0.3, batch 128, lr 1e-4, `random_seed=2021`, horizons 96/192/336/720. — [PatchTST_supervised/scripts/PatchTST/etth2.sh](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/scripts/PatchTST/etth2.sh#L8-L42)
- Official supervised ETTm2 script: `seq_len=336` (line 8), `--patch_len 16` and `--stride 8` (lines 38–39), e_layers 3, n_heads 16, d_model 128, fc_dropout 0.2, `--lradj 'TST'`, batch 128, lr 1e-4. — [PatchTST_supervised/scripts/PatchTST/ettm2.sh](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/scripts/PatchTST/ettm2.sh#L8-L45)
- The univariate ETTh2 / ETTm2 scripts use the same values: seq_len 336, patch_len 16, stride 8. — [scripts/PatchTST/univariate/etth2.sh](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/scripts/PatchTST/univariate/etth2.sh#L13-L44)
- Code defaults are `--seq_len` 96, `--patch_len` 16, `--stride` 8 and `--padding_patch 'end'` (run_longExp.py lines 32, 43–45). The backbone computes `patch_num = int((context_window - patch_len)/stride + 1)` and adds 1 when padding is 'end' (PatchTST_backbone.py lines 35–38). — [run_longExp.py](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/run_longExp.py#L43-L45); [layers/PatchTST_backbone.py](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/layers/PatchTST_backbone.py#L35-L38)
- README: "The default model is PatchTST/42." The supervised scripts folder has no L = 512 (PatchTST/64) variant. — [README.md](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/README.md)
- Paper, Section 3.1: N = ⌊(L−P)/S⌋ + 2, with S repeated copies of the last value padded at the end. — [arXiv 2211.14730](https://arxiv.org/abs/2211.14730)
- Paper, Model Variants: "PatchTST/64 … uses the look-back window L = 512. PatchTST/42 … has the default look-back window L = 336. Both of them use patch length P = 16 and stride S = 8." — [arXiv 2211.14730](https://arxiv.org/abs/2211.14730)
- Paper, self-supervised setting: "input sequence length is chosen to be 512 and patch size is set to 12, which results in 42 patches" (non-overlapping). The code defaults agree: `--context_points` 512, `--patch_len` 12, `--stride` 12 (patchtst_pretrain.py lines 24, 31–32). — [arXiv 2211.14730](https://arxiv.org/abs/2211.14730); [patchtst_pretrain.py](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_self_supervised/patchtst_pretrain.py#L24-L32)
- Appendix A.4.1 "Varying patch length":
  - Setup: L fixed at 336, "stride length is set the same as patch length, meaning no overlapping", H = 96. The text lists P = [4, 8, 16, 24, 32, 40]; the Figure 4 caption lists P = [2, 4, 8, 12, 16, 24, 32, 40] (an inconsistency within the paper).
  - Conclusion: "MSE scores don't vary significantly with different choices of P … PatchTST benefits from increased patch length, not only in forecasting performance but also in the computational reduction. The ideal patch length may depend on the dataset, but P between {8, 16} seems to be general good numbers."
  - Source: [arXiv 2211.14730, App. A.4.1](https://arxiv.org/abs/2211.14730)
- Figure 4 covers only Weather, Electricity and Traffic (no ETT panel; checked on the rendered page image). Approximate readings from the image:
  - Weather: MSE falls from ≈0.1555 at P = 2 to ≈0.150 for P = 16–32, then ≈0.151 at P = 40.
  - Electricity: flat within ≈0.132–0.1345, lowest near P = 8 and 16.
  - Traffic: lowest ≈0.39 at P = 12, rising to ≈0.42 at P = 24–32 and ≈0.455 at P = 2.
  - Source: [arXiv 2211.14730, Fig. 4](https://arxiv.org/abs/2211.14730)
- Table 9 (varying look-back L ∈ {24, 48, 96, 192, 336, 720}, "supervised PatchTST/42") includes L = 96 results:
  - ETTh2: 0.294 / 0.343 (H96), 0.412 / 0.433 (H720).
  - ETTm2: 0.178 / 0.260 (H96), 0.400 / 0.398 (H720).
  - The patch length used at L = 96 is not stated in the table or caption.
  - Source: [arXiv 2211.14730, Table 9](https://arxiv.org/abs/2211.14730)
- Paper, Table 1 (Traffic case study): MSE at H96 drops from 0.518 (L = 96) to 0.397 (L = 336) without patching, and to 0.367 with patching (P = 16, S = 8) at L = 336. — [arXiv 2211.14730](https://arxiv.org/abs/2211.14730)

### Inferences
- Official PatchTST on ETTh2 / ETTm2 is 16 / 8 at L = 336, so N = 42 (computed: floor(320/8) + 2). Run at L = 96 with the same P / S, it would give N = 12. The patch covers 4.8 % of the input at L = 336 and 16.7 % at L = 96. P = 32 at L = 96 covers 33 %.
- The appendix tested P = 32 and P = 40 only at L = 336, where N is 10–11 non-overlapping tokens (computed). It never tested a long patch at L = 96, and never on ETT.

### Gaps
- Which P / S produced the L = 96 column of Table 9 is not stated; presumably 16 / 8, but not verified.
- Exact Figure 4 values were read approximately from a low-resolution rendering.

## Q2. thuml Time-Series-Library (TSLib): PatchTST defaults, ETTh2 / ETTm2 scripts at L = 96, and other patch-based models

### Takeaway
In TSLib, PatchTST is hard-coded to P = 16, S = 8. Its constructor defaults are used, the `--patch_len` flag is ignored, and the scripts never set patch values, so ETTh2 / ETTm2 at L = 96 get N = 12. Other TSLib models at L = 96 on ETTh2 / ETTm2 with fewer than 12 tokens:

| Model in TSLib | Token unit at L = 96 | N |
|---|---|---|
| TimeXer | non-overlapping P = 16 | 6 temporal tokens + 1 global token |
| Crossformer | hard-coded segment 12 | 8 segments |
| SegRNN | segment 24 (ETTh2), 48 (ETTm2) | 4 (ETTh2), 2 (ETTm2) |

### Cited Findings
- PatchTST in TSLib:
  - `models/PatchTST.py` line 36: `def __init__(self, configs, patch_len=16, stride=8)`, with `padding = stride` (line 45).
  - `head_nf = d_model * int((seq_len - patch_len)/stride + 2)` (lines 68–69).
  - The model is built as `self.model_dict[self.args.model](self.args)` (exp_long_term_forecasting.py line 23), so only `configs` is passed and patch_len / stride keep the constructor defaults.
  - `run.py` line 141 defines `--patch_len` (default 16), but PatchTST never reads it.
  - Sources: [models/PatchTST.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/PatchTST.py#L36-L69); [exp/exp_long_term_forecasting.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/exp/exp_long_term_forecasting.py#L23); [run.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/run.py#L141)
- `PatchTST_ETTh2.sh`: `--seq_len 96` for horizons 96/192/336/720, e_layers 3, n_heads 4, no patch flags. — [scripts/long_term_forecast/ETT_script/PatchTST_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/PatchTST_ETTh2.sh#L14)
- `PatchTST_ETTm2.sh`: `--seq_len 96`, no patch flags. Settings differ by horizon:

  | Horizon | e_layers | n_heads | batch |
  |---|---|---|---|
  | 96 | 3 | 16 | 32 |
  | 192 | 3 | 2 | 128 |
  | 336 | 1 | 4 | 32 |
  | 720 | 3 | 4 | 128 |

  — [PatchTST_ETTm2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/PatchTST_ETTm2.sh#L14)
- TimeXer in TSLib:
  - Model: `self.patch_num = int(configs.seq_len // configs.patch_len)` (line 124), with non-overlapping unfold (`step=self.patch_len`, line 41).
  - `head_nf = d_model * (patch_num + 1)` (line 153; the +1 is the global token).
  - `TimeXer_ETTh2.sh` and `TimeXer_ETTm2.sh` set `--seq_len 96` and no patch_len, so the default 16 applies and N = 6 (computed).
  - Sources: [models/TimeXer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/TimeXer.py#L123-L153); [TimeXer_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/TimeXer_ETTh2.sh#L14)
- Crossformer in TSLib: `self.seg_len = 12` and `self.win_size = 2` are hard-coded (lines 23–24), and `in_seg_num = ceil(seq_len/seg_len)` (lines 28–30). `Crossformer_ETTh2.sh` / `Crossformer_ETTm2.sh` use `--seq_len 96`, giving 8 segments (computed). — [models/Crossformer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/Crossformer.py#L23-L35); [Crossformer_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/Crossformer_ETTh2.sh#L14)
- SegRNN in TSLib:
  - `SegRNN_ETTh2.sh`: `seq_len=96`, `--seg_len 24` (line 19).
  - `SegRNN_ETTm2.sh`: `seq_len=96`, `--seg_len 48` (line 19).
  - Model: `seg_num_x = seq_len // seg_len` (models/SegRNN.py line 28), so N = 4 for ETTh2 and N = 2 for ETTm2 (computed).
  - Sources: [SegRNN_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/SegRNN_ETTh2.sh#L5-L19); [SegRNN_ETTm2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/SegRNN_ETTm2.sh#L5-L19); [models/SegRNN.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/SegRNN.py#L27-L29)
- MultiPatchFormer in TSLib:
  - Four hard-coded scales (P / S): 8 / 8, 16 / 8, 24 / 7, 32 / 6 (lines 89–96), as Conv1d kernel / stride, with end replication padding of S (lines 98–101).
  - Scripts exist only for ETTh1 / ETTm1, at `--seq_len 96`.
  - Computed tokens at L = 96 with padding: 13 / 12 / 12 / 12. The longer patches use smaller strides, which keeps about 12 tokens.
  - Sources: [models/MultiPatchFormer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/MultiPatchFormer.py#L89-L101); [MultiPatchFormer_ETTh1.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/MultiPatchFormer_ETTh1.sh#L14)
- PAttn in TSLib: hard-coded `patch_len=16, stride=8` with end padding (lines 12–22); scripts for ETTh1 only. — [models/PAttn.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/PAttn.py#L12-L22)
- LightTS in TSLib: `chunk_size=24` default (line 44), so N = 4 chunks at L = 96 (computed). This is a chunking MLP, not a patch transformer. Script for ETTh1 only. — [models/LightTS.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/LightTS.py#L44-L63)
- WPMixer in TSLib:
  - `WPMixer_ETTh2.sh`: `seq_lens=(512 …)`, `patch_lens=(16 16 16 16)`, `strides=(8 8 8 8)`.
  - `WPMixer_ETTm2.sh`: `seq_lens=(512 …)`, `patch_lens=(48 48 48 48)`, `strides=(24 24 24 24)`, `levels=(1 1 1 1)`.
  - The patches are cut from wavelet-coefficient series (`patch_num = int((input_seq - patch_len)/patch_stride + 2)` on each resolution branch).
  - Sources: [WPMixer_ETTm2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/WPMixer_ETTm2.sh#L10-L26); [WPMixer_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/WPMixer_ETTh2.sh#L9-L25); [models/WPMixer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/WPMixer.py#L115-L117)
- iTransformer in TSLib embeds each variable's whole look-back window as one token (`DataEmbedding_inverted`: `nn.Linear(c_in, d_model)`, where c_in = seq_len). This is the extreme of one temporal "patch" equal to the whole input. — [layers/Embed.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/layers/Embed.py#L129-L132)
- Reference accuracies at L = 96, taken from iTransformer and reproduced in the SegRNN README:

  | Model (setting) | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
  |---|---|---|---|---|
  | PatchTST | 0.302 / 0.348 | 0.431 / 0.446 | 0.175 / 0.259 | 0.402 / 0.400 |
  | Crossformer | 0.745 / 0.584 | 1.104 / 0.763 | 0.287 / 0.366 | 1.730 / 1.042 |

  — [SegRNN README, "Comparison Results for Lookback L = 96"](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/README.md#L95-L125)

### Inferences
- Third-party PatchTST numbers at L = 96 (iTransformer, TimeMixer and TimeXer baselines, all built on the TimesNet / TSLib benchmark) correspond to P = 16, S = 8, N = 12. The library makes any other patch length impossible without editing code.
- TSLib therefore holds three precedents for ≤ 8 tokens at L = 96 on ETTh2 / ETTm2: TimeXer (6), Crossformer (8) and SegRNN (4 / 2). None of them uses overlapping 32 / 16 patches.

### Gaps
- The TSLib WPMixer script values could not be traced to the official WPMixer repo, which was not checked. The coefficient length after level-1 decomposition (about 257 for L = 512) is my estimate, so the WPMixer token count (about 10 for ETTm2) is not verified.

## Q3. Other patch- or segment-based forecasters with official ETT settings

### Takeaway
Most supervised patch transformers and mixers copy PatchTST's P = 16, S = 8 (CARD, xPatch, PatchMixer, HDMixer, Time-LLM, GPT4TS for ETTh2, PatchTSMixer). Longer units appear in four kinds of models:
- models whose authors tuned P per dataset: PITS (P = 24), MTST (a P = 96 branch), WPMixer (P = 48 for ETTm2);
- segment and period models: SegRNN (24 / 48), SparseTSF (period 24), Crossformer official (segment 6–24);
- multi-scale Pathformer, which offers P = 32 at L = 96;
- pretrained foundation models (TimesFM 32, Moirai 32–128, TTM 64, Timer 96).

### Cited Findings
Summary table. All N values are computed from the cited code formula; "pad" means PatchTST-style end padding (+1 token).

| Model | Source of values | L (ETTh2 / ETTm2) | P / S | N |
|---|---|---|---|---|
| PatchTST | official script | 336 / 336 | 16 / 8 | 42 |
| PatchTST | TSLib | 96 / 96 | 16 / 8 (hard-coded) | 12 |
| TimeXer | paper + official + TSLib | 96 / 96 | 16 / 16 (non-overlap) | 6 (+1 global) |
| CARD | paper Table 6 + official `long_term_forecast_l96` | 96 / 96 | 16 / 8 | 11 (no pad) |
| CARD | official `long_term_forecast_l720` | 720 / 720 | 16 / 8 | 89 |
| xPatch | paper + official `xPatch_unified.sh` | 96 / 96 | 16 / 8 (defaults) | 12 (pad) |
| PatchMixer | official | 336 / 336 | 16 / 8 | 42 |
| HDMixer | official (ETTh2 only found) | 336 | 16 / 8 (initial; patches are length-extendable) | 42 |
| PITS | official | 336 / 768 | 24 / 12 | 27 / 63 (+1 if pad) |
| MTST | paper Table 6 + official | 336 / 336 | two branches: 16 / 8 and 96 / 48 | 42 and 7 (pad) |
| MTST | paper App. C.2 | 96 | branches P = [12, 16], S = P/2 | 16 and 12 (pad) |
| Pathformer | paper + official | 96 / 96 | per layer 4 candidate P, non-overlap, router keeps top-2; lists include 32 | P = 32 → 3; 16 → 6; 12 → 8 |
| Crossformer | official (ETTh1 / ETTm1 only) | 168, 720 / 288, 672 | segment 6, 12, 24 (non-overlap) | 28 / 30 / 24 / 48 / 56 / 28 |
| Crossformer | TSLib | 96 / 96 | 12 / 12 | 8 |
| SegRNN | official | 720 / 720 | 24 / 48 (non-overlap) | 30 / 15 |
| SegRNN | official `Lookback_96` + TSLib | 96 / 96 | 24 / 48 | 4 / 2 |
| SparseTSF | official | 720 / 720 | period w = 24 / 4 (downsampling, not tokens) | 30 / 180 periods |
| GPT4TS (OFA) | official | 336 / 512 | 16 / 8 and 16 / 16 | 42 / 33 |
| Time-LLM | official | 512 / 512 | 16 / 8 (defaults) | 64 |
| PatchTSMixer (TSMixer, KDD 2023) | paper | 512 | 16 / 8 | 63 (no pad) |
| WPMixer | TSLib | 512 / 512 | 16 / 8 and 48 / 24 (on wavelet coefficients) | not verified |

Per-model sources:

- **TimeXer, paper**:
  - "For long-term forecasting datasets, we uniformly use the patch length 16 and fix the length of the look-back series at 96."
  - For short-term EPF data: input 168, "patch length as 24 without overlapping".
  - N = ⌊T/P⌋ patch tokens plus one global token.
  - Source: [arXiv 2402.19072](https://arxiv.org/abs/2402.19072)
- **TimeXer, official repo**: `run.py` line 140 `--patch_len` default 16; `scripts/multivariate/ETT/TimeXer_ETTh2.sh` and `TimeXer_ETTm2.sh` use `--seq_len 96` with no patch_len flag; `models/TimeXer.py` line 124 `patch_num = int(seq_len // patch_len)`. — [run.py](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/run.py#L140); [TimeXer_ETTh2.sh](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/scripts/multivariate/ETT/TimeXer_ETTh2.sh#L14)
- **CARD**:
  - Paper Table 6: ETTm1 / ETTm2 / ETTh1 patch 16, stride 8. ETTh2 is cut off in the extracted text but is 16 / 8 in the official script.
  - In the attention-map analysis on ETTh1 / ETTh2: "input length is set as 96 and we use patch length 8 with stride 8 to convert 96 time steps into 12 tokens".
  - Official `long_term_forecast_l96/scripts/CARD/ETT.sh`: ETTm2 `--seq_len 96` (line 73) with `--patch_len 16 --stride 8` (lines 90–91); ETTh2 `--seq_len 96` (line 160) with 16 / 8 (lines 177–178).
  - Official `long_term_forecast_l720` etth2 / ettm2 scripts: seq_len 720, 16 / 8.
  - `CARD.py` line 48: `patch_num = int((seq_len - patch_len)/stride + 1)`, no padding.
  - Sources: [arXiv 2305.12095](https://arxiv.org/abs/2305.12095); [ETT.sh](https://github.com/wxie9/CARD/blob/ca6d34bcf26355bfdb6fc05f49c66e7601817f66/long_term_forecast_l96/scripts/CARD/ETT.sh#L73-L178); [CARD.py](https://github.com/wxie9/CARD/blob/ca6d34bcf26355bfdb6fc05f49c66e7601817f66/long_term_forecast_l96/models/CARD.py#L44-L57)
- **xPatch**:
  - Paper: "for a fair comparison with PatchTST and CARD, we adopt their setup for patch embedding, setting P = 16 and S = 8."
  - `scripts/xPatch_unified.sh`: `seq_len=96` (line 14), no patch flags on ETT, so the defaults apply: `--patch_len` 16, `--stride` 8, `--padding_patch end` (run.py lines 46–48).
  - `layers/network.py` lines 17–20: patch_num = (L−P)//S + 1, +1 with padding.
  - Source: [arXiv 2412.17323](https://arxiv.org/abs/2412.17323); [xPatch_unified.sh](https://github.com/stitsyuk/xPatch/blob/d12eecaa11409109582f5e2ffdebcc2cffd47b3e/scripts/xPatch_unified.sh#L14); [run.py](https://github.com/stitsyuk/xPatch/blob/d12eecaa11409109582f5e2ffdebcc2cffd47b3e/run.py#L46-L48)
- **PatchMixer**: official etth2.sh / ettm2.sh `seq_len=336` (line 8), `--patch_len 16 --stride 8` (lines 36–37). `models/PatchMixer.py` line 50: `patch_num = int((lookback - patch_size)/stride + 1) + 1`. — [scripts/PatchMixer/etth2.sh](https://github.com/Zeying-Gong/PatchMixer/blob/cfc6c1386e7fe1633f92ef4b258ff1a4649008b4/scripts/PatchMixer/etth2.sh#L8-L37); [models/PatchMixer.py](https://github.com/Zeying-Gong/PatchMixer/blob/cfc6c1386e7fe1633f92ef4b258ff1a4649008b4/models/PatchMixer.py#L49-L50)
- **HDMixer**: official `scripts/etth2.sh` `seq_len=336` (line 10), `patch_len=16`, `stride=8` (lines 21–22). Only etth1 / etth2 scripts are present. — [scripts/etth2.sh](https://github.com/hqh0728/HDMixer/blob/da17f94b63b869633556b6bf65a5c68e3f322e2b/scripts/etth2.sh#L10-L22)
- **PITS**:
  - Official `PITS_supervised/scripts/etth2.sh`: `seq_len=336` (line 8), `--patch_len 24 --stride 12` (lines 32–33).
  - Official `ettm2.sh`: `seq_len=768` (line 8), `--patch_len 24 --stride 12`.
  - Paper: validation hyperparameter search over "patch size (P ∈ {12, 18, 24}), and input horizon (L ∈ 336, 512, 768)".
  - Sources: [etth2.sh](https://github.com/seunghan96/pits/blob/a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1/PITS_supervised/scripts/etth2.sh#L8-L33); [ettm2.sh](https://github.com/seunghan96/pits/blob/a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1/PITS_supervised/scripts/ettm2.sh#L8-L33); [arXiv 2312.16427](https://arxiv.org/abs/2312.16427)
- **MTST**:
  - Paper: grid search over "the number of branches, B ∈ {2, 3, 4}, and the patch-sizes in different branches P_b ∈ {4, 8, 16, 24, 36, 48, 64, 96}. The stride length is set to a default value of S = P/2."
  - Paper Table 6: ETTh2 and ETTm2 use 2 branches, P = [16, 96], S = [8, 48].
  - Official etth2.sh / ettm2.sh: `seq_len=336`, `--n_branches 2`, `--patch_len_ls '16, 96'`, `--stride_ls '8, 48'`, `--padding_patch 'end'`.
  - App. C.2 (L = 96): "we slightly modify the patch length for each branch since we need P < L … At each layer, the patch length is set to P = [12, 16]."
  - Sources: [arXiv 2311.04147](https://arxiv.org/abs/2311.04147); [scripts/MTST/etth2.sh](https://github.com/networkslab/MTST/blob/d52b6b52cf47f6c07c121bd3e2b6d851c3af00bc/scripts/MTST/etth2.sh#L8-L43); [ettm2.sh](https://github.com/networkslab/MTST/blob/d52b6b52cf47f6c07c121bd3e2b6d851c3af00bc/scripts/MTST/ettm2.sh#L8-L40)
- **Pathformer**:
  - Paper: all models use "input length (H = 36 for the ILI dataset and H = 96 for others)". "Pathformer is composed of 3 Adaptive Multi-Scale Blocks … Each AMS Block contains 4 different patch sizes … selected from a pool of commonly used options, namely {2, 3, 6, 12, 16, 24, 32}." A patch of size S divides the input into P = H/S patches.
  - Official `scripts/multivariate/ETTh2.sh`: `seq_len=96` (line 8). `--patch_size_list 16 12 8 32 12 8 6 4 8 6 4 2` for H96 / 192 / 336, and `16 12 8 32 12 8 6 32 8 6 16 12` for H720 (line 111). `--k 2`.
  - Official `ETTm2.sh`: `seq_len=96`, `--patch_size_list 16 12 8 32 12 8 6 32 8 6 16 12` for all horizons.
  - `layers/Layer.py` line 40: `self.stride = patch_size`, i.e. non-overlapping.
  - The scripts use sizes 4 and 8, which are not in the paper's stated pool; the pool lists 3, which is not used in the ETT scripts.
  - Sources: [arXiv 2402.05956](https://arxiv.org/abs/2402.05956); [ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTh2.sh#L8-L111); [ETTm2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTm2.sh#L8-L32); [layers/Layer.py](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/layers/Layer.py#L40)
- **Crossformer (official)**:
  - Only ETTh1 and ETTm1 scripts exist; no ETTh2 / ETTm2.
  - ETTh1: `--in_len 168 --seg_len 6` (H24, 48) and `--in_len 720 --seg_len 24` (H168, 336, 720).
  - ETTm1: in_len 288 with seg_len 12 (H24) and 6 (H48); in_len 672 with seg_len 12 (H96), 24 (H288) and 12 (H672).
  - `main_crossformer.py` defaults: `--in_len` 96, `--seg_len` 6.
  - Sources: [scripts/ETTh1.sh](https://github.com/Thinklab-SJTU/Crossformer/blob/c10c8eadb153d1dd9798250967747ca3ebb81383/scripts/ETTh1.sh#L3-L23); [scripts/ETTm1.sh](https://github.com/Thinklab-SJTU/Crossformer/blob/c10c8eadb153d1dd9798250967747ca3ebb81383/scripts/ETTm1.sh#L3-L23); [main_crossformer.py](https://github.com/Thinklab-SJTU/Crossformer/blob/c10c8eadb153d1dd9798250967747ca3ebb81383/main_crossformer.py#L16-L18)
- **SegRNN**:
  - Paper: "uniform configuration … a look-back of 720, a segment length of 48".
  - Official scripts: `etth2.sh` seq_len 720, `--seg_len 24`; `ettm2.sh` seq_len 720, `--seg_len 48`.
  - `scripts/SegRNN/Lookback_96/etth2.sh`: `seq_len=96` (line 15), `--seg_len 24` (line 28). `Lookback_96/ettm2.sh`: `seq_len=96`, `--seg_len 48`.
  - README results at L = 96, SegRNN:
    - ETTh2: 0.278 / 0.335 (H96), 0.432 / 0.455 (H720).
    - ETTm2: 0.173 / 0.255 (H96), 0.389 / 0.407 (H720).
    - Per the README these beat or match the iTransformer-reported PatchTST at L = 96 on most cells.
  - Sources: [arXiv 2308.11200](https://arxiv.org/abs/2308.11200); [Lookback_96/etth2.sh](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/Lookback_96/etth2.sh#L15-L28); [Lookback_96/ettm2.sh](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/Lookback_96/ettm2.sh#L15-L28); [README](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/README.md#L95-L125)
- **SparseTSF**:
  - Official `scripts/SparseTSF/linear/etth2.sh`: `seq_len=720`, `--period_len 24`. `ettm2.sh`: `seq_len=720`, `--period_len 4`.
  - Paper: w is set to the main period "(e.g., w = 24 for ETTh1) or to a smaller value if the data has an extremely long cycle (e.g., w = 4 for ETTm1)".
  - Sources: [linear/etth2.sh](https://github.com/lss-1138/SparseTSF/blob/956823c43739ffd95f89d0c2b3c73897a37a1c07/scripts/SparseTSF/linear/etth2.sh#L12-L25); [linear/ettm2.sh](https://github.com/lss-1138/SparseTSF/blob/956823c43739ffd95f89d0c2b3c73897a37a1c07/scripts/SparseTSF/linear/ettm2.sh#L12-L25); [arXiv 2405.00946](https://arxiv.org/abs/2405.00946)
- **GPT4TS (OFA)**:
  - Official `Long-term_Forecasting/scripts/ETTh2.sh`: `seq_len=336`, `--patch_size 16 --stride 8`, gpt_layer 6.
  - Official `ETTm2.sh`: `seq_len=512`, `--patch_size 16 --stride 16`. Its horizon loop reads `96 192 336 729`, an apparent typo for 720.
  - `models/GPT4TS.py`: patch_num = (L−P)//S + 1, +1 with padding.
  - Sources: [ETTh2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/scripts/ETTh2.sh#L3-L31); [ETTm2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/scripts/ETTm2.sh#L3-L31); [GPT4TS.py](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/models/GPT4TS.py#L17-L23)
- **Time-LLM**: official `scripts/TimeLLM_ETTh2.sh` and `TimeLLM_ETTm2.sh` use `--seq_len 512` and set no patch flag, so the defaults apply: `--patch_len` 16, `--stride` 8 (run_main.py lines 77–78). `patch_nums = int((seq_len - patch_len)/stride + 2)` (TimeLLM.py line 183). — [TimeLLM_ETTh2.sh](https://github.com/KimMeen/Time-LLM/blob/b13e881f86cd0475ce1b72c17110430663334955/scripts/TimeLLM_ETTh2.sh#L24); [run_main.py](https://github.com/KimMeen/Time-LLM/blob/b13e881f86cd0475ce1b72c17110430663334955/run_main.py#L77-L78); [models/TimeLLM.py](https://github.com/KimMeen/Time-LLM/blob/b13e881f86cd0475ce1b72c17110430663334955/models/TimeLLM.py#L183)
- **PatchTSMixer**: one stated configuration is "Input Sequence length sl = 512, Patch length pl = 16, Stride s = 8 … Forecast sequence length fl ∈ {96, 192, 336, 720}". For ETT it uses "a lower hardware and model configuration with high dropout (nl = 3, do = 0.7 …)". n = ⌊(sl − pl)/s⌋ + 1. — [arXiv 2306.09364](https://arxiv.org/abs/2306.09364)
- **Pretrained foundation models (for context)**:
  - TimesFM uses input patch 32 and output patch 128 as its example configuration. — [arXiv 2310.10688](https://arxiv.org/abs/2310.10688)
  - Moirai pre-defines patch sizes by frequency: "Hourly: 32, 64 • Minute-level: 32, 64, 128" (also Yearly / Quarterly 8; Monthly 8, 16, 32; Weekly / Daily 16, 32; Second-level 64, 128). — [arXiv 2402.02592, App. B.1](https://arxiv.org/abs/2402.02592)
  - TTM: "patch length pl = 64 (when sl is 512), 128 (when sl is 1024 or 1536) and 8 (when sl is 96); stride s = pl". That gives 8 tokens at sl = 512 and 12 at sl = 96. — [arXiv 2401.03955](https://arxiv.org/abs/2401.03955)
  - Timer uses segment (token) length S = 96 for pretraining (N = 15 tokens), and S = 24 in its anomaly-detection setup. — [arXiv 2402.02368](https://arxiv.org/abs/2402.02368)
  - MOMENT uses T = 512 split into N = 64 disjoint patches of length P = 8. — [arXiv 2402.03885](https://arxiv.org/abs/2402.03885)

### Inferences
- Among supervised models, P = 16 with S = 8 is the dominant convention. Where an official input-96 ETT setting exists (TSLib PatchTST, CARD l96, xPatch unified), it gives 11–12 tokens.
- Long-patch, few-token settings on ETTh2 / ETTm2 come from three places: segment-recurrent / period models (SegRNN, SparseTSF), multi-scale models that also keep a short-patch path (Pathformer, MTST, MultiPatchFormer), and pretrained foundation models.
- MTST's long branch at L = 336 (P = 96, S = 48, about 7 tokens) has the closest overlap ratio and token count to 32 / 16 at L = 96 (6 tokens): both use S = P/2 and P ≈ 1/3 of L. However, MTST pairs it with a 16 / 8 branch, and at L = 96 the authors changed to P = [12, 16].

### Gaps
- The Crossformer paper (OpenReview) could not be read (HTTP 403), so its own statement of the segment-length search and sensitivity figure is not verified. Only the official scripts were read.
- No official ETTh2 / ETTm2 scripts exist for Crossformer (ETTh1 / ETTm1 only) or HDMixer ETTm2.
- Not checked:
  - PatchTSMixer's official IBM granite-tsfm configs; its ETT-specific patch length is not verified.
  - PDF (Periodicity Decoupling Framework, ICLR 2024); the repo clone failed.
  - TimeMixer++; it is not a fixed-patch model, so it was skipped.
  - The official WPMixer repo.
- The Time-LLM and GPT4TS papers' own text statements of patch length could not be located in the extracted text. Their values come from code only.

## Q4. Which settings use P ≥ 24 or N ≤ 8 at input 96 (or other short inputs)?

### Takeaway
At L = 96 on ETTh2 / ETTm2 there are explicit precedents for N ≤ 8, but none with exactly P = 32, S = 16:

| Model and source | Unit at L = 96 | N |
|---|---|---|
| SegRNN, official + TSLib | non-overlapping 24 (ETTh2) / 48 (ETTm2) | 4 / 2 |
| TimeXer, paper + official + TSLib | non-overlapping 16 | 6 (+1 global) |
| Crossformer, TSLib | non-overlapping 12 | 8 |
| Pathformer, official | non-overlapping 32 among routed candidates (also 16 → 6, 12 → 8) | 3 |
| LightTS, TSLib, ETTh1 only | chunk 24 | 4 |

P ≥ 24 at longer inputs: PITS 24 / 12 (L = 336 / 768), MTST 96 / 48 (L = 336), SegRNN 24 / 48 (L = 720), Crossformer official 24 (L = 672 / 720), WPMixer 48 / 24 on ETTm2 (L = 512), and the foundation models (TimesFM 32, Moirai 32–128, TTM 64, Timer 96).

### Cited Findings
- SegRNN `Lookback_96`: ETTh2 seg 24 and ETTm2 seg 48 at seq_len 96, with published L = 96 results in the README. — [SegRNN Lookback_96/ettm2.sh](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/Lookback_96/ettm2.sh#L15-L28); [README](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/README.md#L95-L125)
- TimeXer: patch length 16, look-back 96, non-overlapping, so ⌊96/16⌋ = 6 patch tokens plus 1 global token. — [arXiv 2402.19072](https://arxiv.org/abs/2402.19072); [TimeXer models/TimeXer.py](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/models/TimeXer.py)
- TSLib Crossformer: `seg_len = 12` hard-coded, giving 8 segments at seq_len 96. — [models/Crossformer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/Crossformer.py#L23-L30)
- Pathformer: patch size 32 is a candidate in the first AMS layer for ETTh1 / ETTh2 / ETTm2 at seq_len 96 (`16 12 8 32 …`), and also in the second layer for ETTh2-H720 and ETTm2 (`… 12 8 6 32 …`). Patches are non-overlapping (stride = patch size), so P = 32 gives 3 patches. — [ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTh2.sh#L29); [ETTm2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTm2.sh#L29); [Layer.py](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/layers/Layer.py#L40)
- MultiPatchFormer (TSLib) includes P = 24 and P = 32 at seq_len 96, but with strides 7 and 6, so each scale still has about 12 tokens (computed). — [models/MultiPatchFormer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/MultiPatchFormer.py#L89-L101)
- At L = 96, TTM uses pl = 8, giving 12 tokens. — [arXiv 2401.03955](https://arxiv.org/abs/2401.03955)
- At L = 96, MTST uses P = [12, 16], not its L = 336 long branch. — [arXiv 2311.04147, App. C.2](https://arxiv.org/abs/2311.04147)
- iTransformer is the extreme case: 1 temporal token per variable, the whole 96-step window. — [TSLib layers/Embed.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/layers/Embed.py#L129-L132)

### Inferences
- Verdict on "P = 32, S = 16, N = 6 at L = 96 on ETTh2 / ETTm2": **unusual but not unprecedented**.
  - Unusual: the mainstream supervised setting at L = 96 is 16 / 8, about 12 tokens (TSLib PatchTST, CARD, xPatch). I found no official script that uses exactly 32 / 16 at L = 96.
  - Not unprecedented on token count: 6 tokens equals TimeXer's patch-token count at L = 96 on the same datasets.
  - Not unprecedented on unit length: SegRNN uses even longer units at L = 96 (24 and 48, giving 4 and 2 tokens) with competitive published numbers. Pathformer offers a 32-length, 3-token view at L = 96.
  - The distinctive part is the combination: a single scale, overlapping (50 %) 32-step patches, at L = 96.
- In patch-to-input ratio, 32 / 96 = 33 %. This matches Pathformer's 32-patch view (33 %) and MTST's long branch (96 / 336 = 29 %), and is below SegRNN's ETTm2 segment (48 / 96 = 50 %).

### Gaps
- I did not find any paper reporting ETTh2 / ETTm2 accuracy for a single-scale PatchTST-style model at L = 96 with P = 32. The closest evidence is PatchTST's P sweep at L = 336 (non-ETT datasets) and PITS's P sweep at L = 512 on ETTh2 / ETTm2 (see Q5).
- Which Pathformer experts the router actually selects (whether P = 32 is used at inference) is not reported in the scripts; not verified.

## Q5. Is patch length fixed or tuned per dataset? Sensitivity studies

### Takeaway
Most papers treat P = 16 (S = 8) as a fixed convention inherited from PatchTST and keep it for every ETT dataset; PatchTST itself recommends P ∈ {8, 16}. Every sensitivity study I found reports small effects, and the ones that move toward longer patches report flat or better results:
- PatchTST: "benefits from increased patch length".
- PatchMixer: losses "decrease or show minor fluctuations with larger patches".
- SegRNN: error "consistently decreases" as the segment grows, until the segment equals the input.
- TimeXer at L = 96: robust, worse only with small patches.
- PITS at L = 512 on ETTh2 / ETTm2: flat for MLP encoders up to P = 32.

None tests P = 32 at L = 96 on ETTh2 / ETTm2.

### Cited Findings
- **Fixed by convention**:
  - CARD Table 6: patch 16, stride 8 for all ETT datasets. — [arXiv 2305.12095](https://arxiv.org/abs/2305.12095)
  - xPatch: "for a fair comparison with PatchTST and CARD … P = 16 and S = 8". — [arXiv 2412.17323](https://arxiv.org/abs/2412.17323)
  - TimeXer: "uniformly use the patch length 16" for long-term forecasting, 24 for short-term. — [arXiv 2402.19072](https://arxiv.org/abs/2402.19072)
  - TSLib PatchTST hard-codes 16 / 8. — [models/PatchTST.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/PatchTST.py#L36)
- **Tuned per dataset**:
  - PITS searches P ∈ {12, 18, 24} on validation data and picks 24 for ETTh2 / ETTm2. — [arXiv 2312.16427](https://arxiv.org/abs/2312.16427); [etth2.sh](https://github.com/seunghan96/pits/blob/a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1/PITS_supervised/scripts/etth2.sh#L32-L33)
  - MTST grid-searches P_b ∈ {4, …, 96}. — [arXiv 2311.04147](https://arxiv.org/abs/2311.04147)
  - Pathformer sets per-dataset and per-horizon size lists. — [ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTh2.sh#L29-L111)
  - SegRNN uses 24 for ETTh* and 48 for ETTm*. — [SegRNN scripts](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/ettm2.sh#L21)
  - SparseTSF uses 24 for ETTh* and 4 for ETTm*. — [SparseTSF linear/ettm2.sh](https://github.com/lss-1138/SparseTSF/blob/956823c43739ffd95f89d0c2b3c73897a37a1c07/scripts/SparseTSF/linear/ettm2.sh#L25)
  - WPMixer in TSLib uses 16 for ETTh2 and 48 for ETTm2. — [WPMixer_ETTm2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/WPMixer_ETTm2.sh#L16)
  - Moirai maps sampling frequency to patch size. — [arXiv 2402.02592](https://arxiv.org/abs/2402.02592)
- **PatchTST, L = 336, H = 96, non-overlapping, P from 2 to 40, on Weather / Electricity / Traffic**: robust to P; "benefits from increased patch length"; "P between {8, 16} seems to be general good numbers". Traffic is best at P ≈ 12 and worsens toward 24–32 (approximate figure reading). — [arXiv 2211.14730, App. A.4.1 / Fig. 4](https://arxiv.org/abs/2211.14730)
- **PatchMixer**:
  - Fig. 5: P = [1, 2, 4, 8, 12, 16, 24, 32, 40], L = 336, T = 96, "top 3 largest datasets". "For patch-based methods, losses generally decrease or show minor fluctuations with larger patches. Notably, PatchMixer consistently achieves greater performance gains at larger patch sizes."
  - Fig. 6: stride 1–16 at L = 336, T = 720. "MSE oscillates irregularly within a range of ±0.002 … the patch stride parameter doesn't significantly aid in optimization."
  - Source: [arXiv 2310.00655](https://arxiv.org/abs/2310.00655)
- **TimeXer, App. B.2**: "We fix the look-back window to 96 and vary the patch lengths P ∈ {2, 4, 6, 8, 12, 24}" on five short-term EPF datasets (not ETT). "the average prediction performance does not vary dramatically … Notably, the model generally performs lower when the patch length is small." App. B.1: non-overlapping patches beat overlapping ones (P = 24, S = 12), possibly because "excessive overlap can result in a smoothed representation for each patch". — [arXiv 2402.19072](https://arxiv.org/abs/2402.19072)
- **PITS, App. I / Fig. I.1** (ETTh2 and ETTm2, "common input horizon of 512", P ∈ {1, 2, 4, 8, 12, 16, 24, 32}, average MSE over 4 horizons):
  - The MLP encoder is "more robust" to patch size than the Transformer.
  - Approximate readings from the figure image:

    | Dataset | MLP + PI task | Transformer + PI task |
    |---|---|---|
    | ETTh2 | ≈0.335–0.339 across all P; P = 32 among the lowest | ≈0.338–0.348 (lowest near P = 24) |
    | ETTm2 | ≈0.252–0.254, flat | not read |

  - Main-text Fig. 6 shows the same conclusion on ETTh1 with P ∈ {2, …, 32}.
  - Source: [arXiv 2312.16427](https://arxiv.org/abs/2312.16427)
- **SegRNN, Fig. 6** (ETTm1, look-back 192 and horizon 192, w ∈ {1, 6, 12, 24, 48, 96, 192}): "As the segment length increases (i.e., the number of iterations decreases), the forecast error consistently decreases. However, when the segment length equals the look-back length, the model degenerates into a multi-layer perceptron, leading to an increase in prediction error … a relatively large yet appropriate segment length … significantly improves the performance." — [arXiv 2308.11200](https://arxiv.org/abs/2308.11200)
- **SparseTSF**:
  - Table 6, ETTh1, w ∈ {6, 12, 24, 48}: H96 MSE 0.376 / 0.369 / 0.359 / 0.380. Best at w = 24, the main period.
  - Table 9, H = 720, w ∈ {144, 72, 48, 24, 12, 6, 2, 1}:
    - ETTm2: 0.375 / 0.371 / 0.373 / 0.352 / 0.354 / 0.349 / 0.349 / 0.357, so best at small w.
    - ETTm1: 0.450 / 0.450 / 0.422 / 0.422 / 0.421 / 0.415 / 0.415 / 0.429.
  - Source: [arXiv 2405.00946](https://arxiv.org/abs/2405.00946)
- **Moirai ablation**: "simply fixing the patch size to 32" (instead of frequency-dependent sizes) worsened normalized MAE. — [arXiv 2402.02592](https://arxiv.org/abs/2402.02592)
- **MOMENT** lists the effect of patch length (4 vs 8) as future work. — [arXiv 2402.03885](https://arxiv.org/abs/2402.03885)

### Inferences
- Precedent supports treating P as a tunable, dataset-dependent hyperparameter: PITS, MTST, Pathformer, SegRNN and SparseTSF all choose it per dataset. A reviewer is therefore unlikely to object to P = 32 in itself if it was selected on validation data. It may object if P = 32 was chosen without a sweep, or on test data.
- The published sensitivity evidence leans toward "longer is equal or better" at long inputs (L = 336–512). Evidence at L = 96 is limited to TimeXer (EPF datasets, up to P = 24 non-overlapping, robust) and SegRNN's L = 96 scripts (24 / 48 segments, competitive accuracy). An ablation of P ∈ {8, 16, 24, 32} at L = 96 on ETTh2 / ETTm2 would therefore be new evidence, not a replication.
- Overlap: PatchMixer and TimeXer report that stride or overlap matters little or slightly hurts, so the S = P/2 choice (as in PatchTST and MTST) is conventional, not a liability.

### Gaps
- No found study varies P at L = 96 specifically on ETTh2 / ETTm2 for a patch transformer or mixer.
- The ETTm2 Transformer + PI curve in PITS Fig. I.1 was not read precisely.
- Exact Figure 4 (PatchTST), Figure 5 (PatchMixer) and Figure I.1 (PITS) values were not extractable as text; the readings above are approximate. PatchMixer Fig. 5 values were not read at all.
- The Crossformer paper's segment-length sensitivity result could not be checked (OpenReview blocked).

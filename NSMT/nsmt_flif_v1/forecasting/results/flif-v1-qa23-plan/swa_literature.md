> v2 (2026-12-22): corrections from Codex audits AN (P3-1 to P3-3) and AQ (P3-1) applied in place; each is marked **Correction**. The original v1 is kept in the audit input folders.

# SWA for spiking Transformers on time series: verified literature and PyTorch 1.12 API check

Date: 2026-12-21 (KST). Scope: literature and API check only. Nothing was trained, and no project file was edited.
Conventions: "Quote:" means verbatim text from the source I opened (PDF text extraction; line breaks and hyphens removed).
"My arithmetic" or "my inference" marks numbers or readings that are not in the source.
UNVERIFIED marks references I did not open myself, usually ones cited only second-hand.

Downloads (local, scratch only): /tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/swa/dl/
API probes (CPU only, the local PyTorch 1.12.0 env): .../scratchpad/swa/test_swa_utils_112.py, output in .../scratchpad/swa/test_out.txt (the key lines are copied below).

---------------------------------------------------------------------------------------------------

## 1. The SWA algorithm as published (Izmailov, Podoprikhin, Garipov, Vetrov, Wilson, UAI 2018)

Opened:
- arXiv v3: https://arxiv.org/pdf/1803.05407v3 (25 Feb 2019; includes Appendix A).
- UAI 2018 proceedings PDF: https://auai.org/uai2018/proceedings/papers/313.pdf. Its main text matches v3 for Algorithm 1, the "≈ 75%" sentence, the BN pass, Tables 1 and 2, and the "intermediate value" advice. It contains no Appendix A, so the per-model SWA learning rates below come from arXiv v3, Appendix A.1.

### 1.1 Learning-rate schedule (Sec. 3.1)
- Cyclical schedule. Quote: "In each cycle we linearly decrease the learning rate from α1 to α2. The formula for the learning rate at iteration i is given by α(i) = (1 − t(i))α1 + t(i)α2, t(i) = 1/c (mod(i − 1, c) + 1)." Also: "The base learning rates α1 ≥ α2 and the cycle length c are the hyper-parameters of the method. Here by iteration we assume the processing of one batch of data."
- The cycle is discontinuous. Quote: "we propose to use a discontinuous schedule that jumps directly from the minimum to maximum learning rates ... because for our purposes exploration is more important than the accuracy of individual proposals. For even greater exploration, we also consider constant learning rates α(i) = α1."
- Units caveat (my inference): Sec. 3.1 defines c in iterations, but the experiments give c in epochs (cycle length 5 in Sec. 4.3; "c = 100 epochs" for Shake-Shake). ImageNet uses "α1 = 0.001, α2 = 10−5 and c = 1"; if c were 1 iteration, the formula would give a constant α2, so c = 1 must mean one epoch there.

### 1.2 Algorithm 1 (Sec. 3.2), verbatim structure
```
Require: weights ŵ, LR bounds α1, α2, cycle length c (for constant learning rate c = 1), number of iterations n
Ensure: wSWA
w ← ŵ {Initialize weights with ŵ};  wSWA ← w
for i ← 1, 2, ..., n do
  α ← α(i) {Calculate LR for the iteration}
  w ← w − α∇Li(w) {Stochastic gradient update}
  if mod(i, c) = 0 then
    nmodels ← i/c {Number of models}
    wSWA ← (wSWA · nmodels + w)/(nmodels + 1) {Update average}
  end if
end for
{Compute BatchNorm statistics for wSWA weights}
```
- Start point. Quote: "we start with a pretrained model ŵ ... The pretrained model ŵ can be trained with the conventional training procedure for full training budget or reduced number of epochs (e.g. 0.75B). In the latter case we just stop the training early without modifying the learning rate schedule."
- What is averaged. Quote: "When using a cyclical learning rate we capture the models wi that correspond to the minimum values of the learning rate ... For constant learning rates we capture models at each epoch. Next, we average the weights of all the captured networks wi to get our final model wSWA." So the average includes one model per cycle (cyclical) or one per epoch (constant).
- BatchNorm. Quote: "If the DNN uses batch normalization ..., we run one additional pass over the data, as in Garipov et al. [2018], to compute the running mean and standard deviation of the activations for each layer of the network with wSWA weights after the training is finished, since these statistics are not collected during training. For most deep learning libraries, such as PyTorch or Tensorflow, one can typically collect these statistics by making a forward pass over the data in training mode."
- Cost (Sec. 3.3). Quote: "As we apply this operation at most once per epoch, SWA and SGD require practically the same amount of computation."

### 1.3 Budgets, start time, number of averaged models (Sec. 4, App. A)
- Budget definition. Quote: "the number of epochs required to train the model until convergence with conventional SGD training, such that we do not see improvement with SGD beyond this budget."
- Start at 75 %. Quote: "For VGG, Wide ResNet and Preactivation-ResNet models we first run standard SGD training for ≈ 75% of the training budget, and then use the weights at the last epoch as an initialization for SWA with a fixed learning rate schedule. We ran SWA for 0.25, 0.5 and 0.75 budget to complete the training within 1, 1.25 and 1.5 budgets respectively."
- Shake-Shake and PyramidNet: "we use a full budget to get an initialization ..., and then train with a cyclical learning rate schedule for 0.25 and 0.5 budgets."
- Snapshot count (my arithmetic): with a constant LR there is one snapshot per SWA epoch. VGG-16 (B = 200) gets 50 / 100 / 150 snapshots for 0.25 / 0.5 / 0.75 B; PreResNet-164 (B = 150) gets about 37 / 75 / 112.
- ImageNet: "we used pretrained models from PyTorch.torchvision ... ran SWA for 10 epochs with a cyclical learning rate schedule" (α1 = 0.001, α2 = 1e-5, c = 1), giving +0.6 to 0.9 % top-1 (Table 2: ResNet-50 76.15 → 76.97 after 10 epochs).
- SWA learning rates (arXiv v3, App. A.1): PyramidNet cyclic α1 = 0.05, α2 = 0.001, c = 3; VGG and WRN constant 0.01; PreResNet constant 0.01 (CIFAR-10) / 0.05 (CIFAR-100). The SGD baselines' initial LR α1 was 0.05 (VGG) and 0.1 (ResNet, WRN). So the SWA LR was 0.1× to 0.5× the initial LR (my arithmetic).
- LR advice (Sec. 4.3). Quote: "setting the learning rate to some intermediate value between the largest and the smallest learning rate used in the annealing scheme in conventional training usually gave us the best results."
- Initialization advice (Sec. 4.4). Quote: "for practical purposes we recommend initializing SWA from a model pretrained with conventional training (possibly for a reduced number of epochs), as it leads to faster and more stable convergence than running SWA from scratch."
- Optimizer: every experiment uses SGD with momentum 0.9 (App. A.1). There is no Adam or AdamW experiment. All tasks are image classification (CIFAR-10/100, ImageNet), and the reported numbers are means of 3 runs.

### 1.4 Claimed mechanism
- Flat or wide region in the same basin. Quote: "SWA is finding a solution in the same basin of attraction as SGD ... but in a flatter region of the training loss. SGD typically finds points on the periphery of a set of good weights." Also: "the training loss for SWA is often slightly worse than for SGD suggesting that SWA solution is not a local optimum of the loss."
- Train/test shift. Quote: "the train loss and test error surfaces are qualitatively similar, they are not perfectly aligned. The shift between train and test suggests that more robust central points ... can lead to better generalization."
- Width measured along random rays and along the SGD–SWA line (Figs. 4 and 5, PreResNet-164 and VGG-16 on CIFAR-100).
- Ensemble approximation (Sec. 3.5) needs smoothness. Quote: "We will assume that f is a scalar (e.g. the probability for a particular class) twice continuously differentiable function with respect to w." The argument shows that the gap between weight averaging and prediction averaging is "of the second order of smallness" for nearby FGE points. This assumption matters for spiking networks (Sec. 5.2).
- Convex view (Sec. 3.6). Quote: "Polyak and Juditsky [1992] showed that averaging SGD proposals achieves the best possible convergence rate ... The proof relies on the convexity of the underlying problem and in general there are no convergence guarantees if the loss function is non-convex." The Gaussian-sampling picture is borrowed from Mandt et al. (2017) "under several simplifying assumptions" for SGD with a constant LR. (Polyak & Juditsky 1992, Ruppert 1988, Mandt et al. 2017 and Garipov et al. 2018 are UNVERIFIED by me; cited only via the SWA paper.)

### 1.5 When they claim SWA helps, and limitations they report
- Claimed conditions: averaging iterates of SGD "with a cyclical or high constant learning rate", started from a pretrained point. Quote (Sec. 5): "SWA is extremely easy to implement, architecture-agnostic, and improves generalization performance at virtually no additional cost."
- EMA comparison. Quote (Sec. 4): "We found an exponentially decaying average of SGD to perform comparably to conventional SGD at convergence."
- Gains are smaller when SGD is already strong. Quote: "consistent improvement by ≈ 0.5% on CIFAR-10 (excluding Shake-Shake, for which SGD performance is already extremely high)". In Table 1, 1.5 budgets is slightly below 1.25 budgets for Shake-Shake (97.12 vs 97.16) and VGG-16 CIFAR-10 (93.64 vs 93.70), within the reported std.
- Training SWA from scratch with a constant LR works (WRN-28-10, 81.7 on CIFAR-100), but the paper recommends pretrained initialization (quote above).
- The paper has no failure-case section. Its stated limits are implicit: SGD only, vision only, BN networks, 3 seeds, budgets defined by SGD convergence.

---------------------------------------------------------------------------------------------------

## 2. Follow-up results relevant to our setting

### 2.1 SWA with Adam / AdamW (all empirical; I found no theory of SWA under Adam's preconditioning in the papers I opened)
1. Kaddour, Liu, Silva, Kusner, "When Do Flat Minima Optimizers Work?", NeurIPS 2022. https://arxiv.org/pdf/2202.00661 (v5)
   - Protocol. Quote: "for SWA we follow Izmailov et al. [48] and hold the update frequency ν constant to once per epoch and tune the start time E ∈ {0.5T, 0.6T, 0.75T, 0.9T} ... For the sake of simplicity, we average the iterates of the baseline directly". This means no SWA LR schedule. Hyperparameters were selected "using a grid search over a held-out validation set."
   - Findings. Quote: "5. SWA does not work well with Transformers. SWA often does not improve and sometimes hurts performances" (ViT and NLP). Also "3. SWA underperforms on NLP tasks ... only improving the results in 1/10 cases, and even hurting the performance on 4 tasks". Note: their ViT used SGD (Table 6); their RoBERTa fine-tuning baseline is Adam (App. A.3: "decreases the performance by around −0.23±0.20 compared to Adam" on RTE).
   - AdamW ablation (App. A.6, Table 4, one seed): ResNet-34 on CIFAR-100, AdamW baseline 72.14, SWA +0.57. With SGD the baseline was 76.14 and SWA +1.50. Quote: "AdamW under-fits the model and generalizes poorly compared to SGD."
   - Constant LR at the end (App. A.8). Quote: "At the last 25% of training (starting from epoch 150), we set the learning rate to 0.05. We find that this slightly worsens the SWA performance by −0.66% compared to running SWA without changing the learning rate schedule".
   - Payoff. Quote: "8. Flat-minima optimizers offer asymmetric payoffs: at worst, they decreased performance by −0.30%, at best, they increased it by 2.60%."
2. Guo, Jin, Liu, "Stochastic Weight Averaging Revisited", Applied Sciences 2022 (Semantic Scholar venue; the arXiv page has no journal ref). https://arxiv.org/pdf/2201.00519 (v4)
   - Quote: "on a graph dataset MUTAG ... The baseline optimizer selected is Adam ... if we run Adam with 300 epochs, then we get a test accuracy (TA) value 89%, while if we replace Adam with SWA for the last 30 epochs, we can only get a smaller TA value 84%." Also: "using SWA does not always lead to better generalization than some advanced SGD optimizers like Adam."
   - Their ablation separates the WA operation from the cyclical/high-constant LR schedule. Quote: "if the backbone SGD converges well, then the performance gap of SWA and SGD is reduced or even becomes indistinguishable." Also: "the WA operation in SWA still contributes to variance reduction but does not always lead to wide optima."
3. Cha et al., "SWAD: Domain Generalization by Seeking Flat Minima", NeurIPS 2021. https://arxiv.org/pdf/2102.08604 (v4)
   - Adam, constant LR 5e-5, ImageNet-pretrained ResNet-50, "batch normalization statistics are frozen during training". Weights are averaged every iteration ("dense"). The start and end iterations come from validation loss (Sec. 2.3 below).
4. Kaddour, "Stop Wasting My Time! Saving Days of ImageNet and BERT Training with Latest Weight Averaging" (LAWA), arXiv 2209.14981 (v2, preprint). https://arxiv.org/pdf/2209.14981
   - Quote: "averaging the weights of the k latest checkpoints, each collected at the end of an epoch". RoBERTa-Base was trained "with Adam [20] for 200 epochs ... polynomial learning rate decay with 10k warmup steps". Quote: "θLAWA's final validation performance is noticeably better than θADAM's".
   - Recommended k. Quote: "default value k = 6 ... averaging too many checkpoints (k > 16) results in worse performance."
   - BN. Quote: "If the network includes batch norm layers, then their statistics for θLAWA are unknown. Prior work [14] has suggested computing them by an inference pass through the training dataset. We do not observe a large effect of doing so compared to simply copying θE's statistics, possibly because we only average the k latest weights". For ResNet-50 they did recompute BN with "a full inference pass through the training dataset".
   - Early averaging hurts. Quote: "We empirically confirm that averaging during the early phase worsens the baseline's performance". Also: "LAWA may not always cause speed-ups because Kaddour et al. [16] reported some negative results".
5. Sanyal, Neerkaje, Kaddour, Kumar, Sanghavi, "Early Weight Averaging meets High Learning Rates for LLM Pre-training", WANT workshop @ NeurIPS 2023. https://arxiv.org/pdf/2306.03241 (v2)
   - AdamW nanoGPT-2. The SWA baseline: "we adhere to the original pre-training procedure until 75% completion, after which SWA training is initiated with a new SWA scheduler (cosine annealing). We compute the SWA uniform average every 10 steps." Fig. 1 validation loss for GPT2-small: original 2.963, EMA 2.949, SWA 2.952, LAWA 2.917.
   - Quotes: "models trained with higher learning rates exhibit greater improvements when averaged along the training trajectory". Also: "checkpoint averaging acts as a surrogate for LR decay". Also: "applying SWA during the early stages of training leads to divergence (Figure 11)". Gains shrink late in training "due to the LR scheduler that continuously decays the weight".
6. Morales-Brotons, Vogels, Hendrikx, "Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits", TMLR. https://arxiv.org/pdf/2411.18704 (v1, 27 Nov 2024). The PDF header reads "Published in Transactions on Machine Learning Research (04/2024)" and the arXiv comment reads "Accepted at TMLR, April 2024". I report this as printed; the dating looks inconsistent with the arXiv date.
   - SGD only (Nesterov). No Adam. Vision only.
   - SWA vs EMA. Quote (Table 1 caption): "The EMA model consistently outperforms the baseline in accuracy and loss, and the same is true for SWA. The best and second-best accuracies are split between EMA and SWA, with no averaging method performing clearly better."
   - Quote: "EMA requires less learning rate decay compared to SGD since averaging naturally reduces noise".
   - BN, important for us. Quote: "model parameters tolerate larger averaging window sizes than BN statistics ... the EMA model can diverge when a very slow decay (i.e., large α) is used. Interestingly, if we recompute the BN stats of that same EMA model ... we recover full performance, indicating that it is BN that breaks an EMA model ... We also observe that recomputing BN stats always improves generalization." Also: "Models that do not use BN (e.g., VGG-16, Transformer models) naturally avoid this problem." Spiking Transformers usually use BN, and so does our code (emb_bn and the layer BNs), so this caveat applies to us.
7. Wortsman et al., "Model soups", ICML 2022. https://arxiv.org/pdf/2203.05482 (v3). This averages separately fine-tuned models from one pretrained initialization (AdamW fine-tuning), not one trajectory. It is relevant to selection by validation and to basins (Sec. 3).

### 2.2 EMA vs SWA in PyTorch 1.12
AveragedModel(model, avg_fn=ema_avg, use_buffers=True) gives an EMA. The docstring example lambda is `0.1 * averaged + 0.9 * model`, a 0.9 weight on the current model and only an illustration. The 1.12 file has no `multi_avg_fn` or `get_ema_multi_avg_fn`; I grepped and found none.

### 2.3 Time series and anomaly detection (closest found; none is a spiking model)
1. Lu, Meng, Chen, "ReNF: Rethinking the Design of Neural Long-Term Time Series Forecasters", arXiv 2509.25914 v6 (14 May 2026), preprint. https://arxiv.org/pdf/2509.25914v6
   - EMA, not SWA, on an MLP forecaster. Adam, "a fixed random seed of 2021", EMA decay searched in [0.99, 0.999]. Quote: "This shadow model is then used for all evaluations and early stopping."
   - Motivation matches our forecasting pipeline. Quote: "the validation and test losses exhibit significantly different and, at times, conflicting dynamics during training. This issue invalidates the early stopping criterion".
   - Table 11 (origin = with EMA, then w/o EMA), Avg MSE: ETTh1 0.391 vs 0.409; ETTm1 0.331 vs 0.358 (H96: 0.270 vs 0.303). This is one seed. They also note: "the fundamental reasons why it yields such significant accuracy improvements specifically for MLP architectures are not yet comprehensively understood."
2. Pessoa, Amblard, Russo, Nogueira, "UTOPYA ...", arXiv 2605.18188 (v1, preprint). https://arxiv.org/pdf/2605.18188
   - Multimodal anomaly detection plus time-series prediction. AdamW, cosine, early stopping on validation. This is a negative SWA result. Quote: "SWA with label smoothing reduced the val–test gap (seed 42: from 0.137 to 0.064; seed 123: from 0.016 to 0.110) but degraded absolute test performance (seed 42: 0.689 → 0.674; seed 123: 0.717 → 0.653)." Caveats: 2 seeds, SWA confounded with label smoothing, and their seed-123 "reduced the gap" claim does not match their own numbers (0.016 → 0.110 increases).
3. Seki et al., "Reduced-Lead ECG Classifier Model Trained with DivideMix and Model Ensemble", CinC 2021. https://arxiv.org/pdf/2109.12063
   - ECG classification (PhysioNet/CinC 2021, not MIT-BIH beats). Adam, 40 epochs, "SWA was applied for the last 13 epochs". SWA is combined with DivideMix and model ensembling; I found no SWA-only ablation in the paper.
4. Enyeart & Lin, "Some Best Practices in Operator Learning", arXiv 2412.06686 (preprint). https://arxiv.org/pdf/2412.06686
   - Dynamical-system operator learning (DeepONet, FNO, Koopman AE), base LR 0.001; the optimizer is not stated in the SWA section I read. Quote: "stochastic weight averaging improved the accuracy of the model when the learning rate was the same or one tenth of the original learning rate ... When the learning rate was significantly bigger than the original learning rate, the model preformed worse." Caveat: their own Table 7 (DeepONet, KdV: none 1.261e-2 vs SWA LR 1e-4 4.700e-2) and Table 9 (pendulum, SWA LR 1e-3: 4.919e-4 vs none 4.370e-4) contradict "In each experiment".
- No paper applying SWA to Transformer long-horizon forecasting (ETTh1/ETTm1) or to reconstruction-based time-series anomaly detection was found. The searches were arXiv API abstract queries ("stochastic weight averaging" AND time series / forecasting; "weight averaging" AND anomaly; SWA AND ECG) plus web searches.

### 2.4 SWA or weight averaging in spiking neural networks: no direct SWA result found in this search (model EMA in a Spiking Transformer recipe exists; see the correction below)
- Searches: arXiv API abstract queries (`"weight averaging" AND spiking`: 4 hits, none relevant; `"stochastic weight averaging" AND (SNN OR neuromorphic)`: 0 hits), Semantic Scholar search (one query answered, no SNN+SWA paper; later queries rate-limited, HTTP 429), and several web searches. I found no paper that applies SWA, LAWA, or EMA of weights to a surrogate-gradient SNN or a spiking Transformer. This is a negative search result, not proof of absence; Google Scholar full-text search was not used.
- **Correction (2026-12-22, Codex audits AN P3-1 / AQ P3-1).** Model EMA of weights has been used in Spiking Transformer training: Hybrid Attention Spike Transformer (2025; https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/csy2.70010), Table 1, AdamW with model EMA, decay 0.99996. This citation comes from the auditor; I did not open the source. It is EMA as part of a training recipe, not a tested effect of uniform-average SWA. So the claim above is limited to: no direct SWA (uniform trajectory averaging) result for SNNs or spiking Transformers was found in this search.
- Tangential only:
  - Motta & Nanni, arXiv 2603.13037 (abstract opened via the arXiv API). This is federated averaging across separately trained on-chip STDP models (binary weight updates). Quote: "element-wise weight averaging (FedAvg) destroys it (p = 0.002)". It is a cross-model, cross-basin setting, not trajectory averaging.
  - Flatness work in SNNs: Nicholson, "Sharpness Aware Surrogate Training for Spiking Neural Networks", arXiv 2603.18039, and arXiv 2604.09696 (abstracts opened). These use SAM, not averaging.
  - Spikformer reference code (https://raw.githubusercontent.com/ZK-Zhou/spikformer/main/cifar10/train.py, timm-derived) has `--model-ema` with `default=False` and decay 0.9998. Neither cifar10.yml nor imagenet.yml contains "ema", so the published configs do not enable it (grep only).

---------------------------------------------------------------------------------------------------

## 3. Early stopping and best-validation selection

- Original SWA: no validation set is used. The start is a fixed budget fraction (≈ 0.75 B), the length is 0.25 / 0.5 / 0.75 B, and the budget is "epochs required ... until convergence with conventional SGD".
- In later work it is common to tune the start (and sometimes the end) on a held-out validation set:
  - Kaddour et al. 2022: start E ∈ {0.5T, 0.6T, 0.75T, 0.9T} chosen on held-out validation (Sec. 2.1). Starts chosen per task ranged 50 % to 90 % (Tables 6 to 11).
  - SWAD (Cha et al. 2021). Quote: "we search the start iteration (when the validation loss achieves a local optimum for the first time) and the end iteration (when the validation loss is no longer decreased, but keep increasing). More specifically, we introduce three parameters: an optimum patient parameter Ns, an overfitting patient parameter Ne, and the tolerance rate r". They used Ns = 3, Ne = 6, r = 1.2 / 1.3, evaluated every 50 to 500 iterations. Their ablation warns against picking the window that maximizes validation accuracy. Quote: "We also evaluate SWADfit-on-val that uses the range achieving the best performances on the validation set, but it becomes overfitted to the validation, results in lower performances than SWAD." (Table 5: 82.4 vs 83.0 out-of-domain average.)
  - Morales-Brotons et al.: 80/20 train/validation split; "perform hyperparameter optimization on the validation set, including the early stopping epoch for EMA ... Finally, we train on the full training data using the selected hyperparameters and evaluate on the test set. Note that early stopping is not tuned again on the test set."
  - SWALP (Yang et al., ICML 2019, https://arxiv.org/pdf/1904.11943): "Based on a held-out validation set, we find the learning rate schedule for SWALP."
  - Model soups, greedy soup. Quote: "only keeping the model in the soup if performance on a held out validation set (disjoint from the training and test sets) improves." Greedy soups "avoid adding in models which may lie in a different basin".
  - LAWA suggests: "Another heuristic might be to collect a checkpoint whenever the validation loss has not improved [28]" (untested there).
  - ReNF: early stopping is run on the EMA shadow model's validation loss.
- There is no single standard protocol. A defensible pre-registrable choice is either (i) a fixed fraction (original SWA), or (ii) a validation-loss rule fixed in advance (SWAD-like). Both should avoid choosing the window by its own best validation score (SWAD fit-on-val result) and must never use test data.
- Consequence for MIT-BIH: the stored protocol (VAL=0) has no validation split (the last epoch is evaluated on test), so the SWA start, length, LR and snapshot rate must be fixed a priori. **Correction (2026-12-22, AN P3-3 / AQ P3-1):** our VAL=1 option holds out fold 0 of `StratifiedKFold(5, shuffle=True, random_state=42)` over the training-file beats (`dataloader.py:371-386`). The code does not split by patient; whether one patient's beats fall on both sides cannot be settled without patient identifiers. qa23 uses VAL=1 and still fixes every SWA choice a priori. Tuning them would need a new pre-registered patient-disjoint split carved from the training records, followed by retraining on the full training set.

---------------------------------------------------------------------------------------------------

## 4. PyTorch 1.12.0 `torch.optim.swa_utils`, verified against the tag source

Opened:
- https://raw.githubusercontent.com/pytorch/pytorch/v1.12.0/torch/optim/swa_utils.py (raw view of github.com/pytorch/pytorch/blob/v1.12.0/torch/optim/swa_utils.py), 287 lines, sha256 0463ba480499ee3ed47635bfdb3439c57675be0ec0e6788760cba993fff57140.
- The installed copies in the local envs `ts_snn` (torch 1.12.0) and `snn_recall` (torch 1.12.0+cu113) are byte-identical to this tag file (same sha256; `diff` reports identical).
- Docs: https://raw.githubusercontent.com/pytorch/pytorch/v1.12.0/docs/source/optim.rst (SWA section) and https://docs.pytorch.org/docs/1.12/optim.html (rendered 1.12 page; WebFetch confirmed the same sentences).
- Also https://raw.githubusercontent.com/pytorch/pytorch/v1.12.0/torch/nn/modules/batchnorm.py and .../torch/optim/lr_scheduler.py at v1.12.0.

### 4.1 AveragedModel(model, device=None, avg_fn=None, use_buffers=False)
- `self.module = deepcopy(model)`. The default avg_fn is `averaged + (model_param − averaged)/(num_averaged + 1)`, an equal-weight running mean. The first `update_parameters` call copies the model (n_averaged = 0). Probe T1b confirms the parameters equal the mean of the snapshots.
- `use_buffers` exists in 1.12.0, default False. Docstring: "if True, it will compute running averages for both the parameters and the buffers of the model."
- With use_buffers=False in 1.12.0, buffers are never touched after construction. The averaged copy keeps the BN running stats present at `AveragedModel(...)` time (probe T1: unchanged after 5 updates). The docs example constructs AveragedModel before training starts, so without `update_bn` the averaged model would carry the untrained epoch-0 BN stats.
- Version difference: the local torch 2.0.1 file (/home/anaconda3/lib/python3.11/site-packages/torch/optim/swa_utils.py) adds "If not apply running averages to the buffers, keep the buffers in sync with the source model", copying buffers on every update. Code tested on 2.x therefore behaves differently on 1.12.0.
- With use_buffers=True, running_mean and running_var are averaged across snapshots. This is an average of the snapshots' EMA statistics, not the statistics of the averaged weights. `num_batches_tracked` (int64) is also averaged, and the float result truncates on copy (probe T2: [1, 2, 3, 4] → 1). That is harmless when BN momentum is a number.
- Docstring note. Quote: "Empirical evidence has shown that updating the statistics in normalization layers increases accuracy, but you may wish to empirically test which approach yields the best results in your problem." Also: "avg_fn is not saved in the state_dict of the model."
- SNN-specific (probe T8a, SpikingJelly 0.0.0.0.14, torch 1.12.0+cu113): if the model's LIF neurons still hold a membrane tensor from a forward pass with autograd (no `functional.reset_net`), `AveragedModel(model)` fails inside deepcopy with "RuntimeError: Only Tensors created explicitly by the user (graph leaves) support the deepcopy protocol at the moment". After `reset_net` it works (T8b). SpikingJelly neuron state lives in `_memories` (v, v_threshold, v_reset), not in `buffers()`, so `use_buffers=True` never averages neuron state. Only BN buffers appear (T8b). Learnable thresholds or time constants that are `nn.Parameter`s are averaged like any weight.

### 4.2 update_bn(loader, model, device=None) (decorated `@torch.no_grad()`)
- Source behaviour, line by line. For every `torch.nn.modules.batchnorm._BatchNorm` module it sets `running_mean = zeros`, `running_var = ones`, saves momentum, then sets `momentum = None` and `num_batches_tracked *= 0`. It calls `model.train()`, then for each batch does `if isinstance(input, (list, tuple)): input = input[0]`, optionally `.to(device)`, and calls `model(input)`. Finally it restores each BN's momentum and calls `model.train(was_training)`.
- momentum=None means a cumulative average. batchnorm.py v1.12.0: `if self.momentum is None:  # use cumulative moving average  exponential_average_factor = 1.0 / float(self.num_batches_tracked)`. Every batch gets equal weight regardless of its size. Probe T3: running_mean equals the mean of per-batch means and does not equal the pooled sample mean when the last batch is small. running_var equals the mean of the per-batch unbiased variances.
- Inputs: only `input[0]` is passed, as a single positional argument. A forward that needs extra arguments raises TypeError (probe T4: "missing 1 required positional argument: 'x_mark'"), and a dict batch fails (T4b). The 1.12 docs warning says: "update_bn() assumes that each batch in the dataloader loader is either a tensors or a list of tensors where the first element is the tensor that the network swa_model should be applied to. If your dataloader has a different structure, you can update the batch normalization statistics of the swa_model by doing a forward pass with the swa_model on each element of the dataset."
- Recurrent or neuron state: update_bn never resets state between batches. With a carried state, the BN statistics change (probe T5, toy recurrent module: max |Δ running_mean| 0.275; probe T8c, real SpikingJelly LIF followed by BN: max |Δ| 0.011 with vs without per-batch `reset_net`). Our training loop resets before every batch (nsmt_base/forecasting/train.py: `x, y, _, _ = batch` then `functional.reset_net(model)` then `model(x)`). So update_bn must be given a wrapper whose forward calls `reset_net` first; it can also be reimplemented with the same steps. The 4-tuple batch itself is fine because input[0] is x. The ECG loader returns `(data, label)`.
- Train mode side effects:
  - (a) Dropout and DropPath are active during the pass (probe T6: running_var with dropout 0.664 vs 0.196 without, toy case). This matches how running stats are collected during training, but it makes the pass stochastic, so fix the seed.
  - (b) `model.train(was_training)` resets every submodule to the top-level flag. A BN deliberately kept in eval inside a training-mode model is switched back to train, and its running stats are overwritten, because all _BatchNorm modules are reset (probe T9). This matters for nsmt_base/forecasting/ours.py, which puts BatchNorm1d modules in eval for `train_mode` not in {'training', 'pre_training'}.
- Only `_BatchNorm` subclasses are reset. LayerNorm has no running stats. A custom BN written with `F.batch_norm` and its own buffers would be skipped silently.

### 4.3 SWALR(optimizer, swa_lr, anneal_epochs=10, anneal_strategy='cos', last_epoch=-1)
- Formula (source): `step = self._step_count - 1` (and `max(1, step)` if anneal_epochs == 0). `t = clamp(step / max(1, anneal_epochs), 0, 1)`. alpha is t ('linear') or (1 − cos(π t))/2 ('cos'). `lr_new = swa_lr·alpha + lr_prev_initial·(1 − alpha)`, where the starting LR is recovered from the current `group['lr']` by inverting the previous alpha. Net effect: SWALR anneals from whatever LR the optimizer has when SWALR's stepping begins to swa_lr over `anneal_epochs` calls of `.step()`, then holds swa_lr constant. Annealing counts scheduler steps, not epochs; if you step per iteration, it counts iterations.
- Probes: T7b (cos, 4 steps, 1e-3 → 1e-4) gave 0.001, 0.000868, 0.00055, 0.000232, 0.0001, then constant. T7c (linear) gave 0.001, 0.000775, 0.00055, 0.000325, 0.0001. T7d: cosine stepped for epochs < 20, then only SWALR; the anneal starts from the cosine LR at the switch (0.00025 → 0.000238 → 0.000213 → 0.0002).
- Pitfall T7a/T7g: with `anneal_epochs=0`, constructing SWALR immediately sets lr = swa_lr. The base-class `__init__` calls `step()`, and with anneal_epochs = 0 the code forces step ≥ 1, so alpha = 1. If SWALR is constructed at the start of training, as in the docs example, a recursive `CosineAnnealingLR` then continues from swa_lr: 0.0002, 0.000199, ... instead of 0.001, 0.000997, ... With the default anneal_epochs = 10, construction leaves the LR unchanged.
- Interaction with another scheduler: the 1.12 docs pattern steps only one scheduler per epoch (`if epoch > swa_start: swa_model.update_parameters(model); swa_scheduler.step() else: scheduler.step()`). Stepping both is not coordinated. In probe T7e (SWALR with anneal 0 plus ReduceLROnPlateau, both stepped, loss worsening), SWALR resets the LR to swa_lr every step and the plateau scheduler halves it again. The LR alternates 2e-4 / 1e-4 instead of the plateau's cumulative 1e-4 → 5e-5 → ... In v1.12.0, `ReduceLROnPlateau` is a plain `object` that writes `group['lr']` directly. timm schedulers (used by our MIT-BIH pipeline via timm) also write `group['lr']`, so the same conflict applies.
- AdamW coupling: PyTorch AdamW multiplies weights by (1 − lr·weight_decay) each step (probe T7f: 0.999 for lr 1e-2, wd 0.1). A constant swa_lr therefore also fixes the effective decay strength during the SWA phase. SWALR does not reset the Adam moment buffers.

---------------------------------------------------------------------------------------------------

## 5. Theory caveats

### 5.1 Why averaged weights need BN recomputation
- SWA paper: the running stats of w_SWA "are not collected during training" (quote in 1.2). They are statistics of other weights.
- REPAIR (Jordan, Sedghi, Saukh, Entezari, Neyshabur; arXiv 2211.08403 v3, https://arxiv.org/pdf/2211.08403; ICLR 2023 per https://iclr.cc/virtual/2023/poster/10833, opened) names the failure mode. Quote: "variance collapse: interpolated deep networks suffer a collapse in the variance of their activations, causing poor performance". Also: "for architectures which contain BatchNorm after every convolutional layer, applying REPAIR only to convolutional layer outputs is mathematically equivalent to resetting the BatchNorm statistics of the network. Performing such a reset on averaged networks goes back to (Izmailov et al., 2018)". Caveat: their setting is interpolation between independently trained, permutation-aligned networks, not a single trajectory. They also note "LayerNorm networks are unique in reaching a relatively low barrier before REPAIR".
- EMA paper: large averaging windows "fail unless BN stats are recomputed"; recomputing "always improves generalization" (quote in 2.1).
- LAWA: with only the k = 5 to 10 latest checkpoints, copying the last BN stats worked about as well (quote in 2.1). So the need grows with window length.
- SNN-specific (my inference, not tested in any paper found): BN in a spiking net sets the input current relative to a fixed threshold, so stale or mismatched BN stats shift firing rates as well as accuracy. Re-measure firing rate and synaptic-operation energy on the averaged model after update_bn. Do not reuse the last-epoch numbers.

### 5.2 Weight averaging with hard thresholds (spikes)
- SWA's ensemble argument (Sec. 3.5) assumes f is "twice continuously differentiable function with respect to w". A deterministic LIF network with Heaviside spikes is not. Gygax & Zenke (arXiv 2404.14964 v3, https://arxiv.org/pdf/2404.14964; the Neural Computation 37(5) venue comes from a search-result listing only, because the MIT Press page returned 403, so the venue is UNVERIFIED). Quote: "SNN models ... are not differentiable due to the binary nature of the spike, which precludes the use of standard gradient-based training techniques based on back-propagation". For a fixed input, the output is piecewise constant in w (my inference from the Heaviside forward). **Correction (2026-12-22, AN P3-2 / AQ P3-1):** this overgeneralizes. The spike trains are piecewise constant in w, but the whole-network output is not in general: real-valued paths such as the membrane query and the linear head are continuous in w. The correct statement is that the hard threshold means the smoothness assumption of SWA §3.5 cannot be guaranteed in general, and the first-order argument does not carry over through the spiking units. The averaged model's accuracy and firing change are checked empirically. Whether the averaged weights stay in a good region is an empirical question.
- Related statement from a non-SNN source, abstract only: Le, "Training Non-Differentiable Networks via Optimal Transport", TMLR (arXiv 2605.01928 v4). Quote: "Hard thresholds, quantization, and discrete routing can produce training losses with flat regions and jumps, where ordinary gradients vanish or are undefined."
- Closest empirical precedent, also not spikes: SWALP evaluates averaged full-precision weights with quantized activations. Quote: "During inference, we use the full precision average as the weight in forward propagation and keep activations in 8 bits". 8-bit steps are much finer than binary spikes, so this is weak support.
- I found no analysis of weight averaging across binary or spiking activations. Treat it as an open question and test it directly (linear-path checks in 5.3, with hard spikes in the forward pass and BN recomputed at each point).

### 5.3 Linear mode connectivity requirement and how it is checked
- The averaged checkpoints must lie in one low-loss basin. SWA claims this for its own trajectories ("same basin of attraction as SGD", Fig. 5). Greedy soups exist because of the opposite case ("models which may lie in a different basin").
- Frankle, Dziugaite, Roy, Carbin, "Linear Mode Connectivity and the Lottery Ticket Hypothesis", ICML 2020 (https://arxiv.org/pdf/1912.05671 v4).
  - Definition. Quote: "Let Eα(W1, W2) = E(αW1 + (1 − α)W2) for α ∈ [0, 1] ... Let Esup(W1, W2) = supα Eα(W1, W2) ... The error barrier height on the linear path between W1 and W2 ... is Esup(W1, W2) − Ē(W1, W2)".
  - Check. Quote: "Empirically, we consider instability < 2% to be stable ... We use 30 evenly-spaced values of α, and we average instability from three initializations and three runs per initialization". The 2 % margin was set for their image benchmarks; it is not a universal constant.
  - Quote: "every network becomes stable early in training, meaning the outcome of optimization from that point forward is determined to a linearly connected minimum" (vision networks). Whether this holds for our SNN within a 30-epoch budget is unknown.
- How it is checked in practice: linear interpolation of train and test (or validation) loss/error between endpoints. SWA paper Fig. 5 uses SWA ↔ SGD. Kaddour et al. 2022 Fig. 5 / App. A.3 use Adam ↔ SWA solutions. Frankle uses the barrier on 30 α points. With BN, recompute BN at each interpolated point; otherwise variance collapse inflates the barrier (REPAIR).

---------------------------------------------------------------------------------------------------

## Recommended minimal protocol (pre-registrable; same recipe for our model AND a spiking Transformer baseline)

Principle: the claim tested is not "SWA helps our model". It is the interaction Δ_ours − Δ_base, where Δ = (averaged model) − (current-recipe model) on the same seed. Apply the identical SWA code path to (i) our model and (ii) the spiking Transformer baseline (e.g. Spikformer(DE)). Optionally add the existing memoryless or ablation controls. A gain shared by both is a recipe gain, not a property of our model. Comparisons of our model against the baseline should then be made SWA vs SWA, alongside the current-recipe comparison.

Arms per model (paired by seed):
- A0 current recipe. MIT-BIH: last-epoch weights. Forecasting: best-validation checkpoint. Re-run as a reproduction gate against stored rows.
- A1 "pure averaging" on the same trajectory as A0, with no LR change and zero extra training. This isolates the averaging operation (Guo et al.; Kaddour et al. average baseline iterates directly).
  - MIT-BIH: uniform average of end-of-epoch weights from a fixed start of about 0.75 B, as in the original paper. With B = 30 that is epochs 23 to 30, 8 snapshots (my arithmetic). Fix the start before seeing results.
  - Forecasting: uniform average of the k latest per-epoch checkpoints ending at the early-stopping best epoch e*, with k fixed in advance (LAWA default k = 6; LAWA reports k > 16 worse). As a secondary arm, average from e* to the stopping epoch.
- A2 SWA proper. Same total epochs as A0; at the fixed start, stop stepping the base scheduler (cosine/timm or ReduceLROnPlateau) and switch to a constant swa_lr via SWALR (anneal_epochs ≥ 1, constructed at swa_start or with anneal_epochs > 0; never both schedulers stepped). Average one snapshot per epoch. Pre-register swa_lr as a fixed fraction of each model's own peak LR. The SWA paper's choices were 0.1 to 0.5× the initial LR ("intermediate value"). Also record A2-last (the last iterate of the SWA phase) so the schedule effect and the averaging effect separate.
- Forecasting with early stopping: either keep the early-stopping rule on the base model and add A1 only, or pre-register early stopping on the averaged model's validation loss, as ReNF does with EMA, with BN recomputed before each validation pass. Do not choose the averaging window by its own best validation score (SWAD fit-on-val overfit). Test data is never used for selection.
- Anomaly detection: recompute the detection threshold from the averaged model's scores with the unchanged rule. Report the score distribution shift. Note the one negative SWA result in time-series anomaly detection (UTOPYA, confounded).

Fixed elements for both models: same start fraction, same snapshot frequency, same swa_lr ratio, same BN recomputation, same seeds (e.g. the 5 used before), same metrics, same energy estimator, and your existing decision rule (|mean| and seed-count thresholds; adoption bar with energy limit), applied to Δ and to the interaction.

Checks (each should pass before results are read):
1. Environment: torch.__version__ == 1.12.0 and swa_utils.py sha256 0463ba48…7140 (tag file). Do not rely on 2.x buffer-sync behaviour.
2. Neuron state: call `functional.reset_net` before constructing AveragedModel (deepcopy fails otherwise), before every forward in the BN pass, and before every evaluation batch. Assert the membrane state is reset at batch start.
3. Averaging correctness: `n_averaged` equals the planned snapshot count, and the averaged parameters equal the offline mean of the saved snapshot state_dicts (max abs diff ≤ 1e-6).
4. BN: a custom update_bn wrapper (reset_net, then forward on x only) over the full training loader, once at the end and before any validation use. Fix the seed (dropout or DropPath active). Check after it: `num_batches_tracked` equals the number of batches, momenta and module modes are restored, and deliberately frozen BN modules are handled as intended (stock update_bn unfreezes them). Report a no-recompute diagnostic (stale BN) beside it.
5. LR trace: log the per-epoch LR of the optimizer for every arm. Assert the base scheduler is not stepped after swa_start and the constant-phase LR equals swa_lr. Log AdamW weight decay, since its effective strength scales with LR.
6. Same-basin check: train loss and validation error along w(t) = (1 − t)·w_A0 + t·w_avg and between the first and last averaged snapshot (11 or more points; Frankle used 30), with hard spikes and BN recomputed at each point. Report the barrier Esup − Ē and pre-register a threshold. Frankle's < 2 % is an image-task convention. Use training or validation data, not test.
7. Spiking activity: firing rates and synaptic-operation energy re-measured on the averaged model, for both models.
8. Separation: report the individual snapshots ("SWA samples") and A2-last next to the averages, so a gain can be attributed to averaging, to the LR schedule, or to neither.
9. Parity audit: a config manifest showing identical SWA fields for our model and the baseline, differing only in model-specific base hyperparameters such as peak LR.
10. No tuning on test. For MIT-BIH (no validation split in the stored VAL=0 protocol; VAL=1 = stratified fold 0 of the training beats, not patient-disjoint; correction 2026-12-22), all SWA choices are fixed a priori, or tuned on a newly pre-registered patient-disjoint split of the training records followed by retraining.

Known limits to state with any result: SWA evidence is mostly SGD and vision. Under Adam or AdamW the results are mixed, with negative cases for Transformers and NLP (Kaddour 2022) and for Adam on graphs (Guo 2022). The original mechanism's smoothness assumption does not hold for hard-threshold forwards. ~~No prior SWA result exists for SNNs or spiking Transformers, and none for Transformer forecasting on ETT.~~ **Correction (2026-12-22, AN P3-1 / AQ P3-1):** within this search, no direct SWA result was found for SNNs or spiking Transformers (model EMA has been used in a Spiking Transformer recipe; see 2.4), and none for Transformer forecasting on ETT. This is a search result, not proof of absence.

---------------------------------------------------------------------------------------------------

## Reference list (status)
Opened (PDF or source text read):
- Izmailov et al. 1803.05407v3; UAI 2018 PDF 313.
- PyTorch v1.12.0: swa_utils.py, batchnorm.py, lr_scheduler.py, optim.rst; docs.pytorch.org/docs/1.12/optim.html.
- Kaddour 2209.14981; Sanyal et al. 2306.03241; Morales-Brotons et al. 2411.18704; Kaddour et al. 2202.00661; Guo et al. 2201.00519; Cha et al. 2102.08604; Wortsman et al. 2203.05482; Yang et al. 1904.11943; Enyeart & Lin 2412.06686.
- Lu et al. 2509.25914v6; Pessoa et al. 2605.18188; Seki et al. 2109.12063.
- Frankle et al. 1912.05671; Jordan et al. 2211.08403; Gygax & Zenke 2404.14964.
- Spikformer train.py (GitHub raw).
Abstract only (arXiv API): 2605.01928 (Le), 2603.13037 (Motta & Nanni), 2603.18039 and 2604.09696 (Nicholson).
UNVERIFIED (cited second-hand, not opened): Polyak & Juditsky 1992; Ruppert 1988; Mandt et al. 2017; Garipov et al. 2018 (FGE); Cai et al. 2021 (EMA BN); Entezari et al. 2021; Ainsworth et al. 2022.

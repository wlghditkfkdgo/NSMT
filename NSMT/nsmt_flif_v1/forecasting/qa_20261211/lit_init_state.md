# Non-zero initial state in SNNs / RNNs — literature notes

Written 2026-12-11 19:05 KST. Web research only. "Verified" below means I opened the paper text
(PDF converted with pdftotext), the official code, or the bibliographic record in this session; the
exact thing opened is named per entry. Numbers are copied from the opened text; nothing is from memory.
Downloaded PDFs / code used for the checks: `scratchpad/lit/pdf/`, `scratchpad/lit/code/`.

Legend for "verified?": yes = paper text or code opened; partly = only abstract / record / a
secondary source opened; no = not opened.

---------------------------------------------------------------------------------------------------

## 1. ANN-to-SNN conversion: optimal / shifted initial membrane potential

Setting common to all of family 1: a trained ANN is converted, IF neurons, a STATIC image is presented
for T steps, the firing rate over T steps must match the ANN activation. The initial potential is a
rounding-offset correction (it turns floor into round). This is a rate-code argument; it does not
transfer as such to a T = N sequence where each step sees a different token.

### 1a. Bu, Ding, Yu, Huang — "Optimized Potential Initialization for Low-latency Spiking Neural Networks", AAAI 2022
- arXiv 2202.01440; AAAI 36(1):11-20, doi 10.1609/aaai.v36i1.19874. verified: yes (full text).
- What: every neuron of layer l starts at v^l(0) = V_th^l / 2 (a constant, analytically derived, not
  learned; per layer because the threshold is per layer).
- Theorem 1 (quoted): "The expectation of square conversion error reaches the minimum value when the
  initial value v^l(0) is V_th^l/2, meanwhile the expectation of conversion error reaches 0".
  Assumption: piecewise-uniform distribution of the pre-activation.
- Motivation text: with zero init "the neurons in converted SNN take a long time to fire the first
  spike, and thus the network is 'inactive' in the first few time-steps".
- IMPORTANT for us — Fig. 2 compares four inits: zero, optimal (V_th/2), random uniform, random
  Gaussian (distribution parameters not given in the text). Quoted: "the performance of converted
  SNNs with non-zero initialization (orange, green and red curves) is much better than that of the
  converted SNN with zero initialization (blue curve), and the converted SNN with optimal
  initialization achieves the best performance. Moreover, the SNN with zero initialization cannot
  work if the latency is fewer than 10 time-steps." With > 256 steps all inits reach the ANN accuracy.
- Constant-init sweep (Fig. 3 / Fig. 5): "the optimal initial value is always between 0.4 and 0.6"
  (threshold normalised to 1).
- Numbers: CIFAR-10 93.38 % top-1 at 16 steps (abstract); VGG-16 90.96 % at 8 steps; ImageNet 64.70 %
  at 32 steps and 72.47 % at 64 steps; applied to other conversion methods: RMP model +20 %p (87 vs
  67 %) at 64 steps, RNL model +45 %p (70 vs 25 %) at 32 steps.

### 1b. Bu, Fang, Ding, Dai, Yu, Huang — "Optimal ANN-SNN Conversion for High-accuracy and Ultra-low-latency Spiking Neural Networks", ICLR 2022
- arXiv 2303.04347 (journal-ref field: ICLR 2022). verified: yes (full text).
- What: the source ANN is trained with a quantization clip-floor-SHIFT activation (shift phi = 1/2);
  in the converted SNN, quoted: "we set the initial membrane potential v^l(0) in converted SNN as
  theta^l/2 to match the optimal shift phi = 1/2 of quantization clip-floor-shift activation".
  Not learned. Theorem 2: with shift 1/2 the expected conversion error is zero even when the ANN
  quantization steps L differ from the SNN steps T.
- Effect: Fig. 4 compares with / without the shift term (curves; I did not extract numbers).

### 1c. Hao, Ding, Bu, Huang, Yu — "Bridging the Gap between ANNs and SNNs by Calibrating Offset Spikes", ICLR 2023
- arXiv 2302.10685. verified: yes (full text).
- What: "offset spike" = desired minus actual spike count of a neuron. In a first stage the SNN is
  run, the residual membrane potential tells the sign of the offset spike; in a second stage the
  initial membrane potential of each neuron is shifted up or down by a derived optimal distance
  (Theorem 2) so that it fires one more / one fewer spike. So v(0) is per-neuron AND per-input
  (computed from a first pass over the same sample), not learned, iterative.
- Number: ImageNet 67.12 % top-1 at 6 time-steps (abstract).

### 1d. Related conversion items (lighter check)
- Li, Deng, Dong, Gong, Gu — "A Free Lunch From ANN: Towards Efficient, Accurate Spiking Neural
  Networks Calibration", ICML 2021, arXiv 2106.06984. verified: yes (text). "Potential Calibration":
  "We can directly set v^(l)(0) to T x e^(l+1) to calibrate the initial potential" (e = layer error
  measured on a few calibration samples). Computed, per channel/neuron, not gradient-trained.
- Bojkovic, Anumasa, De Masi, Gu, Xiong — "Data Driven Threshold and Potential Initialization for
  Spiking Neural Networks", AISTATS 2024 (PMLR 238). verified: partly (PDF opened, abstract /
  introduction only): thresholds and initial membrane potentials set per layer from the ANN
  activation statistics.
- Hao, Bu, Ding, Huang, Yu — "Reducing ANN-SNN Conversion Error through Residual Membrane Potential",
  AAAI 2023 (oral), arXiv 2302.02091. verified: partly (abstract only): works on the RESIDUAL
  potential, not on the initial one.
- Deng & Gu — "Optimal Conversion of Conventional ANNs to SNNs", ICLR 2021, arXiv 2103.00476.
  verified: partly (abstract; Bu et al. describe it as a bias / threshold shift, not an initial
  potential).
- Liu et al. — "Efficient ANN-SNN Conversion with Error Compensation Learning", arXiv 2506.01968
  (2025). verified: partly (abstract): "optimized membrane potential initialization strategy".
- Xu, Huang, Dong, Chen, Liu, Yu — "Error Amplification Limits ANN-to-SNN Conversion in Continuous
  Control", ICML 2026, arXiv 2601.21778. verified: partly (abstract). Cross-Step Residual Potential
  Initialization (CRPI): "carries over residual membrane potentials across decision steps". This is
  the one conversion paper with a SEQUENTIAL setting: state carry-over between consecutive inputs
  instead of reset to 0 (see family 5).

---------------------------------------------------------------------------------------------------

## 2. Directly trained SNNs: learnable / data-estimated initial membrane potential

### 2a. Shen, Zheng, Wang, Pan — "Rethinking the Membrane Dynamics and Optimization Objectives of Spiking Neural Networks", NeurIPS 2024
- doi 10.52202/079017-2943 (OpenAlex); proceedings PDF opened (hash a867a94a...); no arXiv version
  found. Code: github.com/StephenTaylor1998/IMP-SNN (not opened). verified: yes (full text).
- What: "We can assign an independent learnable IMP for each spiking neuron." s^[0] in R^N (per
  neuron, shared across samples), initialised s^[0] = Uniform(-lambda, lambda)^N, then trained by
  back-propagation. No extra inference cost (the state buffer exists anyway).
- Setting: direct training (surrogate gradient), static images repeated T steps (ImageNet, T = 4)
  and event-camera frames (CIFAR10-DVS, N-Caltech101, T = 10). Not a token-per-step sequence model.
- Reported effect:
  - CIFAR10-DVS, VGG, T = 10 (Table 4): SDT 83.70 -> IMP + SDT (lambda = 0) 83.70 (no change);
    TET 84.90 -> IMP + TET (lambda = 0) 85.90; TET-S (eps = 0.01) 86.10 -> IMP + TET-S lambda = 0
    86.20, lambda = 0.2 87.10, lambda = 0.4 86.40.
  - ImageNet100, SEW-ResNet18, T = 4: TET 78.50 -> 78.70; SDT 79.10 -> 79.90; LTS 80.20 -> 80.80.
  - ImageNet-1k SEW-ResNet50: 71.83 % (+4.05 over baseline; the gain is IMP + LTS together: LTS
    alone gives +3.46, quoted "with the introduction of the learnable IMP, the accuracy can be
    further increased by 2.2%/1.86%/4.05%" for ResNet18/34/50 = cumulative figures).
  - CIFAR10-DVS 85.9 % at resolution 48 ("2.73% higher than the baseline").
- Authors' own limitation (quoted): "IMP has a small gradient during training, which makes it
  sensitive to initialization (Figure 4). In addition, learnable IMP may lead to an excessive number
  of parameters, as it assigns initial states to each neuron".
- My reading of Table 4: with lambda = 0 (learnable but started at 0) the gain is 0.0 to +1.0 %p; the
  random spread at initialisation (lambda = 0.2) matters as much as the learning, and too wide (0.4)
  loses most of it. So this is in practice "random per-neuron init that is then fine-tuned".

### 2b. Kook, Yu, Oh, Park — "Stabilizing Direct Training of Spiking Neural Networks: Membrane Potential Initialization and Threshold-robust Surrogate Gradient", WACV 2026
- arXiv 2511.08708; doi 10.1109/wacv61042.2026.00820. verified: yes (full text).
- What (MP-Init): one scalar per layer. During training the mean membrane potential at the LAST
  time step U[T] of each layer is tracked in a running mean r (initialised 0); "Before feeding each
  batch into the network (during both training and inference), we initialize the membrane potential
  of every layer to this running mean, i.e., U[0] = r." Not gradient-trained; a statistic, like
  BatchNorm running stats. Deterministic at test time.
- Argument: the membrane potential is a Markov chain with a stationary distribution; "zero
  initialization is a primary contributor to TCS" (temporal covariate shift = distribution of
  membrane / activation differs across time steps); the constant that minimises the expected squared
  gap to the stationary distribution is its mean (Lemma 1).
- Criticism of 2a (quoted): IMP "does not directly address TCS and incurs a large parameter overhead
  scaling with the number of neurons O(N). By contrast, our approach initializes membrane potentials
  at the layer level O(L)".
- Setting: direct training, static images (CIFAR, ImageNet) and DVS-CIFAR10, T = 2 to 10.
- Effect (Table 1, ResNet-19): CIFAR100 T = 4: tdBN 75.55 -> 76.09; TEBN 75.96 -> 76.45; TAB 76.25
  -> 77.24. DVS-CIFAR10 T = 10: tdBN 76.60 -> 77.37; TEBN 75.17 -> 76.70; TAB 76.43 -> 76.93 (the
  pairing baseline / +MP-Init is read from a flattened table; consistent with Table 2: 75.55 -> 76.09
  and 76.60 -> 77.37). Gains are +0.5 to +1.5 %p. Fig. 8: gain holds at equal or lower firing rate.

### 2c. Ding, Zuo, Jing, He, Deng — "Rethinking Spiking Neural Networks from an Ensemble Learning Perspective", ICLR 2025
- arXiv 2502.14218. verified: yes (full text).
- What: not an init method. It treats each time step as a sub-network whose "initial state" is the
  membrane it inherits. Quoted: "the initial membrane potential is usually set to 0 ..., which leads
  to a drastic discrepancy in the membrane potential for the first two timesteps, thus degrading the
  performance". Remedy = membrane potential smoothing (learnable per-layer mixing with the previous
  step) + guidance between adjacent steps.
- NEGATIVE result on random init (Table 1, CIFAR10-DVS, accuracy when inferring with 1..5 steps):
  Vanilla 10.00 / 60.10 / 69.50 / 73.30 / 74.10; Random MP 11.90 / 61.50 / 71.40 / 72.30 / 74.90;
  theirs 66.60 / 74.30 / 75.50 / 75.70 / 76.60. Quoted: "a natural solution is to randomly initialize
  the membrane potential ... similar to (Ren et al., 2023). However, ... this practice (Random MP)
  only slightly alleviates the problem and still struggles to achieve satisfactory performance."
  (Table 1 is from "randomly selected individual models", i.e. single runs.)

### 2d. Other mentions (not opened in full)
- Yan et al. — "Latency and accuracy tradeoffs in Spiking Neural Networks", arXiv 2609.35260 (2026).
  verified: partly (abstract): "bounded tuning of firing thresholds and initial membrane potentials"
  for speech commands (GSCv2, SSC) — a trained initial potential on a real sequence task, details
  not checked.
- Park, Lee, Nam, Yoon — "An Efficient Approach to Boosting Performance of Deep Spiking Network
  Training", NIPS 2016 workshop, arXiv 1611.02416. verified: partly (abstract): initial membrane
  potential "on the backward path" of deep spiking networks affects convergence; different object
  (backward path), old.
- Agrawal et al. — "A Spiking Heterogeneous Harmonic Resonate-and-Fire State Space Model for Time
  Series", ICML 2026: cites 2a (OpenAlex citation list). verified: no (record only; content not
  opened, do not cite for a claim).
- PLIF (Fang et al. ICCV 2021), snnTorch `Leaky` (options seen in code: learn_beta,
  learn_threshold, learn_graded_spikes_factor): learnable time constant / threshold, NO learnable
  initial potential. snnTorch code opened; PLIF not opened.

---------------------------------------------------------------------------------------------------

## 3. Random initial membrane potential (recurrent / sequence SNNs, simulations)

### 3a. Yin, Corradi, Bohte — "Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks", Nature Machine Intelligence 3:905-913 (2021)
- doi 10.1038/s42256-021-00397-w; arXiv 2103.12593. verified: yes (arXiv text + official code
  byin-cwi/Efficient-spiking-networks).
- Paper (Methods, quoted): "For all neurons, the starting value of the membrane potential is
  initialized with a random value distributed uniformly in the range [0, theta]." (theta =
  threshold). No ablation against zero; stated as part of the initialisation recipe.
- Code: SHD script `mem_layer1 = torch.rand(batch_size, hidden)` (zeros version commented out);
  GSC layers: one layer `torch.rand(...) * b_j0`, others `torch.zeros` with the rand line commented
  out. So the authors themselves used both.
- Setting: direct training (surrogate gradient, BPTT), recurrent SNN, REAL sequences (ECG, SHD, SSC,
  GSC, S-MNIST) — the closest setting to ours among the random-init precedents.

### 3b. Zheng, Zhong, Hu, Xiao, Wu, Yu, et al. — DH-SNN, "Temporal dendritic heterogeneity incorporated with spiking neural networks for learning multi-timescale dynamics", Nature Communications 15:277 (2024)
- doi 10.1038/s41467-023-44614-z. verified: yes for the code (github.com/eva1801/DH-SNN,
  SHD/SNN_layers/spike_dense.py, spike_rnn.py, s-mnist main); main article HTML opened.
- Code: `set_neuron_state(batch_size)`: `self.mem = torch.rand(batch_size, output_dim)`,
  `self.spike = torch.rand(batch_size, output_dim)`; dendritic current `d_input` zeros (rand in one
  variant). Uniform [0, 1) per neuron AND per sample, redrawn on every forward call (the S-MNIST
  model calls set_neuron_state inside forward with no train / eval switch, so it is random at test
  time too). Default vth = 0.5 in these layers, so about half of the neurons start above threshold.
- The main article text does NOT mention or justify this (searched for "initial": only timing-factor
  initialisation). Supplement not checked. So this is a code practice inherited from 3a, not a
  studied design choice.

### 3c. Bittar & Garner — "A surrogate gradient spiking baseline for speech command recognition", Frontiers in Neuroscience 16:865897 (2022)
- doi 10.3389/fnins.2022.865897. verified: yes (code idiap/sparch `sparch/models/snns.py` + article
  PDF).
- Code: every layer type (LIF, adLIF, RLIF, RadLIF, readout): `ut = torch.rand(batch, hidden)`,
  `st = torch.rand(...)`, adaptation `wt = torch.rand(...)`, under the comment "# Initializations",
  inside the forward pass (so also at test time). The article text does not discuss it (no hit for
  "initial" / "random" in that sense).
- Setting: direct training, real sequences (SHD, SSC, HD, SC), feed-forward and recurrent.

### 3d. Ren, Ma, Chen, Peng, Liu, Zhang, Guo — "Spiking PointNet: Spiking Neural Networks for Point Clouds", NeurIPS 2023
- arXiv 2310.06232; doi 10.52202/075280-1811. verified: yes (full text).
- What: "membrane potential perturbation" (MPP): "we add some membrane potential perturbation
  randomly to initial the spiking neurons ... at each epoch in the training phase"; V_th = 0.5, "The
  initial perturbations, delta, range from 0 to 0.5". Purpose: regularisation / ensemble effect when
  training with ONE time step and inferring with several.
- Setting: direct training, static point clouds.
- Effect (Table 4, trained with 1 step): ModelNet10 inferring 1 / 2 / 3 / 4 steps: without MPP
  91.99 / 92.43 / 92.53 / 92.32, with MPP 91.66 / 92.98 / 92.98 / 93.31. ModelNet40: without 86.98 /
  87.26 / 87.21 / 87.13, with 87.72 / 88.46 / 88.25 / 88.61. Gain +0.5 to +1.5 %p, one case -0.33.

### 3e. Bu et al. AAAI 2022 (see 1a): random uniform / Gaussian init beats zero, loses to V_th/2 (conversion).

### 3f. Zero-init counter-examples among recurrent SNNs
- Bellec, Salaj, Subramoney, Legenstein, Maass — LSNN, "Long short-term memory and learning-to-learn
  in networks of spiking neurons", NeurIPS 2018, arXiv 1803.09574. verified: yes for the official
  code (IGITUGraz/LSNN-official `lsnn/spiking_models.py`): `zero_state` returns tf.zeros for v, z,
  adaptation b. So LSNN starts from ZERO, not random.
- SeqSNN (Lv et al., ICML 2024 time-series forecasting SNNs; microsoft/SeqSNN): `functional.reset_net
  (self)` / `utils.reset` at the start of each forward. verified: yes (code only). Zero reset per
  window is the standard in SNN time-series forecasting code.

### 3g. Neuroscience-style simulation convention
- Maass, Natschlaeger, Markram — "Real-Time Computing Without Stable States: A New Framework for
  Neural Computation Based on Perturbations", Neural Computation 14:2531-2560 (2002), doi
  10.1162/089976602760407955. verified: yes (text). Quoted: "the initial conditions of each leaky
  I&F neuron, that is, the membrane voltage at time t = 0, were drawn randomly (uniform distribution)
  from the interval [13.5 mV, 15.0 mV]" (= reset to threshold). Purpose stated: "these randomly drawn
  initial conditions served as implementation of noise in our simulations (in order to test the
  noise robustness of our approach)".
- Brian2 official example CUBA.py: `P.v = 'Vr + rand() * (Vt - Vr)'`. verified: yes (code). Standard
  practice to avoid all neurons firing in synchrony at t = 0.
- I did not find a paper that STUDIES (ablation with numbers) random initial membrane potential in a
  directly trained recurrent SNN on sequences. In 3a-3c it is an unexamined recipe item.

---------------------------------------------------------------------------------------------------

## 4. RNN / LSTM / reservoir practice

### 4a. Zimmermann, Tietz, Grothmann — "Forecasting with Recurrent Neural Networks: 12 Tricks", in Neural Networks: Tricks of the Trade (2nd ed.), LNCS 7700, pp. 687-707 (2012)
- doi 10.1007/978-3-642-35289-8_37. verified: PARTLY — bibliographic record (OpenAlex) and abstract
  only; the chapter is paywalled and I could not open the text. The trick is described by two
  secondary sources that I did open:
  - Wenke & Fleming 2019 (4d): "Zimmermann et al. proposed a noise term (proportional to the
    back-propagated error) added to the initial hidden state to regularize and stabilize the
    dynamics of the RNN."
  - r2rt blog (4c): "making the magnitude of the initial state noise change according to the
    backpropagated error".
  Do not quote details (formula, trick number) from this chapter without opening it.

### 4b. Echo state networks: washout of the initial transient
- Lukosevicius — "A Practical Guide to Applying Echo State Networks", same book, pp. 659-686 (2012),
  doi 10.1007/978-3-642-35289-8_36. verified: yes (author PDF, Section 4.5 "Initial Transient").
  Quoted: "The initial transient is in essence a result of an arbitrary setting of x(0), which is
  typically x(0) = 0. This introduces an unnatural starting state which is not normally visited once
  the network has 'warmed up' to the task." Rule: "For long sequences discard the initial time steps
  of activations x(n) for training that are affected by initial transient" (tens to hundreds of
  steps).
  DIRECTLY RELEVANT caveat (quoted): "if the data consists of multiple short separate sequences
  (like in sequence classification), 'the initial transient' might be the usual working mode of the
  ESN. In this case discarding the precious (possibly all!) data might be disadvantageous. ... you
  would want to reset the state to some initial (the same) value before each sequence to make the
  classification of sequences independent."
- Jaeger's original echo-state report / tutorial (washout): verified: no (not opened; cited by
  Mohajerin & Waslander as the source of "washout").

### 4c. Blog comparison zero / noisy / learned (the only head-to-head I found for a plain LSTM)
- "Non-Zero Initial States for Recurrent Neural Networks", R2RT blog, 20 Nov 2016 (author name not
  shown on the page). verified: yes (page opened through a summariser tool). Not peer reviewed,
  single run per option.
- Setup: PTB language model, 2-layer LSTM 200 units, state reset between every training step of 50
  tokens (many resets, like our windows). Noise: zero-mean Gaussian added to the initial state,
  switched off at test time.
- Best-validation perplexity (train / validation): zero 96.4 / 162.4; noisy zero 91.4 / 154.3;
  learned variable 84.8 / 147.4; learned + noise 84.3 / 145.3. Conclusion: learned > noisy > zero;
  noise on top of learned is marginal. Caveat in the post: a learned initial state can overfit the
  start of sequences; the idea is "common knowledge" but unevaluated in papers.

### 4d. Learned / input-conditioned initial state
- Forcada & Carrasco — "Learning the Initial State of a Second-Order Recurrent Neural Network during
  Regular-Language Inference", Neural Computation 7(5):923-930 (1995), doi
  10.1162/neco.1995.7.5.923. verified: partly (abstract): learns the initial state with the weights;
  "may be used to improve the learning of regular languages when the size of the network is small".
- Wenke & Fleming — "Contextual Recurrent Neural Networks", arXiv 1902.03455 (2019, preprint, 7
  pages). verified: yes (text). Initial hidden state = small network applied to context (e.g. the
  first input token). On an associative retrieval task the conditioned init "significantly
  outperforms" both zero init and a free learned-parameter init (figure only, no table numbers).
- Mohajerin & Waslander — "Multistep Prediction of Dynamic Systems With Recurrent Neural Networks",
  IEEE TNNLS 30:3370-3383 (2019), doi 10.1109/tnnls.2019.2891257, arXiv 1806.00526 (earlier
  conference version: "State initialization for recurrent neural network modeling of time-series
  data", IJCNN 2017, doi 10.1109/ijcnn.2017.7966138 — record only). verified: yes (arXiv text).
  Compares three inits: (i) washout (zero or random state + run-in period), drawbacks listed: period
  "not fixed and hard to determine", network "may become unstable", washout "does not contribute to
  the learning process"; (ii) learn the initial state as a parameter: "does not provide a mechanism
  to generate the initial state values in general, after the training is finished"; (iii) an
  auxiliary network maps a short input / output history to the initial state — reported to
  outperform washout (helicopter / quadrotor multi-step prediction).
- Beintema, Toth, Schoukens — "Nonlinear state-space identification using deep encoder networks",
  L4DC 2021, arXiv 2012.07697. verified: partly (abstract): data split into independent sections,
  "an encoder function to estimate the initial state at the start of each section" from past
  samples.
- Kemeth et al. — "Initializing LSTM internal states via manifold learning", Chaos 2021, arXiv
  2104.13101, doi 10.1063/5.0055371. verified: partly (abstract).
- DeepAR (Salinas et al.), arXiv 1704.04110. verified: yes (text): "The initial state of the encoder
  h_{i,0} as well as z_{i,0} are initialized to zero"; the conditioning range acts as the warm-up
  and its final state initialises the prediction range. Zero + warm-up-on-context is the mainstream
  forecasting practice.

### 4e. Burn-in / stored state (reinforcement learning with replayed sub-sequences)
- Kapturowski, Ostrovski, Quan, Munos, Dabney — "Recurrent Experience Replay in Distributed
  Reinforcement Learning" (R2D2), ICLR 2019. verified: yes, but the text I opened is the
  under-review OpenReview PDF (references/pdf?id=Hy7PKCFCQ); no arXiv version.
  - Zero start state: simple, but "forces the RNN to learn to recover meaningful predictions from an
    atypical initial recurrent state ('initial recurrent state mismatch')".
  - Stored state: suffers "representational drift" / "recurrent state staleness".
  - Burn-in: "Allow the network a 'burn-in period' by using a portion of the replay sequence" only
    for unrolling; sequences of length m = 80 with burn-in prefix l = 40 or 20. Benefit attributed to
    preventing "'destructive updates' to the RNN parameters resulting from highly inaccurate initial
    outputs on the first few time steps after a zero state initialization".
  - Conclusion: "both stored state and burn-in strategy provide substantial advantages over the
    naive zero state training strategy"; final agent uses both (burn-in 40).
- Hausknecht & Stone — DRQN, arXiv 1507.06527. verified: yes (text): zeroed state per random update
  vs carried state: "both types of updates are viable and yield convergent policies with similar
  performance" (R2D2 paraphrase: "little difference") — a no-difference report.

### 4f. Random / realistic initial states for recurrent sequence models (recent, large scale)
- Buitrago Ruiz & Gu — "Understanding and Improving Length Generalization in Recurrent Models",
  arXiv 2507.02782 (2025; venue not checked). verified: yes (text). Mamba-type models start from
  h_{-1} = 0. Four training interventions on the initial state: (1) Random Noise N(0, sigma^2); (2)
  Fitted Noise (Gaussian with mean / std fitted to final states seen in training, per layer / head);
  (3) State Passing (final state of a DIFFERENT sequence from the previous batch, with zero-init
  dropout p = 0.1); (4) TBTT.
  - (1) "slightly improves the generalization of the 370m model, but does not work for the 780m and
    1.3b models" because i.i.d. Gaussian states are not realistic states.
  - (2) helps 370m and 780m, not 1.3b. (3) and (4) work for all.
  - Train/test: "the random initial state is applied only in training, while a zero-initialized
    state is used for validation. Introducing noise in validation significantly degrades the
    model's performance on the first tokens."
  - Their goal is length generalisation (longer than training), which is not our problem, but the
    ranking "realistic state > fitted noise > i.i.d. noise" and the test-time warning are relevant.

---------------------------------------------------------------------------------------------------

## 5. SNN-specific: initial transient / warm-up / carry-over on sequence tasks

- Honest summary: I found NO paper that studies the initial membrane transient for an SNN on
  time-series forecasting or for a token-per-step (T = N) SNN. arXiv abstract searches for "spiking
  neural" with "burn-in", "initial transient", "warm-up ... membrane", "state reset" returned
  nothing on this. Zero reset per window is the default (SeqSNN code, 3f).
- Yang, Wu, Zhang, Chua, Wang, Li — "Training Spiking Neural Networks with Local Tandem Learning",
  NeurIPS 2022, arXiv 2210.04532, doi 10.52202/068431-0920. verified: yes (text). Online variant:
  "the first few time steps of the firing rate calculation are relatively noisy ... treating the
  first few steps as the warm-up period, during which the parameter updates are not allowed". Table
  5 (CIFAR-10, VGG-16, window 16), T_warm = 2 / 4 / 6 / 8 / 10 / 12 / 14: LIF 91.07 / 92.27 / 92.54
  / 92.71 / 92.73 / 92.74 / 93.00; IF 90.38 / 92.20 / 92.37 / 92.26 / 92.45 / 92.15 / 92.60. This is
  the closest SNN analogue of "discard the first steps from the loss" — static images, layer-local
  rate-matching loss.
- MP-Init (2b) = steady-state initialisation; Ding et al. (2c) = smoothing the first-step
  discrepancy. Both static / DVS classification with T <= 10.
- Xu et al. ICML 2026 CRPI (1d): carry residual membrane potential across consecutive decision steps
  (conversion, continuous control). Abstract only.
- Kang et al. — "Timestep-Compressed Attack on Spiking Neural Networks ...", arXiv 2508.13812
  (2025). verified: partly (abstract): observes "initial timesteps are inefficiently spent
  accumulating membrane potential, a warm-up phase that can be pre-calculated and reused". Supports
  the existence of the transient, in an attack context.
- Event-camera SNNs (Cordone et al. IJCNN 2022, arXiv 2205.04339; Hagenaars et al. NeurIPS 2021,
  arXiv 2106.01862): text searched for reset / warm-up handling; nothing usable found (Cordone:
  "potentials being reset after" each 100 ms sample). No precedent taken from them.

---------------------------------------------------------------------------------------------------

## 6. Negative / cautionary evidence (all quoted items are in sections above)

1. Random init helps only slightly in direct training: Ding et al. ICLR 2025 Table 1 (74.10 -> 74.90
   at 5 steps, 73.30 -> 72.30 at 4 steps; "only slightly alleviates the problem").
2. Learnable per-neuron init: "small gradient ... sensitive to initialization", parameter count =
   number of neurons (Shen et al. NeurIPS 2024 limitations); learnable-from-zero with the standard
   loss gave exactly no gain (83.70 -> 83.70, CIFAR10-DVS); too wide a random range loses the gain
   (87.10 at lambda 0.2 -> 86.40 at 0.4). MP-Init authors: IMP "does not directly address TCS".
3. Random init at test time: Buitrago Ruiz & Gu: noise at validation "significantly degrades the
   model's performance on the first tokens" -> use noise in training only. The SNN codes of 3a-3c
   draw torch.rand in every forward pass including evaluation, which makes test outputs
   non-deterministic unless the seed is fixed; none of those papers reports the resulting variance.
4. i.i.d. random states are not realistic states: Buitrago Ruiz & Gu (random noise fails on larger
   models; fitted noise and real final states work). Same message as MP-Init (start at the
   stationary mean) and R2D2 (atypical start state).
5. Learned initial state as a free parameter: may overfit the sequence start (r2rt blog); gives no
   input-dependent value at test time (Mohajerin & Waslander); lost to a context-conditioned init
   (Wenke & Fleming).
6. No difference: DRQN zeroed vs carried state "similar performance" (Atari). OPI: with enough
   time steps (> 256) all inits coincide — the init only matters when the sequence is short
   relative to the membrane time constant.
7. Short separate sequences: Lukosevicius — the transient "might be the usual working mode"; reset
   to the SAME value each sequence so that sequences are treated independently (argues against
   per-sample random init at test time and against discarding steps when N is small).

---------------------------------------------------------------------------------------------------

## 7. What has real precedent for a recurrent T = N setting like ours (my assessment)

- Zero reset per window: the default everywhere in sequence SNN code (SeqSNN, LSNN) and in
  forecasting RNNs (DeepAR). Precedent: strong. Known cost: first-token mismatch (R2D2, ESN guide,
  Ding et al.).
- Random uniform U[0, threshold) per neuron per sample: real precedent in directly trained recurrent
  SNNs on real sequences (Yin et al. 2021 paper text; DH-SNN and sparch code), but only as an
  unexamined recipe; no ablation exists; the only direct-training ablations (Ding 2025, Spiking
  PointNet 2023) are on static / DVS data and show about 0 to +1.5 %p, sometimes negative. If used:
  training-only noise with a deterministic test init is the defensible variant (Buitrago Ruiz & Gu;
  Spiking PointNet applies it in training).
- Learnable per-neuron vector (IMP): one peer-reviewed precedent (NeurIPS 2024), static / DVS
  classification only, gains about 0 to +1 %p in the controlled table, sensitive to its own
  initialisation. In a T = N model whose membrane is read out as the query, this is equivalent to a
  learned input-independent offset on the first token that decays with the membrane time constant
  (my inference, not from a paper). RNN analogue: learned h0 (Forcada & Carrasco 1995; r2rt blog:
  learned > noisy > zero on PTB with frequent resets, single run).
- Steady-state / statistic-based init (MP-Init: per-layer running mean of the last-step membrane;
  fitted-noise / state-passing in Buitrago Ruiz & Gu): precedent in direct training (WACV 2026,
  +0.5 to +1.5 %p) and in recurrent sequence models. Cheapest to justify ("start where the state
  usually is"), deterministic at test time, no per-neuron parameters. Caveat: derived for a
  stationary input (same image every step); with token-per-step input the "last-token mean" is only
  an approximation of a typical state.
- Input-conditioned init (encoder from the window / first token -> initial membrane): precedent only
  on the RNN side (Contextual RNN 2019; Mohajerin & Waslander 2019; Beintema et al. 2021), where it
  beat both zero and free-parameter init. No SNN precedent found; would be new for SNNs.
- Warm-up / burn-in / discard first steps from the loss: strong RNN / reservoir precedent (R2D2,
  ESN washout) and one SNN precedent (Local Tandem Learning warm-up, +1.9 %p from 2 to 14 warm-up
  steps). With N = 11 to 84 tokens and a loss on the whole window, the ESN guide's caveat applies:
  for short separate sequences the transient is the working mode, so discarding is costly; a
  burn-in would need extra context before the window (overlap with the previous window), which is
  the DeepAR / R2D2 form.
- Carry-over between windows: precedent in conversion-based control (CRPI, ICML 2026, abstract only)
  and stateful RNN training (state passing / TBTT); it presupposes temporally adjacent windows,
  which our shuffled non-overlapping batches do not provide (state passing from an unrelated
  sequence is the variant that does not need adjacency).
- V_th/2 constant (conversion family): strong precedent but the justification is a rate-code
  rounding argument for a constant input; as a constant non-zero init in direct training it is just
  one point of the "constant init" family, with OPI's sweep (0.4 to 0.6 best) as the only numbers.

## 8. Not verified / gaps
- Zimmermann et al. 2012 chapter text (paywalled): only secondary descriptions.
- Jaeger's echo-state report: not opened.
- DH-SNN supplementary information: not opened (main text has no statement on the random init).
- IMP official code, MP-Init code: not opened (paper text only).
- Agrawal et al. ICML 2026; AAAI paper at ojs.aaai.org article 39769 that cites IMP (blocked by a
  bot check): not opened.
- R2D2: opened the under-review version, not the camera-ready.
- Semantic Scholar search was rate-limited (429); OpenReview blocked except the references/pdf
  endpoint.

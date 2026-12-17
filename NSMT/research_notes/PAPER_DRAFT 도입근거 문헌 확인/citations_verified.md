# Introduction-rationale citations: bibliographic verification

Checked 2026-12-17. Scope: bibliographic metadata plus one short verbatim supporting quote per item. This file gives no opinion on the paper.

Sources used: arXiv export API and arXiv PDFs (pdftotext), Crossref REST API, OpenAlex API, OpenReview API v2 search, NeurIPS proceedings pages and bibtex, PMLR pages, CVF open access, ECVA open-access PDF, PubMed E-utilities (abstracts), PMC E-utilities (full text), HAL API, and the authors' official online edition of *Neuronal Dynamics* (neuronaldynamics.epfl.ch, (c) Cambridge University Press).
Blocked, not bypassed: OpenReview `notes?id=` (403), annualreviews.org (403), sciencedirect.com (403), link.springer.com (redirect to an auth/cookie endpoint).

Quote conventions: quotes are verbatim. Subscripts and math come from PDF text extraction (e.g. `si−1` = s_{i-1}), and `...` marks a cut. Line-break hyphens were restored only where the printed word is hyphenated.

---

### 1. Are Transformers Effective for Time Series Forecasting?
- Authors: Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu
- Venue/Year: Proceedings of the AAAI Conference on Artificial Intelligence 37(9), 11121–11128, 2023 (AAAI-23)
- Link: https://doi.org/10.1609/aaai.v37i9.26317 (arXiv: https://arxiv.org/abs/2205.13504)
- Status: VERIFIED
- Quote (abstract; identical in the AAAI abstract on Crossref and on arXiv): "While employing positional encoding and using tokens to embed sub-series in Transformers facilitate preserving some ordering information, the nature of the permutation-invariant self-attention mechanism inevitably results in temporal information loss."
- Claim check: supported, with one caveat. This is the authors' argument, which they back with empirical studies; it is not a formal proof. "Permutation-invariant" is their word. Strictly, self-attention without positional encoding is permutation-*equivariant* (see extra E1). If the draft states this in its own voice, write "permutation-equivariant" and cite E1, or attribute the wording to Zeng et al.
- How verified: Crossref (DOI, pages, published abstract); arXiv API (abstract).

### 2. A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
- Authors: Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, Jayant Kalagnanam
- Venue/Year: ICLR 2023
- Link: https://openreview.net/forum?id=Jbdc0vTOcol (arXiv: https://arxiv.org/abs/2211.14730)
- Status: VERIFIED
- Quote (abstract): "(i) segmentation of time series into subseries-level patches which are served as input tokens to Transformer"
- Claim check: supported.
- How verified: arXiv API (abstract; comment "Accepted by ICLR 2023"); OpenAlex (ICLR published-version location = the OpenReview forum above). The OpenReview note API returned 403 and was not retried.

### 3. Attention Is All You Need
- Authors: Ashish Vaswani et al. (8 authors: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin)
- Venue/Year: Advances in Neural Information Processing Systems 30 (NIPS 2017)
- Link: https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html (arXiv: https://arxiv.org/abs/1706.03762)
- Status: VERIFIED
- Quote (Sec. 3.5 "Positional Encoding"): "Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence."
- Claim check: supported.
- How verified: NeurIPS proceedings page and bibtex; arXiv PDF text (v7).

### 4. Neural Machine Translation by Jointly Learning to Align and Translate
- Authors: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio
- Venue/Year: ICLR 2015 (oral); arXiv:1409.0473
- Link: https://arxiv.org/abs/1409.0473
- Status: VERIFIED
- Quote (Sec. 3.1 "Decoder: General Description"): "The score is based on the RNN hidden state si−1 (just before emitting yi , Eq. (4)) and the j-th annotation hj of the input sentence."
- Claim check: supported. The paper calls this the "alignment model" scoring the "annotations". "Query" is later terminology, so present it as a mapping, not as Bahdanau's own word.
- How verified: arXiv API (comment "Accepted at ICLR 2015 as oral presentation"); arXiv PDF text (v7).

### 5. A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction
- Authors: Yao Qin, Dongjin Song, Haifeng Chen, Wei Cheng, Guofei Jiang, Garrison W. Cottrell
- Venue/Year: Proceedings of IJCAI 2017, pp. 2627–2633
- Link: https://doi.org/10.24963/ijcai.2017/366 (arXiv: https://arxiv.org/abs/1704.02971)
- Status: VERIFIED
- Quote (Sec. 2.2, "Encoder with input attention"): "we can construct an input attention mechanism via a deterministic attention model, i.e., a multilayer perceptron, by referring to the previous hidden state ht−1 and the cell state st−1 in the encoder LSTM unit"
- Claim check: supported, with one precision. The first-stage (input) attention weights the *driving series (input features)* and is conditioned on the encoder's h_{t-1} and s_{t-1}. The second-stage (temporal) attention weights *encoder hidden states across time* and is conditioned on the decoder's d_{t-1} and s'_{t-1}. If the draft means attention over time steps, cite the temporal-attention stage.
- How verified: Crossref (IJCAI DOI, pages, abstract); arXiv PDF text.

### 6. R-Transformer: Recurrent Neural Network Enhanced Transformer
- Authors: Zhiwei Wang, Yao Ma, Zitao Liu, Jiliang Tang
- Venue/Year: arXiv preprint arXiv:1907.05572, 2019. No peer-reviewed venue was found (OpenAlex lists only arXiv; OpenReview search found no match).
- Link: https://arxiv.org/abs/1907.05572
- Status: VERIFIED (as a preprint)
- Quote (abstract): "The proposed model can effectively capture both local structures and global long-term dependencies in sequences without any use of position embeddings."
- Claim check: supported. In Sec. 1 the LocalRNN processes a sliding local window so that "the global sequential information is also incorporated". Cite it as an arXiv preprint, not as a conference paper.
- How verified: arXiv API and PDF text; OpenAlex; OpenReview search.

### 7. Spikformer: When Spiking Neural Network Meets Transformer
- Authors: Zhaokun Zhou et al. (7 authors: Zhou, Zhu, He, Wang, Yan, Tian, Yuan)
- Venue/Year: ICLR 2023
- Link: https://openreview.net/forum?id=frE4fUwz_h (arXiv: https://arxiv.org/abs/2209.15425)
- Status: VERIFIED
- Quote (abstract): "The SSA mechanism in Spikformer models the sparse visual feature by using spike-form Query, Key, and Value without softmax."
- Claim check: supported.
- How verified: arXiv API (abstract); OpenReview API v2 search (dblp record VUx6o9h1fd, "ICLR 2023", 7 authors); OpenAlex (ICLR published-version location = the forum above). The forum page itself was not fetched (direct note reads return 403).

### 8. Spike-driven Transformer
- Authors: Man Yao et al. (7 authors: Yao, Hu, Zhou, Yuan, Tian, Xu, Li)
- Venue/Year: Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pp. 64043–64058
- Link: https://proceedings.neurips.cc/paper_files/paper/2023/hash/ca0f5358dbadda74b3049711887e9ead-Abstract-Conference.html (DOI 10.52202/075280-2798; arXiv 2307.01694)
- Status: VERIFIED
- Quote (abstract, NeurIPS PDF): "we design a novel Spike-Driven Self-Attention (SDSA), which exploits only mask and addition operations without any multiplication"
- Claim check: supported. The membrane shortcut is in Sec. 3.2: "we leverage the membrane shortcut in the proposed Spike-driven Transformer for four reasons". The paper adopts the membrane shortcut from MS-ResNet (its ref. [26]); for the origin of the membrane shortcut, cite extra E2.
- How verified: NeurIPS proceedings page, bibtex, and camera-ready PDF text; arXiv PDF text.

### 9. Efficient and Effective Time-Series Forecasting with Spiking Neural Networks
- Authors: Changze Lv, Yansen Wang, Dongqi Han, Xiaoqing Zheng, Xuanjing Huang, Dongsheng Li
- Venue/Year: ICML 2024, PMLR 235:33624–33637
- Link: https://proceedings.mlr.press/v235/lv24d.html (arXiv: https://arxiv.org/abs/2402.01533)
- Status: VERIFIED
- Quote (Sec. 3.2 "Temporal Alignment and Spike Encoder"): "To utilize the intrinsic nature of SNN to its best, it’s crucial to align the temporal dimension between time-series data and SNNs."
- Claim check: partially supported; needs rewording. Their "temporal alignment" is not one SNN step per series step. The next sentence reads: "Specifically, we divide a time step ∆T of the time series into Ts segments and each of them allows a firing event for neurons whose membrane potentials surpass the threshold, i.e., ∆T = Ts ∆t." Corrected claim: "Lv et al. align the SNN's temporal dimension with the series' time axis by subdividing each series time step into Ts SNN sub-steps (ΔT = Ts·Δt)." Do not cite it as precedent for a strict one-to-one step mapping.
- How verified: PMLR page metadata; arXiv PDF text.

### 10. SpikeGPT: Generative Pre-trained Language Model with Spiking Neural Networks
- Authors: Rui-Jie Zhu, Qihang Zhao, Guoqi Li, Jason K. Eshraghian
- Venue/Year: Transactions on Machine Learning Research (TMLR), 2024 (accepted 2024; arXiv first posted 2023)
- Link: https://openreview.net/forum?id=gcf1anBL9e (arXiv: https://arxiv.org/abs/2302.13939)
- Status: VERIFIED
- Quote (abstract): "Input tokens are instead streamed in sequentially to our attention mechanism (as with typical SNNs)."
- Claim check: supported. Sec. 1: "Combining recurrent dynamics with linear attention enables our network to stream incoming data word-by-word". The model is a spiking RWKV.
- How verified: OpenReview API v2 search (forum gcf1anBL9e, "Accepted by TMLR", pdate 2024-06; dblp record TMLR 2024); arXiv API and PDF text (arXiv comment "Accepted by TMLR"). **Venue/year correction: TMLR 2024, not an unspecified 2023 venue.**

### 11. Toward Relative Positional Encoding in Spiking Transformers
- Authors: Changze Lv, Yansen Wang, Dongqi Han, Yifei Shen, Xiaoqing Zheng, Xuanjing Huang, Dongsheng Li
- Venue/Year: Advances in Neural Information Processing Systems 38 (NeurIPS 2025; spotlight), pp. 77559–77584
- Link: https://proceedings.neurips.cc/paper_files/paper/2025/hash/6fdbdaf19f4f3f8e2e08aa87987e459c-Abstract-Conference.html (DOI 10.52202/085713-2601; arXiv 2501.16745; OpenReview MDWJlTWZHH)
- Status: VERIFIED
- Quote (Sec. 1, NeurIPS camera-ready): "Existing methodologies for implementing positional encoding in spiking Transformers either suffer from ambiguous spike representations across positions [4, 16], or neglect to integrate relative positional relationships entirely [7]."
- Claim check: supported, with one precision. The paper's focus is *relative* PE. Its abstract says spiking *absolute* PE already exists and helps, and that "how to incorporate relative positional information into SNNs remains a challenge". It also says that adapting ALiBi/RoPE "to spiking Transformers encounters significant challenges". Suggested wording: "positional encoding for binary spike representations is non-trivial: existing spiking PEs give ambiguous spike codes across positions or omit relative position, and standard RPEs (RoPE, ALiBi) transfer poorly."
- How verified: NeurIPS proceedings page, bibtex, and camera-ready PDF text; OpenReview search (NeurIPS 2025 spotlight); arXiv PDF text.

### 12. A hierarchy of intrinsic timescales across primate cortex
- Authors: John D. Murray et al. (11 authors; last author Xiao-Jing Wang)
- Venue/Year: Nature Neuroscience 17(12):1661–1663, 2014
- Link: https://doi.org/10.1038/nn.3862 (PMC4241138)
- Status: VERIFIED
- Quote (abstract): "We measured timescales of intrinsic fluctuations in spiking activity across areas and found a hierarchical ordering, with sensory and prefrontal areas exhibiting shorter and longer timescales, respectively."
- Claim check: supported.
- How verified: Crossref; PubMed abstract (PMID 25383900).

### 13. A reservoir of time constants for memory traces in cortical neurons
- Authors: Alberto Bernacchia, Hyojung Seo, Daeyeol Lee, Xiao-Jing Wang
- Venue/Year: Nature Neuroscience 14(3):366–372, 2011
- Link: https://doi.org/10.1038/nn.2752 (PMC3079398)
- Status: VERIFIED
- Quote (abstract): "These timescales ranged from hundreds of milliseconds to tens of seconds, according to a power law distribution, which is consistent across areas and reproduced by a 'reservoir' neural network model."
- Claim check: partially supported; needs precision. These are memory traces of *past rewards* in monkeys playing a competitive game. The abstract says "one or two time constants of reward memory can be extracted for each neuron in prefrontal, cingulate and parietal cortex". The wide, power-law-distributed range is *across* neurons, not within one neuron. Corrected claim: "Individual cortical neurons carry reward-memory traces with one or two time constants each; across neurons these span hundreds of milliseconds to tens of seconds (power-law distributed)."
- How verified: Crossref; PubMed abstract (PMID 21317906).

### 14. Neural heterogeneity promotes robust learning
- Authors: Nicolas Perez-Nieves, Vincent C. H. Leung, Pier Luigi Dragotti, Dan F. M. Goodman
- Venue/Year: Nature Communications 12:5791, 2021
- Link: https://doi.org/10.1038/s41467-021-26022-3 (PMC8490404)
- Status: VERIFIED
- Quote (Results, "Time scale heterogeneity improves learning on tasks with rich temporal structure"): "We found that heterogeneity in time constants had a profound impact on performance on those training datasets where information was encoded in the precise timing of input spikes"
- Claim check: supported, with one precision. The heterogeneity is in both *membrane and synaptic* time constants (initialization and/or training). Suggested wording: "heterogeneous membrane and synaptic time constants improve SNN learning, most on tasks with rich temporal structure."
- How verified: Crossref (metadata and abstract); PMC full text via E-utilities.

### 15. Temporal dendritic heterogeneity incorporated with spiking neural networks for learning multi-timescale dynamics
- Authors: Hanle Zheng et al. (9 authors: Hanle Zheng, Zhong Zheng, Rui Hu, Bo Xiao, Yujie Wu, Fangwen Yu, Xue Liu, Guoqi Li, Lei Deng)
- Venue/Year: Nature Communications 15:277, 2024
- Link: https://doi.org/10.1038/s41467-023-44614-z (PMC10766638)
- Status: VERIFIED
- Quote (abstract): "The model enables multi-timescale dynamics by automatically learning heterogeneous timing factors on different dendritic branches."
- Claim check: supported.
- How verified: Crossref (metadata and abstract); PubMed/PMC IDs.

### 16. Multi-timescale Representation Learning in LSTM Language Models
- Authors: Shivangi Mahto, Vy A. Vo, Javier S. Turek, Alexander G. Huth
- Venue/Year: ICLR 2021
- Link: https://openreview.net/forum?id=9ITXiTrAoT (arXiv: https://arxiv.org/abs/2009.12727)
- Status: VERIFIED
- Quote (Sec. 2.2 "Combining exponential timescales to yield a power law"): "However, LSTM language models contain many units, each of which can have a different timescale. Thus LSTM language models might approximate power law decay through a combination of exponential functions."
- Claim check: supported. The same section derives that unit timescales should follow an Inverse Gamma distribution. On assigning unit timescales, Sec. 3.1.1 says: "For layer 2, we assigned timescales to each unit by selecting values from an Inverse Gamma distribution."
- How verified: arXiv API (journal_ref "ICLR 2021") and PDF text; OpenAlex (ICLR location = the OpenReview forum above).

### 17. Induction of Multiscale Temporal Structure
- Authors: Michael C. Mozer
- Venue/Year: Advances in Neural Information Processing Systems 4 (NIPS 1991), eds. J. Moody, S. Hanson, R. P. Lippmann, Morgan Kaufmann. The proceedings site and its bibtex give year 1991; the printed volume appeared in 1992. First page 275 (end page not confirmed).
- Link: https://proceedings.neurips.cc/paper_files/paper/1991/hash/53fde96fcc4b4ce72d7739202324cd49-Abstract.html
- Status: VERIFIED
- Quote (abstract): "I propose to achieve this using hidden units that operate with different time constants. Simulation experiments indicate that slower time-scale hidden units are able to pick up global structure, ..."
- Claim check: supported.
- How verified: NeurIPS proceedings page and bibtex. **Year note: the official listing is "NIPS 4 (NIPS 1991)", bibtex year 1991; "1992" is the print year. Either is defensible; use one consistently and keep "vol. 4".**

### 18. Can recurrent neural networks warp time?
- Authors: Corentin Tallec, Yann Ollivier
- Venue/Year: ICLR 2018
- Link: https://arxiv.org/abs/1804.11188 (HAL: https://inria.hal.science/hal-01812064)
- Status: VERIFIED
- Quote (Sec. 2 "Time warpings and gate initialization"): "when characteristic timescales of the sequential data at hand are expected to lie between 𝑇min and 𝑇max , initialize the biases of 𝑔 as − log(𝒰([𝑇min , 𝑇max ]) − 1) where 𝒰 is the uniform distribution"
- Claim check: supported. For LSTMs the "chrono initialization" is b_f ∼ log(U([1, Tmax − 1])), b_i = −b_f, "with 𝒰 the uniform distribution and 𝑇max the expected range of long-term dependencies to be captured".
- How verified: arXiv API and PDF text (page header "Published as a conference paper at ICLR 2018"); HAL API (conference "International Conference on Learning Representation 2018", Vancouver). No OpenReview forum link is given because none was confirmed (OpenReview search found no match, OpenAlex lists no ICLR location, and direct note reads return 403).

### 19. On the Parameterization and Initialization of Diagonal State Space Models
- Authors: Albert Gu, Ankit Gupta, Karan Goel, Christopher Ré (order of the paper's own byline in both the NeurIPS PDF and arXiv). The NeurIPS proceedings page and bibtex list Gu, Goel, Gupta, Ré; if you import that bibtex, fix the order to match the byline.
- Venue/Year: Advances in Neural Information Processing Systems 35 (NeurIPS 2022), pp. 35971–35983
- Link: https://proceedings.neurips.cc/paper_files/paper/2022/hash/e9a32fade47b906de908431991440f7c-Abstract-Conference.html (DOI 10.52202/068431-2607; arXiv 2206.11893)
- Status: VERIFIED
- Quote (Sec. 4 "Initialization of Diagonal State Matrices"): "First, the real part of An controls the decay rate of the function. An = − 1/2 is a good default that bounds the basis functions by the envelope e^(−t/2), giving a constant timescale (Fig. 1 (Right))."
- Claim check: **subtly wrong; reword.** In S4D's recommended initializations (S4D-Lin, S4D-Inv), the *decay rate (real part) is the same* for all state dimensions. What is spread out is the *imaginary part* (oscillation frequencies): "Critically, these should be spread out". Spread in timescale comes from the per-channel step size Δ, initialized log-uniformly in [1e-3, 1e-1] (Listing 1: "Geometrically uniform timescale"). A real spectrum A_n = −(n+1) exists only as the S4D-Real variant. Corrected claim: "S4D uses diagonal (complex) linear state spaces whose state dimensions share a default decay rate but have spread-out frequencies, with per-channel timescales Δ initialized log-uniformly." For "a spread of decay rates near 1 as memory", cite LRU (item 20) instead.
- How verified: NeurIPS proceedings page, bibtex, and camera-ready PDF first page; arXiv PDF text.

### 20. Resurrecting Recurrent Neural Networks for Long Sequences
- Authors: Antonio Orvieto et al. (7 authors: Orvieto, Smith, Gu, Fernando, Gulcehre, Pascanu, De)
- Venue/Year: ICML 2023, PMLR 202:26670–26698
- Link: https://proceedings.mlr.press/v202/orvieto23a.html (arXiv: https://arxiv.org/abs/2303.06349)
- Status: VERIFIED
- Quote (Sec. 3.3 "Benefits of stable exponential parameterization"): "initializing the eigenvalues of Λ on a ring closer to the unit disk (increasing 𝑟min closer to 1 in Lemma 3.2) to bias the network towards longer-range interactions and avoid vanishing gradients."
- Claim check: supported. The eigenvalues are sampled uniformly on the ring r_min ≤ |λ| ≤ r_max (Lemma 3.2).
- How verified: PMLR page metadata; arXiv PDF text.

### 21. Incorporating Learnable Membrane Time Constant To Enhance Learning of Spiking Neural Networks
- Authors: Wei Fang, Zhaofei Yu, Yanqi Chen, Timothée Masquelier, Tiejun Huang, Yonghong Tian
- Venue/Year: ICCV 2021. Pages are 2661–2671 on CVF open access and 2641–2651 in IEEE Xplore (Crossref).
- Link: https://doi.org/10.1109/ICCV48922.2021.00266 (CVF: https://openaccess.thecvf.com/content/ICCV2021/html/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.html)
- Status: VERIFIED
- Quote (abstract, CVF): "propose a training algorithm that is capable of learning not only the synaptic weights but also the membrane time constants of SNNs."
- Claim check: supported.
- How verified: CVF open-access page (abstract, pages); Crossref (IEEE DOI, pages).

### 22. Neuronal spike timing adaptation described with a fractional leaky integrate-and-fire model
- Authors: Wondimu Teka, Toma M. Marinov, Fidel Santamaria
- Venue/Year: PLoS Computational Biology 10(3):e1003526, 2014
- Link: https://doi.org/10.1371/journal.pcbi.1003526 (PMC3967934)
- Status: VERIFIED
- Quote (Discussion, "The biophysical interpretation of the fractional order of a neuron"): "The fractional model exhibits spike adaptation with power-law dynamics by integrating all the past voltage values without any additional adaptation currents."
- Claim check: supported. The abstract adds that the fractional derivative integrates "a temporal weighted voltage trace, also called the memory trace". Results say "the fractional derivative transforms the sub-threshold voltage response to a constant stimulus from exponential to a power-law".
- How verified: Crossref; PubMed abstract; PMC full text.

### 23. Hierarchical process memory: memory as an integral component of information processing
- Authors: Uri Hasson, Janice Chen, Christopher J. Honey
- Venue/Year: Trends in Cognitive Sciences 19(6):304–313, 2015
- Link: https://doi.org/10.1016/j.tics.2015.04.006 (PMC4457571)
- Status: VERIFIED
- Quote (abstract): "In this hierarchical systems perspective, memory is not restricted to a few localized stores, but is intrinsic to information processing that unfolds throughout the brain on multiple timescales."
- Claim check: supported.
- How verified: Crossref; PubMed abstract (PMID 25980649).

### 24. A Large-Scale Circuit Mechanism for Hierarchical Dynamical Processing in the Primate Cortex
- Authors: Rishidev Chaudhuri, Kenneth Knoblauch, Marie-Alice Gariel, Henry Kennedy, Xiao-Jing Wang
- Venue/Year: Neuron 88(2):419–431, 2015
- Link: https://doi.org/10.1016/j.neuron.2015.09.008 (PMC4630024)
- Status: VERIFIED
- Quote (abstract): "A hierarchy of timescales naturally emerges from this system: sensory areas show brief, transient responses to input (appropriate for sensory processing), whereas association areas integrate inputs over time and exhibit persistent activity"
- Claim check: partially supported; needs precision. "This system" is a *large-scale dynamical model* of macaque neocortex, built on tract-tracing connectivity with heterogeneity across areas. The paper gives a circuit mechanism; it does not record cortex. Corrected claim: "In a connectome-constrained large-scale model of macaque cortex, a hierarchy of timescales emerges, with sensory areas fast and association areas slow." Cite Murray et al. 2014 (item 12) for the empirical hierarchy.
- How verified: Crossref; PubMed abstract (PMID 26439530).

### 25. Orienting Attention Based on Long-Term Memory Experience
- Authors: Jennifer J. Summerfield, Jöran Lepsien, Darren R. Gitelman, M. Marsel Mesulam, Anna C. Nobre
- Venue/Year: Neuron 49(6):905–916, 2006
- Link: https://doi.org/10.1016/j.neuron.2006.01.021
- Status: VERIFIED
- Quote (abstract): "Here we introduce an experimental paradigm using naturalistic scenes to investigate how long-term memory can guide spatial attention and thereby enhance identification of events in the perceptual domain."
- Claim check: supported. The paper concerns *long-term* memory guiding *spatial* attention.
- How verified: Crossref; PubMed abstract (PMID 16543137).

### 26. Contextual Cueing: Implicit Learning and Memory of Visual Context Guides Spatial Attention
- Authors: Marvin M. Chun, Yuhong Jiang
- Venue/Year: Cognitive Psychology 36(1):28–71, 1998
- Link: https://doi.org/10.1006/cogp.1998.0681
- Status: VERIFIED
- Quote (abstract): "The results show how implicit learning and memory of visual context can guide spatial attention towards task-relevant aspects of a scene."
- Claim check: supported. The learning is implicit.
- How verified: Crossref; PubMed abstract (PMID 9679076).

### 27. Neural Mechanisms of Selective Visual Attention
- Authors: Robert Desimone, John Duncan
- Venue/Year: Annual Review of Neuroscience 18:193–222, 1995
- Link: https://doi.org/10.1146/annurev.ne.18.030195.001205
- Status: METADATA ONLY
- Quote: none. PubMed has no abstract, the publisher page returned 403 (not bypassed), and OpenAlex's stored abstract for this DOI is clearly wrong (it describes the default mode network), so it was discarded.
- Claim check: not checked against text. Biased competition is commonly attributed to this review, but no sentence was read. For a quotable primary statement of top-down biasing, also cite extra E3 (Desimone 1998).
- How verified: Crossref; PubMed record (PMID 7605061, no abstract).

### 28. Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory
- Authors: James L. McClelland, Bruce L. McNaughton, Randall C. O'Reilly
- Venue/Year: Psychological Review 102(3):419–457, 1995
- Link: https://doi.org/10.1037/0033-295X.102.3.419
- Status: VERIFIED
- Quote (abstract): "This suggests that the neocortex learns slowly to discover the structure in ensembles of experiences. The hippocampal system permits rapid learning of new items without disrupting this structure, ..."
- Claim check: supported.
- How verified: Crossref; PubMed abstract (PMID 7624455).

### 29. Reducing Information Loss for Spiking Neural Networks
- Authors: Yufei Guo, Yuanpei Chen, Liwen Zhang, YingLei Wang, Xiaode Liu, Xinyi Tong, Yuanyuan Ou, Xuhui Huang, Zhe Ma (9 authors in the ECCV version; the later arXiv version, titled "InfLoR-SNN: Reducing Information Loss for Spiking Neural Networks", lists 8 and omits YingLei Wang)
- Venue/Year: ECCV 2022, Lecture Notes in Computer Science vol. 13671, pp. 36–52
- Link: https://doi.org/10.1007/978-3-031-20083-0_3 (open-access PDF: https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136710036.pdf)
- Status: VERIFIED
- Quote (abstract, ECVA PDF): "Meanwhile, quantifying the membrane potential to 0/1 spikes at the firing instants will inevitably introduce the quantization error thus bringing about information loss too."
- Claim check: supported. The paper also names hard reset as a second source of information loss.
- How verified: Crossref (LNCS chapter metadata); ECVA open-access PDF text; arXiv API (2307.04356). The Springer landing page redirects to an auth endpoint and was not used.

### 30. Neuronal Dynamics: From Single Neurons to Networks and Models of Cognition
- Authors: Wulfram Gerstner, Werner M. Kistler, Richard Naud, Liam Paninski
- Venue/Year: Cambridge University Press, 2014 (ISBN 9781107060838 hb / 9781107635197 pb)
- Link: https://doi.org/10.1017/CBO9781107447615 (official online edition: https://neuronaldynamics.epfl.ch/online/Ch1.S3.html)
- Status: VERIFIED (quote taken from the authors' official online edition, (c) CUP; the print pages were not checked)
- Quote (Sec. 1.3.1 "Integration of Inputs"): "Thus, in the absence of input, the membrane potential decays exponentially to its resting value."
- Claim check: supported. The same section calls the passive membrane equation "the equation of a leaky integrator or RC-circuit".
- How verified: Crossref (monograph metadata, subtitle, ISBNs); OpenAlex; online edition chapter page.

### 31. Networks of spiking neurons: The third generation of neural network models
- Authors: Wolfgang Maass
- Venue/Year: Neural Networks 10(9):1659–1671, 1997
- Link: https://doi.org/10.1016/S0893-6080(97)00011-7
- Status: METADATA ONLY
- Quote: none (ScienceDirect returned 403 and was not bypassed; Crossref, PubMed, and OpenAlex have no abstract).
- Claim check: not checked against text. The "third generation" framing is in the title. Lv et al. 2024 (item 9, Sec. 1) cite it for "regarded as the third generation of neural network (Maass, 1997)".
- How verified: Crossref; OpenAlex.

### 32. Time-series forecasting with deep learning: a survey
- Authors: Bryan Lim, Stefan Zohren
- Venue/Year: Philosophical Transactions of the Royal Society A 379(2194):20200209, 2021 (published online 15 Feb 2021; the arXiv journal-ref says "2020")
- Link: https://doi.org/10.1098/rsta.2020.0209 (arXiv: https://arxiv.org/abs/2004.13408)
- Status: VERIFIED
- Quote (abstract, published version via Crossref): "we survey common encoder and decoder designs used in both one-step-ahead and multi-horizon time-series forecasting—describing how temporal information is incorporated into predictions by each model."
- Claim check: partially supported; reword. The survey does not say models "must capture temporal dynamics". It frames deep forecasters as encoding history into a latent state. Sec. 2(a) (arXiv v2): "In time series settings, this can be viewed as encoding relevant historical information into a latent variable zt , with the final forecast produced using zt alone". Corrected claim: "Deep forecasting models encode relevant historical (look-back) information into a latent representation from which the forecast is decoded; architectures differ in how they incorporate temporal information."
- How verified: Crossref (metadata and published abstract); arXiv API and PDF text.

---

## Extra items (more appropriate or more quotable primary sources; 4 added)

### E1. Are Transformers universal approximators of sequence-to-sequence functions?
- Authors: Chulhee Yun, Srinadh Bhojanapalli, Ankit Singh Rawat, Sashank J. Reddi, Sanjiv Kumar
- Venue/Year: ICLR 2020
- Link: https://openreview.net/forum?id=ByxRM0Ntvr (arXiv: https://arxiv.org/abs/1912.10077)
- Status: VERIFIED
- Quote (Sec. 2 "Transformer networks"): "A Transformer block is permutation equivariant, which we formally prove in Section A."
- Use: the formal source that self-attention without positional encoding is permutation-*equivariant*, and that "using positional encodings, we circumvent the restriction of permutation equivariance" (abstract). Pair it with items 1 and 3.
- How verified: arXiv API (comment "ICLR 2020 camera-ready version") and PDF text; OpenAlex (ICLR location).

### E2. Advancing Spiking Neural Networks Toward Deep Residual Learning (MS-ResNet)
- Authors: Yifan Hu, Lei Deng, Yujie Wu, Man Yao, Guoqi Li
- Venue/Year: IEEE Transactions on Neural Networks and Learning Systems 36(2):2353–2367, Feb 2025 (arXiv 2021)
- Link: https://doi.org/10.1109/TNNLS.2024.3355393 (arXiv: https://arxiv.org/abs/2112.08954)
- Status: VERIFIED (quote from the arXiv v3 abstract; the journal abstract was not read)
- Quote (abstract, arXiv): "we propose a novel SNN-oriented residual architecture termed MS-ResNet, which establishes membrane-based shortcut pathways"
- Use: the origin of the membrane shortcut that Spike-driven Transformer (item 8) adopts (its ref. [26]).
- How verified: arXiv API; Crossref (journal metadata).

### E3. Visual attention mediated by biased competition in extrastriate visual cortex
- Authors: Robert Desimone
- Venue/Year: Philosophical Transactions of the Royal Society B 353(1373):1245–1255, 1998
- Link: https://doi.org/10.1098/rstb.1998.0280 (PMC1692333)
- Status: VERIFIED
- Quote (abstract): "These interactions can be biased in favour of behaviourally relevant stimuli as a result of many different processes, both spatial and non-spatial, and both bottom-up and top-down."
- Use: a quotable primary statement of biased competition, to sit beside item 27. The abstract ends: "A main source of top-down influence may derive from neuronal systems underlying working memory."
- How verified: PubMed abstract (PMID 9770219).

### E4. Memory-guided attention: control from multiple memory systems
- Authors: J. Benjamin Hutchinson, Nicholas B. Turk-Browne
- Venue/Year: Trends in Cognitive Sciences 16(12):576–579, 2012
- Link: https://doi.org/10.1016/j.tics.2012.10.003 (PMC3728770)
- Status: VERIFIED
- Quote (abstract): "We review recent evidence about how multiple memory systems control attention, consider how such interactions are manifested in the brain, and highlight how this framework for 'memory-guided attention' might help systematize previous findings and guide future research."
- Use: a review-level source for "memory guides where attention is directed", to sit beside items 25 and 26.
- How verified: PubMed abstract (PMID 23141429).

---

## Status summary

| Status | Items 1–32 | Extras |
|---|---|---|
| VERIFIED | 30 (all except 27, 31) | 4 (E1–E4) |
| METADATA ONLY | 2 (27 Desimone & Duncan 1995; 31 Maass 1997) | 0 |
| NOT VERIFIED | 0 | 0 |

| Claim check | Items |
|---|---|
| Supported | 2, 3, 4, 6, 7, 10, 12, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 28, 29, 30 |
| Supported, minor precision advised | 1, 5, 8, 11, 14 |
| Partially supported, reword | 9, 13, 24, 32 |
| Subtly wrong, reword | 19 |
| Not checked against text | 27, 31 |

## Intended uses that must change

- **19 (S4D):** S4D does not spread decay rates across state dimensions; its recommended initializations share the real part (−1/2, "constant timescale"). Frequencies are spread, and timescale spread comes from per-channel Δ initialized log-uniformly. Use LRU (20) for "decays initialized in a range near 1", or Mahto (16) for "a spread of unit timescales".
- **9 (Lv et al. 2024):** "temporal alignment" subdivides each series time step into Ts SNN sub-steps (ΔT = Ts·Δt); it is not a one-to-one step mapping.
- **13 (Bernacchia et al. 2011):** these are reward-memory traces, with one or two time constants per neuron. The wide, power-law range (hundreds of ms to tens of s) is across neurons.
- **24 (Chaudhuri et al. 2015):** the hierarchy of timescales emerges in a connectome-based large-scale *model* of macaque cortex; cite Murray et al. 2014 (12) for the empirical hierarchy.
- **32 (Lim & Zohren 2021):** reword "must capture temporal dependencies" to "encode relevant historical information into a latent representation; architectures differ in how temporal information is incorporated".
- Minor precision: 1 (attribute "permutation-invariant" to Zeng et al., or say "permutation-equivariant" with E1); 5 (DA-RNN input attention is over driving series, temporal attention is over encoder states); 8 (credit the membrane shortcut to MS-ResNet, E2); 11 (relative PE is the focus; existing spiking PEs give ambiguous spike codes across positions); 14 (membrane *and* synaptic time-constant heterogeneity).

## Title / venue / year / author corrections

- 10 SpikeGPT: published in **TMLR 2024** (arXiv 2023).
- 6 R-Transformer: **arXiv preprint 1907.05572 (2019)**; no peer-reviewed venue found.
- 17 Mozer: the official listing is **NIPS 4 (NIPS 1991)**, bibtex year 1991, Morgan Kaufmann; 1992 is the print year. Keep "vol. 4".
- 19 S4D: the byline order is Gu, Gupta, Goel, Ré (as given), but the NeurIPS bibtex lists Gu, Goel, Gupta, Ré; fix the order if importing that bibtex. Pages 35971–35983.
- 29 Guo et al. ECCV 2022: 9 authors (adds YingLei Wang); LNCS 13671, pp. 36–52. The arXiv version has a different title ("InfLoR-SNN: ...") and 8 authors.
- 21 PLIF: pages differ by source: CVF 2661–2671, IEEE 2641–2651.
- 32 Lim & Zohren: 2021 is correct (vol. 379, 20200209), although the arXiv journal-ref says 2020.
- 11 Lv et al. NeurIPS 2025: confirmed (spotlight), pp. 77559–77584.
- All other titles, author lists, venues, and years were confirmed as given.

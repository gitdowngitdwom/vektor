# Vektor: literature notes (scouted 2026-12-16)

Checked against arXiv/venue abstract pages; numbers are the authors'. "Plato's Key" is a blog post; Dec-2026 items are fresh preprints.

## 1. Latent / activation / KV communication

- **CIPHER (Let Models Speak Ciphers)**, Pham et al., ICLR 2024 (2310.06272). Probability-weighted token embeddings instead of sampled tokens; +0.5–3.5% over text debate; shared vocabulary only.
- **Communicating Activations Between LM Agents**, Ramesh & Li, ICML 2025 (2501.14082). *Replacing* a receiver activation with the sender's beats sum/mean; deep layers (k=j=26) best on LLaMA-3; a C4-fit linear map was mixed, an in-distribution one helped.
- **Cache-to-Cache (C2C)**, Fu et al., ICLR 2026 (2510.03215). KV fuser with per-layer Gumbel-sigmoid gates and last-layer-first pairing; sharers include Qwen2.5-0.5B (receiver Qwen3-0.6B). ~3–5% over text, ~2–2.5× faster; some layers hurt.
- **Interlat**, Du et al., ACL 2026 (2511.09149). Last-layer states → receiver input embeddings via a small attention adapter; works across heterogeneous models; compression up to 24× faster.
- **LatentMAS**, Zou et al., ICML 2026 (2511.20639); **Thought Communication**, Zheng et al., NeurIPS 2025 (2510.20733). Training-free shared KV memory (homogeneous agents); identifiable shared/private latent thoughts.
- **StateBridge**, Peng et al., COLM 2026 (2608.13317). No training: orthogonal map from sender final layer into receiver input space, norm-calibrated, as a prefix; best/tied on 22/26 model-task pairs.
- **Latent Cache Flow**, Rossi et al., 2026 (2605.22863); **XKV**, Liu et al., 2026 (2608.20617). Compressed KV translation for differing contexts; XKV spans families, depths and tokenizers, beating text on 4/5 datasets.
- **Channels, Alignment, and the Limits of Text**, Wenzel, 2026 (2607.14103). Llama→Mistral Procrustes 92% top-1; on cross-lingual concept tasks latent only matched text (64.9 vs 63.5%).
- **LatentCommBench**, Tao et al., Dec 2026 (2612.03355). No latent method beats text on average; best learned channel is 11.81 pts below text at ~12,700× the payload; receivers often ignore sample-specific content.
- **Do Latent Channels Actually Communicate?**, Zhang & Emu, 2026 (2607.26773). On MATH-500, ~56% of the gain survives a message from a *different* problem.

## 2. Language-agnostic representations

- **LangBridge**, Yoon et al., ACL 2024 (2401.10695). A linear bridge from a multilingual encoder into a frozen English LM, trained on English only, transfers zero-shot (MGSM 40.5→55.8). Closest Babel precedent; **MindMerger** (Huang et al., NeurIPS 2024, 2405.17386) adds multilingual training data.
- **Do Llamas Work in English?**, Wendler et al., ACL 2024 (2402.10588); **Semantic Hub Hypothesis**, Wu et al., ICLR 2025 (2411.04986). Middle layers form a shared, English-biased concept space (causally used); output language appears in the last layers.
- **Separating Tongue from Thought**, Dumas et al., ACL 2025 (2411.08745). Language is fixed before the concept; the cross-language *mean* concept latent works better.
- **Lost in Multilinguality**, Wang et al., ACL 2025 (2504.04264). Facts stay language-independent until the final layers, where errors arise (Babel answers in English).
- **Middle-Layer Representation Alignment**, Liu & Niehues, ACL 2025. Middle layers align best across >1,000 language pairs; alignment generalizes to unseen languages.
- **On the Biology of a LLM**, Lindsey et al., Anthropic 2025; **Lingua Franca**, Zeng et al., 2024 (2410.11718); **CLT tracing**, Harrasse et al., 2025 (2511.10840). Language-specific features at both ends, shared in the middle; sharing grows with scale; English-biased tokenizers burden non-English early layers.
- **Refusal Direction is Universal**, Wang et al., NeurIPS 2025 (2505.17306); **Shared Doubt**, Kyriakou et al., 2026 (2605.31220). English/monolingual vectors and probes transfer zero-shot from middle layers, degrading with language distance.

## 3. Universal geometry, stitching

- **Platonic Representation Hypothesis**, Huh et al., ICML 2024 (2405.07987). Alignment rises with scale: expect less at 0.36–0.5B.
- **High-Dimensional Abstraction Phase**, Cheng et al., ICLR 2025 (2405.15471). In an intermediate high-ID phase, representations become transferable and predict each other across LMs.
- **Relative representations**, Moschella et al., ICLR 2023 (2209.15430); **Latent Space Translation**, Maiorca et al., NeurIPS 2023 (2311.00664). Anchors or closed-form Procrustes give zero-shot stitching.
- **vec2vec**, Jha et al., 2025 (2505.12540); **mini-vec2vec**, Dar, 2025 (2510.02348). Unpaired translation (GAN + cycle + similarity losses): top-1 100% in-distribution, yet only 3/15 cross-backbone seeds converged; the linear Procrustes variant is stable.
- **Plato's Key**, Cheng et al., Hazy Research, Nov 2026. Rotation + scale (<5k paired facts) moves factual keys across 12 base LLMs incl. Qwen2.5: median 41% vs 55% self-swap; unpaired Wasserstein-Procrustes reaches 87% of that; best at 22–38% depth.
- **TransLatent**, Greenhalgh et al., Dec 2026 (2612.09098). One orthogonal map per model into a shared frame (20 models, 135M–72B); held-out models attach with one map; mid-depth transfer recovers ~90% of the next-token loss gap. Same-family affine stitching: Chen et al., NeurIPS 2025 (2506.06609).

## 4. Interlinguas, hubs, discrete protocols

- **Zero-shot NMT**, Johnson et al., TACL 2017 (1611.04558); Arivazhagan et al., 2019 (1903.07091); Escolano et al., EACL 2021 (2004.06575). Alignment losses make zero-shot reliable; per-language modules added against a frozen system work, but their zero-shot lags shared models.
- **ImageBind**, Girdhar et al., CVPR 2023 (2305.05665). Aligning each modality only to a hub yields zero-shot alignment between never-paired ones.
- **Other-Play**, Hu et al., ICML 2020 (2003.02979). Independently self-trained agents adopt arbitrary conventions and fail with new partners.
- **Universal Activation Bus**, Kim et al., Aug 2026 (2608.09521). One linear adapter pair per model into a shared space (Llama-3.2-3B, Qwen3-4B, SmolLM2-1.7B, Falcon3-3B; half depth). A later-onboarded, never-paired OLMo-2-7B drives the others' upper layers at 79–86% next-token agreement; weaker as receiver.
- **Vision Wormhole**, Liu et al., 2026 (2602.15382). Per-model codecs self-distilled independently; ridge maps to a reference agent on ~300 anchor texts; +6.0 pts over text, but 1,026-token messages and no unseen-pair test. KV analogue: Dery et al., 2026 (2601.06123).
- **Large Concept Models**, Barrault et al., 2024 (2412.08821), on SONAR (Duquenne et al., 2308.11466). RVQ with 64×8,192 codebooks recovers only ~70% of continuous auto-encoding BLEU.
- **Cramming 1568 Tokens into a Single Vector**, Kuratov et al., ACL 2025 (2502.13063). ~1500× compression; capacity is set by the text's cross-entropy, not length.
- **Emergent Quantized Communication**, Carmeli et al., AAAI 2023 (2211.02412). Train continuous, quantize at test; binary ≈ continuous given length. **Anti-efficient encoding**, Chaabouni et al., NeurIPS 2019 (1905.12561): without a length penalty, messages grow. Discrete tokens in a semantic space: Tucker et al., NeurIPS 2021 (2108.01828), VQ-VIB in 2022.
- **Post-Hoc Sparse Coding**, Wu & Zhu, 2026 (2608.10198). k=4 SAE codes cut latent payload 128× (accuracy 49.85→49.77%).

## 5. Knowledge into weights (Telepathy)

- **FFN layers are key–value memories**, Geva et al., EMNLP 2021 (2012.14913).
- **ROME**, Meng et al., NeurIPS 2022 (2202.05262); **MEMIT**, Meng et al., ICLR 2023 (2210.07229). Closed-form rank-one mid-depth MLP writes keyed on the subject's last token, preconditioned by key covariance. **MEND**, Mitchell et al., ICLR 2022 (2110.11309): hypernetwork turns gradients into low-rank edits.
- **Fast Weight Programmers**, Schlag et al., ICML 2021 (2102.11174); **Larimar**, Das et al., ICML 2024 (2403.11901); **KBLaM**, Wang et al., 2024 (2410.10450). Outer-product fast weights; one-shot memory writes; KV-pair knowledge without context tokens.
- **Generative Adapter**, Chen et al., ICLR 2025 (2411.05877). Outer products of context hidden states → per-layer ΔW in one pass; StreamingQA F1 19.5→31.5 vs SFT.
- **Text-to-LoRA**, Charakorn et al., ICML 2025 (2506.06105); **Doc-to-LoRA**, Charakorn et al. (2602.15902), **SHINE**, Liu et al. (2602.06358), **Internalizer**, Devine et al. (2610.11715), all 2026. Text or context → LoRA in one forward pass (D2L trains by context distillation); Internalizer's model-agnostic trunk ports across models.
- **TFlow**, Bao et al., May 2026 (2605.13839). Sender activations → temporary receiver LoRA (three Qwen3-4B): up to +8.5 pts over the lone receiver, competitive with text on 4/5 tasks at up to 83% fewer tokens.
- **MLPs are Hebbians**, Garcia et al., 2026 (2607.10034). Closed-form outer-product fact-storing MLPs at optimal capacity scaling; key geometry sets the penalty.
- **Fine-Tuning or Retrieval?**, Ovadia et al., EMNLP 2024 (2312.05934). Fine-tuning injects facts poorly; paraphrases help.

## What would be new in Vektor's planned experiments

- **Babel**: mostly a replication in a new setting (LangBridge). New: a small *decoder* sender at layer 16/24, an 8-vector bottleneck, a receiver that cannot read the source language. We found no zero-shot cross-lingual test of a generative LLM→LLM latent channel (Wenzel's is a cosine probe).
- **Hub, first contact**: known for state transfer (Activation Bus, TransLatent, Escolano); the rosetta variant replicates Wormhole/Bus onboarding. New: modules trained only by task loss through a frozen partner (S>S, Q>Q), scored by QA; Other-Play flags private conventions as the risk. No LLM↔LLM discrete hub measured in bits against English found.
- **Telepathy**: weight messages exist (TFlow, same family; context→LoRA; ROME/MEMIT). New: cross-family rank-≤8 down-projection memories with an empty context, one update holding six facts.
- **Evaluation**: Vektor sits in LatentCommBench's private-evidence regime, where latent channels lost to text; keep wrong-message controls, add text at matched bits.

## Techniques worth borrowing

1. **Controls**: other-example, zero and mean messages, shuffled slots; text at matched bits.
2. **No-training baseline**: StateBridge-style Procrustes + norm calibration into SmolLM2's input embeddings.
3. **Loss**: self-distil from SmolLM2 reading the card (next-token KL + boundary hidden-state MSE + RMS penalty on injected vectors; Vision Wormhole). Replace, don't add; match embedding norms.
4. **Layer**: pick by cross-lingual cosine on parallel cards; mid-depth (~0.4–0.6) is most language-neutral; Bus quality is flat over 0.25–0.75; factual keys peak at 22–38%. Or learn a layer mix (LayAlign, Ruan et al., 2502.11405).
5. **Language centering**: subtract each language's mean sender state (Libovický et al., Findings EMNLP 2020, 2004.05160); unlabeled text suffices.
6. **Hub** (Bus recipe): per-model ZCA whitening, linear adapters, shared residual MLP; self- + cross-reconstruction + InfoNCE (weight 0.1, τ 0.07); onboard on ~10K positions with the hub frozen. Unpaired fallback: mini-vec2vec, Wasserstein-Procrustes.
7. **Discrete**: FSQ (Mentzer et al., ICLR 2024, 2309.15505) avoids codebook collapse; else VQ with the rotation trick (Fifty et al., 2410.06424) or RVQ for a bit ladder; train continuous, then quantize. Count bits as code entropy; the English baseline is the card's LM cross-entropy (Delétang et al., ICLR 2024, 2309.10668), not tokens or bytes.
8. **Telepathy**: precondition keys with C⁻¹ (covariance of down-proj inputs, as in ROME); per-layer Gumbel-sigmoid gates (C2C); paraphrased training questions; closed-form ROME/Hebbian write as a baseline.

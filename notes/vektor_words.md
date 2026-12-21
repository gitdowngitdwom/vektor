# Vektor words: the vector channel as a discrete language

Script: `vektor_words.py` (analysis). Training: `hub.py --fsq` only. Runs: `runs/fsq-*`.

The codec (`hub.Codec`) sits between a writer and a reader: hub code (512) → d numbers → each rounded to one
of L levels (FSQ) → back to 512. Every message vector becomes a *word* of d small integers.

## 0. A quirk in hub.FSQ: even level counts lose a level

`hub.FSQ` rounds `tanh(x) * (L-1)/2` with no half-step offset (Mentzer et al. shift even L by half a step).
For odd L this gives exactly L levels. For even L, `tanh` never reaches ±(L-1)/2, so only L−1 levels occur in
normal use. For L = 4 and 8, two extra extreme levels (±2, ±4) appear only when tanh rounds to exactly ±1 in
float32 (|x| > ~9), where the gradient is zero. L = 2 has a single level (dead). Checked on CPU with
`hub.FSQ.words` on random inputs:

| spec | nominal bits/vector | levels seen |
|---|---|---|
| 2x4 | 4.00 | {0} |
| 3x4 | 6.34 | {−1, 0, 1} |
| 4x6 | 12.00 | {−2..2} (±2 only at saturation) |
| 6x12 | 31.02 | {−2..2} = 5 levels |
| 8x8 | 24.00 | {−4..4} (±4 only at saturation) |

So hub's 4x6 is really 3x6 (76 bits per card, not 96), 8x8 is 7x8 (180, not 192) and 6x12 is 5x12 (223, not
248). The sweep below uses odd L only, and "bits" always means log2 of the reachable levels.

## Reference points (`python3 vektor_words.py info`, runs/fsq-info.json)

Information on a card (cards.py lists: 8,400 distinct names from 2–3 of 20 syllables, 16 cities, 12 colors,
90 numbers; two different people, three facts each, six sentences shuffled):

| what | bits per card |
|---|---|
| card text, counted: log2(C(8400,2) · (16·12·90)² · 6!) | **62.7** |
| the same as entropy (2-syllable names are drawn as often as 3-syllable ones) | 60.3 |
| facts without sentence order (counted / entropy) | 53.2 / 50.8 |
| the six values alone: 2 · log2(16·12·90) | 28.2 |
| what any question can need: the six values with owners + enough of the names to tell the two apart | ~30 |
| one fixed-length word per message vector: a value word must say which of 118 values and whose (236 words) | 7.88 per vector = **63.1** per card |

English (the card as text, 300 held-out cards; `notes/bits.md` did not exist yet, so these are my own rough
figures plus the bits agent's Qwen code length read from `runs/bits-v15a/collect.json`):

| the card in words | bits per card |
|---|---|
| UTF-8: 164.7 bytes × 8 | 1,318 |
| Qwen tokens × log2(vocab): 50.3 × log2(151,665) | 866 |
| SmolLM2 tokens × log2(vocab): 51.6 × log2(49,152) | 804 |
| DEFLATE, each card alone | 833 |
| DEFLATE, all 300 cards together, per card | 237 |
| Qwen's own code length, −log2 p(card \| "Facts:") (bits agent, runs/bits-v15a/collect.json) | **203** |

Qwen gives the 8,400 names 112 different last pieces (5.9 bits of entropy); the name slots sit at those pieces.

## 1. First attempts: hub's codec trained from scratch fails (both runs at chance)

| run | recipe | pairs | Q>S | wrong | mean | city | color | number | distinct words | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| fsq-5x8 | `--fsq 5x8 --learn C --pairs Q>S`, 1,000 steps, codec from random init | Q>S | **0.047** | 0.050 | 0.040 | 0.080 | 0.068 | 0.000 | 16 (Q) | ce 2.07 → 1.89: the reader learned to hedge, the codec never spread out |
| fsq-shared-5x8 | `--fsq 5x8 --learn C WS RQ --pairs S>S Q>Q --align-steps 300`, 3,000 steps | S>Q (first contact) | **0.017** | 0.017 | 0.013 | | | | S 80, Q 528 | S>S 0.213, Q>Q 0.400, Q>S 0.010; same word from S and Q **0.000**; code cosine same card 0.06 vs other card 0.08; align_acc S 0.61, Q 0.88 |

Continuous hubs for comparison (same metric, S>Q on first contact): h1b-independent-align 0.247 (wrong 0.033,
mean 0.033; cosine 0.42 vs 0.23), h1c-independent-recon 0.437 (wrong 0.033, mean 0.000; cosine 0.73 vs 0.43),
h3 joint 0.93. The 5x8 codec halved the self-loops (S>S 0.98 → 0.21, Q>Q 0.95 → 0.40) and left no shared words.

Why (diagnosis with the bits agent's numbers, runs/bits-v15a/results.json, all post-hoc on v15a's frozen maps):
hub.Codec is linear on both sides (512 → d → FSQ → d → 512), so every message it can produce lies in a
d-dimensional affine subspace of the hub. The continuous rank-d ceiling is low for small d: PCA to 8 dims 10.0%,
16 dims 66.7%, 32 dims 92.7%, 64 dims 95.3%. PCA + uniform scalar quantization (an untrained FSQ) stays at or
below 26% up to 256 bits per card. A nonlinear quantizer does far better at fewer bits: VQ (one of 4,096 learned
512-d points per vector) 96.3% at 96 bits per card; VQ with 256 points 70.0% at 64 bits per card. So the binding
constraint for hub's FSQ is the rank d, not the bit count.

## 2. Warm start: the codec as an autoencoder of Qwen's codes (`vektor_words.py ae`, CPU, no model)

Fit on the bits agent's saved v15a codes (runs/bits-v15a/z.npz: 3,000 fit cards, seed 123; 300 held-out cards),
scored on SmolLM2's side: loss = 1 − centered cosine between R_S(codec(z)) and R_S(z) (the mean message is
subtracted first; raw cosine is useless here, since two different cards' messages already have cosine 0.80).
3,000 Adam steps, batch 1,024, cosine schedule. Calibration of the metric with continuous PCA (bits agent's
accuracies): rank 8 → 0.966 (10.0%), 16 → 0.981 (66.7%), 32 → 0.994 (92.7%), 64 → 0.999 (95.3%).

| codec | bits per card | centered cosine, held-out (AE) | continuous PCA, same rank | distinct words (2,400 held-out vectors) |
|---|---|---|---|---|
| 5x8 | 149 | 0.955 | 0.966 | 882 |
| 3x16 | 203 | 0.963 | 0.981 | 1,713 |
| 5x16 | 297 | 0.972 | 0.981 | 2,127 |
| 3x32 | 406 | 0.981 | 0.994 | 2,239 |
| 5x32 | 594 | 0.986 | 0.994 | 2,342 |

Each warm codec sits just under its continuous rank-d ceiling.

### 2b. Bits against accuracy (Qwen writes, SmolLM2 reads, 300 held-out questions, chance 5.2%)

Warm codec evaluated as is (`vektor_words.py aeeval`), then trained on the task for 400 steps from it
(`hub.py --init-hub runs/fsq-ae-L --fsq L --learn C --pairs Q>S --eval-pairs Q>S --align-steps 0
--recon-frac 0.25 --steps 400`). Both controls on every row: wrong message (the next card's) and mean message.

| codec | bits per card | training | Q>S | wrong message | mean message | city | color | number | distinct words (Q, 2,400 vectors) |
|---|---|---|---|---|---|---|---|---|---|
| none (v15a, continuous) | 131,072 (bf16) | — | 96.3 | 4.0 | 0.0 | 98.2 | 100.0 | 92.1 | — |
| 5x8 | 149 | from scratch, 1,000 steps | **4.7** | 5.0 | 4.0 | 8.0 | 6.8 | 0.0 | 16 |
| 5x8 | 149 | AE only | **7.0** | 2.7 | 0.0 | 5.4 | 13.5 | 4.4 | 882 |
| 5x8 | 149 | AE + 400 task steps | **14.7** | 3.3 | 0.0 | 17.9 | 21.6 | 7.0 | 940 |
| 5x8 | 149 | AE + 400 steps, SmolLM2's reader learns too | **25.7** | 4.0 | 0.0 | 34.8 | 41.9 | 6.1 | 1203 |
| 3x16 | 203 | AE only | **34.3** | 4.7 | 0.0 | 35.7 | 51.4 | 21.9 | 1713 |
| 3x16 | 203 | AE + 400 task steps | **58.7** | 5.7 | 0.0 | 70.5 | 73.0 | 37.7 | 1655 |
| 5x16 | 297 | AE only | **45.7** | 3.7 | 0.0 | 43.8 | 60.8 | 37.7 | 2127 |
| 5x16 | 297 | AE + 400 task steps | **73.7** | 3.7 | 0.0 | 74.1 | 83.8 | 66.7 | 2086 |
| 3x32 | 406 | AE only | **83.7** | 3.7 | 0.0 | 92.0 | 95.9 | 67.5 | 2239 |
| 3x32 | 406 | AE + 400 task steps | **92.0** | 3.0 | 0.0 | 97.3 | 97.3 | 83.3 | 2110 |
| 5x32 | 594 | AE only | **88.3** | 3.7 | 0.0 | 92.9 | 97.3 | 78.1 | 2342 |

References for bits per card. The facts on a card: 53.2 bits counted, 50.8 bits entropy (runs/fsq-info.json).
The card text: 62.7 bits counted. Values only: 28.2. A fixed-length per-vector code needs 7.88 bits × 8 = 63.1
bits per card (236 value-owner words). English, measured four ways: 1,318 bits as UTF-8; 866 as Qwen tokens
(50.3 tokens × log2 151,665); 833 as DEFLATE per card, or 237 per card over all 300 cards; 202.6 by Qwen's
own code length (the bits agent's runs/bits-v15a/collect.json). Text read by SmolLM2 from the card (bits
agent's "text" row) scores 56.0% at 203 bits per card. The bits agent's post-hoc quantizers on the same frozen
maps: VQ-256 per vector 70.0% at 64 bits per card; VQ-4096 96.3% at 96; PCA + scalar ≤ 26% up to 256.

What this shows:
- **The rank d binds, not the bit count.** At equal bits, d matters far more than levels: 5x16 at 297 bits
  (73.7%) is well below 3x32 at 406 (92.0%). The trained codecs reach the continuous PCA ceiling of their rank
  (bits agent: 8 dims 10.0%, 16 dims 66.7%, 32 dims 92.7%): 14.7% at d = 8, 58.7–73.7% at d = 16, 92.0% at
  d = 32. A codec of rank d cannot beat a continuous rank-d channel, so hub's FSQ cannot reach the 30–250 bit
  range at useful accuracy. Below 149 bits per card it would need d ≤ 8, where even continuous codes fail.
- **The warm start is what makes FSQ train.** 5x8 from scratch: 4.7% (16 words in use). AE only: 7.0%. AE + 400
  task steps: 14.7%. Plus SmolLM2's reader adapting (`--learn C RS`): 25.7%, mostly on cities and colors
  (34.8%, 41.9%); numbers stay at chance (6.1%).
- **A nonlinear quantizer gets there with 2–4× fewer bits.** VQ-4096 (one of 4,096 learned 512-d points)
  reaches 96.3% at 96 bits per card, about 1.9× the 51 bits of facts. The best FSQ needs 406 bits per card for
  92.0%, about 8× the facts. Both are far below English as tokens (~800–870 bits per card).
- Both controls stay at chance on every row (wrong 2.7–5.7%, mean 0–4%), so the accuracy comes from the
  card's own message.

Not run: smaller FSQ codes (3x3 … 5x5, 38–93 bits per card; d ≤ 6, below the d = 8 result), and reader
adaptation for the d = 16 codes. With the GPU shared and the rank ceiling measured, those runs would not
change the conclusion.

### 2c. The dictionary of the FSQ codes (`vektor_words.py fsqdict RUN`, CPU)

Qwen's words for the 300 held-out and the 3,000 fit cards (the codec applied to the saved v15a codes; equal to
hub.evaluate's GPU words for 100% of held-out vectors). Dictionaries built on the fit cards, tested on the
held-out cards; entropies over all 3,300 cards.

**fsq-3x16-ft** (203 bits per card, 58.7%):

| kind | distinct words | H(word given value) | H(value given word) | I(word; owner 1st given value) [shuffled] | I(word; owner alpha given value) [shuffled] | I(word; slot given value, owner) [shuffled] | value from word (lookup, held-out) | unseen words | owner 1st from word: lookup / linear |
|---|---|---|---|---|---|---|---|---|---|
| name | 3,161 | 5.55 | 0.33 | 0.99 [0.55] | 0.64 [0.54] | 0.62 [0.53] | 54.2 | 27.0 | 73.0 / 100.0 |
| city | 1,176 | 5.14 | 0.00 | 0.96 [0.16] | 0.17 [0.16] | 1.37 [0.55] | 92.5 | 7.5 | 89.3 / 96.0 |
| color | 887 | 5.02 | 0.00 | 0.98 [0.12] | 0.12 [0.12] | 1.35 [0.42] | 95.3 | 4.7 | 94.7 / 98.7 |
| number | 2,326 | 4.33 | 0.20 | 0.95 [0.37] | 0.36 [0.37] | 1.59 [1.10] | 68.0 | 19.3 | 77.7 / 96.8 |

Kind from the word, linear: 100.0%. Distinct words: 1,655 in the 300 held-out cards, 7,550 in all 3,300; word entropy 10.43 bits (held-out).

What each integer carries (mutual information with one integer, plug-in, 3,300 cards):

| what | summed over integers | integers that carry most of it (bits) |
|---|---|---|
| kind (of 2 bits) | 5.98 | x15 0.86, x3 0.83, x6 0.78, x9 0.64 |
| value within kind | 9.22 | x1 1.10, x8 1.05, x12 1.05, x2 0.90 |
| owner, 1st-mentioned (of 1 bit) | 1.36 | x14 0.64, x13 0.47, x10 0.12, x11 0.06 |
| owner, alphabetical | 0.00 | x5 0.00, x8 0.00, x1 0.00, x0 0.00 |
| slot | 2.56 | x3 0.81, x10 0.57, x15 0.24, x0 0.18 |
| tens digit (numbers) | 2.98 | x4 0.96, x1 0.73, x7 0.48, x8 0.36 |
| ones digit (numbers) | 4.58 | x2 1.09, x12 0.93, x0 0.47, x5 0.47 |

**fsq-3x32-ft** (406 bits per card, 92.0%):

| kind | distinct words | H(word given value) | H(value given word) | I(word; owner 1st given value) [shuffled] | I(word; owner alpha given value) [shuffled] | I(word; slot given value, owner) [shuffled] | value from word (lookup, held-out) | unseen words | owner 1st from word: lookup / linear |
|---|---|---|---|---|---|---|---|---|---|
| name | 5,046 | 6.10 | 0.00 | 0.99 [0.74] | 0.81 [0.73] | 0.80 [0.72] | 31.3 | 68.3 | 31.7 / 100.0 |
| city | 2,930 | 6.78 | 0.00 | 1.00 [0.43] | 0.41 [0.43] | 1.88 [1.23] | 70.0 | 30.0 | 69.8 / 99.7 |
| color | 2,695 | 6.97 | 0.00 | 1.00 [0.39] | 0.40 [0.39] | 1.92 [1.13] | 72.8 | 27.2 | 72.8 / 99.2 |
| number | 5,282 | 5.69 | 0.00 | 0.99 [0.79] | 0.78 [0.79] | 2.19 [1.94] | 29.0 | 71.0 | 29.0 / 97.8 |

Kind from the word, linear: 100.0%. Distinct words: 2,110 in the 300 held-out cards, 15,953 in all 3,300; word entropy 10.94 bits (held-out).

| what | summed over integers | integers that carry most of it (bits) |
|---|---|---|
| kind (of 2 bits) | 8.34 | x2 1.03, x13 1.00, x15 1.00, x26 0.60 |
| value within kind | 20.76 | x11 1.09, x8 1.06, x6 1.06, x30 1.05 |
| owner, 1st-mentioned (of 1 bit) | 1.87 | x24 0.88, x22 0.83, x3 0.05, x10 0.05 |
| owner, alphabetical | 0.01 | x8 0.00, x12 0.00, x29 0.00, x0 0.00 |
| slot | 3.83 | x3 0.66, x15 0.31, x13 0.31, x2 0.31 |
| tens digit (numbers) | 7.27 | x8 0.88, x23 0.82, x29 0.74, x16 0.68 |
| ones digit (numbers) | 10.90 | x25 1.01, x14 0.98, x12 0.96, x19 0.85 |

Vektor–English dictionary for fsq-3x16-ft: the commonest word for the value, spelled one letter per
integer, with −1/0/+1 as n/t/r on even positions and o/a/e on odd positions. Then the commonest word when the
owner is the first-mentioned or the second-mentioned person.

| English | commonest Vektor word (spelled; integers) | share | words for the value | 1st-mentioned owner's word | 2nd-mentioned owner's word |
|---|---|---|---|---|---|
| Oslo | tonanonerenerano (0,-1,-1,0,-1,-1,-1,+1,+1,+1,-1,+1,+1,0,-1,-1) | 10% of 399 | 55 | tonanonerererota (18%) | tonanonerenerano (20%) |
| Lima | naretoteteretoto (-1,0,+1,+1,0,-1,0,+1,0,+1,+1,+1,0,-1,0,-1) | 9% of 428 | 117 | naretoteteretoto (19%) | naretonetetatano (8%) |
| Cairo | nanenenenenatano (-1,0,-1,+1,-1,+1,-1,+1,-1,+1,-1,0,0,0,-1,-1) | 11% of 436 | 83 | nanenenaneratota (13%) | nanenenenenatano (22%) |
| Tokyo | natenanareretaro (-1,0,0,+1,-1,0,-1,0,+1,+1,+1,+1,0,0,+1,-1) | 17% of 412 | 40 | natenanareretaro (35%) | tatenanareteteno (20%) |
| Dublin | nonenananeterena (-1,-1,-1,+1,-1,0,-1,0,-1,+1,0,+1,+1,+1,-1,0) | 9% of 451 | 80 | nonenananeterata (13%) | nonenananeterena (18%) |
| Quito | nenetonerarenaro (-1,+1,-1,+1,0,-1,-1,+1,+1,0,+1,+1,-1,0,+1,-1) | 9% of 403 | 63 | nenetonerarenaro (19%) | nenetoneretaneno (12%) |
| Hanoi | natanetarereraro (-1,0,0,0,-1,+1,0,0,+1,+1,+1,+1,+1,0,+1,-1) | 15% of 369 | 78 | natanetarereraro (29%) | natanenaretereto (10%) |
| Perth | nenenonoranarane (-1,+1,-1,+1,-1,-1,-1,-1,+1,0,-1,0,+1,0,-1,+1) | 15% of 389 | 35 | nenenonoranarore (25%) | nenenonoranarane (31%) |
| Lagos | nanenaterareroto (-1,0,-1,+1,-1,0,0,+1,+1,0,+1,+1,+1,-1,0,-1) | 12% of 429 | 122 | nanenaterareroto (23%) | nanenanetetarano (15%) |
| Turin | nenetonareretaro (-1,+1,-1,+1,0,-1,-1,0,+1,+1,+1,+1,0,0,+1,-1) | 14% of 440 | 50 | nenetonareretaro (29%) | nenetonateteteto (22%) |
| 10 | nararerotenenene (-1,0,+1,0,+1,+1,+1,-1,0,+1,-1,+1,-1,+1,-1,+1) | 7% of 81 | 37 | natarerotenenore (12%) | nararerotenenene (15%) |
| 17 | ronereratarenare (+1,-1,-1,+1,+1,+1,+1,0,0,0,+1,+1,-1,0,+1,+1) | 10% of 81 | 35 | ronereratarenare (17%) | ronererananenete (14%) |
| 23 | rarerarerererare (+1,0,+1,+1,+1,0,+1,+1,+1,+1,+1,+1,+1,0,+1,+1) | 17% of 65 | 25 | rarerarerererare (30%) | rarererereterete (18%) |
| 31 | tarereretenerane (0,0,+1,+1,+1,+1,+1,+1,0,+1,-1,+1,+1,0,-1,+1) | 8% of 79 | 41 | tarereratererote (12%) | tarereretenerane (15%) |
| 42 | rererererenetene (+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,-1,+1,0,+1,-1,+1) | 14% of 64 | 26 | rerererereretate (14%) | rererererenetene (25%) |
| 49 | reneteraterenore (+1,+1,-1,+1,0,+1,+1,0,0,+1,+1,+1,-1,-1,+1,+1) | 11% of 71 | 33 | reneteraterenore (20%) | renereratetenene (16%) |
| 56 | renererateretore (+1,+1,-1,+1,+1,+1,+1,0,0,+1,+1,+1,0,-1,+1,+1) | 9% of 68 | 40 | renererateretore (15%) | reneterateretene (18%) |
| 64 | renerererererene (+1,+1,-1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,-1,+1) | 4% of 73 | 51 | renerererererore (8%) | renerererererene (9%) |
| 77 | ranenerenanenene (+1,0,-1,+1,-1,+1,+1,+1,-1,0,-1,+1,-1,+1,-1,+1) | 13% of 61 | 33 | ranenerenarenore (19%) | ranenerenanenene (28%) |
| 88 | ranaterararenote (+1,0,-1,0,0,+1,+1,0,+1,0,+1,+1,-1,-1,0,+1) | 8% of 75 | 45 | ranaterararenote (15%) | ranenerarananane (15%) |

What the FSQ words are:
- **Compositional, with separate integers for separate facts.** Kind (city, color, number or name) sits in 3–4
  integers at 0.6–1.0 bit each (d = 16: x15, x3, x6, x9; d = 32: x2, x13, x15). Owner sits in two integers
  (x14 0.64 + x13 0.47 bits; d = 32: x24 0.88, x22 0.83). Slot sits in x3 and x10. Numbers are split by digit:
  the tens digit in x4 and x1, the ones digit in x2 and x12 (d = 32: tens x8, x23, x29; ones x25, x14, x12).
  A linear read of the integers recovers kind 100% and the owner 96–100%.
- **Owner means first-mentioned, never alphabetical:** 0.95–0.99 bits at d = 16 against a 0.12–0.55 shuffled baseline,
  versus 0.00–0.01 bits per integer for the alphabetical owner. Same as the VQ words (section 3).
- **Words are not reused whole.** 1,655 distinct words in 2,400 held-out vectors (vocabulary 43 million). Even
  after 3,000 more cards, 5–27% of held-out words were never seen at d = 16 (27–71% at d = 32). A
  whole-word lookup therefore decodes cities 92.5% and colors 95.3% but numbers only 68% and names 54% at
  d = 16. Yet the owner, read linearly from the integers, is 96–100% even where the whole word is new (lookup 73–95%). The meaning lives in the integers, like morphemes,
  not in whole-word identity.
- Synonymy is large: H(word given value) 4.3–5.6 bits, of which about 1 bit is the owner. Given value and owner, the
  slot adds 1.35–1.37 bits for cities and colors (shuffled 0.42–0.55), 1.59 for numbers (shuffled 1.10), and
  nothing beyond the baseline for names. Homonyms are rare for cities and colors (H(value given word) 0.00) but not
  for numbers (0.20) or names (0.33), matching the lower accuracy on numbers.

## 3. The dictionary of a working discrete code: VQ-4096 (`vektor_words.py vqdict`, CPU)

Lexicon: the bits agent's k-means codebook (4,096 points fitted on Qwen's v15a codes, 96.3% at 96 bits per card,
nothing retrained). Each message vector is one word: the index of its nearest point. Words from Qwen for the
300 held-out cards and the 3,000 fit cards; dictionaries are built on the fit cards and tested on the held-out
cards. Entropies are over all 3,300 cards (2 records per kind per card; 6,600 per kind). runs/fsq-vq4096/.

Vocabulary use: 1,440 distinct words in the 300 held-out cards (2,400 vectors), all 4,096 across the 3,300
cards; word entropy 10.2 bits on the held-out cards (of 12).

| kind | values | distinct words | H(word) | H(word given value) | commonest word's share | H(value given word) | I(word; owner, 1st-mentioned given value) [shuffled] | I(word; owner, alphabetical given value) [shuffled] | I(word; slot given value and owner) [shuffled] |
|---|---|---|---|---|---|---|---|---|---|
| name (last piece) | 111 | 2,380 | 10.90 | 4.97 | 10.0% | 0.01 | 0.99 [0.33] | 0.46 [0.32] | 0.44 [0.31] |
| city | 16 | 346 | 8.13 | 4.13 | 14.8% | 0.00 | 0.98 [0.04] | 0.03 [0.04] | 1.51 [0.18] |
| color | 12 | 351 | 8.15 | 4.57 | 14.4% | 0.00 | 0.99 [0.04] | 0.04 [0.04] | 1.59 [0.18] |
| number | 90 | 1,019 | 9.78 | 3.29 | 18.6% | 0.00 | 0.94 [0.12] | 0.13 [0.12] | 1.31 [0.51] |

Decoding the held-out cards with the fit cards' dictionary (word → its commonest label): value from word 98.0%
(names), 100% (cities), 100% (colors), 99.8% (numbers); no unseen words. Owner (first-mentioned) from word
97.3–100%; owner (alphabetical) 48–62%, i.e. near chance.

So a VQ word is unambiguous (H(value given word) ≈ 0: no homonyms) but heavily synonymous: 10–34 words per city or
color, 9–15 per number. The synonyms are not noise. About 1 bit of each word is the owner (first-mentioned,
not alphabetical: Qwen's own "who came first" tag), and 1.3–1.6 more bits are the slot (which of the card's
sentences it came from) given value and owner. The remaining synonymy given value, owner and slot is
1.6–2.0 bits (city 3.15 − 1.51; number 2.36 − 1.31). A word is therefore roughly (value, owner, position) plus
some card context. The fixed-length code needs 7.9 bits per vector (236 value-owner words) and VQ-4096 spends
12. Its extra 4 bits go mostly into slot and context that the question never needs.

A small Vektor–English dictionary (commonest word for the value; words for the first- and second-mentioned owner):

| English | word | share | 1st-mentioned owner | 2nd-mentioned owner |
|---|---|---|---|---|
| Oslo | #11 | 10% of 399 | #11 (20%) | #2931 (13%) |
| Lima | #38 | 15% of 428 | #38 (33%) | #367 (17%) |
| Cairo | #2249 | 13% of 436 | #2249 (26%) | #887 (15%) |
| Tokyo | #345 | 16% of 412 | #345 (32%) | #281 (17%) |
| Dublin | #122 | 16% of 451 | #122 (32%) | #1709 (14%) |
| Quito | #566 | 16% of 403 | #566 (31%) | #275 (16%) |
| Hanoi | #36 | 19% of 369 | #36 (37%) | #1343 (13%) |
| Perth | #238 | 18% of 389 | #238 (35%) | #3733 (17%) |
| Lagos | #329 | 16% of 429 | #329 (30%) | #1517 (24%) |
| Turin | #184 | 16% of 440 | #184 (33%) | #130 (13%) |
| 10 | #191 | 25% of 81 | #191 (48%) | #1866 (46%) |
| 17 | #164 | 26% of 81 | #164 (46%) | #1982 (29%) |
| 23 | #816 | 18% of 65 | #816 (32%) | #341 (29%) |
| 31 | #114 | 16% of 79 | #114 (32%) | #1645 (26%) |
| 42 | #2804 | 17% of 64 | #1599 (29%) | #2804 (31%) |
| 49 | #483 | 23% of 71 | #483 (40%) | #3184 (35%) |
| 56 | #2717 | 24% of 68 | #2717 (40%) | #1947 (32%) |
| 64 | #397 | 22% of 73 | #397 (42%) | #2010 (20%) |
| 77 | #852 | 16% of 61 | #852 (31%) | #1465 (24%) |
| 88 | #392 | 21% of 75 | #392 (39%) | #2306 (29%) |

Colors follow the same pattern (e.g. blue #120 / #3092, black #64 / #174, pink #72 / #3237). A VQ word has no
internal structure (it is one index), so "which integers track what" needs the FSQ codes (section 2, pending).

## 4. One alphabet, several speakers

**4a. A trained shared FSQ alphabet fails** (fsq-shared-5x8; section 1). The h1c recipe with a 5x8 codec
(SmolLM2 and Qwen self-loops, halves trained apart) gave 0.0% same words for the same card and position.
S>Q on first contact was 1.7% (wrong 1.7%, mean 1.3%), against 24.7% for continuous h1b and 43.7% for h1c.
The codec also broke the self-loops (S>S 21.3%, Q>Q 40.0%).

**4b. One VQ codebook fitted on Qwen's codes, used by every writer** (`vektor_words.py vqshare`,
runs/fsq-vqshare). The codebook is the bits agent's VQ-4096 (k-means on Qwen's v15a codes). Writers and
readers come from the coordinator's runs/t1-round-table (`--models Q S L`). Qwen's writer there is v15a's: its
codes equal the saved z, cosine 1.000. SmolLM2's and LFM2's writers were fitted to Qwen's codes. Each writer's
code is snapped to its nearest codeword; 300 held-out cards.

| pair | continuous codes | through the shared codebook | another card's codewords (control) |
|---|---|---|---|
| Q>S | 96.3 | 96.3 | 5.3 |
| S>Q | 83.3 | 85.0 | 3.3 |
| L>S | 91.3 | **96.3** | 5.0 |
| L>Q | 86.3 | 87.7 | 3.7 |

| writer | same word as Qwen (same card, position) | names | cities | colors | numbers | chance (word frequencies) | code cosine with Qwen |
|---|---|---|---|---|---|---|---|
| SmolLM2 | **69.6%** | 55.0 | 75.0 | 69.0 | 79.5 | 0.1% | 0.981 |
| LFM2 | **68.8%** | 59.3 | 66.8 | 68.3 | 80.5 | 0.1% | 0.981 |

Snapping onto Qwen's words never hurts and helps by 1.4–5.0 points (L>S 91.3 → 96.3): the quantizer removes
part of the fitted writers' residual error. The 30% of positions with a different word still decode,
presumably to a synonym of the same value and owner (section 3). Caveat: this is **not first contact**. The
round-table writers were fitted to Qwen's codes on shared cards, so the test measures what a common alphabet
gives after alignment. Compare it with h3 (joint training), not with h1b/h1c. The mean-message control was not
computed for this test, only the wrong-card one.

## Status

Done: sections 1–4. GPU jobs: fsq-5x8, fsq-shared-5x8 (first round); `aeeval` + four 400-step fine-tunes +
one `--learn C RS` (one chained job, ~35 min after a 7.4 h wait for the slot); `vqshare` (one job). No
out-of-memory errors. CPU: `info`, `ae`, `vqdict`, `fsqdict`, `table`.
Not run: FSQ codes below 149 bits per card; reader adaptation for the d = 16 codes; GPU word surgery
(re-spelled messages); longer fine-tunes; second seeds.
Obsolete leftovers of mine (deletion was blocked by a hook): runs/fsq-jobs/, runs/fsq-pilot-5x8.log.

Earlier plan, superseded by sections 1–3 (kept for the record):


The first queued jobs all timed out unrun (the queue was blocked for hours). Requeued without a timeout, one
GPU job at a time:

| job | command | what |
|---|---|---|
| sweep | `gpu_lock.py -- python3 -u vektor_words.py sweep` → runs/fsq-sweep.log | 5x8 first (stops if it does not learn), then 3x3, 3x4, 3x5, 3x6, 5x5, 7x11 (1,000 steps each); then `--learn C RS` walking down from the largest code that loses >5 points (2–3 runs); then `vektor_words.py dict` + word surgery on the best mid-size codec (Qwen's words for 300 + 2,000 cards via `hub.Codec.words`; SmolLM2 reads re-spelled messages) |
| shared | `hub.py --fsq 5x8 --learn C WS RQ --pairs S>S Q>Q --align-steps 300 --recon-frac 0.25 --steps 3000 --seed 24` → runs/fsq-shared-5x8 | part 3: the h1c recipe, one run (no split) |

Analysis on CPU afterwards: `vektor_words.py table`, `vektor_words.py dict RUN --from-answers [--writers Q S]`
(the words hub.evaluate saved in answers.json; lookup decoders cross-validated over two halves of the 300 cards).

Part 1 recipe (task's): `hub.py --fsq L --learn C --pairs Q>S --eval-pairs Q>S --align-steps 0 --recon-frac 0.25
--steps 1000`. Qwen writes, SmolLM2 reads, both maps from v15a and frozen; only the codec (~9k parameters) learns.
Evaluation is hub.evaluate's: 300 held-out questions (random.Random(10,000)), wrong-message control (the next
card's message), mean-message control (the average message), chance 5.2%.

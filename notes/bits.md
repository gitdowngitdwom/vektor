# Bits and speed of a Vektor message (v15a)

Channel: `runs/v15a-last-pieces`. Qwen2.5-0.5B-Instruct reads a card. Its layer-16 states go through the translator as **8 vectors** (2 names, then 6 values). Frozen SmolLM2-360M-Instruct then answers a question about the card. Both models run in bf16 on MPS.

**What is quantized.** The quantized object is the translator's hub code z = LayerNorm(inp(h)), with 512 dims per vector and 8 vectors per card. The reconstruction ẑ goes through the translator's own `out()`, so the receiver sees an ordinary message.

**Data.**
- Quantizers are fit on z from 3,000 training-distribution cards (`random.Random(123)`; 24,000 vectors).
- Everything is scored on `run.evaluate`'s 300 held-out questions (`Random(10_000)`): 112 city, 74 color and 114 number.
- No card appears in both sets.

Code: `bits.py`. All numbers: `runs/bits-v15a/results.json`, which has all 53 configurations, the text baselines and the timings. Per-question answers are in `runs/bits-v15a/eval.jsonl`.

## Commands (as run, from the project folder)

```
python3 gpu_lock.py --timeout 1800 -- sh -c 'python3 -u bits.py collect --out runs/bits-smoke --n-fit 200 --n-eval 32 && python3 -u bits.py fit --out runs/bits-smoke --vq-codes 256 --kmeans-iter 20 && python3 -u bits.py eval --out runs/bits-smoke --only full wrong text text-nodemo pq-pca-M8 pca64-b2 pca512 vq-256 pq-pca-M4@names && python3 -u bits.py speed --out runs/bits-smoke --n 6 --batches 2 && python3 -u bits.py collect' > runs/bits-smoke/smoke2.log 2>&1
python3 -u bits.py fit > runs/bits-v15a/fit.log 2>&1      # CPU only
python3 gpu_lock.py --timeout 3600 -- sh -c 'python3 -u bits.py speed; python3 -u bits.py eval --wait-fit 15 --max-minutes 17 --only "*" pq-pca-M1@names pq-pca-M1@values pq-pca-M2@names pq-pca-M2@values vq-4096@names vq-4096@values' > runs/bits-v15a/gpu1.log 2>&1
python3 gpu_lock.py -- sh -c 'python3 -u bits.py eval --max-minutes 15 --only "*" pq-pca-M1@names pq-pca-M1@values pq-pca-M2@names pq-pca-M2@values; python3 -u bits.py speed --n 3 --batches 1 --out runs/bits-smoke-interleave && python3 -u bits.py speed' > runs/bits-v15a/gpu2.log 2>&1
python3 bits.py text
python3 bits.py report
```

`eval` appends one line per configuration to `eval.jsonl` and skips the ones already done, so it was split over the two GPU jobs.
- The first job's timing ran next to another training job on the GPU. It is kept as `speed-run1-shared-sequential.json`.
- `speed.json` is the second job's run, on a GPU used by no other job.
- The `vq-4096@names` / `@values` variants were dropped to keep the job short.

**Sanity checks.**
- With no quantization, the pipeline gives 290/300 against v15a's saved 288/300. It gives the same answer on 298 of 300 questions.
- The two changed answers are now right (a lucky number 54→55, a color brown→orange). They come from bf16 rounding: `out(z)` matches the direct message on 99.99% of bf16 entries, with a maximum difference of 6.6e-7.
- So treat **±2 answers as noise**.
- With one 512-dim group, PQ with and without the PCA rotation give the identical 210/300. That is expected, because k-means is rotation-invariant.

## Bits per card vs accuracy (300 held-out questions)

- **Bits per card** = 8 × bits per vector, with a fixed-length code.
- **Entropy-coded** = the same codes compressed with a static per-symbol table learned on the fit set.
- **English** = the information content of the card's words under a language model: −log2 p(card | "Facts:"), summed over its tokens. The smaller of the two models (Qwen 202.6 bits; SmolLM2 219.3 bits) is used.

| message | bits / card | entropy-coded | right / 300 | city / 112 | color / 74 | number / 114 |
|---|---:|---:|---:|---:|---:|---:|
| unquantized (8 × 512 float32) | 131,072 | | **290** | 110 | 74 | 106 |
| PCA 64 dims × 4-bit scalar | 2,048 | 1,551 | **286** | 109 | 73 | 104 |
| PQ after PCA, 32 groups × 256 codes | 2,048 | 1,960 | **288** | 110 | 73 | 105 |
| PQ after PCA, 8 × 256 | 512 | 498 | **281** | 108 | 73 | 100 |
| **VQ, one codebook of 4,096 (12 bits / vector)** | **96** | **91** | **289** | 109 | 74 | 106 |
| PQ, 1 × 256 (= VQ-256, 8 bits / vector) | 64 | 63 | **210** | 105 | 68 | 37 |
| **English**: the card in words, read with run.py's text prompt (one worked example) | **203** (Qwen LM) | | **168** | 69 | 35 | 64 |
| wrong card's message (control) | — | | **12** | 5 | 6 | 1 |

**PQ curve.** Each group has 256 codes, so each group costs 8 bits per vector.

| groups M | 64 | 32 | 16 | 8 | 4 | 2 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bits / card | 4,096 | 2,048 | 1,024 | 512 | 256 | 128 | 64 |
| after PCA rotation (axes dealt round-robin to groups) | 289 | 288 | 283 | 281 | 265 | 239 | 210 |
| raw dims (contiguous groups) | 275 | 258 | 240 | 233 | 226 | 222 | 210 |

**PCA + uniform scalar quantization.** Each cell gives right/300 and, in brackets, bits per card. The per-dim range is the min/max on the fit set.

| PCA dims r (variance kept) | float32 | 8 bit | 4 bit | 2 bit | 1 bit |
|---|---:|---:|---:|---:|---:|
| 512 (100%) | 290 (131,072) | 288 (32,768) | 288 (16,384) | 257 (8,192) | 99 (4,096) |
| 128 (99.6%) | 288 (32,768) | 290 (8,192) | 289 (4,096) | 255 (2,048) | 102 (1,024) |
| 64 (98.1%) | 286 (16,384) | 284 (4,096) | **286 (2,048)** | 252 (1,024) | 106 (512) |
| 32 (92.6%) | 278 (8,192) | 277 (2,048) | 280 (1,024) | 241 (512) | 78 (256) |
| 16 (83.1%) | 200 (4,096) | 199 (1,024) | 197 (512) | 144 (256) | 34 (128) |
| 8 (73.9%) | 30 (2,048) | 33 (512) | 30 (256) | 24 (128) | 9 (64) |

**Which slots need the bits.** PQ after PCA quantizes one role, and the other role stays exact. Here M=1 means 8 bits per vector and M=2 means 16.

| quantized | right / 300 | city | color | number |
|---|---:|---:|---:|---:|
| names only, 8 bits/vector | 273 | 104 | 70 | 99 |
| values only, 8 bits/vector | 223 | 110 | 72 | **41** |
| all 8 vectors, 8 bits/vector (64 / card) | 210 | 105 | 68 | 37 |
| names only, 16 bits/vector | 278 | 107 | 69 | 102 |
| values only, 16 bits/vector | 248 | 110 | 72 | **66** |
| all 8 vectors, 16 bits/vector (128 / card) | 239 | 107 | 69 | 63 |

## Text baselines (the same 300 cards)

| measure | bits per card | per fact (/6) | notes |
|---|---:|---:|---|
| Qwen tokens × log2(vocab 151,665) | 866 | 144 | 50.3 tokens (median 50) |
| SmolLM2 tokens × log2(vocab 49,152) | 804 | 134 | 51.6 tokens |
| UTF-8 bytes × 8 | 1,318 | 220 | 164.7 bytes |
| raw DEFLATE of the card | 785 | 131 | |
| **LM code length, Qwen** −log2 p(card \| "Facts:") | **202.6** | **33.8** | median 202.2, p10–p90 182–223; 4.04 bits/token |
| **LM code length, SmolLM2** | **219.3** | **36.5** | median 218.4, p10–p90 200–238; 4.28 bits/token |
| information content of the facts | 50.8 | 8.5 | 2 names × 11.8 bits + values 28.2 bits (city 4.0, color 3.6, number 6.5 per person) − 1 bit (the two people are unordered) |
| information content of the exact text | 60.3 | 10.0 | facts + order of the 6 sentences (log2 720 = 9.5) |

The LM code lengths use a float32 log-softmax on the bf16 models. Each is the cost of the card in words for a decoder that already holds that model. In the same sense, the VQ row's 96 bits assume a decoder that holds the 4,096 × 512 codebook.

## Speed: vector message vs writing the card as text

**Setup.**
- Apple MPS, bf16, on a GPU used by no other job (checked at every phase), with gpu_lock's cache caps.
- Medians over 50 held-out cards at batch 1, after a warm-up pass over all 50.
- The steps are interleaved card by card, so every route meets the same conditions.
- Batch 16: 6 batches (96 cards).
- The words route writes exactly as many tokens as the card has (median 50), greedily with a KV cache. The prompt is "Repeat these facts exactly:" plus the card in Qwen's chat template (84 tokens).

| median ms | vector route | words route | words / vectors |
|---|---:|---:|---:|
| sender: Qwen reads the card once (46.4) + translator → 8 vectors | **54.9** | | |
| sender: Qwen writes the card | | **1,121.5** (prefill 63.2 + 21.7 per token) | 20× |
| receiver: SmolLM2 prefill of 8 vectors (24 positions) / of the card text (68 tokens) | 38.1 | 51.5 | 1.4× |
| receiver: answers (greedy, run.py prompts) | 70.7 | 101.2 | 1.4× |
| **end to end per card** (sender + receiver answer) | **124.6** | **1,227.2** | **9.8×** |
| batch 16, sender | 385.3 (24 per card) | 2,581.5 (161 per card) | 6.7× |
| batch 16, receiver prefill | 151.1 | 389.6 | 2.6× |
| right answers on these 50 cards | 49 / 50 | 29 / 50 | |

Earlier runs agree on the ratio:
- On the shared GPU (n = 50, steps run one after another), end to end was 231.5 vs 2,184.4 ms (9.4×). Absolute times were 1.3–2× slower.
- The exclusive smoke run (n = 6) gave 136 vs 1,198 ms.

The words route is also lossy at the sender. Qwen copies the card exactly only 11/50 times: it drops a sentence or adds words such as a country. Left to stop on its own, it writes a median of 55 tokens (p10 43, p90 89).

## Conclusions

- **About 96 bits per card carry the whole message.** One 4,096-code VQ codebook over whole hub vectors costs 12 bits per vector, 96 bits per card, or 91 entropy-coded.
  - It answers **289/300**, within one answer (0.3 points) of the unquantized message (290/300).
  - That is about 2.1× fewer bits than the card in English under Qwen's LM (203 bits; 219 under SmolLM2).
  - It is about 1.6× the information content of the card text (60.3 bits; 50.8 for the facts alone).
  - The next-cheapest codes within 2 points of the full message each need 2,048 bits: PQ after PCA, 32 × 256 (288), and PCA 64 × 4-bit (286).
- **English costs more bits and gets fewer answers right with this receiver.** The card in words is 203 bits under the better LM (866 as Qwen tokens, 1,318 as UTF-8). SmolLM2 reading those words answers 168/300, while 64 bits of vector code already answer 210/300.
- **The numbers break first.** At 8 bits per vector, cities and colors hold (105/112, 68/74) but numbers fall to 37/114.
  - With only the 6 value vectors quantized, numbers are 41/114. With only the 2 name vectors quantized, the score is still 273/300.
  - A 256-code book shared by names and values has no room for 90 distinct numbers. A role-aware code (separate codebooks for names and values) is the obvious next test. It was not run.
- **The message space is a set of clusters, not a smooth cloud.** The top 8 PCA components keep 74% of the variance but answer only 30/300 (control: 12). With 16 components (83% of the variance) the score is 200/300.
  - Codebooks over whole vectors beat splitting the dims: VQ needs about 21× fewer bits than PQ for the same accuracy.
  - Without the PCA rotation, PQ loses 14–48 answers at the same rate.
- **The vector route is about 10× faster end to end** at batch 1: 125 vs 1,227 ms per card.
  - Almost all of the gap is Qwen writing about 50 tokens: 1,122 ms against one forward pass plus the translator at 55 ms.
  - SmolLM2 also reads 8 vectors faster than 68 text tokens (2.6× at batch 16).
  - At batch 16 the sender gap is 6.7×.

## Caveats

- **Noise.** About ±2 answers out of 300 (see the sanity checks). The 1-answer gap between VQ and the unquantized message is inside it.
- **VQ partly memorizes names.**
  - It overfits the fit set somewhat: relative MSE is 0.015 on the fit set and 0.032 held out.
  - The fit cards contain 2,877 distinct names, and 200 of the 300 held-out questions ask about one of them.
  - On the other 100, VQ gets 92/100 against 95/100 unquantized. On the 200 seen names it gets 197/200 against 195/200.
  - So a little of VQ's score may come from memorized names. A test set with names disjoint from the fit set would settle it.
- **What the bits count.** Bits are counted for z only. Decoder-side knowledge is shared and not sent: the codebooks, the translator, and the LM for English. Fixed-rate bits are the honest number. The entropy-coded column uses a static code table learned on the fit set.
- **Crude scalar quantizer.** It uses per-dim min/max ranges with uniform cells, which is crude at 1–2 bits; Lloyd–Max cells or clipped ranges would do better. The PCA-truncation results (float32 column) do not depend on this.
- **The English accuracy measures SmolLM2's untrained reading, not only the 203 bits.**
  - In the vectors' own prompt, with no worked example, it answers 28/300: its first generated token is a newline, so greedy decoding stops with an empty answer.
  - Without the example, the words route is slightly faster end to end (1,171 ms), but only 1/50 is right.
- **Timing scope.** Times come from one machine under gpu_lock's MPS cache caps (watermarks 0.3 / 0.7), so the ratios carry over better than the absolute milliseconds. The batch-16 run with left padding gave the same tokens as batch 1 on 15/16 cards.

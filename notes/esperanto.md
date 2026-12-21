# Vektor Esperanto: a fixed standard as the shared language (esperanto.py)

Question 1: can two LLMs that never train together talk through a FIXED external code, MiniLM's own reading of
the card? Question 2: can a model of a completely different kind (MiniLM, a 6-layer bidirectional sentence
encoder) join the learned hub by learning one map, and then talk to everyone?

All numbers: run.evaluate's 300 held-out questions (random.Random(10_000), make_example(rng, 2)), run.is_correct,
each with a wrong-message control (the next card's message) and a mean-message control (the average of all 300
messages, the same for every question). Chance about 5.2%.

## Setup

**The standard (Part 1).** sentence-transformers/all-MiniLM-L6-v2 (6 layers, 384 wide, uncased WordPiece, frozen,
float32) reads "[CLS] Facts: <card> [SEP]". The code of a card is hub.plain_norm of its last-layer states at the 8
message positions (last piece of each name at its first mention, names sorted, then each value in card order),
found with cards.message_tokens on MiniLM's own tokenizer and shifted by one for [CLS].
Position check (`esperanto.py check`, tokenizers only, 2,300 cards including the 300 held-out ones): the shift
holds, babel.last_pieces equals cards.message_tokens, every position is the last piece inside its own word, and no
last piece covers a neighbouring character in English or German. Example: "Linmipol ... Kaash" -> `##ash`,
`##pol`, `cairo`, `blue`, `pink`, `84`, `86`, `lisbon`. For the multilingual MiniLM (XLM-R pieces, <s> shift)
the same holds, except that 9.1% of value pieces also cover the following period ("▁13." is one piece).

**Readers** (one per LLM, each trained alone): hub.Reader with hub=384 (plain_norm, gamma, beta, Linear 384 -> 960
or 896, scaled to the LLM's mean embedding norm), trained through that LLM's own answer loss on MiniLM's codes:
300 alignment steps (each vector pointed at the LLM's own piece for the same word, as in h1b), then 2,000 task steps,
batch 8, lr 5e-4, 25% "Repeat the message". Same seed (same card stream) for both. R_S learns on M>S, R_Q on M>Q.

**Writers** (one per LLM, no gradient through any LLM): ridge regression (hub.rosetta's form, the penalty chosen on
500 validation cards) from the LLM's layer-2/3 states at the 8 positions (Qwen layer 16, SmolLM2 layer 21,
source_norm'd) to MiniLM's codes, on 4,000 training cards (seed 40; validation seed 41; never the eval seed).

**First contact:** Q>S = W_Q -> R_S, S>Q = W_S -> R_Q. No two LLMs ever train together.

**Part 2.** The hub runs share v15a's W_Q and R_S (checked: h1b's are bit-identical to v15a's), so everything
through R_S is the same whichever hub is used; only Qwen's reader R_Q differs between h1b, h1c and h3.
W_M = hub.Writer(384 -> 512) on MiniLM's last-layer states at the same 8 positions, fitted by ridge (penalty 1e-2,
hub.rosetta's) to Qwen's hub codes W_Q on the first N of the 4,000 training cards. Hub: h3 (the better of h1c and
h3; its R_S is v15a's, like every hub's). Part 2(a), W_M trained through SmolLM2's reader, is coded
(`esperanto.py join`) but was not run: the coordinator narrowed the scope to Part 1.

## Results, Part 1: the English MiniLM standard (runs/esp-RS, esp-RQ, esp-writers, esp-cross)

| pair | writer -> reader | right | wrong msg | mean msg | city / color / number |
|---|---|---|---|---|---|
| M>S | MiniLM's codes -> R_S (R_S's ceiling) | **35.7** | 4.3 | 3.0 | 53.6 / 55.4 / 5.3 |
| M>Q | MiniLM's codes -> R_Q (R_Q's ceiling) | **41.7** | 3.7 | 3.3 | 58.9 / 55.4 / 15.8 |
| S>S | W_S (ridge) -> R_S | 35.3 | 4.0 | 2.3 | 51.8 / 55.4 / 6.1 |
| Q>Q | W_Q (ridge) -> R_Q | 41.7 | 3.3 | 3.7 | 55.4 / 56.8 / 18.4 |
| **Q>S** | W_Q (ridge) -> R_S, first contact | **32.3** | 5.0 | 2.7 | 48.2 / 48.6 / 6.1 |
| **S>Q** | W_S (ridge) -> R_Q, first contact | **37.7** | 4.0 | 3.3 | 53.6 / 50.0 / 14.0 |
| S>S | W_S (MLP) -> R_S | 32.7 | 4.3 | 2.7 | 50.0 / 50.0 / 4.4 |
| Q>Q | W_Q (MLP) -> R_Q | 40.0 | 4.3 | 3.3 | 52.7 / 59.5 / 14.9 |
| Q>S | W_Q (MLP) -> R_S, first contact | 30.7 | 3.7 | 2.0 | 46.4 / 48.6 / 3.5 |
| S>Q | W_S (MLP) -> R_Q, first contact | 42.0 | 3.7 | 3.3 | 55.4 / 58.1 / 18.4 |
| S>Q | learned hub h1b (independent halves), zero-shot | 24.7 | 3.3 | 3.3 | 35.7 / 44.6 / 0.9 |
| S>Q | learned hub h1c (independent, recon, 3000 steps), zero-shot | 43.7 | 3.3 | 0.0 | 48.2 / 60.8 / 28.1 |
| S>Q | learned hub h3 (joint: trained on S>Q itself) | 93.0 | 3.7 | 0.3 | 96.4 / 94.6 / 88.6 |

300 questions each; one standard error is about 2.8 points at these levels. Readers: 2,300 steps, 15 minutes each,
no skipped steps.

Writer fits (held-out cosine to MiniLM's codes, 500 validation cards; ridge penalty picked on them, 1e-3 for both):

| writer | cosine all / names / values | cosine to another card's code | own code is the nearest of 2,400 (eval) |
|---|---|---|---|
| W_S ridge (SmolLM2 layer 21) | 0.898 / 0.764 / 0.943 | 0.258 | 36.5% |
| W_Q ridge (Qwen layer 16) | 0.897 / 0.758 / 0.943 | 0.259 | 35.3% |
| W_S MLP (1 hidden layer of 1024, cosine loss, 15 epochs) | 0.935 / 0.864 / 0.959 | 0.242 | 45.2% |
| W_Q MLP | 0.935 / 0.865 / 0.958 | 0.243 | 42.0% |

**What this shows.**
- **Through a fixed standard, two LLMs that never met understand each other about as well as each understands
  the standard itself.** The ridge writers lose nothing measurable: S>S 35.3% against M>S 35.7%, Q>Q 41.7%
  against M>Q 41.7%. First contact keeps about 90% of each reader's ceiling: Q>S 32.3% (ceiling 35.7%), S>Q 37.7%
  (ceiling 41.7%), with both controls at 2-5%. No pair of LLMs ever trained together; each one only fitted its
  own two maps to MiniLM.
- S>Q through the standard (37.7%) beats the first independent hub's zero-shot S>Q (h1b, 24.7%), stays somewhat
  below h1c's (43.7%, about 2 standard errors), and far below what a learned code reaches when both halves train together (h3,
  93%). It also stays below what each LLM's own learned channel reaches (h1c: S>S 98%, Q>Q 95%).
- The better MLP writer (cosine 0.935 against 0.898) does not help: every MLP pair is within 2 standard errors of
  its ridge pair. **The writers are not the bottleneck; the standard is.**
- **The ceiling is low because MiniLM's code says what the values are but not whose they are.** Wherever the
  two people's values differ, the answer is one of the card's values but the person is a coin flip, in every pair.
  City answers, right / the other person's / questions: M>S 51/52/103, M>Q 57/46/103, Q>S 45/58/103, S>Q 51/52/103;
  colors and the multilingual pairs alike. Numbers mostly do not cross (5-18%). A linear probe on the cached
  states (fitted on the 4,000 training cards, tested on the 500 validation cards) says why: whether a value
  belongs to the first-mentioned person is readable from SmolLM2's layer-21 states 98.9% of the time and from
  Qwen's layer-16 states 99.8%, but from MiniLM's last-layer codes only 65.5% (chance 50%). Whether a name was
  mentioned first is readable from all three (99.9-100%). The writers are fitted to reproduce MiniLM's code, so
  they throw away the ownership the LLMs had, and no reader can recover it. A fixed standard can only carry
  what the standard itself represents. MiniLM, trained for sentence similarity, keeps the words and largely
  drops the binding that the task needs.

## Results, multilingual standard (runs/esp-RS-ml)

SmolLM2's reader trained (2,300 steps, English cards only) on paraphrase-multilingual-MiniLM-L12-v2's codes. At
test time the multilingual MiniLM reads the held-out card rendered by babel.render (names kept, numbers as digits,
local city and color names); SmolLM2 gets the English question and must give the English value.

| card language | multilingual MiniLM -> R_S: right / wrong / mean | city / color / number | English MiniLM -> its R_S |
|---|---|---|---|
| en | 34.0 / 4.7 / 1.7 | 50.9 / 45.9 / 9.6 | 35.7 / 4.3 / 3.0 |
| de | **37.7** / 4.3 / 1.7 | 58.9 / 56.8 / 4.4 | 21.7 / 2.7 / 2.0 |
| fr | **38.3** / 3.3 / 1.7 | 54.5 / 59.5 / 8.8 | - |
| es | **38.7** / 4.3 / 1.7 | 55.4 / 56.8 / 10.5 | - |
| ru | 21.7 / 4.0 / 1.3 | 41.1 / 17.6 / 5.3 | - |
| zh | 29.3 / 3.3 / 1.7 | 32.1 / 59.5 / 7.0 | - |

- A German, French or Spanish card read by the multilingual MiniLM is answered by SmolLM2 as well as an English
  one (37.7-38.7% against 34.0%), although the reader never saw a non-English card. Answers always come in English:
  SmolLM2 never gave the value as the card wrote it ("Kairo", "Rot"): 0 of 300 in every language. Russian
  (21.7%) and Chinese (29.3%) cross partly: Russian colors (17.6%) and Chinese cities (32.1%) suffer most.
- With the English MiniLM as the standard, a German card drops from 35.7% to 21.7%: the multilingual standard is
  what makes the language not matter.
- The same ceiling holds in every language: values cross, ownership does not (for example German cities
  57/46/103 right / other person's / questions).

## Results, Part 2(b): MiniLM joins the learned hub by reading alongside Qwen (runs/esp-writers-join, esp-join-b)

W_M is fitted only to Qwen's hub codes (W_Q) for the same cards: no gradient through any LLM, and no reader ever
saw MiniLM. Held-out cosine of W_M's codes to W_Q's (500 validation cards; another card's code: 0.52-0.57):

| shared cards N | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|
| cosine all / names | 0.830 / 0.707 | 0.873 / 0.763 | 0.927 / 0.869 | 0.946 / 0.911 | 0.952 / 0.923 | 0.953 / 0.926 |

Evaluated at two points (h3's readers; GPU time was short):

| N | M>S right / wrong / mean | city / color / number | M>Q right / wrong / mean | city / color / number |
|---|---|---|---|---|
| 30 | 46.7 / 5.3 / 0.0 | 63.4 / 55.4 / 24.6 | 44.0 / 3.7 / 1.0 | 57.1 / 56.8 / 22.8 |
| 3000 | **53.7** / 4.0 / 0.0 | 61.6 / 64.9 / 38.6 | **54.0** / 4.0 / 0.0 | 67.9 / 62.2 / 35.1 |

- **Join once, talk to everyone: M>Q equals M>S** (54.0% against 53.7% at 3,000 cards, 44.0% against 46.7% at 30).
  Fitted to one native speaker's codes, the newcomer is understood equally well by a reader that never met it.
  Thirty shared cards already give most of it.
- The hub carries MiniLM's cards better than MiniLM's own code does with readers trained on it (54% against
  36-42%): mapped onto Qwen's codes, MiniLM's weak ownership signal partly crosses (cities, right / the other
  person's / questions: M>Q 67/36/103, M>S 60/43/103, against about 50/50 in Part 1), and numbers cross 35-39%.
  This is still far below Qwen itself through the same hub (Q>S 96%, Q>Q 94%): what MiniLM's reading lacks, a map
  cannot add.

## Caveats and what was not run

- One seed per run; 300 questions (one standard error about 2.8 points). Differences under about 6 points, such
  as ridge against MLP, are not established.
- The readers are linear (hub.Reader, as asked). A stronger reader might read more of MiniLM's weak ownership
  signal (the probe gets 65.5%); it cannot exceed what the code holds.
- MiniLM is read at its last layer, at the last WordPiece of each word. An earlier layer, or MiniLM's states at
  the name inside each fact, might carry more of the binding. Not tested.
- Not run: Part 2(a) (W_M trained through SmolLM2's reader alone, then M>Q); Part 2(b) at N = 10, 100, 300 and 1000
  (only the fits); LLM writers to the multilingual standard (for example Qwen reading a German card -> SmolLM2).
- The ownership probe (logistic regression, train 4,000 cards / test 500) is a scratch analysis on
  runs/esp-cache, not part of esperanto.py.

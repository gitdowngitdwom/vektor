# Depth: writing the message into SmolLM2's residual stream at layer L

Question: is a mid-layer "telepathic" write easier, faster or more accurate than the input-embedding
route (layer 0), and where does it break?

Code: `depth.py`. Runs: `runs/depth-*` (logs `runs/depth-*.log`).

## Setup

- **Writer side.** Qwen2.5-0.5B reads "Facts: " + card; its layer-16 states at the 8 last pieces
  (each name, then each value; `hub.Party.read_cards`) go through `hub.Writer` (896 -> 512 hub code)
  and `hub.Reader` (512 -> 960). Both maps start from scratch for every L, with the same seed (31),
  so the same initial weights and the same training cards at every L.
- **Scale.** The reader normalizes each vector and scales it to the typical norm of SmolLM2's own
  layer-L states at those 8 words when it reads a card as text (mean over 64 cards x 8 words, not
  the held-out cards). At L = 0: SmolLM2's mean word-embedding norm, exactly as `hub.Reader` and every
  earlier channel.
- **Receiver.** `run.Receiver`'s prompt: "Message:" + 8 slots + "\nQuestion: q\nAnswer:". At the input,
  each slot holds the embedding of **" _"** (token 2483: a blank as in a form; no content, not a
  delimiter). A forward pre-hook on SmolLM2's decoder layer L replaces the hidden states at the 8 slots
  with the reader's output (add mode: adds it). In Hugging Face's numbering `hidden_states[L]` is the
  input of decoder layer L, so L = 0 is the existing method (vectors as `inputs_embeds`).
  Generation: the hook is on for the prompt pass only; the answer tokens then read the cached keys and
  values like any other token. For L > 0, gradients flow back through layers L..31 only.
- **Alignment at depth: warm-up only.** The first W steps train only `1 - cos` between each vector and
  SmolLM2's own layer-L state at the same word (its last piece of that name or value) when it reads
  "Facts: " + card as text. At L = 0 that state is the embedding of SmolLM2's own piece. In add mode the
  target is that state minus the blank's layer-L state at the slot. After the warm-up, the task alone:
  answer cross-entropy, 25% "Repeat the message", no alignment term (`--aux 0`).
- **Budget per L.** Pilot: 300 steps (100 warm-up + 200 task) at L = 8. Full run: 1500 steps
  (250 warm-up + 1250 task), batch 8, AdamW lr 5e-4 (100-step ramp, cosine to 10%), recon_frac 0.25.
- **Order (GPU is shared, one job at a time).** One chained job: pilot (checks, layer statistics,
  oracle at all six L, 300-step training at L = 8; it exits non-zero if a check fails or it does not
  learn), then full runs at L = 0, 8, 16. L = 4, 12, 20 only if those three show a trend worth resolving.
- **Evaluation.** 300 held-out questions (random.Random(10_000), make_example(rng, 2)), run.is_correct;
  controls: wrong message (the next card's message) and mean message (the plain average of the 300
  messages, as hub.evaluate). Every 250 steps: the first 64 of those cards (the same 64 every time),
  for steps to 50% and 80%. Chance 0.052.

## Checks (before trusting L > 0)

First pilot (2026-12-17, 16 held-out questions):

- **A. L = 0 reproduces the usual pipeline.** v15a's maps (Qwen's writer + SmolLM2's reader): run.Receiver
  (inputs_embeds) and the hook at layer 0 over the blanks give the same 16/16 answers (16/16 right), the
  same loss (0.006712 both) and max |logit diff| 0.0.
- **B. The hook writes exactly the slots.** Writing back the states layer L already has there (captured
  in the same prompt without injection): max |logit diff| 0.0 at L = 0, 12, 20; adding zero: 0.0; nothing
  before the slots changes (0.0); a random vector of the same norm changes the logits by 16.5 / 21.6 / 25.3.
- **C. Cached vs uncached generation (bf16):** same answer 16/16 at L = 0, 13/16 at L = 12, 15/16 at
  L = 20, messages = SmolLM2's own text states (long free-form answers). The mismatches part late in
  the answer ("Ashsel is a small town in Perth" vs "Ashsel is a town in Perthshire"). The pilot stopped
  here by design. The hook cannot run on a decode step (it raises), and the prompt pass is the same in
  both paths, so this looked like bf16 numerics. Check C now also runs on a float32 copy of SmolLM2 and
  reports the bf16 top-2 margin where the paths part; float32 agreement is the pass criterion.

Second pilot (passed all checks): A and B as above. **C in float32: 16/16 at L = 0, 12, 20, max |logit
diff| 0.0001.** bf16 again 16/13/15 of 16, and every bf16 mismatch parts at a step whose top-2 margin is
0.0 or 0.06 logits (an exact or near tie in bf16): numerics, not the hook.

## SmolLM2's states at the 8 words (64 cards, not held-out)

| L | 0 | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| typical norm (scale used) | 3.3 (3.3 used: word embeddings) | 125 | 164 | 201 | 258 | 312 |
| \|mean state\| / mean \|state\| | 0.31 | 0.74 | 0.71 | 0.75 | 0.81 | 0.84 |
| largest dim of the mean / its norm | 0.30 | 0.81 | 0.78 | 0.76 | 0.77 | 0.80 |
| blank " _" state: norm, cos to mean | 3.1, -0.07 | 109, 0.67 | 168, 0.53 | 208, 0.58 | 254, 0.62 | 305, 0.64 |

From layer 4 on, one massive dimension and a shared direction make up most of every state (max |value|
117-255), so cosine to a target is high for any state with that component; the card-specific part is
the rest.

## Oracle: SmolLM2's own text states, written at layer L (no training, 64 questions)

SmolLM2 reads "Facts: " + card; its layer-L states at the 8 words go straight into the slots.

| L | 0 | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| own states | 1.6 | 4.7 | 9.4 | 9.4 | 10.9 | 7.8 |
| own, scaled to the typical norm | 1.6 | 3.1 | 9.4 | 9.4 | 10.9 | 6.2 |
| another card's states | 0.0 | 1.6 | 1.6 | 1.6 | 1.6 | 1.6 |
| city / color / number (own) | 4 / 0 / 0 | 9 / 8 / 0 | 13 / 23 / 0 | 13 / 23 / 0 | 17 / 23 / 0 | 9 / 23 / 0 |

The receiver's own word states, taken out of the card, are barely a message at any depth (<= 11%, never
a number). Scaling every vector to one typical norm costs nothing. So the warm-up target is a starting
direction, not a ready code: the channel has to learn its own.

## Pilot training (L = 8, 100 warm-up + 200 task steps)

64 questions: 2% after the warm-up, 12% at step 200, **18.8%** at 300 (wrong 1.6, mean 0.0); 0.52 s per
task step. It learned, so the chain went on.

## Sweep, first three layers (1500 steps: 250 warm-up + 1250 task; same seed, init and cards)

| L | vektor | wrong | mean | city | color | number | right / other person / else (284 with different values) | 64-card curve, steps 250-1500 | s per task step | s per warm-up step |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **32.7** | 3.7 | 1.7 | 54.5 | 50.0 | 0.0 | 85 / 77 / 122 | 0, 2, 11, 28, 27, 28 | 0.57 | 0.32 |
| 8 | **40.0** | 3.3 | 0.7 | 50.9 | 50.0 | 22.8 | 104 / 121 / 59 | 14, 22, 25, 31, 38, 39 | 0.51 | 0.31 |
| 16 | **46.3** | 3.0 | 4.3 | 57.1 | 44.6 | 36.8 | 124 / 123 / 37 | 5, 30, 25, 44, 42, 45 | 0.46 | 0.32 |

300 held-out questions; chance 5.2. Steps to 50% and to 80% (64-card evaluations every 250 steps):
**not reached at any of these layers within 1500 steps** (best: L = 16, 44% at step 1000).

- **Deeper is more accurate and cheaper per step** at this budget: 32.7 -> 40.0 -> 46.3%, and
  0.57 -> 0.46 s per step (the backward pass only runs through layers L..31). L = 0 plateaued at ~28%
  (64 cards) from step 1000; L = 8 was still rising.
- **The gain is content, not binding.** Answers that are neither person's value fall 122 -> 59 -> 37
  of 284, and numbers go 0 -> 23 -> 37%. But who-has-what stays a coin flip at every depth: right
  person 85 vs other 77, 104 vs 121, 124 vs 123. (v15a, trained far longer: 272 vs 3.)
- **The warm-up aligns, but does not transfer.** 1 - cos fell 0.98 -> 0.12 (L0), 1.00 -> 0.08 (L8),
  0.98 -> 0.05 (L16); at L = 0 92.8% of vectors had their own piece as the nearest word. Accuracy right
  after the warm-up: 0, 14, 5% (as the oracle predicts). Task training then moved the vectors far from
  SmolLM2's own states: final cosine 0.09 / 0.30 / 0.29 (centered 0.08 / 0.19 / 0.18).
- "Repeat the message" word overlap 4 / 11 / 9%: no depth lets the receiver rewrite the card yet.
- One seed per layer; on 300 questions one standard error is ~2.8 points, so L0 vs L16 (13.6 points)
  is solid, L8 vs L16 (6.3) is suggestive.

# Telepathy: the message written into the receiver's weights

v15a's channel turns Qwen's reading of a two-person fact card into 8 vectors. SmolLM2 reads them in
its context ("Message: ⟨8 vectors⟩\nQuestion: …\nAnswer:") and answers 288 of 300 held-out questions
(96.0%). Telepathy asks whether the same 8 vectors can reach SmolLM2 with **nothing in its context but
the question**, by changing its weights instead: a rank-≤8 "fast weight" update of the MLP
down-projection in 8 of its 32 layers, i.e. new key-value memories (Geva et al. 2021).

**Status: two short runs, both negative.** In both runs, SmolLM2 with only the question in its
context answers exactly as often with another card's weights as with its own card's:

| run | own card's weights | another card's weights |
|---|---|---|
| A | 19 of 300 | 20 of 300 |
| B | 11 of 300 | 11 of 300 |

The written weights do teach it to answer: the unchanged receiver answers nothing (0 of 300). But
nothing card-specific gets through, and after one write no card gets all six of its questions
right. The weight update itself is exact: it matches a model whose weight matrices were really
changed, and it has rank 8 in every layer.

## Design (`telepathy.py`)

- **Receiver context:** exactly `Question: <q>\nAnswer:` (12.8 tokens on average): no message
  vectors, no card, no worked example. Greedy decoding and scoring as in `run.py` (stop at
  end-of-text or a newline, at most 8 pieces, `run.is_correct`).
- **Message:** v15a's 8 vectors, frozen (`runs/v15a-last-pieces/translator.pt`: Qwen layer 16, the
  last piece of each name in alphabetical order, then of each value in card order), 8 × 960 = 7,680
  floats. Exactly what SmolLM2 gets in context in v15a.
- **Synapse writer (trained, 21.2M parameters):** a parameter-free norm and Linear(960→512) per
  vector, a learned embedding per slot, 2 pre-norm self-attention blocks (width 512, 8 heads) over
  the 8 vectors so that a value can pick up its owner's name, a final norm. Then, for each chosen
  layer, a key map Linear(512→2560) scaled to unit length, a value map Linear(512→960)
  (zero-initialised, so training starts from the unchanged receiver) and a scalar gate. The norms
  are plain tensor ops: on this Mac's GPU, `nn.LayerNorm`'s learnable weights can get garbage
  gradients.
- **The write:** in layers 4, 7, 10, 12, 15, 18, 21 and 24 (layers 3, 13 and 27+ carry huge
  activations at the first token), `down_proj` W (960 × 2560) becomes W + Σⱼ vⱼ kⱼᵀ, j = 1..8:
  rank ≤ 8 per layer, one key-value memory per message vector. Where the MLP's hidden activation x
  lines up with a key, (x·kⱼ)·vⱼ is added to the residual stream. A forward hook adds Σⱼ (x·kⱼ) vⱼ,
  computed in float32, to the bf16 layer's output, with each example's own dW.
- **Exactness, checked:** the final evaluation compares, in float32 on the CPU and on a separate
  copy of SmolLM2, the hooks with the same model whose 8 `down_proj` matrices were actually replaced
  by W + dW.
  - Largest logit difference: 7.7e-5 in run A and 1.4e-4 in run B, where logits reach 29–31.
  - The greedy answers were identical.
  - Every dW had rank 8, computed from float64 factors.
- **Training:** AdamW, lr 5e-4, 100 warmup steps, cosine to 10%, batch 8, gradient clip 1,
  non-finite steps skipped (none occurred). Per-parameter gradient norms were printed at steps 2
  and 100 and stayed finite. Only the writer learns; Qwen, the translator and SmolLM2 are frozen.
  - **A:** cross-entropy on " answer" + end-of-text after the question alone, per example (as
    `Receiver.loss`).
  - **B (`--distill 5`):** A plus 5 × a state loss. The teacher is the same frozen SmolLM2 reading
    the same 8 vectors in context (v15a's prompt, which in tokens is "Message", ":", 8 vectors, "\n",
    then exactly the student's sequence). The state loss compares the student's residual stream,
    question alone plus written weights, with the teacher's, as ‖s − t‖² / ‖t‖², at every position
    from the asked name's first piece to the answer's last piece, at the inputs of layers 8, 12, 16,
    20, 24 and 28. It shapes training only: every evaluation gives the receiver the question alone.
- **Evaluation:** `run.py`'s 300 held-out questions (Random(10_000), `make_example(rng, 2)`).
  - telepathy: the card's own weights;
  - wrong weights: the next card's weights, as `run.py`'s wrong message;
  - no weights: the unchanged receiver;
  - v15a: the same 8 vectors in context (`Receiver.answer_from_message`).
  - Persistence: each card's weights are written once, then all 6 questions (3 kinds × 2 people) are
    asked in separate prompts: 1,800 questions on the 300 cards.

## Commands

```
python3 gpu_lock.py -- python3 -u telepathy.py --steps 5 --eval-every 3 --eval-n 16 --persist-n 4 --out runs/telepathy-smoke
python3 gpu_lock.py -- python3 -u telepathy.py --steps 600 --eval-every 150 --out runs/telepathy-a
python3 gpu_lock.py -- python3 -u telepathy.py --steps 1200 --distill 5 --eval-every 200 --out runs/telepathy-b
```

Each run writes `config.json`, `log.jsonl`, `stdout.txt`, `metrics.json` (with `verify`, `fire_map`,
`sizes`, `context`), `samples.json` (40 questions under every condition and 10 persistence cards) and
`writer.pt`. Steps take 0.47–0.51 s, so 1,200 steps take about 10 minutes and the final evaluation
about 1 minute.

## Results (300 held-out questions)

| condition | A: answer loss, 600 steps | B: + state loss, 1,200 steps |
|---|---|---|
| **telepathy** (question only + the card's weights) | 19 (6.3%) | 11 (3.7%) |
| city / color / number | 10 of 112 / 7 of 74 / 2 of 114 | 7 of 112 / 4 of 74 / 0 of 114 |
| wrong weights (the next card's) | 20 (6.7%) | 11 (3.7%) |
| no weights (unchanged SmolLM2) | 0 (295 answers empty) | 0 (295 empty) |
| v15a: the same 8 vectors in context | 288 (96.0%) | 288 (96.0%) |
| persistence: right of 1,800 | 90 (5.0%) | 104 (5.8%) |
| persistence: cards with all 6 right | 0 of 300 | 0 of 300 |
| chance (1/16, 1/12, 1/90 averaged) | 5.2% | 5.2% |
| training / evaluation minutes | 5.1 / 1.1 | 9.5 / 0.8 |

Right and wrong weights stay level at every 64-question check during training as well:

| run | step | own card's weights | another card's weights |
|---|---|---|---|
| A | 150 | 6 | 5 |
| A | 300 | 3 | 2 |
| A | 450 | 2 | 2 |
| B | 200 | 2 | 2 |
| B | 400 | 2 | 2 |
| B | 600 | 3 | 3 |
| B | 800 | 5 | 7 |
| B | 1,000 | 5 | 5 |

**Both runs learned the answer format, the same for every card.** Without weights, SmolLM2 answers
nothing. With the written weights it answers in the right form, but the same for every card:
- run A says "10" for every lucky number and mostly "Nairobi" or "Cairo" for cities;
- run B says "96" or "66" for lucky numbers and mostly "Cairo" or "Bogota" for cities.

**The answer loss stops at the floor of a card-independent answerer.** Guessing uniformly among the
16 cities, 12 colors and 90 numbers costs about 1.25 nats per answer piece, averaged over the kinds.
Run A's loss went from 5.6 to 1.21 nats. Run B's answer loss was 1.19 nats at step 1,200.

**Run B's state loss moved the states, but probably not toward the card.** It fell from 0.315 to
0.080: the written receiver's residual stream came 4 times closer to the teacher's. Right and wrong
weights still answer alike, and the memories still fire alike (below). So what the writer reproduced
is most likely what every card shares, such as the receiver's state whenever any message is in its
context. This is an inference: I did not measure the state loss under wrong weights.

**Where the memories fire: everywhere, and all alike.** `fire_map` teacher-forces 64 held-out
questions with the right answer and measures how strongly each memory fires (|x·k|·|v| summed over
layers) at two places: the asked name, and the prompt's last position. It compares six kinds of
memory, built from:
- the asked value,
- the asked person's other values,
- the other person's values of the asked kind,
- the other person's other values,
- the asked person's name,
- the other person's name.

The asked person's memories and the other person's fire with the same strength, to within 0.2%.
The two name memories differ from the value memories by at most 2%:

| run, place | asked value | other person, asked kind | asked person's name | other person's name |
|---|---|---|---|---|
| A, asked name | 63.91 | 63.91 | 63.61 | 63.62 |
| A, last position | 138.93 | 138.86 | 138.73 | 138.67 |
| B, asked name | 25.15 | 25.15 | 25.18 | 25.24 |
| B, last position | 46.53 | 46.45 | 47.55 | 47.49 |

The keys became one shared direction and the values one shared bias. The added vectors spread over
every kind of position, not concentrated at the asked name. And the shared edit is large: |dW| / |W|
is 0.57–0.88 per layer in A and 0.38–0.62 in B.

## Size and context

| | receiver context | what carries the card |
|---|---|---|
| telepathy | 12.8 tokens, the question only; 0 message positions | rank-8 update of `down_proj` in 8 layers: 8 × 8 × (2560 + 960) = **225,280 floats** (29× the message), touching 8 × 960 × 2560 = 19.7M weight entries (5.4% of SmolLM2's 361.8M) |
| v15a | 23.8 positions, 8 of them message vectors | 8 × 960 = **7,680 floats** |
| card as text | 67.2 tokens, 51.4 of them the card | the words |

The update is a fixed function of the 7,680 message floats, so it holds no more information than the
message. It is only spread over more numbers.

## Best guess at why

1. **The training signal favours one shared edit.** The answer format, and in B the "message in
   context" look of the states, is the same for every card. Its gradient adds up step after step and
   builds a shared bias. The card-specific part (which of 16 cities, whose) differs from example to
   example. It can only come from a product of two learned maps, the key match and the value, and
   neither helps until the other works. Once the shared edit is large (|dW| ≈ half of |W|), the
   card-specific parts are small beside it, and the writer stays at the card-independent floor.
2. **The keys would have to recognise invented names in SmolLM2's own activations.** In context,
   SmolLM2's attention does this matching itself: the question's name pieces attend to the
   message's name vectors. A weight update has no such step. Each key is one fixed direction in the
   2,560-d MLP hidden space. To bind, it must line up with the activation SmolLM2 happens to produce
   at that name's pieces, in that question, for a name the writer never sees spelled: it gets only
   Qwen's state of it, through v15a. Nothing shows the writer what those activations look like
   until a memory already fires there. The fire map shows no memory found the asked name.
3. **Rank is probably not the limit.** 8 memories in each of 8 layers make 64 for 6 facts, and ROME
   stores a fact with a rank-1 edit. The constraint is that one write must serve all six questions.
   A memory keyed on a name fires for all three kinds of question about that person. So its value
   must hold all three facts in a form SmolLM2 can sort by the question, or the keys must also tell
   the kinds apart.
4. **Where it is written may matter, but was not tested.**
   - ROME-style recall puts the edit at the subject's last piece in early-middle layers. Attention
     then carries the attribute to the last position, and SmolLM2 may have no such route for
     invented people's "lucky numbers".
   - SmolLM2 reads the message through attention. Linear attention is itself a fast-weight memory
     (Schlag et al. 2021), so a rank-8 update of the attention projections might be closer to how
     SmolLM2 uses the message than MLP memories are.

## What to try next

- **Oracle first.** For single cards, optimise free rank-8 keys and values directly on the card's
  six questions. This shows whether SmolLM2 can hold the six facts in such an update at all, and
  where good keys fire. Then train the writer to produce those updates: a dense, card-specific
  target instead of 1–4 answer pieces.
- **A loss that pins card-specific roles.** As alignment got v18f going where the answer loss alone
  never did (v18h), try:
  - values pointed at SmolLM2's word embedding of their value;
  - or a contrastive term: the right weights must beat the wrong weights on the same question.
- **Keys from the receiver itself.** Let SmolLM2 read the 8 vectors once and take the keys from its
  own activations. This changes the claim, from telepathy to reading once and keeping only a weight
  change.
- **Longer training alone is not promising.** Right and wrong weights never separated at any check
  (8 checks, 1,800 steps over both runs), so I did not ask for a longer run.

## Caveats

- These are short runs (600 and 1,200 steps). v15a needed 2,000 steps from an already-working
  start.
- Persistence is true by construction: the writer never sees the question, so all 6 answers come
  from one write. The per-card count (all 6 right) is the meaningful statistic.
- The hook adds a float32 delta to a bf16 model. It is exact against patched float32 weights.
  Patching bf16 weights instead would round W + dW to bf16.
- The fire map groups memories by the message slot they were built from. After the writer's
  self-attention, a slot could carry other content, but equal firing (within 2%) means no slot is
  singled out anyway.
- Training cards come from Random(seed) and evaluation cards from Random(10_000), as in `run.py`; a
  shared card is possible only by chance.

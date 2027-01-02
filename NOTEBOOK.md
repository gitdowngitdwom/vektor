# Vektor: two small LLMs talking in vectors instead of words

A **sender** model reads a text. A small **translator** turns the sender's internal states into
vectors, and a **receiver** model takes those vectors as input in place of words. Both language models
stay frozen; only the translator learns.

```
fact card ──► Qwen2.5-0.5B (sender, frozen) ──► layer-16 states, one per word piece, ~53 × 896
                                                   │
                                     translator (7.3M params, trained)
                                                   │
                         one message vector per piece × 960, in SmolLM2's input space
                                                   │
"Message: ⟨vectors⟩ Question: Where does Draash live? Answer:" ──► SmolLM2-360M (receiver, frozen) ──► "Riga"
```

The first runs (v1-v4) squeezed the card into 16 vectors instead, with a 9.4M-parameter translator.

**Where it stands.** Trained first to match the receiver's own word vectors and then on the task (v8,
v9), the channel answers all 300 held-out questions. The vectors are a hybrid of words a person can
still read off them and a larger learned part the receiver depends on (`probe.py`). A control (v10b)
reaches 100% too when the translator sees only the card's word pieces and not what Qwen made of them:
on this task the sender's reading is not needed yet. Even a fixed dictionary, one vector per Qwen
word piece whatever the card (v11d), answers 299 of 300. The receiver links names to facts itself;
the channel learned a re-spelling of the words that the receiver reads far better than the words.
Sent only the facts' values (v12), the channel gets every value across but not whose it is, from
layer 16 as from layer 0. Qwen does know: a probe reads each value's owner off its layer-16 state 99%
of the time, as "the person mentioned first" or "second" rather than as a name (`owner_probe.py`).
Sent with the two names as Qwen read them, the channel answers 99.3% (v13c) where layer 0 cannot
pass 52.5%, and the receiver writes the whole card back from those 14 vectors: what Qwen understood,
and not only the words, crosses the channel. These vectors are no longer words: only 6% still have
their own word piece as the receiver's nearest word. The receiver reads Qwen's tag itself: turned
around along one direction in the value vectors, it makes the receiver give the other person's value
94% of the time (`flip_owner.py`). With three people per card, the channel learns a third tag
and answers 97.7% (v14a). With one vector per name and per value, 8 for a card of 53 word pieces,
it answers 96.0% (v15a): each vector carries a whole word, whose it is, and for a number the digits
its own piece does not show.

The exchange also runs both ways (v16, `exchange.py`): the receiver sends its question as vectors,
and Qwen replies with one vector, its state where it is about to answer. Once the receiver learns
how to ask, through Qwen, the receiver answers 94.7% (v16c), and Qwen's own answers to the learned
question are right more often than to the question in words (97.7% against 95.0%).

When each side knows part of the answer (v17: the receiver knows each person's job, the sender
their city, color and number, and the question names a job), the two models exchanging vectors
answer 99.7%, while either one reading all of it in words gets 50 to 77%.

In two rounds (v18, `rounds.py`), the receiver first asks who has a fact ("Who lives in Riga?"), gets
the person back as one vector, r1, and puts r1 where a name would stand in its next question ("What
is ⟨r1⟩'s lucky number?"). This works, 71.7% (v18f), and the answer follows r1: given the r1 for the
other person, the receiver gives that person's value 203 times of 300. It only got going with r1 also
trained to point at the receiver's word vector for the name; trained on the final answer alone, r1
never came to mean anyone (v18h, 38%). When Qwen holds every fact, one round with the whole question
does better still, 80.7% (v18g), and every version loses a lucky number inside a question. When the
receiver's notes give each person's job only through a fact ("The chef lives in Lima."), two rounds
(v18j, 38.7%) and one (v18b, 45.0%) both stay at a coin flip, as Qwen does in words: going from the
job to the person with that fact is one step too many for a single reading.

## The task

Each fact card describes two invented people, three facts each, in shuffled order:

> Rutoka's lucky number is 23. Draash lives in Riga. Draash's lucky number is 49. Rutoka likes the
> color green. Draash likes the color red. Rutoka lives in Bogota.

The names and facts are random, so the receiver can only answer by reading the message. Training mixes
questions (75%) with "Repeat the message" (25%). Evaluation uses 300 fixed held-out cards.

| Condition | What it measures |
|---|---|
| Vektor | receiver gets the message vectors: 16, or from v5 on also one per sender token |
| Wrong message | receiver gets another card's vectors: guessing level for the trained system |
| Text | receiver reads the card in plain words, with one worked example: the human-language reference |
| Vektor + example | the Text prompt with the vectors in place of the card's words (from v8 on) |
| Chance | 1/16 city, 1/12 color, 1/90 number |

## Results

### v1: 2,000 steps, batch 8, 49 minutes on an M4

| | accuracy |
|---|---|
| Vektor | **17.3%** |
| Wrong message | 4.0% |
| Text (plain words) | 55.7% |
| Chance | 5.2% |

By fact type, via Vektor: city 40%, color 7%, number 2%.

- City names transfer. In a sample of 15 city questions, 7 answers were right and 6 more were the other
  person's city from the same card. The content arrives; binding it to the right person is weak.
- Colors and numbers did not get through yet.
- "Repeat the message" reproduces the sentence pattern perfectly and sometimes the city or color, but
  invents its own names. Invented names are what the binding needs, which explains the mix-ups.
- Accuracy was still rising at every checkpoint (2 → 5 → 9 → 12 → 17%), so v1 is undertrained.

### v2: continues v1 for 4,000 more steps (6,000 in total, 109 more minutes)

| | v1 | v2 |
|---|---|---|
| Vektor | 17.3% | **30.7%** |
| Wrong message | 4.0% | 4.7% |
| Text (plain words) | 55.7% | 55.7% |
| Vektor, city | 40% | 53% |
| Vektor, color | 7% | 41% |
| Vektor, number | 2% | 3% |

- The facts themselves arrive. In a sample of 15 city questions, every answer was a city from the card:
  6 the asked person's, 9 the other person's. "Repeat the message" recovers both cities of a card.
- Who-has-what is a coin flip. The receiver collapses both people into one invented name
  ("Rufel lives in Bogota … Rufel lives in Riga"), so it cannot tell whose fact is whose.
- Numbers still do not get through at all.
- Takeaway: the channel carries known words (cities, colors) but not arbitrary strings (invented
  names, exact digits). For research use, names, IDs and numbers matter, so that is the gap to close.

### v3: same as v1 but reading sender layer 8 instead of 16

| 2,000 steps each | v1 (layer 16) | v3 (layer 8) |
|---|---|---|
| Vektor | 17.3% | 19.7% |
| city / color / number | 40 / 7 / 2% | 45 / 8 / 3% |

No real difference: the layer is not the bottleneck. Names still collapse into one invented name, and
numbers carry no information even digit by digit (tens and ones digits right at chance, about 10%).

### Bug found: NaN and garbage gradients from the translator's input LayerNorm

On the Apple GPU, the backward pass for the learnable weights of the LayerNorm that normalizes the
sender's states returned NaN or garbage. Everything around it had finite gradients, and two identical
backward passes gave gradient norms up to 6% apart. Qwen's states contain a few huge values (up to
~1,500), which likely trip the kernel. This caused every NaN seen so far, including the one blamed on
bfloat16. In v1-v3 it also fed garbage updates into that LayerNorm's weights. (It inflated the
gradient norm used for clipping too, but Adam largely normalizes that away.)

Fix (`translator.source_norm`): normalize the sender's states without learnable weights. The sender is
frozen and the next Linear absorbs any scale and shift, so nothing is lost. Afterwards: 0 NaNs, and
identical passes give identical gradients. v1-v3 checkpoints use the old layout and do not load into
the fixed translator.

### v4 and v5: fixed translator, 16 vectors vs. one vector per token

| 2,000 steps each | v1: 16 vectors | v4: 16 vectors | v5: one per token (~53) |
|---|---|---|---|
| input-norm bug | yes | fixed | fixed |
| receiver precision | float32 | bfloat16 | bfloat16 |
| Vektor | 17.3% | 5.7% | **24.3%** |
| Wrong message | 4.0% | 3.3% | 2.7% |
| city / color / number | 40 / 7 / 2% | 8 / 11 / 0% | 52 / 18 / 2% |
| "Repeat" word overlap | 22% | 13% | 23% |

- **v4 failed**, most likely because of the bfloat16 receiver, not the fix. Its loss sat 0.16 above
  v1's from step 250 on. Measured on the same batches, a bfloat16 receiver gives the 16-vector
  translator gradients with cosine only 0.70-0.98 to the float32 ones, and 15-30% larger norms
  (a systematic error, not just noise). For the per-token translator the cosine is 0.94-0.99 with
  equal norms. Not proven: one seed each, and the 16-vector runs only start to work late, so their
  outcome varies. The default receiver precision is float32 again.
- **v5:** removing compression helps (24% vs 17% at equal steps, city 52%), but numbers stay at 2%
  and colors at 18%. Compression is not the main loss: the training signal has to change.

### Two problems with the training signal

1. **The loss was mostly "Repeat the message".** It was a mean over all target tokens in the batch.
   A reconstruction has ~53 target tokens, an answer 2-4, so on average about 80% of the signal came
   from reconstruction and 20% from the questions, instead of the intended 25 / 75. Fix: average per
   example.
2. **The only signal was the gold answer.** But the receiver can read the facts when they come as
   text. With the one-shot example it gets numbers 59%, cities 59% and colors 37% right (120
   held-out questions; without the example it mostly answers nothing). So numbers are perfectly
   readable for it; the channel loses them. New option `--distill`: at every question and answer
   position, the KL divergence from what the receiver predicts after reading the card as text to
   what it predicts after reading the message. Already at "Where does", the text-reading receiver
   expects one of the card's two names, so this asks the message to carry the names, which the
   gold answer alone never does.

### v6 and v7: per-token, per-example loss, with and without distillation

| 2,000 steps each, per token, bfloat16 receiver | v5 | v6 | v7 |
|---|---|---|---|
| per-example loss | no | yes | yes |
| distillation | no | yes | no |
| Vektor | 24.3% | 25.7% | 20.0% |
| city / color / number | 52 / 18 / 2% | 54 / 23 / 0% | 46 / 9 / 1% |

Neither change helped; the differences are within noise (±2.5 points at 300 questions). In the
samples, number answers are always a number, but never the right one (v6 answers "11" to most), and
reconstructions keep the sentence pattern and cities but turn every name into one invented name and
every number into another number.

**Diagnosis: the channel carries the category, not the precise identity.** "Some number", "a
name", "a city" arrive; which number, name or city does not, except for cities, which are
distinctive single pieces. Training through the receiver's output only says "make the receiver
answer right"; it never says what each vector should be, so nothing forces a vector to be "4"
rather than "5".

### Alignment: tell each vector what it should be

Both models cut the cards into nearly the same word pieces, and 97% of Qwen's pieces exist in
SmolLM2's vocabulary. So each per-token vector gets a direct target: SmolLM2's own embedding of the
same piece (for the other 3%, SmolLM2's first piece of the same text). Loss: cross-entropy over
SmolLM2's whole vocabulary, so the vector is closer to "4" than to "5" and everything else, plus
1 - cosine to pull it onto the target (`--align`). It needs no pass through the receiver, so it is
fast (0.4 s/step); `--no-task` trains on it alone.

Ceiling first: messages built from SmolLM2's exact embeddings of Qwen's pieces, read with the text
condition's one-shot example ("Vektor + example"), score 53% (number 57%, city 59%, color 40%; 120
questions) against 56% for the text itself. Without the example both score ~12%, because the
receiver then does not answer in the expected format. Normalizing the vectors' length, as the
translator does, does not hurt.

300 steps (2.4 minutes) of alignment alone on held-out cards: 99.8% of vectors have the right piece
as nearest neighbor, mean cosine 0.85, and "Vektor + example" answers 53% of 32 questions (text: 62.5%
on the same questions), **numbers 69%**, after 0-3% in every run so far.

### v8 and v9: alignment first, then the task

v8 trains alignment alone. v9 continues from v8 on the question-and-repeat task alone: no alignment
term, no example in the prompt.

| 2,000 steps each, per token, bfloat16 receiver | v8: alignment only | v9: task, from v8 |
|---|---|---|
| Vektor | 10.3% | **100%** (300 of 300) |
| Wrong message | 2.3% | 4.3% |
| city / color / number | 10 / 27 / 0% | 100 / 100 / 100% |
| Vektor + example | 54.0% | 78.7% |
| "Repeat" word overlap | 0% (answers nothing) | 98.7% |
| vectors nearest to their own piece | 100% | 94.5% |
| mean cosine to their own piece | 0.97 | 0.48 |
| minutes | 17 | 48 |

- **v8 reaches the ceiling measured above.** With the text condition's example it scores 54% against
  56% for the text, numbers 61%. Without the example it mostly answers nothing, like plain words in
  that prompt.
- **v9 answers every held-out question.** It was at 97% after 250 steps and 100% from step 500 on
  (64-question checks). Answers are the bare value ("49", "Lima"). "Repeat the message" returns the
  card word for word in 7 of 8 samples; the 8th changes one invented name (Gutosel → Gusopel).
- **The answers come from the message.** With another card's message the receiver stays at chance
  (4.3%).
- **The vectors moved away from the words.** Their cosine to their own piece fell from 0.97 to 0.48,
  yet 94.5% are still nearest to their own piece. Rounded to the nearest pieces, a message still
  reads as its card.

**This does not show that vectors beat words.** Text (56%) is the receiver reading plain words with
no training, only one worked example. v9's channel trained 2,000 steps on exactly this task. Two
checks separate what was learned, below.

### What the vectors carry beyond words (`probe.py`)

`probe.py` splits each of v9's vectors into the part along its nearest SmolLM2 piece (the word part)
and the rest. Then it asks the same 300 questions with the message changed (no example in the
prompt; chance 5%):

| Message given to the receiver | v9 |
|---|---|
| as sent | **100%** |
| rounded to the nearest pieces | 7.0% |
| the card's own pieces (plain words) | 11.0% |
| word part only | 3.3% |
| rest only | 5.3% |
| word part + another card's rest | 10.0% |
| word part + the average rest | 0% |

- **Rounded to words, the message still reads as its card.** Most changed pieces are a name syllable
  in another case or without its space (" Fen" → "fen", " Dr" → " DR"): "Facts: Rutoka's lucky
  number is 23.[Dra→dra]ash lives in Riga. Draash's lucky number is 49. …"
- **From those words alone the receiver answers 7%**, as it does with plain words in this prompt
  (11%): mostly it answers nothing.
- **The rest is the larger part** (average length 3.2, against 1.8 for the word part). It is not a
  shared offset: its cosine to its own average is 0.37, and the average added to the words gives 0%.
  It works only with its own card's words.
- Names moved furthest from their pieces (82% still nearest their own piece, cosine 0.43); numbers
  and colors least (100%, cosine 0.6).

So the two models now talk in a hybrid: a skeleton of words a person can still read off the
vectors, plus a larger learned part the receiver depends on. Neither half works alone.

### Control: the sender's reading is not needed on this task

v10a and v10b repeat v8 and v9 exactly, except that the translator reads Qwen's layer 0: its token
embeddings, which say which word pieces the card has, before Qwen has read anything.

| 2,000 steps each | v8: layer 16, alignment | v10a: layer 0, alignment | v9: layer 16, task | v10b: layer 0, task |
|---|---|---|---|---|
| Vektor | 10.3% | 7.0% | **100%** | **100%** |
| Wrong message | 2.3% | 2.3% | 4.3% | 6.0% |
| Vektor + example | 54.0% | 53.7% | 78.7% | 53.0% |
| "Repeat" word overlap | 0% | 0% | 98.7% | 98.7% |
| vectors nearest to their own piece | 100% | 100% | 94.5% | 93.3% |
| mean cosine to their own piece | 0.97 | 0.99 | 0.48 | 0.42 |
| minutes | 17 | 18 | 48 | 46 |

- **v10b answers all 300 questions too, and learns as fast** (97% at step 250 in both).
- So on this task the translator's own two attention layers do what is needed, starting from the bare
  word pieces. v9's 100% shows a channel the receiver can read. It does not show that Qwen's
  understanding of the card gets through.
- **One difference:** with a worked example in the prompt, a prompt neither channel trained on, v9
  keeps 79% and v10b 53% (78-88% against 39-67% over the last four 64-question checks). With one run
  each this is a hint, not a result: Qwen's reading may make the code hold up better when the prompt
  changes.
- **The layer-0 code is the same kind of hybrid.** Rounded to the nearest pieces it gives 0.7%,
  plain words 11%, its word part alone 5.7%. Its non-word part does more on its own: 25% (v9: 5.3%).

**Where the answers come from.** `probe.py` also sorts every answer into five kinds: the right fact;
another fact from the same card; a fact from the card whose rest was mixed in; something on neither
card; or no answer. Guessing names the right fact and the card's other fact of that kind about
equally often. So the gap between those two columns measures what the message says about who has
which fact.

| Message | right | same card, other fact | the other card | a third card (chance) | neither card | no answer |
|---|---|---|---|---|---|---|
| v9, rest only | 5.3% | 5.3% | 1.7% | 3.7% | 56.7% | 31.0% |
| v10b, rest only | 25.0% | 5.0% | 0% | 0.3% | 17.3% | 52.7% |
| v9, word part + another card's rest | 10.0% | 8.3% | 5.3% | 1.7% | 41.3% | 35.0% |
| v10b, word part + another card's rest | 7.3% | 4.3% | **13.0%** | 1.7% | 30.0% | 45.3% |

The third-card column is not a sixth kind of answer: those answers are also counted under "neither
card". It shows how often an answer names a fact of an unrelated card, one that is in no message, by
chance: the rate to compare "the other card" with.

- **v9's non-word part mostly steers.** On its own it makes the receiver answer two times in three,
  but it gives the right fact no more often than the card's other fact (5.3% each), which is
  guessing. It works only with its own card's words.
- **v10b's carries facts as well.** On its own it gives the right fact 25% of the time, five times
  as often as the card's other fact. Mixed in with another card's words, it brings that card's facts:
  13.0% of the answers, against 1.7% for a card in no message. v9's does so only weakly (5.3%).

### Control 2: a translator that cannot mix the pieces

With `--depth 0` the translator has no attention layers (1.0M parameters): each message vector is a
map of the sender's state at that one position, so the translator can no longer combine pieces
itself. v11a-v11d repeat alignment and task at depth 0, for layer 16 (v11a, v11b) and layer 0 (v11c,
v11d). At layer 0 the translator is a fixed dictionary: a piece gets the same vector on every card,
and the receiver has to link names to facts itself, as with text.

| 2,000 steps each, no attention | v11a: layer 16, alignment | v11b: layer 16, task | v11c: layer 0, alignment | v11d: layer 0, task |
|---|---|---|---|---|
| Vektor | 4.7% | **100%** | 11.7% | **99.7%** |
| Wrong message | 0.7% | 4.7% | 2.7% | 3.7% |
| Vektor + example | 57.3% | 59.7% | 54.3% | **86.3%** |
| "Repeat" word overlap | 0% | 98.7% | 0% | 98.7% |
| vectors nearest to their own piece | 99.8% | 91.0% | 100% | 99.9% |
| mean cosine to their own piece | 0.87 | 0.44 | 0.99 | 0.49 |
| Vektor after 250 steps (64 questions) | | 25% | | 98% |
| minutes | 15 | 46 | 16 | 46 |

- **The dictionary is enough.** With the same vector for a piece wherever it appears, the receiver
  answers 299 of 300. The same pieces as plain words get 11%. So the receiver links names to facts
  itself. Training found a re-spelling of each piece that the receiver reads far better than the
  word, not a message carrying more than the words.
- **The dictionary also learns faster and holds up better:** 98% after 250 steps against 25% for
  layer 16, and 86% with an example in the prompt, the best of all runs. Qwen's layer 16 makes the
  per-piece map harder to learn, because the same piece looks different on every card.
- **Qwen's reading does get into the vectors, but the receiver does not need it.** In v11b, another
  card's non-word part brings that card's facts: 18.3% of the answers, against 4.3% for a card that
  is in no message. On its own it names the right fact 34% of the time, against 10% for the card's
  other fact. Without attention in the translator, both can only come from Qwen's states.

| Message | right | same card, other fact | the other card | a third card (chance) | neither card | no answer |
|---|---|---|---|---|---|---|
| v11b, rest only | 34.0% | 10.0% | 1.0% | 0% | 53.0% | 2.0% |
| v11d, rest only | 15.7% | 9.0% | 3.7% | 3.0% | 66.0% | 5.7% |
| v11b, word part + another card's rest | 21.0% | 15.7% | **18.3%** | 4.3% | 44.0% | 1.0% |
| v11d, word part + another card's rest | 15.7% | 9.0% | 6.0% | 1.3% | 40.0% | 29.3% |

### Values only: the values get through, their owners do not

`--keep values` sends only the vectors at the pieces of the facts' values: "2" "3", " R" "iga",
" green" and so on, about 9 vectors per card instead of 54, with no names and no "lives in". The
other positions are also hidden from the translator, so it cannot move a name into a value's vector
itself. From layer 0 nothing says whose value is whose: the receiver can only pick between the
card's two cities, colors or numbers, which answers 52.5% of these 300 questions (a little more
than half, because the two people sometimes share a value). v12a reads layer 16 and v12b layer 0.
Both start from their aligned dictionaries (v11a, v11c) and train the task for 2,000 steps.
Anything v12a gets clearly above that is what Qwen understood: which person each value belongs to.

| 2,000 steps each, values only | v12a: layer 16 | v12b: layer 0 |
|---|---|---|
| Vektor | 48.7% | 55.3% |
| answers that are one of the card's values of the kind asked for | 100% | 99.7% |
| the right person's value, when the two people's values differ | 46.0% (131 of 285) | 53.2% (151 of 284) |
| Vektor + example | 47.3% | 49.7% |
| Wrong message | 5.0% | 5.0% |
| minutes | 36 | 35 |

- **The values get through, their owners do not.** Every answer is one of the card's two values of
  the kind asked for, so the nine vectors say exactly which cities, colors and numbers the card
  has. Which person has which is a coin flip, from layer 16 as from layer 0 (both within 1.4
  standard errors of 50%).
- `sort_answers.py` sorts the answers this way and keeps them in each run's `answers.json`.

### Where Qwen keeps the owner (`owner_probe.py`)

Does Qwen's state at a value say whose value it is? A bilinear probe, P(owner = a) = σ(h W (a − b)),
picks each fact's owner out of the card's two people from Qwen's state at the value's last piece. It
trains on 10,000 facts from 2,500 cards and is tested on 4,000 facts from 1,000 others, using only
the facts that are not in a person's first sentence (4 per card). The person is given in four ways:

- **spelled:** the mean of Qwen's input embeddings of the name's pieces, before any reading: all a
  receiver has of a name that is not in the message.
- **name alone:** Qwen's state at the same layer at the name's last piece, reading only the name.
- **in card:** Qwen's state at the same layer at the name's last piece, where the card first mentions it.
- **other card:** the same from the next card, the person mentioned first there standing in for the
  one mentioned first here. Only the order of first mention is left.

| Qwen layer | spelled | name alone | in card | other card |
|---|---|---|---|---|
| 0 | 48.0% | 49.3% | 49.3% | 48.3% |
| 4 | 51.8% | 51.4% | 52.5% | 50.7% |
| 8 | 53.8% | 58.0% | 66.4% | 59.4% |
| 12 | 53.6% | 54.7% | 91.6% | 89.5% |
| 16 | 57.6% | 64.3% | **99.2%** | **98.9%** |
| 20 | 54.1% | 58.3% | 97.1% | 96.0% |
| 23 | 61.0% | 60.5% | 95.4% | 94.2% |

- **From layer 12 on, the value's state says whose it is: 99.2% at layer 16.** The facts' positions
  alone would give 62.5%: a fact before the second person's first sentence is the first person's,
  and after it the order says nothing (worked out over all 10 orders of a card's sentences).
- **It says "the person mentioned first" or "second", not a name.** Names from another card, matched
  only by their order of first mention, work as well (98.9%), while the owner's own name, spelled or
  read alone, gets 64% at most. This matches the binding IDs Feng & Steinhardt (2023) found in
  larger models: an entity and its attributes share an abstract ID rather than the entity's name.
- **So v12 could not work.** Its message says, in effect, "the first person's number is 23", but the
  question names a person, and nothing in the message says which name came first. The receiver
  needs the names as Qwen read them in the card.
- **With three people per card the tag says "third" too, less sharply.** At layer 16 the value's
  state picks its owner out of three 94.4% of the time with the card's names and 90.1% with another
  card's names in the same order, against 33.3% by chance and 46.4% from positions alone. The
  spelled names and the names read alone get 54% and 58% (`owner_probe.py --entities 3`,
  `runs/owner_probe_3people.txt`; the rewritten probe gives the same numbers as before for two).
- The state at the period after the value shows the same from layer 12 on (99.4% in card, 98.9%
  other card at layer 16). At layer 4 it still holds the sentence's name itself (84% spelled).
- A first run of this probe gave exactly 50.0% for "in card" at every layer, the sign of a broken
  run: the same probe gets 97% on a small sample. The cause was not found (not the Apple GPU, not
  number overflow). The rewritten probe gathers the states batch by batch in float32 on the CPU; its
  full output, with the period table, is in `runs/owner_probe.txt`.

### Names and values (v13): what Qwen understood gets through

`--keep names-values` sends the pieces of both names where the card first mentions them, the two
names in alphabetical order, then the values in card order: about 14 vectors. The alphabetical
order keeps the message's order from saying who came first; only Qwen's states can. v13a (layer 16)
and v13b (layer 0) start from their aligned dictionaries (v11a, v11c) and train the task for 2,000
steps; v13c continues v13a for 2,000 more on new cards (`--seed 1`).

For the kind of fact asked about, three things can tell whose value is whose:

- **the first sentence's kind:** the card's first sentence is about the person mentioned first, so
  knowing which name came first is enough, since the values are in card order.
- **other kinds, position decides:** the earlier of the two sentences of that kind comes before the
  second person's first sentence (so it is the first person's), or is that sentence. A receiver
  that knows where each value and that first mention sit in the card can tell.
- **other kinds, position cannot:** both come after the second person's first sentence. Only
  knowing whose value each one is can tell.

| names and values | v13a: layer 16 | v13c: v13a + 2,000 steps | v13b: layer 0 |
|---|---|---|---|
| Vektor | 77.3% | **99.3%** | 52.3% |
| the right person's value, when the two people's values differ | 76.7% (217 of 283) | 99.6% (283 of 284) | 49.8% (142 of 285) |
| … the first sentence's kind | 98.9% (94 of 95) | 100% (96 of 96) | 46.9% (45 of 96) |
| … other kinds, position decides | 61.2% (63 of 103) | 99.0% (101 of 102) | 53.4% (55 of 103) |
| … other kinds, position cannot | 70.6% (60 of 85) | **100% (86 of 86)** | 48.8% (42 of 86) |
| Vektor + example | 55.3% | 74.0% | 50.7% |
| Wrong message | 5.7% | 3.7% | 5.7% |
| Repeat the message: words in place (8 cards) | 24% | 98.7% | 18% |
| vectors whose nearest receiver word is their own piece | 40% | 6% | 77% |
| minutes | 34 | 34 | 35 |

- **What Qwen understood gets through.** v13c answers 298 of the 300 questions and picks the right
  person in all 86 that only knowing whose value it is can decide. From layer 0 no amount of
  training can pass 52.5%: each vector is then a function of its word piece alone, so a card and
  the same card with its two names swapped give the same message, while the answer swaps. This is
  the first task here that the channel solves from layer 16 and cannot solve from layer 0.
- **The receiver writes the card back.** Asked to repeat the message, v13c's receiver writes 7 of
  the 8 test cards word for word and the eighth with one name misspelled ("Gugesel" for "Gutosel"),
  every fact under the right name, although the vectors hold no "lives in" and no name next to any
  value. v13a's receiver put most facts under one name.
- **The vectors are no longer words.** Only 6% of v13c's vectors have their own word piece as the
  receiver's nearest word, down from 99.8% at the aligned start (v11a) and 40% in v13a.
- **v13a already sent the owner; the receiver could not use most of it yet.** `message_probe.py`
  runs the owner probe on the message vectors themselves, the same cards and facts as above:

  | owner probe, value against names | in card | other card |
  |---|---|---|
  | Qwen's states, layer 16 | 99.2% | 98.9% |
  | v11a's vectors (the aligned start) | 58.1% | 51.1% |
  | v13a's vectors | 96.5% | 96.1% |
  | v13c's vectors | 99.0% | 98.7% |
  | v13b's vectors (layer 0) | 47.5% | 49.2% |

  Matching the receiver's words (v11a) threw the owner away. Training on the task put it back
  within v13a's 2,000 steps (96.5%), yet the receiver used it on only 71% of the questions where
  nothing else could tell. Only the translator learns, so the next 2,000 steps changed mostly how
  the vectors carry the owner, into a form the frozen receiver reads, and little whether they do
  (96.5% to 99.0%).
- In v13a, the receiver knew which name came first (98.9%) but did not use where the facts sit: it
  did no better where position decides (61.2%) than where it cannot (70.6%). Its 64-question checks
  during training stayed between 53% and 66% up to step 1,500 and reached 77% at step 1,750; v13c's
  first check, 250 steps in, was 97%.
- `sort_answers.py` prints the three-way split; the sorts are in `runs/v12-sort_answers.txt`,
  `runs/v13-sort_answers.txt` and `runs/v13c-sort_answers.txt`. For v12, with no names in the
  message, all six parts stay within about 2 standard errors of a coin flip.

### Flipping the owner (`flip_owner.py`): the receiver reads Qwen's tag

In v13c's message, one direction tells "the person mentioned first" from "second": the difference
between the mean vectors of the first person's values and of the second person's, over 1,000
training cards. Alone it sorts 98.2% of the value vectors and 99.9% of the name vectors, and the
names' own direction is nearly the same (cosine 0.92). `flip_owner.py` mirrors vectors along it,
across the point halfway between the two means, keeps each vector's length, and asks the 300
held-out questions again:

| v13c's message | Vektor | the other person's value, when the two values differ |
|---|---|---|
| as sent | 99.3% | 0.4% (1 of 284) |
| value vectors flipped | 10.3% | **94.3% (267 of 283)** |
| name vectors flipped | 6.3% | **98.6% (281 of 285)** |
| both flipped | 94.7% | 5.6% (16 of 285) |
| value vectors moved as far, along a random direction | 87.0% | 6.1% (16 of 263) |

- **Turning the tag around turns the answers around.** With the values' tag flipped, the receiver
  gives the other person's value in all three parts of the split: 85 of 96 for the first
  sentence's kind, 97 of 101 where position decides, 85 of 86 where it cannot. Flipping the names'
  tag does the same.
- **The receiver matches the two tags.** Flipping both gives right answers again (94.7%).
- **It is this direction, not any change that size.** Moved as far (1.25 on average, a third of
  their length) along a random direction, the value vectors lose some answers but send only 6% to
  the other person.

### Three people per card (v14): the channel learns a third tag

v14z asks v13c's channel, trained only on two people, about cards with three, without training it
(`--steps 0`). v14a trains it on three for 2,000 steps (`--entities 3`, `--seed 2`). The message is
about 21 vectors: the three names in alphabetical order, then the nine values in card order. From
layer 0 a receiver could only guess among the three people's values (35.3% of these questions). With
three people, `sort_answers.py` splits the answers by whether a reader who knows only where each
value and each person's first mention sit could be sure whose value is whose: on these cards it
could for 155 of the 282 questions whose answer is the asked person's alone, and would get 44.5% of
the other 127 and 75.0% in all.

| three people per card | v14z: v13c, untrained on three | v14a: 2,000 steps on three |
|---|---|---|
| Vektor | 69.3% | **97.7%** |
| the right person's value, when no one else has it | 70.1% (197 of 281) | 97.9% (276 of 282) |
| … position decides | 69.5% (107 of 154) | 99.4% (154 of 155) |
| … position cannot | 70.9% (90 of 127) | **96.1% (122 of 127)** |
| asked about the person mentioned first | 93 of 95 | 95 of 95 |
| … second | 59 of 102 (39 give the third's value) | 98 of 102 |
| … third | 45 of 85 (35 give the second's value) | 83 of 85 |
| Wrong message | 7.3% | 6.3% |
| minutes | 2.5 (evaluation only) | 46 |

The receiver reading these cards as text, with an example, gets 42.7%.

- **Trained on two people, the channel already tells the first person from the others.** v14z
  answers 93 of 95 questions about the person mentioned first, but mixes up the second and the
  third: most of its wrong answers about one give the other's value. What it learned to read is
  "first" or "not first".
- **Trained on three, it learns the third tag.** v14a reaches 97.7%, and 96.1% where positions
  cannot tell (a reader with only positions: 44.5%). Asked to repeat the message, it writes most
  of the card back, with a few facts under the wrong name and names that look alike merged (67%
  of words in place; the answer is cut at 80 pieces, about one card).

### One vector per word (v15): 8 vectors, 96%

`--keep last-pieces` sends the same names and values but only the last piece of each: "oka" for
Rutoka, "7" for 27, " Kyoto" for Kyoto. That is 8 vectors for a two-person card of about 53 pieces
(v13c: about 14). v15a starts from v13c and trains 2,000 steps (`--seed 3`).

| one vector per name and per value | v15a: layer 16 |
|---|---|
| Vektor | **96.0%** |
| city / color / number | 98.2% / 98.6% / 92.1% |
| the right person's value, when the two values differ | 98.9% (273 of 276) |
| … other kinds, position cannot | 96.4% (80 of 83) |
| Wrong message | 4.0% |
| vectors whose nearest receiver word is their own piece | 0.9% |
| minutes | 32 |

- **Each vector carries a whole word and whose it is.** Read alone, "7" cannot tell 27 from 37, so
  from layer 0 a number would come down to a 1-in-9 guess at its first digit. From Qwen's state at
  its last digit, the receiver writes the whole number 92% of the time. Of its 12 wrong answers, 3
  are the other person's value and 9 are not on the card: 8 numbers, half of them one digit off (54
  for 55, 77 for 97), and one made-up city. Owners come through about as well as with every piece
  (98.9%; v13c 99.6%).
- **Names that end in the same piece stay apart.** In 9 questions the two names end in the same
  piece ("Zoqui" and "Kaqui"), so from layer 0 their vectors would be identical; v15a answers all 9.
- **A name gets through as something to match, not to spell.** Asked to repeat the message, the
  receiver writes the facts with mostly the right values under the right people, but makes up the
  names from parts of them: "Varvar" for Belfenvar, "Quimori" for Quiormi, "Selgen" for Gutosel
  (64% of words in place). The questions only need it to tell the two names apart.

## Two-way exchange (v16): the receiver asks, the sender answers

Up to v15 the sender sent what was on its card and the receiver picked out what it needed. In the
two-way exchange (`exchange.py`) the receiver first sends its question, and the sender replies with
a single vector:

1. **Ask.** SmolLM2 reads its question. The ask translator turns SmolLM2's states at the question's
   pieces into vectors in Qwen's input space: the query.
2. **Answer.** Qwen reads a worked example, then "Facts: <card>", "Question:", the query and
   "Answer:". The reply translator turns Qwen's state at that last ":" into one vector for SmolLM2.
3. **Reply.** SmolLM2 reads "Message:", that one vector and its question, and answers.

Both models stay frozen; only the two translators (1.0M parameters each, as in v11 to v15) learn.
One vector cannot hold the card the way v15's eight do, so the reply carries the answer only if
Qwen read the query and answered it.

### Can Qwen answer, and where is its answer? (`answer_probe.py`)

Qwen reading the card and the question as words, on the 300 held-out questions:

| prompt | right | city | color | number |
|---|---|---|---|---|
| plain: "Facts: <card>\nQuestion: <q>\nAnswer:" | 18 of 300 | 15 of 112 | 2 of 74 | 1 of 114 |
| the same after a worked example (`DEMO_Q`) | **285 of 300** | 109 of 112 | 65 of 74 | 111 of 114 |
| Qwen's chat template | 266 of 300 | 108 of 112 | 68 of 74 | 90 of 114 |

With the plain prompt Qwen starts "To answer this question, we should know", so the exchange uses
the worked example: a two-person card with other names and values, and one question of each kind.
All 15 of its wrong answers are the other person's value.

Linear probes on Qwen's state at the prompt's last ":" (6,000 training and 1,000 test questions)
show where the answer is by then:

| Qwen layer | city | color | number (both digits) |
|---|---|---|---|
| 12 | 44% | 46% | 8% |
| 16 | 89% | 83% | 59% |
| 20 | **100%** | **97%** | **76%** |
| 23 | 98% | 97% | 60% |

So the reply is read from layer 20 of 24. The number is the weak part: at the ":" Qwen is about to
write only the space before the number.

### Asking: the question gets across intact

The ask translator first learns only alignment (`--align-only`, 1,000 steps, 4 minutes): each query
vector should point at Qwen's embedding of the same word piece. From SmolLM2's layer 11, 16 or 21
(of 32) alike, 99.9% of query vectors end up nearest their own piece, and Qwen answers 95.0 to 95.3%
of the 300 questions from the query, against 95.7% from the question in its own words. The runs
below start from layer 21's.

### One-vector replies (v16a): cities and colors get through, numbers only half

v16a keeps the aligned ask translator as it is (`--freeze-ask`) and trains only the reply
translator, from scratch, for 1,500 steps (`--seed 4`). Besides the exchange itself, the evaluation
gives Qwen the query for the other person on the card (same kind of fact), no query at all, or uses
the reply made for another card.

| the receiver asks, Qwen replies with one vector | v16a |
|---|---|
| Vektor | 65.3% |
| city / color / number | **99.1% / 95.9%** / 12.3% |
| Qwen's own answer to the same query | 95.3% (city 108 of 112, color 66 of 74, number 112 of 114) |
| Qwen gets the other person's query: the receiver gives that person's value | 62.5% (city 102 of 103, color 68 of 69, number 8 of 113) |
| Qwen gets no query | 2.0% |
| the reply made for another card | 3.0% |
| minutes | 26 |

- **The reply carries Qwen's answer to the query, not the card.** Given the other person's query,
  Qwen's reply makes the receiver give the other person's city or color, 170 times out of 172. With
  no query, the receiver is at chance.
- **For cities and colors the exchange beats Qwen's own answers**, 182 against 174 of 186. The
  reply is read at layer 20, where the probe finds the answer more often than Qwen's last layers
  write it.
- **Only a number's first digit gets through.** The receiver writes the right tens digit 110 times
  out of 114 and the right ones digit 14 times (chance about 11). At the ":" Qwen is about to write
  the space before a number: its first digit is ready there, its second is not.

### The reply one piece later, before the first digit (v16b)

Ending Qwen's prompt with the space it writes before a number ("Answer: ", `--style demo-space`)
moves the reply to the piece where Qwen is about to write the first digit. There, at layer 20,
linear probes read the city 99%, the color 97% and both digits of the number 92% (76% at the ":";
`answer_probe.py --styles demo-space --back 1 2`). Qwen's own written answers get worse with this
prompt (242 of 300): a city or a color normally comes with its own leading space, and now has to
follow a separate one. Its state still holds them. v16b continues v16a's reply translator at this
piece for 1,500 steps (`--seed 5`), the ask translator still frozen.

| one-vector reply | v16a: at the ":" | v16b: at the space |
|---|---|---|
| Vektor | 65.3% | **70.7%** |
| city / color / number | 99.1% / 95.9% / 12.3% | 99.1% / 94.6% / **27.2%** |
| number: tens digit / ones digit right | 110 / 14 of 114 | 111 / 32 of 114 |
| other person's query: the receiver gives that person's city or color | 170 of 172 | 172 of 172 |
| Qwen gets no query | 2.0% | 1.7% |
| minutes | 26 | 27 |

- **The second digit starts to get through.** Most wrong numbers are now one off in the ones digit
  (46 for 45, 88 for 87). The in-training checks were still rising (numbers 11% at step 250, 32 to
  36% at steps 1,000 and 1,250) when the learning rate ran down. Since a linear probe reads both
  digits 92% from the same state, what is slow is the translator and the receiver learning it.

### The receiver learns how to ask (v16c): 94.7%

v16c lets both translators learn, starting from the aligned ask translator and v16b's reply
translator. The ask translator learns through Qwen, at a fifth of the reply translator's learning
rate (`--ask-lr-scale 0.2`, `--seed 6`). The run was cut off at step 1,300 of 2,000 when the session
restarted; the results below are from its checkpoint at step 1,250, evaluated with `--steps 0`.
Its steps also slowed from 2.3 to 11 seconds as the Mac ran short of memory (4 hours instead of 1).

| | v16b: the question as aligned words | v16c: the receiver learns how to ask |
|---|---|---|
| Vektor | 70.7% | **94.7%** |
| city / color / number | 99.1% / 94.6% / 27.2% | 99.1% / **100%** / **86.8%** |
| number: tens / ones digit right | 111 / 32 of 114 | 108 / 102 of 114 |
| other person's query: the receiver gives that person's value | 73.7% | 95.8% |
| Qwen gets no query | 1.7% | 3.3% |
| the reply made for another card | 2.7% | 4.0% |
| Qwen's own written answer to the query | 83.0% | **97.7%** |
| query vectors nearest their own word piece / mean cosine to it | 100% / 0.89 | 99.5% / 0.64 |

The 64-question checks during training: numbers 7% at step 250, then 29%, 64%, 79% and 93% at
step 1,250.

- **The receiver learned to ask so that Qwen gets both digits ready.** Numbers went from 27% to
  87%; the ones digit is right 102 times out of 114 (v16b: 32). Nothing told the ask translator
  what to change: it learned only from the receiver's answers, back through Qwen.
- **The learned question works better than words, for Qwen too.** Qwen's own written answers to it
  are right 97.7% of the time, against 80.7% for the same prompt with the question in words and
  95.0% for the best prompt in words (`demo`, 285 of 300). Colors gain most: 73 of 74, against 65
  of 74 in words, where Qwen gave the other person's color.
- **It is still the question, moved.** 99.5% of the query vectors are still nearest their own word
  piece, but their cosine to it fell from 0.89 to 0.64: what the receiver added sits in other
  directions. Given the question in plain words, the reply translator trained alongside the learned
  query gets only 71.3% (numbers 37 of 114).
- **The reply still answers the question asked.** With the other person's query, the receiver gives
  that person's value 95.8% of the time (city 103 of 103, color 69 of 69, number 101 of 113); with
  no query, 3.3%.

## Each side knows part of it (v17): the question carries the receiver's knowledge

In v16 only the sender knew anything; the receiver only had a question. In v17 (`--task split`)
each side holds part of what is needed. The sender has the card as before. The receiver also has
notes with each person's job ("Rutoka is a chef. Draash is a tailor."), and its question names a
job, not a person: "What is the chef's lucky number?". The notes say who, the card says what.

The receiver sends its notes and its question together as the query, and Qwen replies as in v16.
Besides the conditions of v16, the evaluation sends:
- **other query:** the notes with the two jobs swapped. If the receiver's notes decide whom Qwen
  answers about, the receiver now gives the other person's value.
- **question only:** the question without the notes, so nothing says who the chef is (a coin flip
  at best).

### Neither model can put the two together in words (`split_check.py`)

Each model reads the card, the notes and the question as words, after a worked example of the same
kind, on the 300 held-out questions:

| reading words | right | the other person's value |
|---|---|---|
| Qwen, notes in the question | 72.7% | 79 |
| Qwen, notes with the facts | 76.7% | 69 |
| Qwen, the question names the person (no notes needed) | 97.0% | 9 |
| SmolLM2, notes with the facts | 49.7% | 147 |
| SmolLM2, the question names the person | 65.7% | 103 |

Both models answer about one of the two people, and the notes barely help them pick: SmolLM2 is at
a coin flip, and Qwen goes from 97% with the name to 73 to 77% with the job.

The ask translator is aligned again, on notes and questions together (`--align-only`, 1,000 steps,
8 minutes): 99.9% of the query vectors end up nearest their own Qwen piece, and Qwen answers 66.0%
from the query, against 67.3% from the same words (both with the `demo-space` prompt).

### Together they answer 99.7% (v17a)

v17a trains both translators on this task for 2,000 steps, starting from the aligned ask translator
and v16c's reply translator (`--ask-lr-scale 0.3`, `--seed 7`; 40 minutes, now that Qwen reads the
worked example only once, see Notes).

| each side knows part of it | v17a |
|---|---|
| Vektor | **99.7%** (299 of 300) |
| city / color / number | 100% / 99.0% / 100% |
| other query (jobs swapped in the receiver's notes): the receiver gives the other person's value | 98.9% (276 of 279) |
| question only (no notes): the owner's value / the other person's | 45.2% / 40.1% |
| Qwen gets no query | 3.7% |
| the reply made for another card | 2.3% |
| Qwen's own written answer to the query | **99.0%** |
| the notes and question in plain words, through the same translators | 53.7% |
| query vectors nearest their own word piece / mean cosine to it | 97.5% / 0.60 |

The 64-question checks: 80% at step 250, 97% at step 500, 98 to 100% from then on.

- **Two models that each know half beat either model reading all of it.** Read as words, the card
  and the notes together give Qwen 72.7 to 76.7% and SmolLM2 a coin flip. Exchanging vectors, they
  answer 299 of 300. The one miss is a card whose two people are Guvar and Guri.
- **The receiver's notes decide whom the answer is about.** With the jobs swapped in its notes,
  the receiver gives the other person's value 98.9% of the time; without its notes, it is back to
  a coin flip between the two people (126 against 112).
- **The receiver learned to ask so that Qwen can make the link.** Qwen's own written answers to
  the learned query are right 99.0% of the time, against 72.7% for the same notes and question in
  words. It was never told who the chef is: the ask translator learned only from the receiver's
  answers, back through Qwen.

### Who makes the link? (`split_parts.py`)

The query has two parts: the vectors for the notes and the vectors for the question. SmolLM2 reads
the notes first, so its states at the question could already hold who the chef is. `split_parts.py`
mixes the two parts from two readings, the original notes and the notes with the jobs swapped (the
sentences stay in their order):

| query sent to Qwen | the owner's value | the other person's | something else |
|---|---|---|---|
| notes and question, as trained | 299 | 1 | 0 |
| the question's vectors alone, read after the notes | 139 | 119 | 42 |
| the question read without the notes | 147 | 112 | 41 |
| swapped notes, with the question read after the original notes | 183 | 107 | 10 |
| original notes, with the question read after the swapped notes | 134 | 160 | 6 |

- **Neither part says who on its own.** Without the notes' vectors, the question's vectors give a
  coin flip, although SmolLM2 read them right after its notes. The vector at the question's job
  word does not point at the owner's name either (cosine -0.011 against -0.014 for the other
  person's; higher for the owner in 52% of questions).
- **The link is made between the two parts.** When they come from different readings, the answer
  follows the question's reading in 53 to 61% of cases and the notes in 36 to 45%. So the question's
  vectors carry something that only means something next to the notes' vectors, and Qwen puts the
  two together. Since the sentences keep their order when the jobs are swapped, part of it may be
  which sentence of the notes holds the job: a position, not a name.

## Two rounds (v18): ask who, then ask about that person

In v17 one question was enough: the receiver's notes named each person, so Qwen could put notes and
card together in one reading. Here the receiver's notes give each person's job through one of that
person's facts, never their name: "The chef lives in Lima. The tailor likes the color blue." Asked
"What is the chef's lucky number?", the receiver cannot even say whom it means until it has learned
who lives in Lima, and only the card says that. So the exchange takes two rounds (`rounds.py`):

1. **Who?** SmolLM2 reads its notes and "Who is the chef?"; the ask translator turns its states into
   a query. Qwen reads a worked example of such questions (`DEMO_WHO`, same people as `DEMO_Q`), the
   card, the query and "Answer:", and a first reply translator turns its state there into one vector
   in SmolLM2's input space: r1.
2. **What?** SmolLM2 reads "What is", r1, "'s lucky number?", with r1 standing where a name would.
   The same ask translator turns its states, r1's included, into a second query; Qwen answers it as
   in v17, and a second reply translator turns its state into one vector, r2.
3. SmolLM2 reads r2 and its question, and answers.

The shape of the conversation is fixed; what each turn says is learned. Round 2's query holds none of
the notes, and round 1's no question about a fact, so the person can only reach round 2 through r1.
The three translators (ask, reply 1, reply 2; 2.9M parameters) learn from the receiver's answers
alone, round 1's back through round 2. `cards.make_chain_example` picks each note's fact among those
in which the two people differ, never the kind asked about, so every note points at one person and
none holds the answer.

Besides the full exchange, the evaluation runs:

- **r1 for the other job**: round 1 asks "Who is the tailor?" instead, and round 2 and the receiver's
  question stay as they were. If round 2 follows r1, the receiver now gives the other person's value.
- **r1 from another card**: round 2 gets the r1 made for another example.
- **name in words**: round 2 gets the person's name as words ("What is Rutoka's lucky number?"), as if
  round 1 never failed.
- **round 1 in words**: Qwen gets round 1's notes and question in its own word embeddings.
- **Qwen's own answers**: what Qwen writes after round 1's query (the right name?) and after round 2's.

### Neither model finds the person in words (`chain_check.py`)

One model reads the card, the notes and the question as words, after worked examples (300 held-out
questions, the same as `rounds.py`'s):

| reading words | in one step | two rounds: round 1 names the right person | then right | name given |
|---|---|---|---|---|
| Qwen | 54.7% (132 the other person's value) | 148 of 300 | 51.3% | 95.7% |
| SmolLM2 | 53.0% (140 the other person's value) | 164 of 300 | 51.3% | 65.7% |

- **Both models pick between the two people at chance.** Asked "Who is the chef?" after "The chef lives
  in Lima", Qwen names one of the two people on the card every time (40 of 40 looked at), the right one
  half the time: it does not go from the fact to the person who has it.
- **The hard step is finding who, not reading the card:** given the name, Qwen answers 95.7%.
- **In words, two rounds are no better than one question,** since round 2 can only be as right as the
  name round 1 gave it.

Round 1 alone, three ways (`chain_check.py --who`, Qwen, the same 300 questions):

| Qwen is asked | the right person | the other person |
|---|---|---|
| both notes and "Who is the chef?" (round 1 as in `rounds.py`) | 148 | 151 |
| only the chef's note and "Who is the chef?" | 186 | 113 |
| "Who lives in Lima?": the chef's fact, without the job | 228 | 70 |

- **Even the plain lookup is hard for Qwen:** asked who has a fact, it names the right person 76% of
  the time, against 95.7% for the fact of a named person. Picking the note that holds the job costs it
  the rest: 62% with that note alone, a coin flip with both.

### Trained together, round 2 stops listening (v18a)

v18a trains the three translators together for 2,000 steps, from v17a's ask and reply translators
(`--seed 8`, 61 minutes). The 64-question checks stay between 39 and 53% throughout.

| two rounds | before training (64 questions) | v18a (300) |
|---|---|---|
| Vektor | 46.9% | 44.0% |
| r1 for the other job | 48.4% | 44.3% |
| r1 from another card | 46.9% | 46.0% |
| name in words | **96.9%** | **45.0%** |
| round 1 in words | 45.3% | 42.3% |
| Qwen's own answer after round 1: the right name | 37.5% | 52.7% |
| Qwen's own answer after round 2: the right value | 54.7% | 44.3% |

- **Round 2 learned to ignore r1.** The full exchange and both controls give the same answer in 282
  of 300 questions, and given the right name in words, round 2 now answers 45% where it answered 97%
  before training. The receiver gives one of the two people's values: right 132, the other person's
  117, something else 51.
- **Round 1 never found the person.** After round 1, Qwen names the right person 158 times of 300, a
  coin flip, and even then the receiver is right only 69 times.
- **Why it stalls.** At the start r1 says nothing usable, so the cheapest way down for the loss is
  for round 2 to spread its answer over both people's values: the loss falls from 1.2 to 0.5 while
  the accuracy stays at a coin flip. Once round 2 ignores r1, nothing is left to teach round 1. Round
  2 shares its ask translator with round 1, so it drifted along.

### Round 1 alone: r1 carries the card's names, not which one (v18c)

v18c (`--stage who`) trains round 1 alone, from v17a's translators: the receiver reads "Message:", r1
and "Who is the chef?", and must say the name. Round 2 keeps v17a's translators, with an ask
translator of its own, and the evaluation runs the full exchange with them (2,000 steps, `--seed 8`,
46 minutes).

| round 1 alone | v18c (300) |
|---|---|
| the receiver reads r1: the right name | 1.3% |
| the receiver reads r1: the first two letters of the right name / of the other person's | 101 / 99 |
| Qwen's own answer after round 1: the right name | 51.7% |
| two rounds with round 2 as in v17a: Vektor / name in words | 43.7% / 94.7% |

- **The receiver cannot spell an invented name from one vector,** as in v1-v2: the loss falls from
  10.2 to 3.3 and it writes names made of the card's syllables ("Drara" for Draash, "Belts" for
  Belsel). With one vector per word (v15) it could not spell names either, but there it only had to
  match them.
- **Which of the two it is stays a coin flip,** in the receiver's syllables (101 against 99) and in
  Qwen's own answers (51.7%). r1 carries the names on the card but not the choice, as Qwen's words do.

### Round 2 frozen, round 1 learns through it (v18d)

v18d (`--freeze-round2`) trains round 1 on the full exchange, from v18c's round 1, while round 2 keeps
v17a's translators, so it cannot stop listening (2,000 steps, `--seed 8`, 62 minutes).

| two rounds, round 2 frozen | v18d (300) |
|---|---|
| Vektor | 43.0% |
| r1 for the other job / r1 from another card | 42.3% / 42.0% |
| name in words | 94.7% |
| round 1 in words | 41.3% |
| Qwen's own answer after round 1: the right name / the other person's / not a name | 77 / 76 / 147 |

- **Round 2 kept listening; round 1 still never said who.** Given the name in words, round 2 answers
  94.7% as before. But the full exchange gives the same answer as both controls in 276 of 300
  questions: r1 makes no difference to it.
- **Round 1 found the other way down: make round 2 hedge.** The loss falls from 1.4 to 0.95 with the
  accuracy at a coin flip, as in v18a, only this time from round 1's side. Its query drifted from
  asking for a name: half of Qwen's own answers to it are now a city, a color or a number.
- **Three ways of training, one wall.** Every run stops at the step Qwen cannot take in words either:
  going from a fact to the person who has it, with two notes to choose from.

## The fact instead of the job (v18e)

To see whether a vector answer can be used in the next question at all, `--task fact` gives round 1 a
question Qwen can answer. It draws the same cards, people and kinds as the job chains, but the receiver
has no notes and its question names the person by the fact its note held: "What is the lucky number of
the person who lives in Riga?". Round 1 asks "Who lives in Riga?", after a worked example of such
questions about DEMO_Q's people (`rounds.DEMO_REV`); round 2 and the receiver's answer stay as before.

### In words, one step does as well as two rounds (`chain_check.py --task fact`)

| reading words | in one step | two rounds: round 1 names the right person | then right | name given |
|---|---|---|---|---|
| Qwen | 75.7% (72 the other person's value) | 228 of 300 | 75.3% | 95.7% |
| SmolLM2 | 58.7% (124 the other person's value) | 165 of 300 | 53.0% | 65.7% |

- **Asked by the fact, Qwen finds the person 76% of the time,** and answers as often in one step as in
  two rounds: what limits it is finding who has the fact, not putting two steps together. On this
  task a second round is not needed in words; what it tests is whether r1 can carry a person into
  round 2.

### Round 2 reads one vector as a name

Before any training on this task (`--steps 0`, `runs/v18e-fact-start`), round 2 with v17a's
translators, given in r1's place (300 questions):

| in r1's place | right |
|---|---|
| the name's pieces (as SmolLM2's word vectors) | 92.7% |
| the name's first piece only | 81.0% |
| the name's pieces averaged into one vector | 56.7% |
| r1: round 1 through v17a's ask translator, v18c's reply translator | 43.0% |

- **One vector is enough to name a person** if it is the name's first piece: 81%, against 93% for the
  whole name. An average of the pieces is not (57%).
- **Round 1 has to say who first.** Through v17a's ask translator, Qwen's own answer to "Who lives in
  Riga?" is the right name in 85 of 300 questions and not a name in 139, against 228 right in words.
  The ask translator aligned on notes and questions (v17) keeps it close to the words: 11 of 16 in
  a first check.

### Pointing r1 at the name (`--stage align1`)

Only the first reply translator learns, for 1,000 steps (batch 16, `--seed 9`, 19 minutes): r1 should
point at SmolLM2's word vector for the first piece of the right name, the one vector round 2 reads at
81%. Round 1 asks through the ask translator aligned in v17; round 2 keeps v17a's translators.

| after pointing r1 at the name (300) | `runs/v18e-fact-align` |
|---|---|
| r1 nearest the right name's first piece | 36.7% (16% at step 250; 42% of training batches at the end) |
| Qwen's own answer after round 1: the right name / the other person's / not a name | 158 / 113 / 29 |
| Vektor | 44.3% |
| right when Qwen named the right person / the other person | 72 of 158 / 45 of 113 |

- **The aligned ask translator loses part of the question:** Qwen names the right person in 158 of
  300, against 228 from the words, and answers 23 of the 102 color questions with a color.
- **r1 does not carry Qwen's choice yet:** whether Qwen named the right person or the other makes no
  difference to the final answer. The alignment is far from done (cosine 0.30 to its target).

### Two rounds that work (v18f)

Round 2 stays frozen (v17a's translators). Round 1 starts from the stage above, and both its translators
learn from the full exchange's loss plus the alignment of r1 to the name's first piece (`--align1-weight
1`): 2,000 steps, batch 8, `--seed 10`, 64 minutes.

| 300 held-out questions | `runs/v18f-fact-rounds` |
|---|---|
| **Vektor: two rounds, every message a vector** | **71.7%** (215 right, 53 the other person's value) |
| r1 for the other person's fact in its place | 23.7% right, the other person's value in 203 |
| r1 from another card in its place | 44.0% |
| Qwen's own answer after round 1: the right name | 255 of 300 (words: 228) |
| r1 nearest the right name's first piece | 71.7% |
| Qwen in words: two rounds / one step | 75.3% / 75.7% |

By the fact round 1 asks about:

| round 1 asks | Qwen names the right person, words | through vectors | Vektor right |
|---|---|---|---|
| Who lives in Riga? | 78 of 104 | 103 of 104 | 81 of 104 |
| Who likes the color green? | 75 of 102 | 102 of 102 | 86 of 102 |
| Whose lucky number is 49? | 75 of 94 | 50 of 94 | 48 of 94 |

- **The answer to round 1 travels as one vector and is used in round 2's question.** 71.7%, against
  44% with another card's r1 and 75% in words. Put the r1 for the other person in its place and the
  answer follows it: the other person's value in 203 of 300.
- **Through vectors, round 1 beats the words for cities and colors and loses the numbers.** Qwen names
  the right person for 205 of 206 city and color questions (words: 153), and those end 81% right. A
  number goes through the ask translator as noise: 50 of 94, a coin flip, against 75 in words.
- **r1 is a name only where round 2 reads it.** SmolLM2 reading r1 as a message says nothing, and with
  round 1's question to Qwen in words instead of vectors, the result is a coin flip (45%): the first
  reply translator reads what the learned query leaves in Qwen, not any answer of Qwen's.
- **The anchor matters.** r1 learns to point at a word vector, the one round 2 reads in a name's
  place. Trained on the answer alone, r1 never got past hedging, on the job chains (v18a, v18d) and
  on this task (v18h, below).

### One round does better here (v18g)

The same questions in one round (`exchange.py --task fact`): SmolLM2 sends the whole question, "What
is the lucky number of the person who lives in Riga?", and Qwen, after a worked example of such
questions (`DEMO_FACT`), replies with one vector. The ask translator starts as v18f's round 1 did
(v17's alignment), the reply translator from v17a; same budget as v18f (2,000 steps, batch 8, ask
at 0.3 of the learning rate, `--seed 10`), 35 minutes.

| same 300 questions | one round (v18g) | two rounds (v18f) | Qwen in words, one step |
|---|---|---|---|
| right | **80.7%** | 71.7% | 75.7% |
| asked by the city: right | 97 of 104 | 81 of 104 | |
| asked by the color | 93 of 102 | 86 of 102 | |
| asked by the lucky number | 52 of 94 | 48 of 94 | |
| the other person's query (or r1) in its place: their value | 77.9% | 70.0% | |

- **On this task one round wins:** 242 right against 215; 54 questions are right only in one round and
  27 only in two (McNemar z = 3.0). Like v17a, it is also above Qwen reading the question in words.
- **Both lose the number in the question:** asked by a lucky number, both are a coin flip. No earlier
  query carried a number (v16 and v17 asked about named people), and in training the ask translator
  lets the digits blur: 59% of its vectors keep their own piece as the nearest.
- **Where the second round costs:** asked by a city or a color, round 1 names the right person 205 of
  206 times, yet 167 end right, against 190 in one round. With round 2 frozen, a person passed as one
  name-like vector gets through about 81-88% of the time (the name's own first piece: 81%).
- **Why one round is enough here:** Qwen holds every fact, so the whole chain fits in one question
  and Qwen follows it in one reading. A second round is needed when the asker holds part of the
  knowledge itself, so that what it asks next depends on the first answer.

### Without the anchor, round 1 never starts (v18h)

v18h is v18f without any anchor: no alignment stage (round 1 starts from v17's aligned ask translator
and v17a's reply translator, as the alignment stage did), `--align1-weight` 0, and otherwise the same:
round 2 frozen, 2,000 steps, batch 8, `--seed 10`, 63 minutes.

| 300 held-out questions | v18h, no anchor | v18f, anchor |
|---|---|---|
| Vektor | 38.0% (114 right, 108 the other person's value) | **71.7%** |
| answer unchanged with the r1 for the other person's fact or from another card | 285 of 300 | 108 of 300 |
| Qwen's own answer after round 1: the right name | 153 of 300 (158 before training) | 255 of 300 |
| r1 nearest the right name's first piece | 0% | 71.7% |

- **Nothing crosses round 1.** Swap r1 for the other person's or another card's, and 285 of 300
  answers stay the same. The receiver gives one of the two people's values at random, whatever Qwen
  named in round 1: when Qwen named the right person, 59 end right and 59 with the other's value.
- **The loss fell only to a hedge:** from 1.66 to about 1.3 in the first 150 steps, then flat, with the
  accuracy at a coin flip. r1 settled where frozen round 2 answers with one of the card's people, no
  one in particular, as in v18d.
- **Round 1's question never improved:** with r1 making no difference, no useful gradient reaches
  the ask translator, and Qwen names the right person as often as before training.
- **So the anchor is what starts the shared code here.** Pointing r1 at a word vector that round 2
  already reads gives round 1 a signal from the first step. Through the final answer alone, 2,000
  steps did not find one: what v18a and v18d showed on the job chains, now on a task where round 1
  can be learned.

## The job chains again, with the anchor (v18i, v18j)

The recipe that made two rounds work on the fact chains, now on the job chains, where round 1 asks
"Who is the chef?" after the notes (`DEMO_WHO`). First only the first reply translator learns, to
point r1 at the name's first piece (v18i: 1,000 steps, batch 16, `--seed 9`, 22 minutes). Then round 1
learns from the full exchange with that alignment added, with round 2 frozen as v17a's (v18j: 2,000
steps, batch 8, `--seed 10`, 68 minutes). Round 1 starts from v17's aligned ask translator, as on
the fact chains.

| 300 held-out questions | v18i, r1 pointed at the name | v18j, two rounds | v18f, the fact chains |
|---|---|---|---|
| Vektor | 46.7% | 38.7% (116 right, 103 the other person's value) | **71.7%** |
| the r1 for the other job (person) in its place: the answer changes | 52 of 300 | 29 of 300 | 171 of 300 |
| the r1 from another card in its place: the answer changes | 82 of 300 | 97 of 300 | 121 of 300 |
| Qwen's own answer after round 1: the right name / the other person's | 150 / 134 | 151 / 149 | 255 / 45 |
| r1 nearest the right name's first piece | 35.3% | 44.7% | 71.7% |

- **Round 1 still does not find the person.** After v18j, Qwen names the right person 151 times and
  the other 149, whatever kind of fact the chef's note gives: a city 50 of 104, a color 51 of 102,
  a number 50 of 94. On the fact chains, the same training took it from 158 to 255 of 300.
- **r1 now carries a name, but the same one whichever job is asked about.** It points at the right
  name's first piece in 44.7% of questions (0% without the anchor, v18h), and round 2 reads it: with
  the r1 from another card in its place, the answer changes in 97 of 300 questions (v18h: 10), and the
  right name's first piece there gives 84.0%. But with the r1 for the other job, only 29 answers change
  (on the fact chains, 171): asked "Who is the chef?" or "Who is the tailor?", round 1 sends about the
  same r1. Nor does the answer follow Qwen's own pick: when Qwen named the right person, 53 end right
  and 60 with the other's value; when it named the other, 63 and 43.
- **The same wall, a fourth time.** v18a, v18c, v18d and v18j all leave Qwen at a coin flip between the
  two people, where it is in words (148 against 151, `chain_check.py --who`). To answer "Who is the
  chef?" Qwen has to go from the job to the fact in the chef's note, then to the person on the card who
  has that fact, all in one reading, and no learned query got it to do that. On the fact chains, where
  round 1 is a plain lookup, the same recipe works. What stops two rounds here is not the channel but
  a step that one model has to take on its own.

### One round on the job chains (v18b)

The same questions in one round (`exchange.py --task chain`): SmolLM2 sends its notes and the whole
question, and Qwen, after a worked example of such questions (`DEMO_CHAIN`), replies with one vector.
Same start and budget as v18g: v17's aligned ask translator, v17a's reply translator, 2,000 steps,
batch 8, ask at 0.3 of the learning rate, `--seed 10`, 41 minutes.

| same 300 questions | one round (v18b) | two rounds (v18j) | Qwen in words, one step |
|---|---|---|---|
| right | 45.0% (135, 109 the other person's value) | 38.7% (116, 103) | 54.7% (164, 132) |
| the notes' jobs swapped (one round) or the r1 for the other job (two rounds): the answer changes | 23 of 300 | 29 of 300 | |
| Qwen's own answer: the right value | 37.3% | 44.7% (after round 2) | |

- **One round is a coin flip as well.** Swap the two jobs in the notes and 277 of 300 answers stay the
  same; send the question without the notes and the receiver is right about as often (41.0%). The
  loss fell from 1.7 to 0.5 while the accuracy stayed flat: the hedge between the two people's values
  again.
- **Neither arrangement beats the other:** 65 questions are right only in one round and 46 only in
  two (McNemar z = 1.8), and both are below Qwen reading the words in one step.
- **So on the job chains rounds do not help, because no single reading can find the person.** Asking
  in two rounds only pays if each round is a step the model answering it can take. The next task is
  built that way.

## Three people and a boss (v19): one step per round

On the job chains, round 1 had to take two steps in one reading. The boss chains are built so that
every step is one that Qwen can take in words, and only a sequence of rounds puts them together
(`cards.make_boss_example`). Each card has three people. The receiver's notes say, by name, whose boss
is whom, around a circle: "Rutoka's boss is Draash. Vartori's boss is Rutoka. Draash's boss is
Vartori." The question names a person by one of their facts and asks about that person's boss: "What
is the lucky number of the boss of the person who likes the color brown?". The card says who likes
brown (Draash), the notes say who Draash's boss is (Vartori), and the card says Vartori's lucky number.
As on the fact chains, the clue is a fact no one else on the card shares, never of the kind asked.

### In words, three rounds beat one step (`chain_check.py --task boss`)

Each model reads the card, the notes and the question as words, after worked examples about three
other people (`exchange.DEMO_CARD3`), on 300 held-out questions. Chance among the three people's values
is about 100.

| reading words, 300 questions | Qwen right | Qwen: the person's own value | SmolLM2 right |
|---|---|---|---|
| one step: the notes and the whole question | 77 | 155 | 110 |
| two rounds: who has the fact, then the notes and "What is ⟨name⟩'s boss's lucky number?" | 87 | 150 | 119 |
| three rounds: who has the fact; the notes and "Who is ⟨name⟩'s boss?"; "What is ⟨boss⟩'s lucky number?" | **136** | 55 | 110 |

Each round alone, with the right name given:

| Qwen, words | right | |
|---|---|---|
| round 1: who likes brown? | 194 of 300 | another of the three: 103 |
| round 2 of two: the notes and "What is Draash's boss's lucky number?" | 65 | Draash's own value: 189 |
| round 2 of three: the notes and "Who is Draash's boss?" | 158 | the third person: 124, Draash: 12 |
| round 3 of three: "What is Vartori's lucky number?" | 266 | |

- **Asked for Draash's boss's lucky number, Qwen gives Draash's own,** 189 times of 300 with the name
  given and 155 times in one step. The name in the question matches the card directly, and "boss" is
  skipped.
- **One step per round does better.** Asked "Who is Draash's boss?" alone, Qwen names the right boss
  158 times, and given the boss's name, it gives the value 266 times. Three rounds end right 136 times,
  against 77 in one step and 87 in two rounds. The weak step is reading the notes: when Qwen misses
  the boss, it names the third person (124), the one whose boss Draash is, so it reads the relation
  the wrong way round.
- **SmolLM2 stays near chance throughout** (98 to 119 of 300).

## Vektor 2: one shared code for every model (`hub.py`)

Up to v19 every channel joins one fixed pair: Qwen's states go through a translator made for
SmolLM2. With more models that means a translator for every pair. `hub.py` puts one shared code in
the middle instead. Each model gets a **writer**, from its states at about two thirds of its depth
to 512 shared numbers per vector, and a **reader**, from the 512 numbers to vectors in its own input
space. Any writer can then talk to any reader, and a newcomer needs one writer and one reader to
talk to everyone.

v15a defines the language: its translator, cut in two, is Qwen's writer and SmolLM2's reader, so
the Q>S line in every table below is v15a itself (96.3%). Task, held-out questions and controls are
v15's: 300 questions, another card's message, and the average message.

### Learning alone, then meeting (h1)

Each new half learns only with itself, through the half that v15a fixed. SmolLM2's writer learns to
be understood by SmolLM2's frozen reader (S>S), and Qwen's reader learns to understand Qwen's frozen
writer (Q>Q). SmolLM2's writer and Qwen's reader never meet in training, so S>Q is first contact.

| run | how the halves learn | S>S | Q>Q | S>Q, first contact | S>Q, another card's message |
|---|---|---|---|---|---|
| h1a | the task, 2,000 steps | 40.0% | 34.7% | 4.7% | 3.3% |
| h1b | 300 alignment steps first | 48.3% | 45.3% | 24.7% | 3.3% |
| h1c | alignment, then 3,000 steps with a quarter of the questions replaced by "write out the whole card" | 98.3% | 95.3% | **43.7%** | 3.3% |

- **Writing out the whole card was the missing piece.** v15a trained with it (`--recon-frac 0.25`).
  Without it both halves stall below 50%, and a third of their misses give the other person's value.
- **The two writers agree,** without ever having been compared: for the same card and position
  their codes have a cosine of 0.73, against 0.43 between different cards, and SmolLM2's code is
  nearest to Qwen's code of the same card and position 40% of the time (h1b: 0.42, 0.23, 6%).
- **First contact loses values more than owners.** Of h1c's 300 S>Q answers, 131 are right, 64 give
  the other person's value and 105 a value that is not on the card. Colors get through best (61%),
  then cities (48%), then numbers (28%).

### A third model joins (LFM2-350M)

LiquidAI's LFM2-350M is built differently from both: 16 layers, most of which mix by short
convolutions instead of attention, width 1024 and its own tokenizer. Its writer reads layer 11.
Reading the card as words, it answers 22 of 30 questions. It joins the h1c hub in two ways, with
everything else frozen:

- **n1, by talking:** its writer learns by being understood by SmolLM2 (L>S), its reader by
  understanding Qwen (Q>L), 2,500 steps.
- **n2, by reading alongside:** LFM2 and Qwen read the same 3,000 cards, and LFM2's writer is a
  least-squares fit to Qwen's codes of those cards (one solve, no training). Only its reader
  learns, on Q>L, 2,000 steps.

| 300 questions | L>S | Q>L | L>Q | S>L | L>L | another card's message |
|---|---|---|---|---|---|---|
| n1, by talking | 94.3% | 55.7% | 49.7%\* | 43.7%\* | 49.3%\* | 2.3 to 3.7% |
| n2, by reading alongside | 91.3%\* | 93.3% | 86.3%\* | 64.7%\* | 87.7%\* | 3.3 to 4.3% |

\* never trained: first contact.

- **Join once, talk to everyone.** In n2 only LFM2's reader trained, and only with Qwen. Its
  fitted writer has never been tried, yet SmolLM2 understands it 91.3%, Qwen 86.3% and LFM2 itself
  87.7%.
- **Reading the same cards beats talking, for the writer.** The fitted writer's codes match Qwen's
  at a cosine of 0.98 for the same card and position (0.56 between different cards); n1's learned
  writer reaches 0.70.
- **The weak link is SmolLM2's writer,** which only ever learned with SmolLM2's reader: Qwen
  understands it 43.7% of the time, LFM2 64.7%.
- **n1's reader knows the values but not yet their owners.** 128 of its 133 Q>L misses give the
  other person's value; n2's reader, trained on the same pair, makes 20 such misses. It is not
  that n1's writer and reader had their gradients clipped together: n1b, which clips each map on
  its own (`--clip per-map`), makes the same misses (Q>L 53.7%; 135 of its 139 misses give the
  other person's value).

| 300 questions | right | the other person's value | a value not on the card |
|---|---|---|---|
| h1c, S>Q | 131 | 64 | 105 |
| n1, Q>L | 167 | 128 | 5 |
| n1, L>Q | 149 | 51 | 100 |
| n2, Q>L | 280 | 20 | 0 |
| n2, L>Q | 259 | 25 | 16 |
| n2, S>L | 194 | 58 | 48 |

### Meeting without a shared card (h1d, h1e, h3)

h1c's halves learned apart and met at 43.7%. Two changes to how they learn, still without either
model ever seeing the other's code for the same card:

- **h1d, noisy hearing** (`--code-noise 0.5`): noise is added to every code in training, so each
  reader learns to understand a range of accents around a word instead of one exact code.
- **h1e, the shape of Qwen's codes** (`--match-codes 1.0`): SmolLM2's writer is also pulled towards
  codes shaped like the ones Qwen writes (a sliced Wasserstein distance to Qwen's codes for 2,000
  other cards). It is never told which code stands for which card.
- **h3, the upper bound:** S>Q trained directly, SmolLM2's writer and Qwen's reader together.

| run | S>S | Q>Q | S>Q | another card's message | code cosine to Qwen's: same card / another card |
|---|---|---|---|---|---|
| h1c | 98.3% | 95.3% | 43.7% | 3.3% | 0.73 / 0.43 |
| h1d, noisy hearing | 97.0% | 82.0% | 66.0% | 3.3% | 0.84 / 0.48 |
| h1e, the shape of Qwen's codes | 97.3% | 76.7% | 60.7% | 3.0% | 0.91 / 0.55 |
| h1f, both, each map clipped on its own, 4,500 steps | 97.7% | 88.7% | 75.3% | 3.3% | 0.93 / 0.55 |
| h1g, h1f continued for 4,500 more steps | 98.7% | 97.7% | **82.7%** | 4.0% | 0.93 / 0.55 |
| h3, trained together | 97.0% | 93.7% | 93.0% | 3.7% | 0.78 / 0.46 |

- **Both help, mostly with cities and colors** (h1c: 48% and 61% of those questions right; h1d:
  81% and 78%; h1e: 82% and 77%; h1f: 90% and 85%). Numbers stay hardest (h1c 28%, h1d 43%,
  h1e 29%, h1f 54%).
- **Together, and for longer, they reach 75.3%** (h1f; 226 right, 36 the other person's value, 38
  a value not on the card). S>Q had not levelled off: the 64-question checks every 750 steps gave
  36, 45, 56, 64 and 80%.
- **The cost is Qwen's own numbers.** Q>Q falls almost only on numbers: 60% right in h1d, 49% in
  h1e and 75% in h1f, against 93% in h1c. In h1f they were still coming back (checks: 14, 21, 29,
  50, 82%).
- **Another 4,500 steps take first contact to 82.7%** (h1g: h1f continued, new seed, everything
  else the same). By kind: cities 90%, colors 84%, numbers 75% (h1f: 54%). Qwen's own numbers come
  all the way back (Q>Q 97.7%, numbers 97%). The checks: 64, 66, 83, 80, 92%, so it may still be
  rising.
- **Close codes are not the same as understood codes.** h1e's codes come closer to Qwen's than
  h1d's (0.91 against 0.84) but are understood less often, and h3's, at 0.78, are understood 93% of
  the time.

### How many shared cards does a newcomer need? (h2)

When both models can read the same cards, a writer can be fitted to Qwen's codes in one solve, as
LFM2's was in n2. h2 refits SmolLM2's writer from scratch on the first N cards, with h1c's maps
otherwise:

| shared cards | 10 | 30 | 100 | 300 | 1,000 | 3,000 |
|---|---|---|---|---|---|---|
| S>Q | 35.7% | 57.3% | 70.7% | 79.0% | 82.3% | 84.3% |
| S>S | 45.3% | 74.0% | 84.7% | 88.7% | 91.0% | 93.0% |
| code cosine to Qwen's, same card | 0.925 | 0.953 | 0.965 | 0.976 | 0.980 | 0.981 |

- **Without a single shared card, h1f gets as far as 100 to 300 shared cards** (75.3%; 70.7% at
  100, 79.0% at 300), **and h1g as far as 1,000** (82.7%; 82.3% at 1,000).
- **SmolLM2 understands itself a little less after the fit** (S>S 98.3% in h1c, 93.0% at 3,000
  cards): its reader learned SmolLM2's own accent, and the fit swaps it for Qwen's.

### Practice after meeting (h4)

The other way to close the gap: after first contact the listener practises. From h1c, only Qwen's
reader learns, on S>Q questions (with the right answer to learn from, as in all training here),
400 steps of 8 questions:

| | S>Q | Q>Q | another card's message | S>Q misses: the other person's value / not on the card |
|---|---|---|---|---|
| h1c, first contact | 43.7% | 95.3% | 3.3% | 64 / 105 |
| h4, after 3,200 practice questions | 84.0% | 90.3% | 3.3% | 32 / 16 |

- **It is fast:** after 50 steps (400 questions) a 64-question check already gave 72%.
- **Practice and shared cards end up in the same place:** 84.0% after 3,200 practice questions,
  84.3% after 3,000 shared cards. The fit needs no answers and no training; practice needs no card
  that both models read.
- Qwen's reader gives up a little of its own (Q>Q 95.3% to 90.3%) as it learns SmolLM2's accent.

### The round table: three models, nine directions (t1)

Both newcomers' writers fitted to Qwen's codes on 3,000 shared cards (LFM2's from n2, SmolLM2's
refitted the same way), every writer talks to every reader. Every reader learned only from Qwen's
writer, and neither fitted writer was ever used in training.

| writer ↓ reader → | Qwen | SmolLM2 | LFM2 |
|---|---|---|---|
| Qwen | 95.3% | 96.3% | 93.3% |
| SmolLM2 | 83.3% | 92.3% | 88.3% |
| LFM2 | 86.3% | 91.3% | 87.7% |

- Another card's message: 3.3 to 4.3% in every cell.
- Any two writers' codes for the same card and position have a cosine of 0.98 (0.56 between
  different cards).
- With three models the hub needs six maps (a writer and a reader each), as many as one translator
  per direction; with ten models it would need 20 instead of 90.

### Is it a language? The round table on cards it never saw (`hub_probe.py`)

Every map frozen as t1 left it, 300 questions per test, four directions (Q>S, S>Q, L>S, Q>L), the
wrong-card control, and each receiver reading the same cards as words (with the one-shot example).
Everything so far was trained on 2 people with 16 cities, 12 colors and the numbers 10 to 99.

| | Q>S | S>Q | L>S | Q>L | another card's message | as words: SmolLM2 / Qwen / LFM2 |
|---|---|---|---|---|---|---|
| the usual cards (a check) | 96.3% | | | | 4.0% | |
| 3 people (12 vectors) | 59.3% | 44.3% | 54.0% | 59.7% | 5.0 to 6.7% | 42.7 / 80.0 / 60.0% |
| 4 people (16 vectors) | 42.0% | 32.0% | 37.3% | 43.7% | 3.7 to 6.3% | 36.0 / 79.3 / 58.0% |
| new cities and colors: only those questions | 0 to 2% | 0 to 2% | 0% | 0 to 2% | | 50.3 / 86.0 / 64.0% (all questions) |
| pets and jobs: only those questions | 0 to 8% | 0 to 3% | 0 to 7% | 0 to 16% | | 62.7 / 85.3 / 77.0% (all questions) |

- **More people: the values get through, their owners do not.** With 3 people Q>S answers 59.3%,
  more than SmolLM2 reading the card itself (42.7%), but 93 of its 122 misses give another person's
  value; with 4 people, 132 of 174. Who-owns-what was learned for 2 people and does not stretch, as
  in v14 (v13c on 3 people, untrained: 69.3%).
- **New words do not get through at all.** Cities and colors it never saw: 0 to 2% in every
  direction, while the numbers on the same cards stay at 73 to 93%. The receiver answers a word it
  was trained on instead: violet becomes purple, olive orange, gold silver; 65 of Q>S's 74 answers
  to the color questions are one of the 12 training colors.
- **Nor do new kinds of fact.** Jobs 0%, pets 3 to 16%, while the cities on the same cards come
  through (42 to 90%).
- **The writers still agree on the new words** (codes for the same card: cosine 0.93 to 0.95 for new
  cities and colors, 0.85 to 0.88 for pets and jobs, 0.97 to 0.98 for 3 and 4 people). What is missing is room in
  the code: trained on 16 cities, the maps only had to keep 16 cities apart.
- **Asking differently tells nothing here.** "Who lives in Lima, Rutoka or Draash?" and "Whose lucky
  number is larger?" are at chance from the message and from the words alike (Qwen reading the card:
  53% and 50%): these models cannot answer them at all.

**Passing a message on (relay).** A model that heard a message writes it on with its own writer,
from its states where it heard the vectors, with no words in between; the next model answers.

| chain | right | another card | cosine of the code written on to the first writer's code |
|---|---|---|---|
| Q>S>L | 8.7% | 3.3% | 0.70 |
| Q>L>S | 4.0% | 1.0% | 0.71 |
| S>Q>L | 29.7% | 3.3% | 0.70 |
| S>L>Q | 13.3% | 5.3% | 0.72 |
| L>Q>S | 22.3% | 3.7% | 0.70 |
| L>S>Q | 5.3% | 3.0% | 0.70 |
| Q>S>Q, back to the sender | 6.0% | 2.7% | 0.70 |
| Q>S>L>Q, Q>L>S>Q (two hops) | 2.3%, 2.0% | 1.7% | 0.55, 0.59 after the second |

- **Hearing is not reading.** A model's states where it heard a message are not the states it has
  where it reads the card (its writer, fitted on reading, gives codes at 0.70 cosine instead of
  0.98), so what it writes on is mostly lost. Qwen passes on the most (22 to 30%).
- **Teaching a reader to leave the reading trace helps, but not enough** (rs1: only SmolLM2's reader
  learns, 1500 steps on Q>S, plus `--state-match 1.0`, a loss pulling SmolLM2's states where it hears
  the vectors toward its states where it reads the card). Its states agree at 0.79 cosine instead of
  0.63 (on training cards), Q>S stays at 96.7% (L>S 91.0%, S>S 94.0%), and relay through SmolLM2
  doubles: Q>S>L 18.0% (was 8.7%), Q>S>Q 14.0% (6.0%), L>S>Q 15.0% (5.3%), L>S>L 14.7%; the code
  it writes on is at 0.81 cosine to the original instead of 0.70.

So far the shared code is a code book for this task: it carries the words and the 2-person grammar it
was trained on.

### Thousands of words, a fifth held out (`open_hub.py`, o1)

Qwen's writer and SmolLM2's reader keep learning, from the round table's maps, on cards drawn from
real word lists: 3,681 cities of 100,000 people or more (GeoNames), 193 one-word color names (the
xkcd color survey) and, as a fourth fact, 6,237 common English words ("Rutoka's lucky word is
harbor."), with 2 to 4 people per card. A fifth of all words never appears in training: 973 cities,
46 colors and 1,682 words, chosen by a hash of the word. 300 alignment steps (each vector toward
SmolLM2's own last piece of its word), then 3,000 steps of 8 cards, a quarter of them "Repeat the
message." (55 minutes).

| 300 questions | Q>S | another card's message | SmolLM2 reads the card | Qwen reads the card |
|---|---:|---:|---:|---:|
| held-out words, 2 people | 23.0% | 0.0% | 56.3% | 79.3% |
| training words, 2 people | 28.3% | 0.0% | | |
| held-out words, 3 people | 14.3% | 0.0% | | |
| held-out words, 4 people | 9.7% | 0.7% | | |
| the old cards (16 cities, 12 colors) | 41.0% (t1: 96.3%) | 4.3% | | |

- **Some words it never saw now get through.** Held-out answers that are one SmolLM2 token long
  are right 42% of the time (training ones 58%), held-out lucky words 46%; `hub_probe.py`'s new
  cities, all well known and mostly one token (Madrid, Boston), 45%, and its new colors 31%, where
  the round table got 0 to 2%.
- **Words of several tokens do not.** Held-out cities 1.4% (training cities 9.6%); 95% of cities take
  SmolLM2 2 to 5 tokens. One vector has to make the frozen receiver say the whole word, and a
  linear reader does not manage that for thousands of words.
- **The old cards suffer:** 96.3% becomes 41.0%. Numbers, three tokens in SmolLM2 (a space and two
  digits), fall from 92% to 23%.
- New kinds of fact still do not get through (pets and jobs 2 to 4%).

### One code per word, spelled out by the receiver (o2, `open_hub.py --spell 4`)

Each word still travels as one hub code, but SmolLM2's reader turns it into five vectors: four
slots, each trained toward one of SmolLM2's own pieces of the word (its last four, right-aligned,
a blank before shorter words), then the round table's reading of the code (what the word means and
whose it is). Qwen's writer reads its states at the word's last four pieces instead of the last one.
300 alignment steps, then 3,000 task steps as in o1 (81 minutes). "Spelled right": every slot's
nearest SmolLM2 piece is the right one.

| 300 questions | Q>S | o1 | words spelled right |
|---|---:|---:|---:|
| held-out words, 2 people | 26.3% | 23.0% | 44.1% |
| training words, 2 people | 38.7% | 28.3% | 68.9% |
| held-out words, 3 people | 18.0% | 14.3% | 44.3% |
| held-out words, 4 people | 18.7% | 9.7% | 44.1% |
| the old cards | 48.3% | 41.0% | 76.5% |
| `hub_probe.py`'s new cities and colors | 38.7% | | 57.8% |

- **Numbers come through:** held-out 54.4% (o1 29.1%), always spelled right, and about as often
  right as when SmolLM2 reads the card itself (57% on the same cards).
- **The spelling is mostly a memorized list.** Words spelled right, held-out against training words
  (200 cards each): colors 14.5% against 100%, common words 44% against 65%, cities 5% against
  19%; the made-up names (from a fixed set of syllables) 58% against 64%. New words come out as known
  words of like meaning: swamp as grass, copper as bronze, azure as lavender, shoulder as head. The
  code is made from Qwen's layer-16 states, which carry what a word means more than how it is
  written, and the first pieces of long words are right least often (29%, the last 61%).
- **Spelled right is not enough.** Asked about a city, color or word, SmolLM2 answers right 30% of
  the time when that word was spelled right (37 of 221 cards) and 14% when not. Trained on words it
  could memorize, the reader taught it to answer from the meaning slot more than from the pieces.
- Snapping each slot to its nearest SmolLM2 piece makes it worse: 26.3% becomes 17.3%.
- The first final evaluation ran out of GPU memory (all slots of 16 cards against SmolLM2's 49,152
  pieces at once). The check now goes a few hundred slots at a time, and `--eval-only` reran the
  evaluation from the saved `spell.pt`.

Next, one fix for each gap. o3 (`--form-layer 0 --drill 16`, from o2): Qwen's writer also reads its
own token embeddings of the word's pieces (how it is written), through zeroed weights, and every
step adds 16 cards of other strings for the spelling loss alone: 114,162 of them (both models' word
pieces, every GeoNames city, the whole common-word list, made-up blends), none held out by the hash.
o4 (`--drill-answers`): part of the answer training uses those strings as values too, so answers
cannot come from a memorized list.

o3 got the spelling of held-out words (64 check cards, every slot right) from o2's 42% to 59% in 250
steps, 65% at 500, 69% at 1,000 and 70% at 1,500, then ran out of GPU memory at its first answer
step, with nothing saved: saving came only after answer checks. It now also saves after every
spelling check. o4 (a 750-step drill phase, 68% at its end, then answer training with half of the
cards' values drawn from the drill strings) ran out of memory 140 steps into answer training. In
both, PyTorch's own memory (tensors and its cache) was under 4 GiB; the other 4.3 to 4.5 GiB were
held by Metal outside PyTorch, most likely compiled kernels for every new tensor shape, so emptying
PyTorch's cache could not help. The step log now records it (`gpu_gib`, `tensors_gib`), and the
final evaluation can run in a fresh process (`--skip-eval`, then `--eval-only`).

o4b restarts the answer training from o4's saved spelling phase, without the separate drill (the
made-up values keep the spelling loss on drill strings), and logs the answer loss for real and
made-up values apart (`ce_real`, `ce_made_up`). Over its first 100 steps the loss on made-up strings
fell from 8.4 to 3.2, and GPU memory rose from 3.2 to 5.7 GiB with tensors steady at 2.1 GiB, each
25 steps adding about half as much as the last. In o4 the answer loss had risen from 6.2 to 8.3;
o4 kept its optimizer from the drill phase and ran the drill beside the answers, o4b starts a new
optimizer with warmup and no drill.

It did not hold. Spelling slipped from 87% of pieces right to 83% while the learning rate warmed up
to 5e-4, and at step 230 the answer loss jumped from about 3 to 8 for real and made-up values alike:
the check at step 250 got 0 of 64, and spelling fell to 32% of words. o4 had done the same within
50 answer steps. The loss on made-up strings is large, and its gradient reaches the spelled slots
and pulls them off the right pieces, which makes copying harder still. (No step had a non-finite
loss.) o4b then ran out of memory at step 360.

o4c separates the two jobs (`--snap-train`): in answer training SmolLM2 reads the exact embedding of
each spelled slot's nearest piece, as it would in text, so the answer loss trains only the meaning
slots and the spelling loss alone trains the spelling. It also pads every batch to a multiple of 32
tokens (`--pad-to 32`; logits change by at most 6e-5 of 23), which keeps GPU memory level at 5.4 GiB,
and runs at half o4b's learning rate (2.5e-4). By step 475 the answer loss was 0.9 on real words
(o2's was about 3 at that point) and 2.7 on made-up strings; the 64-card check, snapped, rose from
34% at step 250 to 42% at step 500 (o2's final, as sent: 26.3% of 300).

o4c's final evaluation, 300 questions per set, every set snapped (o2, as sent, in brackets):

| | o4c | o2 |
|---|---:|---:|
| held-out words, 2 people | **34.7%** | 26.3% |
| training words, 2 people | 47.3% | 38.7% |
| held-out words, 3 people | 20.7% | 18.0% |
| held-out words, 4 people | 19.3% | 18.7% |
| the old cards | 54.7% | 48.3% |
| the probe's new cities and colors | 45.3% | 38.7% |
| held-out words spelled with every slot right | 70.3% | 44.1% |

By kind, held-out: city 31.1% (6.8), color 13.1% (16.7), number 53.2% (54.4), word 44.4% (27.0).
The same held-out cards as sent, not snapped: 24.3%. The 64-card check stopped rising after step
500 (34, 42, 42, 42, 42%).

**What is left is binding.** Of the 300 held-out answers 104 are right, 97 are the other person's
value and 99 neither; on training words 142, 133 and 25. The message carries the values on the card,
but who has which is a coin flip (the depth runs find the same at every layer). The message puts
every name first, in alphabetical order, then every value in card order, so ownership has to travel
inside the vectors, and the receiver does not learn to read it there. o5 (`--order grouped`) gives the
message a word order: each name, then that person's own values, so position carries who has what.
Same length, everything else as in o4c, continued from it.

### A word order solves who has what (o5, `open_hub.py --order grouped`)

| 300 questions per set, every set snapped | o5 | o4c | SmolLM2 reading the card as text |
|---|---:|---:|---:|
| held-out words, 2 people | **61.0%** | 34.7% | 56.3% |
| held-out words, 3 people | **59.7%** | 20.7% | |
| held-out words, 4 people | **57.7%** | 19.3% | |
| training words, 2 people | 92.3% | 47.3% | |
| the old cards | 99.7% | 54.7% | |
| the probe's new cities and colors | 80.0% | 45.3% | |
| held-out words, 2 people, as sent (not snapped) | 48.3% | 24.3% | |

- **Binding is solved by position.** Answers that are the other person's value: 0 of 300 on held-out
  words (o4c: 97), 2 on training words (o4c: 133), 6 and 17 with 3 and 4 people. More people now
  cost little (61.0, 59.7, 57.7%), where before each extra person halved the result.
- **On held-out words the vectors beat the text.** SmolLM2 answers 61.0% from Qwen's message and
  56.3% from the card itself: in text it has to work out who has what, here the order hands it over.
- **What is left is spelling.** All 117 held-out misses are off the card: 61 colors, 44 cities, 12
  words; numbers are 100%. By the answer's length in SmolLM2 pieces: words of one piece 92.5%, of
  two 16.7%; cities of two 68%, three 36%, four or more 21%; colors of three 0%. The receiver copies
  what it is given, and what it is given is spelled near-right (Hsinchu as "H Hinhu", Mudanjiang as
  "Manejjiang", Mbeya as "Mbaba") or spelled as a related known word (chestnut as "cranberry",
  fuchsia as "brownish", desert as "forest"). Words of five pieces or more cannot be right at all:
  only the last four are spelled.
- The 64-card check: 56, 62, 70, 66% at steps 250 to 1000. Training: 33.6 minutes.

### What spelling costs (o5, `open_hub.py --eval-only --oracle-spell`)

The same held-out cards again, once with each spelled slot replaced by SmolLM2's own embedding of
the right piece (the meaning slots as sent), as if the spelling were perfect:

| held-out words | o5 as trained | spelled perfectly | SmolLM2 reading the card | Qwen reading the card |
|---|---:|---:|---:|---:|
| 2 people | 61.0% | **95.0%** | 56.3% | 79.3% |
| 4 people | 57.7% | **85.7%** | | |

- **Spelling is all that is left.** When the asked word arrives spelled right, SmolLM2 answers
  98.9% of the time (179 of 181); when it arrives spelled wrong, 3.4% (4 of 117).
- With perfect spelling the vector message beats both models reading the card as text: SmolLM2 by
  39 points and Qwen, the sender itself, by 16.
- Perfectly spelled, 2 people: cities 95.9%, colors 91.7%, numbers 98.7%, words 93.7%; one answer
  of 300 is the other person's value. With 4 people, 22 of 300 are, so binding starts to slip there.

### A separate speller (`speller.py`; o5 + sp1)

o5's spelling comes out of the same code as each word's meaning, and that is why new words come
out as known words of like meaning. sp1 spells on its own: a small transformer (3 encoder and 3
decoder layers, width 512) reads Qwen's input embeddings of a word's pieces, nothing above them,
and writes SmolLM2's pieces one at a time, each knowing the ones before it. Neither model runs:
it learns from the two embedding tables and the two tokenizers, on the spelling drill's 114,162
strings in lower case and capitalized (229,224; no held-out word among them), 12,000 steps of
512 strings, 104 minutes. `open_hub.py --speller` then puts its pieces into o5's messages for
every value (names and numbers keep o5's own spelling, which is right for all of them). o5 itself
is not retrained.

Every slot right, held-out words: cities 78.5% (o5's own spelling of the asked words: 36.5%),
colors 60.9% (28.6%; 46 colors), words 90.8% (81.0%).

| 300 questions per set | o5 + sp1 | o5 | o5, spelled perfectly | SmolLM2 reading the card | Qwen reading the card |
|---|---:|---:|---:|---:|---:|
| held-out words, 2 people | **87.0%** | 61.0% | 95.0% | 56.3% | 79.3% |
| held-out words, 3 people | **81.7%** | 59.7% | | | |
| held-out words, 4 people | **80.0%** | 57.7% | 85.7% | | |
| training words, 2 people | 91.7% | 92.3% | | | |
| the old cards | 99.7% | 99.7% | | | |
| the probe's new cities and colors | **95.7%** | 80.0% | | | |

- **The vector message now beats both models reading the card as text**, Qwen by 7.7 points and
  SmolLM2 by 30.7, on words neither the writer nor the speller has seen.
- By kind, held-out, 2 people: cities 90.5% (o5: 40.5%), colors 70.2% (27.4%), words 88.9%
  (81.0%), numbers 100%.
- Asked word spelled right: 97.9% answered right (237 of 300). Spelled wrong: 47.5% (61), because
  many wrong spellings are the right letters cut into other pieces, which SmolLM2 still copies
  about half the time.
- **Where the speller still goes wrong:** 118 of its 209 misses on held-out cities, 10 of 18 on
  colors and 40 of 155 on words spell the right text with other piece boundaries ("chest|nut" for
  "chestnut"). Most of the rest are words Qwen writes as a single piece that the speller never
  saw: it reads their letters off that piece's embedding and sometimes lands on a word of like
  meaning (Albuquerque as "Edmonton", adobe as "adhesives").
- On training words o5's own spelling is a little better (97.9% against 95.5% of words with every
  slot right): it has learned those words by heart.

**Decoding the speller better.** Two things help without retraining: beam search (4 beams), and
cutting what it spells the receiver's way, that is, the pieces decoded to text and cut again by
SmolLM2's own tokenizer (only the receiver's tokenizer is used, never the word that was sent).
Every slot right, held-out words:

| decoding (`--speller-decode`) | cities | colors | words |
|---|---:|---:|---:|
| greedy | 78.5% | 60.9% | 90.8% |
| greedy, cut the receiver's way (`canonical`) | 90.9% | 82.6% | 93.1% |
| beam search (`beam`) | 80.2% | 65.2% | 91.3% |
| the best beam already cut the receiver's way (`beam-canonical`) | 85.6% | 69.6% | 92.6% |
| beam search, the best beam cut the receiver's way (`beam-recut`) | **93.1%** | **87.0%** | **94.1%** |

o5 + sp1 with `beam-recut`: **88.7%** on held-out words with 2 people (greedy 87.0%), 84.3% with
3, 80.3% with 4, 92.0% on training words, 99.7% on the old cards and 97.0% on the probe's new
cities and colors. In held-out messages 93.8% of all words now have every slot right (o5's own
spelling: 70.8%). An asked word spelled right is answered right 97.4% of the time, and one spelled
wrong never. What is left: 25 of 300 asked words spelled wrong, 2 longer than four pieces, and, with
4 people, 21 answers that are the other person's value.

### The other way: SmolLM2 writes, Qwen reads (sp2, o6)

**The speller, reversed (sp2).** `speller.py --src S --tgt Q --names 30000 --restrict`: SmolLM2's
pieces of a word in, Qwen's pieces out, trained on the same strings plus 30,000 made-up names and
the numbers (so every word of a card can be spelled by it). `--restrict` lets it write only the
43,966 Qwen pieces in its training targets. Read out that way, it failed on new words: held-out
words 24% (greedy), cities 70%, colors 28%. Qwen's vocabulary is three times SmolLM2's, and 86%
of the held-out words are a single Qwen piece. Only 30% of the held-out words can be written
with the restricted pieces at all, and the speller wrote a piece of like meaning instead
(above -> over, accuracy -> correctness).

The same trained speller, allowed to write every Latin-script Qwen piece (68,934:
`speller.latin_pieces`, `--speller-readout latin`), no retraining:

| sp2, every slot right | cities | colors | words | training words |
|---|---:|---:|---:|---:|
| restricted pieces, greedy | 70.1% | 28.3% | 24.4% | 94.5% |
| restricted pieces, beam-recut | 88.6% | 52.2% | 32.3% | 99.3% |
| Latin-script pieces, greedy | 75.4% | 54.3% | 89.8% | 94.3% |
| Latin-script pieces, beam-recut | **94.6%** | **76.1%** | **97.6%** | 99.3% |
| all 151,936 pieces, beam-recut | 94.7% | 76.1% | 97.5% | 99.4% |

The pieces it never wrote in training were never pushed down in training either, so once they are
allowed it can write them. Numbers and made-up names (training sample): 100% and 95.8%.

**o6: the reverse run, trained with the speller.** `open_hub.py --sender S --receiver Q --speller
... --speller-decode beam-recut --speller-readout latin`: the speller spells every word of the card
(names, values, numbers) and its pieces are fixed. Only the meaning slots and the reader are
learned, from the round table's SmolLM2 writer and Qwen reader, with o5's word order. There is no
spelling loss and no drill.

**GPU memory.** Qwen as the receiver ran out of GPU memory by step 50: memory grew by about 70 MB
a step. Running the speller on the CPU and one example per pass did not stop it. The cause was the
answer loss: a reconstruction example's answer is the whole card (130-250 tokens), and its logits
over Qwen's 152k pieces are about 100 MB, of a new size each time. `run.Party.answer_ce` now makes
them 32 rows at a time and again in the backward pass (gradient checkpointing). The loss is
identical (4.280 at step 1 either way), it costs about 7% in speed, and GPU memory is flat at
3.8 GiB (o5: 5.5 GiB).

**o6's results** (84 minutes; checks on held-out words: 89% at step 250, 95% at 500, 97% from
1,000 on). 300 questions each:

| | o6: SmolLM2 -> Qwen | o5 + sp1: Qwen -> SmolLM2 (beam-recut) |
|---|---:|---:|
| held-out words, 2 people | **88.7%** | 88.7% |
| held-out words, 3 people | **90.7%** | 84.3% |
| held-out words, 4 people | **89.0%** | 80.3% |
| training words, 2 people | 97.7% | 92.0% |
| the old cards | 99.7% | 99.7% |
| the probe's new cities and colors | 97.0% | 97.0% |

- Qwen reading the same held-out cards as text answers 79.3%: what SmolLM2 sends it is worth more
  to it than the card itself. SmolLM2 reading those cards as text answers 56.3%.
- By kind (held-out, 2 people): city 94.6%, color 69.0%, word 93.7%, number 100%.
- Who has what holds: with 4 people, 5 of 300 answers are the other person's value (o5 + sp1: 21).
- Every miss left is spelling. Where the asked word is spelled right, Qwen answers right 98.9%,
  99.6% and 97.8% of the time (2, 3, 4 people). Where it is spelled wrong (29, 24 and 21 of 300) or
  is longer than four pieces (2, 3, 6), never.

**What the speller still gets wrong.** sp2's misses on held-out words (Latin-script pieces,
beam-recut) are mostly a piece too few or too many: grapefruit -> grape, orchid -> orch, beaver ->
beav, boating -> boat, metallic -> metal, african -> africanan, cemetery -> cemeteryate. Of the
cities, 28 of 53 misses are longer than four Qwen pieces (Bloemfontein -> emfontein). A beam of 8
changes nothing. A first guess was the order it writes in: right-aligned, the blanks first, so it
must know how many pieces a word has before it writes the first one. `speller.py --align left`
writes the pieces left to right and then a blank to stop. It is turned back into open_hub's order
(right-aligned) before it is sent, so the message is the same.

**Three fixes that do not work.** Each is checked on unseen words that are not test words: 1,000
GeoNames towns under 100,000 people and 1,000 dictionary words (`/usr/share/dict/words`), held out
by the same hash as the test, so no speller saw them (`speller_boost.py`, `speller_rerank.py`).

1. *Left to right (sp4).* No better. Held-out words, Latin-script pieces, beam-recut:

   | Speller | Cities | Colors | Words |
   |---|---|---|---|
   | sp2, right-aligned | 94.6% | 76.1% | 97.6% |
   | sp4, left to right | 92.6% | 80.4% | 97.3% |

   o6 evaluated with sp4 answers 88.7%, 90.0% and 90.0% (2, 3, 4 people); with sp2, 88.7%, 90.7%
   and 89.0%. The order is not the cause. Qwen -> SmolLM2 the same way (sp5, names and numbers too):
   93.1%, 87.0% and 93.9% (sp1: 93.1%, 87.0%, 94.1%), made-up names 99.5%, numbers 100%. Not better,
   but it spells every word, which a run trained with it needs (o7).
2. *A boost for the pieces it never wrote.* Trained on a restricted set of pieces, it might favor
   them. It does not: most of sp4's misses use only pieces it wrote in training (cities 56 of 72,
   colors 8 of 9, words 26 of 45), and a boost for the others only hurts (towns 93.0% -> 85.1% at
   +1 on the logits, 61.4% at +2).
3. *Reading the spelling back.* Each beam candidate is scored again by a speller of the other way
   (sp1, Qwen -> SmolLM2): how likely it spells the candidate back into SmolLM2's own pieces of the
   word. Weighted in at 0.25, 0.5, 1 or 2, it only hurts (towns 93.0% -> 92.0%, 90.1%, 87.5%,
   85.2%; dictionary words 90.5% -> 89.0%, ...). The speller of the other way has the same blind
   spot: the pieces of words it never read.

What is left are real misspellings, and swaps for a word of similar meaning: Tulsa -> Tulta,
Kolkata -> Kolata, Greeley -> Greley, april -> apil, december -> deprus, mainly -> mostly, Norfolk ->
Norwegian. The speller reads the sender's input embeddings, which carry a word's meaning more than
its letters.

**Next: reading past a misspelling (o8).** A person spelling a name over the phone adds what it is:
"T-U-L-S-A, the city in Oklahoma". The message has both already: four spelled slots and a meaning
slot. But the reader never needed the meaning slot to fix a spelling: in training the speller spells
the training words right (98-99%), and where the asked word is misspelled, Qwen never answers right.
`open_hub.py --spell-noise 0.2` gives a fifth of the words in training one of the speller's own near
misses (its other beam candidates) in place of its spelling, and the answer stays the right word.
o8 is o6 with it: the same cards in the same order, the same speller.

**o8 does not read past them.** Held-out words, 2 / 3 / 4 people: 89.0 / 89.7 / 87.0% (o6: 88.7 /
90.7 / 89.0). Where the asked word is misspelled, still 0 of 29 / 24 / 21. Training words 96.3% (o6
97.7), the old cards 98.0% (99.7). The near misses cost a little and fix nothing. The reason shows
when the spelling is taken away (`--eval-only --blank-spelling`: every spelled slot left blank, the
names' too). Held-out words with 2 people, training words with 2 people, held-out words with 4 people:
o6 0.3 / 1.0 / 0.7%, o8 2.7 / 2.7 / 1.3%. The meaning slot carries nothing, not even for training
words it saw thousands of times. The spelling does all the work: the message is the receiver's own
word pieces, picked by a speller, and a misspelled word cannot be fixed from a slot that says nothing.

A bug, found and fixed: o8's first final evaluation gave 7%. In `evaluate` the new `--blank-spelling`
flag was named `blank`, and the loop reuses that name for the blank piece's id after the first batch
of 16 cards, so every later batch went out with its spelling blanked. o8's checks during training ran
on the code from before the flag, and the meaning-only figures above blank every batch anyway. The
flag is now `meaning_only`, and o8's final evaluation was run again (the figures above).

**Next: a shared lexicon (o9).** Text spends tokens on "likes the color"; the message does not: a
2-person card is 50 vectors (10 words, 5 slots each) against 72 Qwen tokens as text. But each word
costs as much as in text. A language of its own would send the words both sides know as one vector
each and spell only the new ones, the way a shared dictionary works. `open_hub.py --spell-drop 0.5`
sends half of the values that are training words (the lexicon: about 10,200 words, numbers included)
as their meaning slot alone, their four spelled slots left out of the message. Names and new words are
always spelled. `--short-known` (eval only) sends every known value as one vector: a 2-person card of
training words becomes 18 vectors instead of 50, a quarter of its length as text. o9 is o6 continued
with it for 2,500 steps.

**o9: one vector per known word is not learned this way.** The spelled path is unchanged (held-out
words, 2/3/4 people 88.7/88.0/88.0%, o6 88.7/90.7/89.0; training words 98.0%; the old cards 99.7%).
But with every known value as one vector (`--short-known`), Qwen answers 9.0% of the questions on
training-word cards (18 vectors): cities 0%, words 0%, colors 14%, numbers 23%. The in-training check
stayed at 0% until step 1,500. On the old cards (16 vectors) it is 32%: the 12 old colors 96%, which
o6 inherited from the round table's code book, the 16 old cities 1%. In training, most cities and
words were sent alone and asked about only a few times; but even the 90 numbers, about a hundred times
each, reached only 23%.

**Next: how much can a vector carry at all? (`cram.py`)** Before training writers for denser
messages, a ceiling: for each card, K vectors in Qwen's input space are found by gradient descent
through frozen Qwen itself (Kuratov et al., ACL 2025, repeat long texts from one vector this way).
Objectives: repeat the card word for word, answer all its questions, or both. Then Qwen answers every
question from the vectors alone; for vectors written only to be repeated, those questions are new.
Also: repeating the card first and answering from that, the card as text, and another card's vectors.
Run cram-b: the first 8 held-out 2-person cards (8 facts, 71.5 Qwen tokens each as text), 500 steps of
Adam at 0.3 on vectors measured in embedding units (a first run with 16 cards and 6 settings at once
took over 13 s a step and was stopped).

**cram-b: one vector carries a whole card, either to be repeated or to be understood.** Written to be
repeated, one vector brings back 3 of the 8 cards word for word and 80% of their facts (on the CPU in
float32, 2 of 2 cards after 400 steps), yet Qwen answers none of the 64 questions from it directly; it
answers 62.5% after repeating the card first and reading that. Written to answer, one vector gets all
64 (100%; the card as text 79.7%, another card's vector 0%), and asked to repeat it, Qwen says nothing
or something unrelated. Asked to do both, one vector answers 89% and repeats nothing (its repeat loss
1.58 after 500 steps, against 0.30 written for repeating alone). Ten vectors written to answer: 100%.
So the place in Qwen's input space that Qwen can recite and the place it can answer from are not the
same: one vector is room enough for either, here not for both. These vectors are found card by card
for exactly the questions asked: a ceiling for a writer, not a writer.

**Nor is it reading (`probe_cram.py`).** The same vectors, asked what they were never written for: two
other wordings of each question ("Which city is Rutoka's home?", "Name the city Rutoka lives in."),
the value given and the person asked ("Who lives in Hsinchu?"), and a true and a false statement to
confirm. Reading the card as text, Qwen answers the rewordings as well as the originals (79.7% both).
From the one vector written for the questions it answers 9.4% of the rewordings (city 6, color 3,
number 6, word 22%; another card's vector 0%); from the one written to answer and repeat, 12.5%; from
ten vectors, 45.3%. One vector written this way is a lookup table keyed by the question's wording, not
a message Qwen reads, and the code turns more general with more room. The reversed and yes/no
questions tell nothing apart here: reading the text, Qwen is at chance on them (51.6%, 49.2%).

**Next: written for meaning (cram-c).** Two new objectives: many (every fact once a step, asked in one
of six wordings, none of them REWORDED's or sharing their frames) and state (many, and Qwen's states
at every question and answer position, in every layer, should be its states there when it reads the
card itself: the gap is |s - t|^2 / |t|^2, position by position). Each with 1 and 10 vectors; every
configuration is now also asked the REWORDED wordings. Queued with it, the same rewordings for the
trained channels (`open_hub.py --eval-only --reworded` on o7 and o6) and for zip-k8's vectors
(`zip.py --eval-only`; cancelled, see below).

**cram-c: written for six wordings, ten vectors are read, not looked up.** The same 8 held-out cards
and settings as cram-b; every configuration is also asked REWORDED's two wordings, which none was
written for (64 questions in the card's own wording, 128 reworded; another card's vectors 0% in all):

| written for | vectors | own wording | reworded |
|---|---|---|---|
| the card's own questions (cram-b, qa) | 1 | 100% | 9.4% |
| | 10 | 100% | 45.3% |
| six wordings (many) | 1 | 87.5% | 37.5% |
| | 10 | 100% | 93.0% |
| six wordings and Qwen's inner states (state) | 1 | 76.6% | 38.3% |
| | 10 | 100% | 93.8% |
| Qwen reads the card | | 79.7% | 81.2% |

Ten vectors written for six wordings answer 93% of two wordings they never saw: more than Qwen
reading the card, at 7 text tokens a vector. Matching Qwen's inner states adds nothing to that (93.8
against 93.0%) and, with one vector, costs on the card's own wording (76.6 against 87.5%). One vector
stays narrow whatever it is written for (about 38% reworded): there, room is the limit, not the
objective. For a writer, the lesson is to train on many wordings; inner-state matching is not needed.
The vectors are 2.5 (ten) to 3.5 (one) times as long as a word embedding.

**zip-k8: a learned writer sends one message for every card.** `zip.py --k 8`: an encoder (24
million numbers) reads Qwen's own pieces of the card and writes 8 vectors into Qwen's input space;
frozen Qwen must repeat the card and answer its questions from them. 2,000 steps of 16 training-word
cards, 145 minutes. On 64 held-out-word cards Qwen answers 0.2% of the questions from the vectors
(training-word cards 0.4%; the card as text 77.9%; another card's vectors 0%) and repeats no card.
The losses were the same on held-out and training cards all along and stopped falling early (held-out
repeat / answers: 2.47 / 3.72 nats a piece at step 250, 1.82 / 3.34 at step 2,000). The encoder writes
the same 8 vectors for every card: between any two cards' vectors the cosine is 1.000 in every slot,
and 0.01% of their energy differs from card to card (at 2.1 times the size of a word embedding). It
found the one message that serves the average card (the template and the likely answers) and stopped
reading the card. One card's vector exists (cram-b: 100%), but a writer starting from noise does not
find such vectors: early on, what differs between cards is noise to frozen Qwen, and a constant
message lowers the loss faster. The reworded evaluation of zip-k8 was cancelled as moot.

**o7: Qwen writes, SmolLM2 reads, with sp5.** Trained like o6: the separate speller spells every
word, only the meaning is learned, 2,500 steps from the round table. Held-out words, 2/3/4 people
93.0/92.0/88.0% (o5 with sp1: 88.7/84.3/80.3%); training words 94.7%; the old cards 99.7%;
hub_probe's new words 97.7%. When the asked word is misspelled, SmolLM2 still answers 3 of 22
(2 people) and 3 of 21 (3 people). Both directions now beat the receiver reading the card itself: on
the 300 held-out 2-person cards, SmolLM2 answers 56.3% from the text and 93.0% from Qwen's vectors;
Qwen answers 79.3% from the text and 88.7% from SmolLM2's (o6). The text condition has its one-shot
example and nothing trained; the vector channel's writer and reader are trained on this task.

**o7 and o6, asked in other words: the channels carry the facts.** The same 300 held-out 2-person
cards, every question in open_hub.REWORDED's two wordings, which no channel was trained on
(`open_hub.py --eval-only --reworded`; 600 questions a set):

| held-out words, 2 people | own wording | reworded |
|---|---|---|
| Qwen's vectors, SmolLM2 answers (o7) | 93.0% | 90.0% |
| SmolLM2's vectors, Qwen answers (o6) | 88.7% | 86.7% |
| SmolLM2 reads the card | 56.3% | 46.7% |
| Qwen reads the card | 79.3% | 80.8% |
| another card's message (o7 / o6) | | 0.7% / 0.0% |

Training-word cards, reworded: o7 91.3%, o6 94.3%. The trained question forms were not what the
channels learned to serve: rewording costs them 2-3 points, and costs SmolLM2 reading the card 10.
Both directions still beat the receiver reading the card itself. The runs' own "another card's
message" (44%, 43%) is wrong for this set: it has each card twice in a row, so half the "other"
messages are the same card's; the table scores only rows whose next card differs
(`reworded_control.py`, a scratch check). The weakest kind reworded is o6's colors (69.6%).

**pack-a: Qwen's own memory, with only the slots learning, packs nothing either.** `pack.py --ks 8`:
8 learned vectors (the same for every card) follow the card; frozen Qwen reads the card and keeps, at
those 8 positions, what its attention gathers there, in every layer; the questions see only those 8
positions and the fixed prefix (a 4-D attention mask hides the card; checked against plain reading).
Only the 8 x 896 numbers learn, from the answers alone (training-word cards, cram's six wordings),
600 steps of 16 cards, 34 minutes. On 64 held-out-word cards (24 questions each: own wording /
REWORDED's two, never trained on):

| Questions see | Own wording | Reworded |
|---|---|---|
| the card (text, same layout) | 77.5% | 77.8% |
| 8 packed slots | 1.2% | 1.3% |
| the card's last 8 positions (nothing learned) | 12.5% | 12.5% |
| the 8 slots before training | 0.2% | 0.1% |
| only the prefix (blind) | 0.2% | 0.1% |

The held-out answer loss fell to 3.68 nats by step 100 and to 3.15 by step 600, about where zip-k8
stalled (3.34), and the answers are one guess per kind of question: blue, 11, Krasnoyarsk (a training
word). Frozen Qwen does gather the card at positions after it (its last 8 positions alone answer
12.5%), but learned inputs alone cannot make it keep the facts in a form its questions find. Runs with
1 and 32 slots were dropped.

**pack-b: a trained packer packs the facts, not who has which.** `pack.py --lora 16`: the packing Qwen
gets its own low-rank adapters (rank 16 in every projection of every layer, 8.8 million numbers),
active only at the card's and the slots' positions; the reading Qwen stays frozen and reads the packet
through its own attention (500xCompressor's layout, with the reader frozen and the answers as the only
signal). 8 slots, 800 steps of 16 cards, 57 minutes. On the same 64 held-out-word cards frozen Qwen
answers 41.4% of the questions from the 8 positions (reworded 39.6%; pack-a 1.2%; text 77.5%). The
held-out answer loss fell from 1.59 at step 100 to 0.55 at step 800, still falling. Of all answers,
40.2% are right, 40.6% are the other person's value of the same kind, 5.8% misspell the right one and
12.6% are not on the card; for lucky words, 49.2% right and 49.5% the other person's. The packet holds
both people's facts (81% of answers are one of the two) but not which person has which.

**Packets compose (`pack.py --eval-only`, pack-b's packer).** Each person's sentences packed on their
own, as two agents would (the packer never saw a one-person card), 8 slots each, at the same positions:

| Questions see | Own wording | Reworded |
|---|---|---|
| only the packet of the person asked about (split own) | 93.9% | 92.3% |
| both packets (split pack) | 40.2% | 38.0% |
| the whole card's packet (pack) | 41.4% | 39.6% |
| both half-cards as text, side by side (split text) | 50.4% | 47.7% |
| the card as text (pack-a) | 77.5% | 77.8% |
| a packet of the packet (relay) | 0.2% | 0.1% |

One packet a person, read by the questions about that person, beats the card as text by 15-16 points:
binding is the whole gap, and routing by name closes it (here the routing is given: each question
sees the packet of the person it names). Packing a packet again gives nothing; the packer never
learned to read one.

**bridge-a: SmolLM2 reads Qwen's packet, half as well as Qwen does.** `bridge.py` writes pack-b's
packet into SmolLM2's memory: for each of SmolLM2's 32 layers, two linear maps from the packer's slot
states at the same relative depth of Qwen to SmolLM2's keys and values at 8 positions (18.4 million
numbers; checked: SmolLM2's own keys and values of a card, put in this way, give exactly what reading
the card gives). Only the bridge learns, from frozen SmolLM2's answers: 1,000 steps, 63 minutes. On
the 64 held-out-word cards:

| SmolLM2 answering from | original wording | reworded |
|---|---:|---:|
| pack-b's packet, through the bridge | **18.9%** | 19.3% |
| the next card's packet | 0.2% | 0.2% |
| the card as text | 51.4% | 44.4% |
| nothing | 0.0% | 0.0% |

Qwen reading the same packets: 41.4% / 39.6%. Of SmolLM2's answers through the bridge, 19.2% are
right, 18.6% the other person's, 7.4% misspelled and 54.8% not on the card. By kind, right: numbers
38.3% (Qwen from the packet 40.1%), words 33.6% (49.2%), colors 2.6% (36.7%), cities 2.3% (34.9%).

**What crosses is meaning, not spelling.** By how many pieces the answer takes in the reader's
tokenizer, right through the bridge / Qwen from the packet / SmolLM2 from the text: one piece 25.3 /
50.3 / 45.5%; two or more 1.2 / 31.9 / 46.8%; numbers (a space and two digits) 38.3 / 40.1 / 48.4%.
Wrong colors are near in meaning (darkgreen as "dark", sand as "sandstone", chocolate as "coffee");
wrong cities are the name's start (Tongchuan as "Tongch", "Tongchun") or another real city. o5 found
the same at the input layer (chestnut as cranberry), and speller.py fixed it there. Every answer of
two or more pieces here is a held-out word, and the bridge learned from training-word cards only;
the ten digits, all seen in training, cross as well as anything.

**A dictionary between the two vocabularies costs nothing.** The two tokenizers share 39,237 pieces.
One linear map (ridge regression) from Qwen's normalized embedding of a piece to SmolLM2's embedding
of the same piece, fitted on four fifths of them, takes 90.9% of the other fifth exactly to their own
piece in SmolLM2 (95.1% within the nearest five), and 94.3% of all shared pieces. It needs no text and
no training: the two embedding tables alone. (v11's dictionary was learned, for the old cards' pieces.)

**Three models, one hub (`lexicon.py`, lexicon-a).** It holds for LFM2 too, a model of another kind
(convolution layers) with a tokenizer of its own; 29,809 pieces are shared by all three (as text). A
direct dictionary between two of them translates 88.5 to 94.8% of the held-out pieces exactly. One map
per model into a hub of 512 numbers, fitted from the three embedding tables in 20 seconds (SVD, then six
rounds of fitting each map to the hub and averaging), does better for every pair, and a fourth model
would need one map into the hub, not one per partner:

| held-out pieces (5,961) to exactly their own | Q>S | Q>L | S>Q | S>L | L>Q | L>S |
|---|---:|---:|---:|---:|---:|---:|
| direct dictionary | 91.7% | 94.8% | 94.7% | 93.8% | 93.5% | 88.5% |
| through the 512-number hub | **98.4%** | **97.7%** | **98.6%** | **97.8%** | **98.2%** | **97.5%** |

The words of the three models are one vocabulary in three coordinate systems. What a shared language
still has to carry is everything above the words: who has which fact, and what follows from them.

**Qwen's working memory, read by SmolLM2 through closed-form maps (`stitch.py`).** No packing and no
training: both models read the same card as text, and for each of SmolLM2's 32 layers a ridge regression
maps Qwen's residual stream (normalized, at the best of the five depths around the same relative depth)
to SmolLM2's own keys and values there, piece by piece. Then SmolLM2 answers with its memory of the card
replaced in every layer by the mapped copy of Qwen's (forward hooks; SmolLM2's own keys and values put
back the same way give exactly its text score). 64 held-out-word cards:

| SmolLM2 answering from | original wording | reworded |
|---|---:|---:|
| the card as text | 51.0% | 44.9% |
| Qwen's memory of the card, mapped (stitch-a: fitted on 400 training-word cards, 29,444 pieces) | 17.8% | 15.9% |
| the same, fitted on 1,000 cards of drill words instead (stitch-b: 114,162 strings, 81,220 pieces) | 15.6% | 14.5% |
| another card's memory, mapped (stitch-a's maps) | 0.4% | 0.2% |

- **A linear map carries three quarters of the memory, and that is not enough.** On validation cards the
  maps predict SmolLM2's keys and values with R² 0.77 (0.90 in layer 0, 0.61 to 0.86 above), with 400
  cards as with 1,000, ridge 0.001 as 0.1. SmolLM2 reads a third of what it reads from the text.
- **It is the same loss as the bridge's:** numbers 40.9% right (text 49.0%), colors 15.9% (wrong ones
  near in meaning: cobalt as "ruby"), cities 7.8%, lucky words 1.6%.
- **More pieces in the fit do not help** (stitch-b): what is missing is not the words but what a linear
  map from one depth of Qwen cannot express. The bridges have to learn it.
- stitch-a was run by the prototype of `stitch.py` (`runs/stitch-a/prototype.py`, the same method).

**pack-c and bridge-b.** pack-c (pack-b, plus four of each card's facts asked the other way round,
`--reverse`: "Who lives in Hsinchu?") reads back at 42.6% (41.5% reworded), against pack-b's 41.4%, and
answers the reverse questions at 34.4%: the names now travel in the packet. bridge-b (`--anchor`: the
packet into SmolLM2's residual stream through that dictionary plus a learned low-rank map per layer)
scores 0% before training and 14.5% (13.3%) after, below bridge-a's 18.9%, although its held-out loss
is lower (1.47 against 2.24).

**Training the memory maps (stitch-c, stitch-ss).** From stitch-b's maps, 400 steps of Adam on
SmolLM2's answer loss (8 training-word cards a step, learning rate 0.0001, gradient norm clipped at 1;
0.0003 diverged within 100 steps), both models frozen, about 40 minutes on the CPU:

| SmolLM2 answering from | original wording | reworded |
|---|---:|---:|
| the card as text | 51.0% | 44.9% |
| Qwen's memory, trained maps (stitch-c) | **83.6%** | **82.6%** |
| its own memory, maps trained the same way (stitch-ss, the control) | 98.8% | 98.4% |
| another card's memory, trained maps (stitch-c) | 0.4% | 0.3% |

- **Training recovers what the fit could not express:** numbers 99.0% right, lucky words 87.8%, colors
  76.0%, cities 69.0% (18.2% of city answers misspelled: names the two tokenizers split differently).
- **The maps are mostly a reading adapter:** on SmolLM2's own memory they lift it from 51.0% to 98.8%.
  The model boundary costs 15 points.

**No card text on the receiver's side (stitch-d, `--positions sender`).** stitch-c's positions follow
SmolLM2's own splitting of the card, a hint at spelling. With one position per Qwen piece instead, filled
with " the" pieces whose keys and values are all replaced, stitch-c's maps give 82.8% (81.8%), and maps
fitted and trained that way from the start give **84.8% (84.3%)**; another card's memory, 0.4% (0.3%).

**The other direction (stitch-sq: `--sender S --receiver Q --positions sender`).** 24 maps from SmolLM2's
residual stream to Qwen's keys and values (5.9 million weights), fitted on 1,000 drill cards and trained
400 steps on Qwen's answers, with no card text on Qwen's side: Qwen answers **81.1% (78.9%)** from
SmolLM2's memory, against 78.1% (77.7%) from the text; another card's memory, 0.0%. Numbers 98.2% right,
lucky words 86.5%, colors 67.7%, cities 66.1% (both wordings). Memory now crosses both ways, at least as
well as the text each way. The training run's own scoring stopped at its first condition (`text S` does
not exist when Qwen reads: the text condition is named after the receiver), so two more runs scored the
trained maps: stitch-sq-textq (`text Q`; run as `runs/stitch-sq-eval`, renamed; its `own Q` check needs
the receiver's own positions and stopped there) and stitch-sq-eval (`stitched,other card`).

**Why SmolLM2 reads LFM2's writing badly (drift-fit, drift-trained, fit-to-s).** pivot.py now reports a held-out
state error (mean squared error between the written states and Qwen's own states, both divided by their root
mean square, on the 16 watch cards) at step 0 and at every evaluation, and has a `noisy Q via maps` condition
(Qwen's own states plus Gaussian noise, `--noise` variance per element). On pivot-a's two writers:

| pivot-a writer | Qwen's held-out answer loss | state error, all layers | at SmolLM2's 15 depths | SmolLM2 reads |
| --- | --- | --- | --- | --- |
| fit alone (writer.pt) | 8.52 | 0.152 | 0.160 | 40.4% / 39.4% |
| trained on Qwen's answers (writer-trained.pt) | 0.38 | 0.180 | 0.185 | 42.6% / 40.2% |

Training on Qwen's answers moved the states only a little further from Qwen's own (+16%) and changed SmolLM2's
reading by 2 points, so drift is not the problem. Qwen's own states with noise of the same size (0.185) are read
at 66.4% / 65.3%: random error of this size costs 19 points, the writer's error 42. By kind of fact (both
wordings): numbers 100% from Qwen's own states, 89.3% with noise, 19.5% (fit) and 20.3% (trained) from LFM2's
writing; Qwen itself reads LFM2's numbers at 93.0%. The cause is the pieces: LFM2 writes "23" as one piece, Qwen
and SmolLM2 as "2", "3". With `--positions sender` the message holds one state per LFM2 piece, so a number
arrives as one state; Qwen learned that layout while training, SmolLM2's maps only know one state per digit.
Words 56.2%, colors 49.2%, cities 38.3% from LFM2's writing, against 67.7%, 64.3%, 41.4% with noise.

**pivot-b: write in the common format's own pieces (`--positions pivot`).** The newcomer reads the card cut at
Qwen's piece boundaries (each Qwen piece's text through LFM2's tokenizer alone: "23" becomes "2", "3", and on
the cards checked nothing else changes), and its state at the last of its pieces inside each Qwen piece is
written for that piece: one state per Qwen piece, the layout SmolLM2's maps were trained on. Otherwise as
pivot-a (fit on 400 drill cards, 300 steps on Qwen's answers, stitch-d's maps). The fit explains 78.6% of
Qwen's states on validation cards (pivot-a: 75%); held-out state error 0.131 at step 0, 0.159 at the kept step
250 (0.136 and 0.162 at SmolLM2's depths); held-out answer loss 8.32 to 0.343.

| Reader | pivot-a (LFM2's pieces) | pivot-b (Qwen's pieces) | the card as text |
| --- | --- | --- | --- |
| Qwen | 75.0% / 73.9% | **78.9% / 79.1%** | 78.1% / 77.7% |
| SmolLM2, through stitch-d's maps | 42.6% / 40.2% | **55.5% / 56.0%** | 51.0% / 44.9% |
| Qwen, the next card's writing | 0.0% / 0.0% | 0.0% / 0.2% | |

By kind (both wordings), SmolLM2: numbers 93.2% (pivot-a 20.3%), words 53.9% (56.2%), colors 41.1% (49.2%),
cities 34.9% (38.3%); Qwen: numbers 96.9%, words 83.1%, colors 68.2%, cities 68.0%. Written in the format's own
pieces, LFM2's memory reads as well as text for Qwen and better than text for SmolLM2, a model it never trained
with. The remaining gap to Qwen's real memory (84.8%) is in words, colors and cities, below what SmolLM2 gets
from Qwen's states with noise of the same size (67.7%, 64.3%, 41.4%): the writer's errors fall where SmolLM2's
maps look. Colors fell 8 points from pivot-a (384 questions each, about 3 standard errors); not explained yet.

**Reading maps that tolerate errors (stitch-dn, pivot-b-dn).** stitch.py `--noise v`: while training, Gaussian
noise of variance v per element is added to Qwen's normalized states at each depth, which are then normalized
again (held-out losses and scores stay clean). stitch-dn starts from stitch-d's trained maps and trains 400 more
steps with v = 0.16 (about the size of the writer's error); the step-300 maps are kept (held-out answer loss
0.224; stitch-d's maps start at 0.279). LFM2 plays no part in it. pivot-b-dn scores pivot-b's writer
through them (`--writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn/maps-trained.pt`).

| SmolLM2 reads | stitch-d's maps | stitch-dn's maps |
| --- | --- | --- |
| Qwen's own states | 84.8% / 84.3% | **85.5% / 85.6%** |
| Qwen's own states plus noise | 66.4% / 65.3% (variance 0.185) | **78.1% / 77.4%** (variance 0.162) |
| LFM2's writing, in Qwen's pieces (pivot-b) | 55.5% / 56.0% | **62.1% / 59.0%** |

By kind (both wordings), LFM2's writing through stitch-dn's maps: numbers 94.5%, words 61.5%, colors 43.2%,
cities 40.9% (Qwen's own states: 99.7%, 90.4%, 82.8%, 69.5%). The noise costs nothing on clean states. The
writer's errors still cost 16 to 18 points more than noise of the same size, most of all on colors (43.2%
against 77.9% with noise).

**Control (stitch-dc, pivot-b-dc): the same 400 extra steps without noise.** Same start, batches and selection
(step-300 maps kept, held-out answer loss 0.236). Qwen's own states: **88.3% / 87.7%** (numbers 99.5%, words
93.5%, colors 87.8%, cities 70.8%), the best clean score so far. With noise (variance 0.162): 68.6% / 69.2%.
LFM2's writing: 55.9% / 55.8%, no better than stitch-d's maps (55.5% / 56.0%). So longer training sharpens the
reading of Qwen's own memory but not of anyone else's writing; the noise trades about 3 points on clean memory
(85.5% against 88.3%) for 6 points on LFM2's writing (62.1% against 55.9%) and 9 points on noisy memory.

**More noise (stitch-dn4, pivot-b-dn4).** stitch-dn's recipe with variance 0.4, 2.5 times the writer's error.
No step beat the starting maps on held-out answer loss (0.279; the best, 0.287, at step 400), and a bug, fixed
afterwards in stitch.py and pivot.py, then kept and saved the last maps while reporting step 0. So the scores
below are the step-400 maps' (their results.json and maps-trained.pt are relabelled, with a note).

| SmolLM2 reads | no noise (stitch-dc) | variance 0.16 (stitch-dn) | variance 0.4 (stitch-dn4) |
| --- | --- | --- | --- |
| Qwen's own states | 88.3% / 87.7% | 85.5% / 85.6% | 85.4% / 85.3% |
| Qwen's own states plus noise (variance 0.162) | 68.6% / 69.2% | 78.1% / 77.4% | 79.7% / 78.3% |
| LFM2's writing (pivot-b's writer) | 55.9% / 55.8% | **62.1% / 59.0%** | 59.0% / 57.4% |

By kind (both wordings), LFM2's writing through stitch-dn4's maps: numbers 93.5%, words 61.7%, colors 41.4%,
cities 35.2% (stitch-dn's: 94.5%, 61.5%, 43.2%, 40.9%). On the same 1,536 answers, stitch-dn's maps beat
stitch-dn4's on LFM2's writing by 2.1 points, but by card the 95% interval is -0.6 to 4.8 (the first version of this
entry gave a standard error of 0.9, treating the 24 questions on a card as independent). Noise about as large as the
writer's error did best of the three doses; its lead over 0.4 is not solid.

**A writer held near Qwen's own states (pivot-c).** pivot.py `--state-weight 5`: while training, the writer's
loss adds 5 times the mean squared error between its states and Qwen's own (normalized) states at the same
pieces, over all 24 layers, on the training cards. Otherwise pivot-b's recipe (same fit, 300 steps); the
step-250 writer is kept (held-out answer loss 0.330; pivot-b's 0.343). SmolLM2 reads through stitch-dn's maps.

| | pivot-b | pivot-c (state weight 5) |
| --- | --- | --- |
| held-out state error, all layers (the fit: 0.131) | 0.159 | **0.140** |
| held-out state error, SmolLM2's depths (the fit: 0.136) | 0.162 | **0.145** |
| Qwen reads it | 78.9% / 79.1% | 78.7% / 79.0% |
| Qwen reads the next card's (control) | 0.0% / 0.2% | 0.0% / 0.1% |
| SmolLM2 reads it, stitch-dn's maps | 62.1% / 59.0% | 62.1% / 59.8% |

By kind (both wordings), SmolLM2: numbers 94.0%, words 64.1%, colors 43.0%, cities 41.1%; Qwen: numbers
97.1%, words 82.6%, colors 66.4%, cities 69.5%. The state loss removes most of the drift that answer training
adds (0.145 against 0.162 at SmolLM2's depths) at no cost to Qwen, and SmolLM2 reads it the same (0.5 points
better, 95% interval by card -0.6 to 1.6). The size of the writer's error is not what SmolLM2 trips
on; where it falls is (next).

**Which errors matter (view-b, view-fit).** At each layer Qwen reads a written state only through its input norm
and its key and value projections: 2 x 128 of its 896 directions, "Qwen's view". Answer training sees nothing
else. pivot.py's conditions `error inside Qwen's view` and `error outside Qwen's view` split the writer's error
(written minus Qwen's own state) at each depth with the orthogonal projector onto those 256 directions, and give
SmolLM2 Qwen's own states plus one part, through stitch-dn's maps. view-b splits pivot-b's trained writer;
view-fit its closed-form fit before any answer training (`--writer runs/pivot-b/writer.pt`).

| SmolLM2 reads | trained writer (view-b) | fit alone (view-fit) |
| --- | --- | --- |
| Qwen's own states (stitch-dn) | 85.5% / 85.6% | 85.5% / 85.6% |
| ... plus the error outside Qwen's view | 83.6% / 83.4% | 83.6% / 83.0% |
| ... plus the error inside Qwen's view | **70.5% / 70.2%** | **71.9% / 71.5%** |
| the written states, whole | 62.1% / 59.0% (pivot-b-dn) | 60.7% / 57.9% |
| share of the squared error inside Qwen's view | 34% | 25% |

| both wordings | numbers | words | colors | cities |
| --- | ---: | ---: | ---: | ---: |
| Qwen's own states | 99.7% | 90.4% | 82.8% | 69.5% |
| trained writer, error outside | 99.0% | 87.5% | 78.9% | 68.5% |
| trained writer, error inside | 97.4% | 71.9% | 62.5% | 49.5% |
| fit alone, error outside | 98.7% | 87.5% | 79.2% | 67.4% |
| fit alone, error inside | 97.1% | 73.2% | 65.4% | 50.8% |
| fit alone, whole | 91.7% | 60.7% | 43.8% | 39.3% |

The errors that cost SmolLM2 are in the directions attention reads: 15.3 points (95% interval by card 12.2 to
18.3) against 2.1 (-0.3 to 4.6) for the errors outside Qwen's view, although SmolLM2's maps take in all 896 directions and two
thirds of the squared error lies outside (71% of the directions). Together they cost more than their sum (26
points on the same questions). And the fit alone, never trained on anyone's answers, reads for SmolLM2 about as
well as the trained writer (1.2 points less, 95% interval by card -1.5 to 3.8), while Qwen itself gets 29.3% from it,
against 78.9% after training (self-fit below; this entry first said Qwen "cannot read it at all", inferred from a
held-out answer loss of 8.32). So answer training teaches the writer what Qwen in
particular needs, inside Qwen's view, where it adds error (25% to 34% of it), and no clearer content; for a third
reader the content is already in the closed-form fit. A linear fit is least-squares optimal in every direction at
once, so weighting it toward Qwen's view changes nothing: smaller errors there need a richer writer. And a reader
that tolerates errors reads what the reader the format came from cannot: Qwen may need such maps too (self-fit).

Correction: this notebook first said the fit alone reads worst. That was pivot-a's fit, in LFM2's own pieces
(40.4% through stitch-d's maps, numbers 19.5%); written in Qwen's pieces it does not.

**Qwen reads its own format through tolerant maps (stitch-qq, self-fit).** stitch-qq: stitch.py `--sender Q
--receiver Q` with noise 0.16, so Qwen reads its own memory of a card through maps to its own keys and values that got
the same training as SmolLM2's. Clean: 99.4% / 99.1% (its text, untrained: 78.1% / 77.7%), Qwen's counterpart of
stitch-ss's 98.8%. self-fit (`--self-maps`): LFM2's fit alone, no answer training, read by Qwen through its own
projections 29.3% / 28.1%, through stitch-qq's maps 54.7% / 54.5% (26.0 points more, by card 22.0 to 30.0). So a
newcomer that only fits in closed form is readable by both through tolerant maps (Qwen 54.7%, SmolLM2 60.7%), but
below untrained text for Qwen, and far below an equally trained text reader for both. The answer-trained writer goes
the other way: 68.4% / 66.9% through stitch-qq's maps (self-b), against 78.9% / 79.1% through the projections it was
trained on. What answer training adds is fitted to Qwen's own projections.

**A devil's advocate (22 December).** One agent reviewed everything above with the task of proving us wrong; its
main points were recomputed from the runs' files, and the papers it named were read. What fell:
- The text baseline is untrained, the maps are trained on this kind of question. With the same training each model
  reads its own memory of the card at 98.8% (SmolLM2) and 99.4% (Qwen): text beats another model's memory by 10 to 18
  points on cards.
- "A reader it never met does better than with text" holds only with the numbers, and all 90 numbers are in the
  training cards. Without number questions (own wording): text 48.7%; LFM2's writing 42.7% through stitch-d's maps
  (6.0 points less, by card 0.2 to 11.8) and 51.0% through stitch-dn's (2.3 more, -3.3 to 8.0). Qwen's memory: 79.7%
  (stitch-d) and 84.4% (stitch-dc), so that gain is not from the numbers.
- 57 of handoff-a's 64 notes were cut at the 120-piece limit.
- Close work from August to December 2026 has a blind reader, other model families and closed-form newcomers:
  PreLat (2612.02983), Universal Neuralese (2612.08683), KV-Lingo (2609.32610), HeteroFold (2609.32259), XKV
  (2608.20617). LatentCommBench (2612.03355), already in notes/literature.md, finds no latent method ahead of text on
  average.
What held: no held-out word leaks, the filler positions leak nothing, reruns and hooks are exact, the noise gain (4.2
points, by card 1.3 to 7.1), the split by Qwen's view (13.2, 9.7 to 16.6), and Qwen's memory over untrained text on
unseen words (31.0, 26.6 to 35.4). The paper got a list of corrections.

**Real text, first test (real.py, real-a).** 96 paragraphs of SQuAD 2.0's 35 dev articles (at most 1,000 characters),
404 questions with short answers; right when the answer contains one of SQuAD's accepted answers. SmolLM2 answers,
except where noted; GPU, bfloat16; times are medians per paragraph until SmolLM2 is ready for questions.

| what SmolLM2 gets | right | F1 | time |
| --- | ---: | ---: | ---: |
| nothing ("No text is available.") | 5.2% | 8.2 | |
| the paragraph as text (untrained) | 38.1% | 40.8 | 112 ms |
| a note by Qwen, at most 120 pieces | 13.6% | 15.2 | 2,680 ms |
| Qwen's memory through stitch-dc's maps | 5.4% | 9.1 | 235 ms |
| Qwen's memory through stitch-dn's maps | 5.9% | 9.0 | 184 ms |
| another article's paragraph, stitch-dn's maps | 3.0% | 5.9 | 182 ms |
| (Qwen reads the paragraph and answers) | 78.0% | 78.0 | 114 ms |

Maps trained on cards carry nothing on real text. The notes keep 30% of the accepted answers. Qwen answering itself is
twice as good as SmolLM2 reading the text, so "ask the model that read it" is a rival no card test showed, and the
stronger model should be the one that answers. Next: maps fitted on 1,500 and trained on SQuAD's train paragraphs, both
ways, each next to the equally trained text reader (real-sq, real-qq, real-qs, real-ss).

**Real text, trained maps (real-qs, real-qq).** Maps fitted on 1,500 of SQuAD's train paragraphs, then trained 1,000 steps on
the reader's answers to the train questions (batch 8, no noise). Same 404 questions about articles never trained on, float32;
95% intervals resample whole articles.

| who answers, from what | right | 95% | F1 |
| --- | ---: | ---: | ---: |
| SmolLM2, nothing | 5.7% | 3 to 8 | 8.5 |
| SmolLM2, the text (untrained) | 38.1% | 33 to 44 | 40.4 |
| SmolLM2, Qwen's memory, maps only fitted | 10.1% | | 12.8 |
| **SmolLM2, Qwen's memory, maps trained** | **60.4%** | 56 to 65 | 69.1 |
| SmolLM2, another article's memory | 4.7% | 2 to 8 | 6.1 |
| Qwen, the text (untrained) | 78.0% | 74 to 82 | 78.0 |
| Qwen, its own memory, maps only fitted | 77.2% | | 77.4 |
| Qwen, its own memory, maps trained | 83.7% | 79 to 88 | 86.6 |

- **The memories carry real text**: 22 points (16 to 28) above SmolLM2 reading the text itself, 56 above another article's
  memory. The held-out loss was still falling at the last step (0.643 at 800, 0.631 at 1,000).
- **Between models the fit is not enough** (10%); within one model it is (77%). On cards the fit alone gave 17.8%.
- **What gets lost:** where Qwen's own memory gives the right answer, SmolLM2 finds it 67% of the time. One-word answers 71%,
  four words or more 41%. Many misses are near: "New Porthill" for New Rochelle, "humidity" for high humidity.
- **The fair opponent wins (real-ss):** SmolLM2's own memory, with the same training, gives **80.7%** (F1 84.7; only fitted:
  37.4%). Qwen's memory gets 60.4%, 20 points less. So the lead over the untrained text reader (38.1%) is training, not Qwen, as
  on the cards. What holds: a model that never saw the text answers 60% from another's memory, against 5% from a wrong one.

**A memory is handed over in 10 ms (`memory.py`).** The reader need not compute anything: every layer's keys and values are
given, so the maps' output goes straight into its working memory, keys turned to their positions. Against pushing filler
pieces through the reader (real.py) the keys and values agree to 0.00006 and the next piece's probabilities to 0.000002. On the
GPU, median of 24 paragraphs: Qwen reads the text 112 ms, takes over a memory of it 10 ms, once the sender has read it.

**Votes: the rival that hands nothing over (`vote.py`).** Each reader keeps its own source. For each next *byte* of the answer it
gives probabilities with its source and with none; a rule makes one choice for the team. Bytes, because the models cut text
into different pieces; the byte probabilities are exact (sums over every spelling above 0.1%; the 839 predictions checked for
Qwen and LFM2 agree with plain runs to 0.00001). Prompt and rule were chosen on 190 practice questions from other articles:

- three examples of different kinds instead of real.py's one: LFM2 47.9 to 52.6%, SmolLM2 39.5 to 47.4%, Qwen 68.4 and 67.9%.
- the rule *trust*: each reader counts by how much more likely its source makes the question, then the answer so far, than no
  source does. Averages, a product and the devil's advocate's rule (count by how far the source moved the reader) did worse.

Two sources on different topics, Qwen reading one and LFM2 the other, both ways round (vote-mixed; 404 questions, 808 answers):

| | right | names the source |
| --- | ---: | ---: |
| the right reader alone (Qwen 79.2, LFM2 54.2) | 66.7% | |
| **vote, trust** | **66.8%** | 99.9% |
| vote, average | 58.7% | 99.0% |
| vote, evidence (Bayes) | 60.1% | 97.9% |
| vote, by effect of the source | 58.5% | 99.3% |
| everyone answers, the surest wins | 60.4% | 80.8% |
| ask the reader whose source best explains the question | 66.7% | 99.9% |
| keywords pick the reader | 66.5% | 99.6% |
| Qwen reads both texts | 75.9% | |
| Qwen behind its two memories (real-qq's maps, trained on one at a time) | **79.8%** | |

- **A vote is worth what picking the right reader is worth, and no more.** The average mixes answers: 39% of its answers are
  neither reader's ("The most distinctive feature of ctenophora is the tentacles" starts as one reader's and ends as the other's).
- **Picking needs no vote:** each reader's surprise at the question names the source in 999 of 1,000 cases, keywords in 996.
- **Several memories at once work without training for it:** 4.0 points (0.9 to 6.9) above reading both texts, though only the
  memory route has trained parts.

Two sources on one topic (vote-same: each scored paragraph next to another one of its own article):

| | right | names the source |
| --- | ---: | ---: |
| the right reader alone | 66.7% | |
| vote, trust | 65.2% | 96.5% |
| ask the reader whose source best explains the question | 64.4% | 96.3% |
| keywords | 65.2% | 96.5% |
| the surest wins | 57.7% | 74.3% |
| vote, average | 56.6% | 93.7% |
| Qwen reads both texts | 75.0% | |
| Qwen behind its two memories | **79.0%** (+4.0, 0.6 to 7.3) | |

**Questions with two sources (`two.py`, HotpotQA).** 300 dev questions of the "bridge" kind ("Where was the author of A born?"),
each with its two paragraphs; chat prompts with four examples; prompts and rules chosen on other questions. Qwen gets 3.0% with no
source. Comparisons ("Who was born first?") are left out: on practice questions Qwen is at chance even with both texts (47%).

| | two Qwens, one paragraph each | Qwen and LFM2 |
| --- | ---: | ---: |
| one model with one paragraph, on average | 37.5% | 34.3% |
| one Qwen reads both texts | 51.3% | |
| Qwen behind two memories (its own, real-qq's maps) | 49.0% | |
| **both answer alone, the surest wins** | **52.3%** | 40.8% |
| vote, average | 48.0% | 43.2% |
| vote, trust by the answer only | 50.0% | |
| vote, evidence | 42.0% | 43.5% |
| vote, trust by question and answer (the best rule above) | 27.0% | 26.3% |

- **Two memories are as good as two texts** (-2.3, -6.7 to 1.7), with maps that only ever saw one paragraph at a time.
- **The dumbest rule is as good as everything else.** Two equal readers who share nothing, the surer one answering, match one
  model that reads both texts. That says more about the questions than about the rule:
- **These questions do not need both sources.** In 229 of the 300 only one paragraph holds the answer. Qwen gets 51.5% of those
  from that paragraph alone, 41.5% from both (2.6% from the other). The second text only distracts. HotpotQA is known for such
  shortcuts; as a test of two sources meeting, these scores are worth nothing.
- **Trust turns against us:** the reader that recognises the question is often the one without the answer.
- **Letters can join two sources.** Asked for a line of facts first, Qwen (one paragraph) and LFM2 (the other) wrote together, by
  average vote: "The Cinematic Orchestra was signed to Ninja Tune in London." Neither had both halves. On the score it does not
  pay (two-ql-facts, 150 of the questions: 41.0% with the line first, 45.3% without; two notes, Qwen answering 38.3%).

**Both sources needed by construction (two-people-qq, -ql).** One source says what each of three people does, the other where each
lives; 200 questions such as "In which city does the pilot live?". "Right if it named someone" leaves out answers that name none
of the three values: guessing gives 33%.

| | right | another person's value | right if it named someone |
| --- | ---: | ---: | ---: |
| Qwen reads both texts | **47.0%** | 42% | 53% |
| Qwen behind its own two memories | 29.0% | 52% | 36% |
| Qwen behind SmolLM2's two memories (real-sq's maps) | 30.0% | 62% | 33% |
| two Qwens vote, average | 9.0% | 21% | 30% |
| the surest wins | 13.5% | | |
| two Qwens first write a line of facts by vote, then vote | 36.5% | 34% | 51% |
| each writes a note, Qwen answers from both | 44.5% | 44% | 50% |

- **Votes fail here, as the devil's advocate predicted:** facts that never meet in one place cannot be combined.
- **Two memories fail too.** Qwen names the right kind of value but picks among the three people at random. The memories are both
  there; the link between them is not. Open: does a memory lose who has what, or only the second step? (One-step questions on the
  same memories would tell.)
- **Words let facts meet:** a jointly written line or two notes do about as well as reading both texts. Even that is weak (47%):
  two steps in one go are hard for models this small.

**The other direction on real text: SmolLM2 reads, Qwen answers (real-sq).** 1,000 steps in all (200 before a crash), the sender in
bfloat16; same 404 questions.

| Qwen answers from | right | F1 | handoff |
| --- | ---: | ---: | ---: |
| nothing | 6.7% | 11.9 | |
| the text (untrained) | 77.5% | 77.7 | 97 ms |
| **SmolLM2's memory** | **61.4%** | 67.9 | 170 ms, SmolLM2's reading included |
| a note by SmolLM2 | 51.2% | 53.8 | 2,207 ms |
| the memory of another article / another paragraph of the same one | 5.2% / 4.0% | | |
| (SmolLM2 answers itself, same prompt) | 38.1% | 40.8 | |
| (Qwen's own memory, same training: real-qq) | 83.7% | 86.6 | |

Against the bars set for the milestone: 79% of the full-text score (bar 85%: missed), 10.2 points above notes (bar 10: just met),
13 times faster than a note (bar 10: met). Asking the model that read the text is no rival in this direction: SmolLM2 gets 38%
itself, Qwen 61% from its memory. The held-out loss was still falling at the end (0.707 at 600, 0.681 at 800).

**LFM2 reads, Qwen answers (real-lq, real-lq-eval).** Fitted on 1,500 paragraphs, 1,000 steps: 52.5% (F1 61.7; another article's
memory 5.4%, another paragraph of the same one 3.7%). SmolLM2's memory gives Qwen 61.4%.

**Who has what (two-people-one).** The two lists of the test above, asked in one step ("In which city does Boris live?", "What is the
job of Rosa?"), 200 questions, guessing 33%: Qwen 92.0% from both texts, 71.5% behind its own two memories, 57.5% behind SmolLM2's,
57.5% behind LFM2's. So memories already lose who has what in one step; two steps cannot work on top of that. The maps have only
ever seen one Wikipedia paragraph at a time. (Two Qwens voting, one list each: 99.5%. The one that has the name settles it.)

**Ten sources on one topic (vote-ten, vote-ten-pick).** Each scored paragraph among nine others of its own article.

| 404 questions | right | names the source |
| --- | ---: | ---: |
| the right reader alone (ten Qwens, one paragraph each) | 79.2% | |
| vote, trust | **77.0%** | 96.0% |
| ask the reader whose source best explains the question | 76.2% | 95.5% |
| keywords pick the reader | 73.0% | 88.6% |
| one Qwen reads all ten paragraphs | 57.4% | |
| the surest wins | 55.9% | 60.4% |
| Qwen behind its ten memories at once | 49.0% | |
| vote, average | 14.9% | |

| the first 85 of them (stopped to free the GPU) | right | names the source |
| --- | ---: | ---: |
| one Qwen reads all ten paragraphs | 52.9% | |
| Qwen behind all ten of SmolLM2's memories at once | 9.4% | |
| **Qwen picks one of SmolLM2's ten memories, then answers** | **63.5%** (54 to 73) | 90.6% |
| the same with LFM2's memories / its own | 47.1% / 67.1% | 82.4 / 81.2% |
| the same with the ten paragraphs as text | 78.8% | 94.1% |

- **Many sources are where sharing one number pays:** each reader reports how much more likely its source makes the question than no
  source does, and the best one answers. That beats one model reading everything by 20 points, and names the source.
- **Memories should be kept apart, too.** Side by side they drown each other (9%); picked by the same number, SmolLM2's memories
  give Qwen more than reading all ten texts itself (+10.6, 0.0 to 21.5). The same choice among texts stays ahead.

**Second round (real-sq2, real-lq2, real-qq2).** `real.py --mix 4,2,2`: per step four paragraphs, two pairs of paragraphs as two
memories side by side, two drills (`drills.py`: made-up people or studies, two or three kinds of facts each, over one to three
memories, asked in both directions; the test's names, cities, jobs and sentences are left out). At a learning rate of 0.0001 Qwen's own
maps blew up after 50 steps (loss 0.35 to 8.3); now 0.00005, and a jump of the loss sends the maps back to their last good state.
SmolLM2 to Qwen after 1,000 steps: **65.6%** on SQuAD (was 61.4%; 84.6% of what Qwen gets from the text), held-out drills 1.01 to 0.42.
But one-step questions on the two lists stay at 58.5% (was 57.5%): the drills were not what was missing. LFM2 to Qwen: **55.2%** (was
52.5%). Qwen's own memories: 83.9% (was 83.7%), so that is about the ceiling for this kind of map and training.

**Two memories clash in how they number their entries (people-one-exact, clash.py).** Behind only one memory at a time, Qwen knows who
has what; behind two it does not. Same 200 one-step questions, no difference but the arrangement:

| Qwen answers from | both side by side | the one it picks |
| --- | ---: | ---: |
| its own exact memories (maps only fitted: next to its true keys and values) | 68.5% | **99.5%** |
| SmolLM2's memories (real-sq2) | 58.5% | **91.5%** |
| LFM2's memories (real-lq) | 57.5% | 73.0% |

Each list has its own order. Split by whether the person asked about stands at the same place in both lists:

| side by side | same place (70) | another place (130) | wrong answers that are the entry at the person's place in the other list |
| --- | ---: | ---: | ---: |
| Qwen's own memories | 97% | 53% | 58 of 61 |
| SmolLM2's | 90% | 42% | 56 of 70 |
| LFM2's | 86% | 42% | 45 of 65 |
| Qwen reads both lists as one text | 100% | 88% | 16 of 16 |

- **The models find who has what by entry number,** as known within one model ("ordering ID", https://arxiv.org/abs/2409.05448; binding
  IDs, https://arxiv.org/abs/2310.17191). Two texts read separately both start at 1, so Boris (second in one list) gets the city of the
  second entry in the other.
- **The numbers cross between model families:** through linear maps trained on other text, Qwen reads SmolLM2's and LFM2's entry
  numbers as its own. Separately read caches are known to lose accuracy side by side (KVLink, https://arxiv.org/abs/2502.16002; APE,
  https://arxiv.org/abs/2502.05431); we found no one who puts it down to this clash (two searches).
- **Counting on does not repair it:** with a few throwaway entries read before the second text, Qwen's own memories reach 77.5%,
  SmolLM2's 63.5%, LFM2's 55.5%. The numbering seems to start again with each list.

**One small question at a time (people-two-plan).** So keep memories apart and never need two at once. Qwen, with no source at hand,
splits the question (four examples, first try, not tuned), and each small question is answered behind the one memory that makes it most
likely: "Who is the judge?" Frank. "Where does Frank live?" Lima. 200 questions that need both sources; guessing is 33%:

| Qwen answers from | in one go | step by step | step by step, sources apart |
| --- | ---: | ---: | ---: |
| both texts | 47.0% | 60.5% | **73.5%** |
| its own memories | 24.5% | 45.0% | 68.5% |
| **SmolLM2's memories** | 28.5% | 36.5% | **60.0%** |
| LFM2's memories | 23.5% | 36.0% | 41.5% |

- **Without having seen a text, Qwen beats itself reading both texts in one go:** +13.0 (3.0 to 23.0). Handled the same way, texts stay
  ahead of SmolLM2's memories (-13.5, -20.5 to -6.5).
- LFM2's memories blur names ("Frank Jonas", "Samantha" for Simon), which breaks the second step.

**Again on fresh people (people-two-final).** 400 new questions (seed 1), the second-round maps, nothing else changed. It holds:

| Qwen answers from | in one go | step by step | step by step, sources apart |
| --- | ---: | ---: | ---: |
| both texts | 49.0% | 64.5% | **78.2%** |
| its own memories (real-qq2) | 33.0% | 58.0% | 54.5% |
| **SmolLM2's memories** (real-sq2) | 29.5% | 47.8% | **65.5%** |
| LFM2's memories (real-lq2) | 25.8% | 40.5% | 45.0% |

SmolLM2's memories, apart and step by step, against both texts in one go: +16.5 (10.2 to 23.0).

**On real questions splitting hurts (hotpot-plan).** The same recipe on HotpotQA's 300 bridge questions, most of which one paragraph
answers: both texts 51.3% in one go, 40.3% step by step (-11.0, -17.0 to -5.0), 33.0% with the texts apart; SmolLM2's memories 32.3%,
27.0% and 25.0%. The question already names what to look for ("What English campaigner did Angela Down portray?"), so the first small
question finds the answer and the second one leaves it: of 66 answers that were right after step 1, 35 were wrong after step 2. Picking
one memory by the question fails here too (16.7%, against 23.3% for either one at random): the paragraph that explains the question best
is the one it starts from, not the one it ends at. *Dead end:* "does it need both?" cannot be read off how much better both sources
together explain the question than the better one alone. The median is 6.8 nats on the made-up questions, which all need both, and 7.0 on
these.

**A mixed team needs a zero point per reader (vote-ten-team, vote-level).** Ten sources on one topic again, 404 questions; now SmolLM2 and
LFM2 read five each, both ways round, and every memory gives its own score and answer (`--only-memory`). A memory is picked by how likely
question and answer are together behind it, against no source (`vote.choose`; with the question alone it is 0.7 points less).

| Ten sources, Qwen answers | right | names the source |
| --- | ---: | ---: |
| from the text it picks (ten readings) | 76.5% | 94.3% |
| from the text that shares the rarest words with the question (one reading) | 73.0% | 88.6% |
| from all ten texts at once | 57.4% | |
| from the one it picks of SmolLM2's memories | 58.9% | 87.6% |
| from the one it picks of LFM2's memories | 47.8% | 82.7% |
| from the one it picks of the team's memories, scores as they are | 42.7% | 59.9% |
| from the one it picks of the team's memories, each reader's zero point taken off | **53.5%** | 84.0% |
| from all ten memories at once (SmolLM2's, LFM2's, the team's) | 15.6, 11.4, 13.9% | |

- **Why the mixed team failed at first:** any memory disturbs Qwen's reading of the question, and LFM2's do it more. Behind an unrelated
  memory of SmolLM2's the question loses 10 nats on average, behind one of LFM2's 29; the *right* LFM2 memory still loses 10. So
  SmolLM2's wrong memories beat LFM2's right ones. One number per reader repairs it: +10.8 (8.4 to 13.2). It carries over: measured on
  training articles it is -10.5 and -29.7, on the test -10.2 and -29.4. Search engines that merge lists from several collections have the
  same problem.
- **The first 85 questions had flattered us** (63.5% from SmolLM2's memories against 52.9% for all ten texts at once). On all 404:
  58.9% against 57.4%, no difference (+1.5, -4.7 to 8.0).
- **The plain rival wins.** Finding the paragraph by its rarest words and letting Qwen read that one text gives 73.0%, 14 points more than
  the best memories (8.8 to 19.1), and one reading takes about as long as taking over ten memories. Where the text is at hand and short,
  memories are not worth it yet.

**A practice review of real studies (`review.py`, review-practice).** The whole of step 3 on a topic of our own before the real one: ten
openly licensed trials of creatine, thinking and sleep (`data/practice/make.py`), SmolLM2 and LFM2 read five abstracts each, and Qwen
answers 50 questions written before any model had seen one.

| Qwen answers from | right | names the source |
| --- | ---: | ---: |
| the section it picks, as text | 78% | 94% |
| all ten abstracts as one text | 50% | |
| the section it picks, as memory | **38%** | 86% |
| the section it picks, as its reader's note | 34% | 86% |
| all memories at once; all notes at once; nothing | 8%; 16%; 2% | |

Finding the right study works, reading the details out of it does not: 48% on SmolLM2's five studies, 28% on LFM2's.
- **Numbers and terms blur:** 123 participants become "133", twenty-nine "Twenty-five", the PFC the "PNF". The maps have only ever seen
  Wikipedia and its questions.
- **The wrong section of the right study:** every section carries the study's title, so all of them seem to fit. With one memory per whole
  study (review-practice-whole) it is 46% from memories and 84% from texts.

**The same with SmolLM2 reading all ten (review-practice-s, review-practice-s-whole).** Sections: 42% right, 84% name the study. One memory
per whole study: 50% and 78%. So LFM2 as the second reader costs 4 points either way. From here on number words count as digits
("Twenty-nine" is 29).

**Wider maps: read four depths of the sender instead of one (`real.py --wide 1,near-5,near,near+5`; real-sq3-fit, real-sq3).** Each map
now sees the sender near its input, a little before, at and a little after its own depth, side by side. In closed form that explains 76%
of Qwen's keys and values (one depth: 71%; LFM2: 73%, was 70%). After the same 1,000 steps on SQuAD:

| SmolLM2's memory, Qwen answers | one depth (real-sq) | four depths (real-sq3) |
| --- | ---: | ---: |
| SQuAD, 404 questions | 61.4% | **64.4%** (+3.0, -1.2 to 7.1; exact +5.0, 1.2 to 8.7) |
| practice review, whole studies, right | 50% (real-sq2) | 54% |
| practice review, names the study | 78% (real-sq2) | 90% |

LFM2 gains less (real-lq3; closed form also on 1,000 passages of abstracts, then 1,000 steps on SQuAD and the practice by rules described below):
56.7% on SQuAD after 55.2% (+1.5, -3.4 to 6.3).

**Training without the reader's work on the text (`direct_loss`).** Whole abstracts did not fit into training. Now the memory is written
straight into Qwen's cache and only the questions run through Qwen, four at a time, in a few fixed array sizes (every new size costs
GPU memory for as long as the process lives). Same loss to six digits, gradients within 0.001%, less than half the memory and time.

**Practice on study abstracts taught an exam, not the studies (real-sq5, numbers-sq, review-practice-sq5).** 9,720 passages of open
abstracts (`data/abstracts/fetch.py`; creatine left out, 200 abstracts never trained on), with questions made by rules (`gaps.py`: fill
the gap, what comes next, how many, which dose), next to SQuAD: 1,000 more steps from real-sq3. By its own measures it was the best run
so far: the loss on held-out abstracts fell from 2.75 to 0.42.

| SmolLM2's memory, Qwen answers | before (real-sq3) | after (real-sq5) | from the text |
| --- | ---: | ---: | ---: |
| questions by the same rules on held-out abstracts: how many, how much, how long (172) | 74.4% | **93.6%** | 80.2% |
| SQuAD, people's questions (404) | 64.4% | 67.8% (+3.5, 0.0 to 7.0) | 77.5% |
| practice review, people's questions about studies (50) | 54% | 48% | 84% |
| ... names the study | 90% | 80% | 96% |
| ... behind the right study | 56% | 56% | |

- **Better than the text is the warning sign.** On questions by the same rules the memory beats the text itself. The maps learned what the
  rules want. On people's questions about studies nothing is gained.
- **What it did learn:** numbers. In the review's table all nine numbers of participants are right (123, thirty, "Twenty-one"), and SQuAD's
  answers with digits went from 71% to 76%.
- **What it broke:** answers became snippets, as in the gap questions ("strength" for strength training, "using the", "5 mg"), and the
  memories hardly explain whole questions any more, which is what picks the right study.

**How far is the memory from the text? (`asks.py`, echo-start-sq3, echo-start-sq5)** A measure that no exam of ours can flatter: Qwen
writes its own questions about a study it has in front of it ("How many women participated in the trial?"), answers them, is asked the
questions of three other studies on a similar topic, and goes on word for word from random places. At every piece of question and answer
its bets on the next piece are kept (the 32 likeliest and the rest). Then the same behind the memory: how far are the bets apart, in
nats per piece? On 32 held-out abstracts:

| maps | its own questions | its own answers | others' questions | its answers to them | the text, word for word |
| --- | ---: | ---: | ---: | ---: | ---: |
| real-sq3, before the practice by rules | 0.53 | 1.23 | 0.48 | 0.88 | 1.40 |
| real-sq5, after it | 1.29 | 2.04 | 1.20 | 2.72 | 2.11 |

The practice that looked like the best run so far had doubled the distance to the text.

**So let the reader set its own exam (`real.py --echo`; real-sq6).** Behind the memory Qwen has to spread its bets as it does behind the
text, whatever it is asked: own questions, others' questions, going on word for word. No person writes a question or an answer, so any
text will do; 640 abstracts here, next to SQuAD's paragraphs and answers as before. The idea is not ours: Cartridges
(https://arxiv.org/abs/2506.06266) trains a small cache for one document this way; here the same signal trains maps for any document.

Started from real-sq3 (not from real-sq5, which was twice as far from the text), with one more look at the sender for every map (next entry), 1,000
steps. The distance on held-out abstracts fell from 1.87 to 0.49 nats per piece, though not steadily: 0.70 after 100 steps, 0.97 after 700, down again as
the learning rate fell.

| SmolLM2's memory, Qwen answers people's questions | real-sq3 | real-sq5, rules | **real-sq6, its own exam** | from the text |
| --- | ---: | ---: | ---: | ---: |
| practice review, whole studies (50) | 54% | 48% | **64%** | 84% |
| ... behind the right study, whichever it picks | 56% | 56% | **70%** | |
| ... names the study | 90% | 80% | 86% | 96% |
| ... the table's cells (49) | | 25 | **38** | |
| experts' questions about 60 COVID papers, one passage each (312, covid-dev) | 34.3% | 32.4% | **39.1%** | 57.1% |
| SQuAD (404) | 64.4% | 67.8% | 64.4% (+0.0, -4.2 to 3.6 against real-sq3) | 77.5% |

- **This time people's questions about studies gained:** +10 against real-sq3 (0 to 20, resampling studies; 9 won, 4 lost), +16 against real-sq5 (6 to 26). On the
  experts' questions (COVID-QA, asked by biomedical experts; its other 62 papers are kept for the end) +4.8 against real-sq3 (0.7 to 9.3, resampling papers), +6.7
  against real-sq5 (2.4 to 10.7). No question of ours, no answer key, no person's label was in that half of the training.
- **How strict is the grading?** "BRIL" fails where "bonerestricted IFITM-like (BRIL) protein" is accepted, "Wuhan, China" where "Wuhan, Hubei Province, China" is. So every
  rejected answer (430 different ones from the text, real-sq3 and real-sq6) was read once more by Claude, shuffled, without its source (79 of real-sq6's had been seen with
  it before), and accepted if it means the same (`runs/covid-dev/by-meaning.json` has the rule): text 73.4%, real-sq6 55.4%, real-sq3 51.0%. The gain shrinks into the noise (+4.5, -1.0 to 10.3), the
  distance to the text does not (-17.9, -23.1 to -12.8). Either way the memory reaches about three quarters of the text, as in the practice review.
- **Six reviews of ten papers each (review-covid-sq6, `data/covid/dev`, 132 questions):** Qwen picks the right paper from the memories 93.2% of the time (texts: 94.7%, keywords:
  97.0%), and answers 36.4% (texts it picks 56.1%, keywords and that text 57.6%; real-sq3's memories 31.8%). Finding the source is solved, the details are not.
- **What got better is what the snippets had lost:** units ("0.35 g/kg", "5 g"), long names ("Stroop Word-Color Interference Test", "Psychomotor Vigilance
  Test"), whole findings ("There was no significant effect on the measures of cognitive performance", which Qwen misses when it reads the text itself).
- **Meaning arrives, letters do not.** Some misses show what kind of thing a memory is: "a sentry practitioner's network" for a sentinel one, "intrinsic immune mechanisms"
  for innate ones, "hepatocarcinoma", "direct viral toxicity" for direct viral effects.
- **What stays lost:** rare words cut into odd pieces ("dextrose" is now "Deoxycholate"), and which of two numbers belongs to which group.
- **Wikipedia did not gain.** The new practice was on abstracts only. (real-sq5 had gained there, +3.5, with as many SQuAD paragraphs per step.)

**Fifteen times the texts, five times the steps, on rented cards (`cloud.py`; long-*, calm-*, squad-*, covid-*, review-practice-*).** Qwen wrote its exam about all 9,520 passages of
study abstracts and 3,000 SQuAD paragraphs (20 minutes on an A100). Then five trainings of 5,000 to 6,000 steps, all from real-sq6, on Modal's A10 cards, two side by side, at half
precision (the same losses as at single precision), about 1.0 s per step against 5.9 on the Mac. `--average 0.998` scores and keeps a running average of the maps; `--resume-every 250`
goes on after an interruption, because the cards are taken away now and then (5 times that night; an interrupted run ends on exactly the same maps).

| SmolLM2's memory, Qwen answers | SQuAD (404) | experts' questions (312) | practice review (50) | table (49) |
| --- | ---: | ---: | ---: | ---: |
| real-sq6, before | 64.4% | 39.1% | 64% | 38 |
| calm-plain-0 / calm-plain-1: no dictionary, two orders of the texts | 71.3 / 73.0% | 46.5 / 50.3% | 70 / 70% | 40 / 39 |
| calm-book-0 / calm-book-1: with the dictionary, the same two orders | 73.5 / 73.8% | 51.3 / 51.0% | 70 / 68% | 39 / 38 |
| long-book-fast: with the dictionary, a higher learning rate, 6,000 steps, no average | 72.8% | 50.3% | 70% | 39 |
| **soup-book: the three with the dictionary, averaged into one set of maps** | **77.0%** | **53.2%** | **72%** | 39 |
| soup-plain: the two without, averaged | 73.3% | 48.7% | | |
| long-shallow: SmolLM2's words and first layer only, 6,000 steps | 26.0% | 6.7% | 16% | 19 |
| the text itself | 77.5% | 57.1% | 84% | 40 |

- **More texts and more steps are most of it:** without the dictionary +7.8 points on SQuAD (3.7 to 11.8) and +9.3 on the experts' questions (4.6 to 14.2) against real-sq6.
- **The dictionary helps a little:** +1.5 on SQuAD (-0.7 to 3.7), +2.7 on the experts' questions (0.3 to 5.3), over both orders.
- **Averaging the three maps helps again:** +3.2 on SQuAD (0.5 to 6.2) and +2.6 on the experts' questions (-0.7 to 5.8) against the best single one. Maps are linear and start from the same
  place, so their mean is a map too. Averaging the two without the dictionary did nothing.
- **Now the memory is about as good as the text** on SQuAD, and 3.8 points behind it on the experts' questions (-9.9 to 2.2). Mind that the maps were also trained on SQuAD's answers and
  the text reader was not: through maps with that training Qwen's own memory gives 83.9%.
- **Words alone stay useless**, however long they train.

**The practice review with all that (review-practice-final; soup-book, whole studies):**

| Qwen answers from | right | names the study | table (49) |
| --- | ---: | ---: | ---: |
| the text it picks | 84% | 96% | 40 |
| keywords pick a text | 80% | 94% | |
| **the memory it picks** | **72%** | **90%** | **39** |
| all ten texts at once | 50% | | |
| the note it picks (120 pieces, by SmolLM2) | 22% | 62% | |
| all notes / all memories at once | 16 / 0% | | |
| nothing | 2% | | |

Milliseconds per study: SmolLM2 reads it 227, Qwen takes the memory over 24, Qwen reads the text itself 203, SmolLM2 writes a note 2,687. The bar set in advance (85% of the text's
score, 10 points above notes, ten times faster than a note) is met: 86%, +50 points, 11 times counting SmolLM2's reading. But this review has been looked at all along. The real test
is the user's topic, with everything frozen before its questions existed (`runs/frozen.txt`).

**The test nobody had looked at (covid-test, after freezing).** The experts' 412 questions about the other 62 COVID papers, kept aside since the split was made:

| Qwen answers from | right | |
| --- | ---: | ---: |
| the text | 56.6% | |
| **SmolLM2's memory, soup-book** | **50.7%** | -5.8 against the text (-9.7 to -2.1) |
| SmolLM2's memory, real-sq6 | 42.0% | soup-book +8.7 (4.8 to 12.6) |

So the gains of the night are not a matter of having looked: 90% of the text's score here, 93% on the papers used for choosing.

Six reviews of ten papers each from the same set (review-covid-test, 162 questions): the memory it picks gives 43.8% and is from the right paper 95.1% of the time, the text it picks 54.9% and
97.5%, keywords and that text 50.6% and 90.1%.

**Which sentence did it come from? (`point.py`)** Qwen never sees a text, but every place of a memory stands for a piece of one. While it answers, its attention over the memory is added up,
less where it goes for questions about nothing in particular, and the sentence with the most is named. In the practice review 93% of its answers from the right study point to a sentence
that holds an accepted answer (chance: 15%), and all of its right answers do. From the text itself: 96%, and all.

**The real review: do teams of AI agents beat a single one? (review-agents, `data/agents`, page/agents.html)** The topic was agreed on at half past midnight on 23 December. Ten papers from arXiv,
all from 2026 and under CC BY or CC BY-SA, the newest that ask the question and give numbers (`data/agents/make.py` says how they were found; their results played no part), each as title,
abstract and conclusion, 1,800 to 3,800 characters. Then everything was frozen (`runs/frozen.txt`), and a separate Claude that was not shown the method wrote 50 questions, five per paper,
and a table of five questions asked of every paper, with all accepted answers. (A one-line index of the project's memory was in its context; it reports not having used it.) Only then did a
model answer. One run, nothing changed afterwards:

| Qwen answers from | right | names the paper | table (47 cells) |
| --- | ---: | ---: | ---: |
| **the memory it picks (SmolLM2 read all ten; soup-book)** | **54%** | **96%** | 22 |
| the text it picks | 52% | 94% | 23 |
| keywords pick a text | 46% | 82% | |
| all ten texts at once | 48% | | |
| the note it picks (120 pieces, by SmolLM2) | 12% | 54% | |
| all notes / all memories at once | 12 / 0% | | |
| nothing | 0% | | |

- **From memory as good as from the text:** 27 against 26 of 50 (+2 points, -14 to 20, resampling papers; 9 questions won, 8 lost). Against the notes +42 (28 to 54; 21 won, none lost).
- **The bar set on 21 December is met on an exam nobody tuned for:** 104% of the text's score (85% asked for), 42 points above notes (10), and taking over a memory takes 33 ms where a note takes
  3.2 s (ten times faster asked for; counting SmolLM2's own reading, 0.34 s, it is 9.6 times).
- **What limits it now is the reader.** This exam is harder than ours, and Qwen gets about half of it from the text, too. Its two halves of right answers overlap only in part (18 questions), so
  much of the rest is luck of wording.
- **It points to where it read it:** 79% of its answers from the right paper point to a sentence that holds an accepted answer, all of the right ones do (chance: 10%).
- **What the ten papers say** is on the page, with Qwen's mistakes marked: teams win when their members know different things, when the work is too long for one agent, or when every result can be checked on its
  own; at the same budget the lead is mostly small or gone. One of them (https://arxiv.org/abs/2609.35875) concludes that iterating pays inside a model and stops paying once it goes through written text.

**A reader three times as big (calm-big: Qwen2.5-1.5B-Instruct behind SmolLM2's memory; `--receiver R`).** Its own exam on 4,700 passages of abstracts and 1,500 SQuAD paragraphs, maps fitted from
scratch (no dictionary yet), one training of 6,000 steps on a rented card; the maps with the lowest held-out loss are from step 2,500.

| Qwen answers | small (0.5B), text | small, memory (soup-book) | big (1.5B), text | big, memory (calm-big) |
| --- | ---: | ---: | ---: | ---: |
| SQuAD (404) | 77.5% | 77.0% | 84.9% | 75.5% |
| experts' questions (312) | 57.1% | 53.2% | 67.3% | 56.4% |
| practice review (50) | 84% | 72% | 98% | 80% |
| **the real review (50)** | 52% | 54% | **94%** | 64% |

- **The bigger reader makes more of the same small model's memory** on reviews and experts' questions, after 200 steps already as well as the small one after thousands.
- **But it makes far more of the text.** On the real review it gets 47 of 50 from the texts and 32 from the memories. "As good as the text" holds for a tiny reader, not for this one: what SmolLM2
  understood, or what the maps carry of it, is now the limit.

**Second round (big-book-0 to 2, soup-big).** From calm-big's last step (not the one its watch had kept: that watch weighs SQuAD's few paragraphs as much as the exam), with the dictionary (`--wide ...,book,book2`: this reader's
vectors are longer than SmolLM2's, so it takes two slots), twice the texts for its exam (9,500 passages), three branches of 5,000 steps in different orders, averaged:

| behind SmolLM2's memory, the big Qwen answers | first round | one branch | **soup-big** | from the text |
| --- | ---: | ---: | ---: | ---: |
| SQuAD (404) | 75.5% | 81.4% | **83.4%** | 84.9% (-1.5, -5.3 to 2.3) |
| experts' questions (312) | 56.4% | 61.2% | **63.5%** | 67.3% (-3.8, -8.8 to 1.3) |
| **experts' questions nobody had looked at (412)** | | | **61.2%** | 68.7% (-7.5, -12.1 to -3.0) |
| practice review (50) / names the study | 80 / 92% | | **82 / 92%** | 98 / 100% |
| the real review (50) / names the paper | 64 / 88% | | **66 / 88%** | 94 / 98% |

- **On short texts the big reader's memory is now close to the text as well,** and better than what the small reader makes of the text itself (untouched test: +4.6, 0.2 to 8.8). A tiny model reads, a bigger one understands:
  that is a division of labour that could be worth something.
- **On the reviews it is not.** The likely reason is length. The practice texts end at 2,000 characters, the review's papers go up to 3,800. Behind the right paper the memory gives 13 of 15 answers for the three papers under
  2,200 characters (the text: 14), and 23 of 35 for the seven longer ones (the text: 33). Fifteen questions are few, so this is a guess to test: practise on longer texts.

**Graded by meaning (covid-test-soup-big).** An answer counts when an accepted wording stands in it, so "6 days" fails where the expert wrote "≈6 days". A separate Claude, which saw the questions, the
accepted answers and both answers in shuffled order, but not where they came from, graded all pairs that were not both right by the letter (191 of 412), and 40 of the others as a control (all right). By
meaning the big Qwen gets **79.4% from SmolLM2's memory and 87.1% from the text** (by the letter 61.2 and 68.7%). The gap is the same: -7.8 points (-12.5 to -3.5). I had expected it to shrink, because the
memory's answers copy less exactly; but the letter cost both as many right answers (73 and 74). What the memory really loses: rare names (the gene SPG4 becomes "Fing"), numbers in long lists (which
interval belongs to which country), and now and then the wrong one of two places.

**What a longer text costs (`real.py --join k`; length-1 to 4, length-big-1 to 8).** The same 404 SQuAD questions, but their paragraph now stands somewhere among its neighbours in one text of k paragraphs:

| text (median) | small Qwen, text | small, memory (soup-book) | big Qwen, text | big, memory (soup-big) |
| --- | ---: | ---: | ---: | ---: |
| 1 paragraph, 700 characters | 77.5% | 77.0% (-0.5, -3.9 to 3.1) | 84.9% | 83.4% (-1.5, -5.4 to 2.4) |
| 2, 1,430 characters | 70.8% | 69.6% (-1.2, -5.3 to 3.0) | 81.2% | 74.8% (-6.4, -10.8 to -2.2) |
| 4, 2,955 characters | 66.3% | 55.9% (-10.4, -16.1 to -5.0) | 79.2% | 71.5% (-7.7, -12.3 to -3.0) |
| 8, 6,049 characters | | | 76.2% | 55.0% (-21.3, -26.7 to -16.3) |

So the guess from the review holds: a memory fades with the length of its text, much faster than reading does. The maps never practised on more than 2,000 characters.

**The expensive answer: practise on longer texts (`asks.py --join`; longer-0, longer-1, soup-longer).** The big reader wrote its exam about 2,500 runs of SQuAD paragraphs of up to 6,500 characters and
1,500 pairs of abstracts (15 minutes on an A100); two branches of 4,000 steps from soup-big, a third of the texts still short; their mean:

| behind SmolLM2's memory, the big Qwen answers | soup-big | soup-longer | |
| --- | ---: | ---: | --- |
| 1 paragraph | 83.4% | 81.9% | -1.5 (-4.0 to 1.0) |
| 2 | 74.8% | 75.7% | +1.0 (-2.1 to 4.1) |
| 4 | 71.5% | 72.0% | +0.5 (-2.7 to 3.6) |
| 8 | 55.0% | 63.1% | **+8.2 (4.3 to 12.1)**, still -13.1 (-17.1 to -9.3) against the text |
| experts' questions (312) | 63.5% | 61.2% | |
| practice review / the real review (50 each) | 82 / 66% | 80 / 72% | the real one: 6 won, 3 lost |

It helps at the longest texts only. The mean of both sets of maps (soup-both) is no better than soup-big: 82.4, 71.3 (four paragraphs), 63.8% (experts).

**The cheap answer: many short memories instead of a long one (`late.py`; late-4, late-big-8, late-longer-8).** The same long texts, but the reader stands behind one paragraph's memory at a time and
the most likely answer counts. "Late": the sender reads the whole text in one go and its memory is cut afterwards, so every piece knows what came before it. "Early": it reads every paragraph on its own.

| | small Qwen, 4 paragraphs: memory (soup-book) | text | big Qwen, 8 paragraphs: memory (soup-big) | text |
| --- | ---: | ---: | ---: | ---: |
| in one piece | 56.7% | 64.6% | 55.2% | 77.2% |
| cut late, picked | 65.8% | 70.5% | 73.0% | 81.7% |
| **cut early, picked** | **74.5%** | 76.7% | **79.2%** | 83.9% |
| cut late, the right piece given | 68.6% | 73.8% | 77.5% | 85.4% |
| cut early, the right piece given | 76.2% | 79.2% | 83.2% | 85.6% |

- **+24 points (18.5 to 30.3) for the big reader, +17.8 (13.2 to 22.7) for the small one, without any training.** Three times what the longer practice brought, and with short memories that practice brings
  nothing (78.2%). Most of the loss was never in the memory: the right paragraph's share of the long memory alone gives 77.5% where the whole gives 55.2%. The reader gets lost among the places.
- **My favourite lost:** a piece that knows its context sounded better than one that does not. But a small sender reads worse late in a long text: cut late is 5 to 9 points behind cut early, for memories
  and for the small reader's own text alike.
- The text gains from it as well, so the fair rival is the text cut the same way: -2.2 for the small reader (-6.1 to 2.1), -4.7 for the big one (-8.9 to -0.3).
- It finds the right one of eight paragraphs of the same article in 95% of the cases. (Picked the old way, see below; ten letters change this table by at most 0.5 points.)

**A mistake of ours: long answers were punished (`vote.choose`, `review.py --letters`).** Which paper an answer comes from was decided by how likely question *and* answer are behind it. Every letter of an
answer costs likelihood, so a short wrong answer from another paper beats a long right one. Where the two ways differ in the experts' practice reviews (23 of 132 questions), the answer picked
the old way had 24 letters on average, the one from the paper that explains the question best 79. Now every answer counts as if it had ten letters:

| big Qwen, right / names the paper | the old way | ten letters | |
| --- | ---: | ---: | --- |
| experts' practice reviews (132), memories | 53.0 / 81.8% | 62.1 / 98.5% | +9.1 (4.7 to 13.8) |
| the same, texts | 69.7 / 96.2% | 71.2 / 98.5% | +1.5 (-1.4 to 4.7) |
| the same, memories of at most 800 characters | 51.5 / 85.6% | 64.4 / 98.5% | +12.9 (6.1 to 20.5) |
| practice review (50), memories | 82 / 92% | 90 / 100% | +8.0 (2.0 to 14.0) |

The question alone does as well on papers and a little worse among paragraphs of one article; anything from 5 to 20 letters gives nearly the same. The small Qwen gains less (practice review 72 to 74%). The real review of
23 December was frozen with the old way, and its numbers stay as they are.

**Do short memories help with papers, too? No (pieces-*; `review.py --chars 800`, `--late`).** The experts' practice reviews (132 questions, papers of 1,100 to 1,500 characters) and the practice review (50):

| big Qwen, soup-big, ten letters | whole papers | cut early, 800 characters | cut late |
| --- | ---: | ---: | ---: |
| experts' practice reviews, memories / texts | 62.1 / 71.2% | 64.4 / 71.2% | 65.2% |
| practice review, memories / texts | 90 / 96% | 88 / 98% | 82% |
| the real review (papers of 1,800 to 3,800 characters), memories / texts | 70 / 94% | 66 / 84% | |

- The recipe that gave 24 points on SQuAD gives nothing here, and on the longest papers even the text reader loses 10 points (4 to 16) when they are cut. SQuAD's paragraphs stand on their own and
  every question was written about one of them. The parts of a paper lean on each other. The small Qwen says the same (real review: 48% from pieces, 58% from whole papers).
- So: one memory per paper up to about 4,000 characters, through the maps that practised on longer texts; one per paragraph where paragraphs stand alone.

**The papers kept aside, as reviews (pieces-covidtest-*; `runs/frozen-pieces.txt`).** Six reviews of ten papers, 162 questions by experts. The big Qwen had been asked about each of these papers on its own
(61.2%) but never had to choose between them; the small one's answers there had been chosen again the new way before (43.8 to 47.5%).

| | the old way of choosing: right / names the paper | ten letters | |
| --- | ---: | ---: | --- |
| whole memories | 50.6 / 79.0% | **61.7 / 98.8%** | +11.1 (6.5 to 16.1) |
| memories of 800 characters | 52.5 / 85.2% | 61.1 / 99.4% | +8.6 (4.2 to 14.2) |
| whole texts | 65.4 / 93.2% | 68.5 / 99.4% | +3.1 (0.6 to 6.5) |

The memory gives 90% of the text's score (-6.8, -14.0 to 0.7). The small Qwen, ten letters: whole memories 47.5 / 99.4%, short ones 48.1 / 98.1%, texts 56.2 / 99.4% either way.

**The real review once more, now with what we know (not a clean test any more: we have looked at it all night).** Big Qwen, soup-longer, whole papers, ten letters: **39 of 50 from memory, the right paper 49 times**
(before: 33 and 44), from the texts 47 and 50. The small Qwen: 29 and 50 from memory, 28 and 49 from the texts (frozen: 27 and 48; 26 and 47).

**A shelf of sixty papers (`library.py`; library-big-test, library-big-dev).** All sixty papers of a split side by side, 120 and 125 passages with a memory each; a question goes past all of them, the
three that explain it best are answered, ten letters decide. 294 questions, big Qwen:

| papers on the shelf | 10 | 20 | 40 | 60 |
| --- | ---: | ---: | ---: | ---: |
| **memories: names the paper / right** | 99.0 / 62.6% | 96.3 / 61.2% | 95.9 / 61.6% | **93.5 / 59.9%** |
| texts, found the same way | 99.0 / 70.1% | 97.6 / 69.7% | 95.9 / 69.4% | 94.2 / 68.0% |
| memories find, the text answers | 99.0 / 69.4% | 96.3 / 67.7% | 95.9 / 67.3% | 93.5 / 66.0% |
| Qwen3-Embedding-0.6B finds three, then as above from the text | 97.6 / 69.7% | 93.9 / 67.7% | 91.5 / 66.0% | 88.8 / 64.3% |
| bge-small | 95.2 / 67.7% | 91.5 / 65.6% | 86.1 / 62.9% | 82.3 / 60.2% |
| MiniLM | 94.9 / 68.4% | 91.5 / 66.0% | 86.7 / 61.9% | 83.0 / 59.2% |
| word search (BM25), the best three (added at noon, half precision on the Mac) | 97.6 / 68.4% | 95.6 / 67.3% | 92.2 / 65.3% | 90.1 / 63.6% |
| rarest shared words, the best one | 91.8 / 64.3% | 90.1 / 62.6% | 84.4 / 57.1% | 81.0 / 55.1% |

- **From ten to sixty papers the memories lose 2.7 points (0.7 to 5.1).** All at once in one context they gave 0%.
- **For finding, a memory is as good as the text** (93.5 against 94.2%) better than a modern search model that is larger than SmolLM2 (+4.8, 0.6 to 9.2), and just about
  better than plain word search (+3.4, 0.0 to 7.6), which is the stronger rival here. Holding the question against every passage
  with a language model is an old idea (Sachan et al. 2022, https://arxiv.org/abs/2204.07496); new here is that the passages are another model's memories, so the big model never reads them.
- **For answering it is not:** 8.2 points behind the text (2.1 to 14.3). Finding with memories and answering from the text is level with the search model (+1.7, -1.4 to 4.8).
- **It is slow:** 1.26 s on an A10 to hold one question against 120 memories (the texts: 1.30 s), and that grows with the shelf. The search models need milliseconds.


**The ten papers in full (`data/papers`, `library.py`; library-papers-small, library-papers-big).** So far the models had read titles, abstracts and conclusions (28,000 characters). Now all the running
text, appendices included: 430,000 characters in 715 passages, cut at the papers' own paragraphs (at most 1,000 characters), each behind its paper's title and its heading. SmolLM2 reads every passage once.
Written down at 08:35 on 23 December, before the exam existed (`runs/frozen-papers.txt` has the code, the maps, the texts and the commands): two separate Claudes, not shown the method, write six questions
per paper about details that are not in the abstract or conclusion, with every passage that answers them. Then each reader runs once. What we expect, and call a success:
1. from memory at least 85% of the right answers that the same reader gives when it goes through the texts in the same way;
2. the memories have the right passage among their best three at least as often as the best search method (BM25, MiniLM, bge-small, Qwen3-Embedding-0.6B);
3. and a rival we expect to lose against: the best search method with the text in hand gives more right answers than the memory, by 5 to 10 points.

Both runs went through once. Right answers of 60, by the letter (as planned) and by meaning: afterwards a separate Claude graded all 460 different answers, with the question, the accepted wordings and the
passage before it, but not where an answer came from (`data/papers/by-meaning.json`):

| | small Qwen: letter / meaning | finds the passage | big Qwen (1.5B): letter / meaning | finds the passage |
| --- | ---: | ---: | ---: | ---: |
| **SmolLM2's memories alone** | **28 / 27** | 34 | **34 / 32** | 42 |
| the texts, gone through the same way | 30 / 30 | 45 | 36 / 38 | 43 |
| memories find the passage, its text answers | 21 / 21 | 34 | 36 / 37 | 42 |
| word search (BM25) picks 3, their text answers | 21 / 21 | 30 | 29 / 29 | 30 |
| Qwen3-Embedding-0.6B picks 3, their text answers | 18 / 18 | 30 | 24 / 25 | 29 |
| bge-small picks 3 / MiniLM picks 3 / rarest words | 17 / 15 / 14 | 29 / 25 / 24 | 25 / 24 / 23 | 29 / 26 / 24 |
| the right passage given: memory | 43 / 44 | | 47 / 45 | |
| the right passage given: text | 42 / 42 | | 52 / 54 | |
| *not planned beforehand: a search method picks 30, then the reader goes through them* | | | | |
| Qwen3 picks 30: memories / texts | 28 / 27, 30 / 30 | 35, 46 | 35 / 33, 38 / **40** | 43, 45 |
| BM25 picks 30: memories / texts | 26 / 25, 29 / 29 | 32, 43 | 32 / 30, 33 / 35 | 40, 40 |
| bge picks 30: memories / texts | 27 / 26, 26 / 26 | 33, 41 | 33 / 31, 34 / 36 | 40, 41 |

- **Expectation 1 (85% of what the texts give):** met by the letter (93 and 94%), just missed by meaning for the big reader (90 and 84%).
- **Expectation 2 (finds the passage at least as well as the best search method):** met. Among the best three: 45 and 52 of 60 against 33 for BM25.
- **Expectation 3 (we lose against search and text) was wrong for the usual way** (search, then read three passages): the memories are ahead by 10 and 5 points against word search (-1.7 to 23.3, -5.0
  to 15.0) and by 15 and 12 against the search model (1.7 to 30.0, 1.7 to 20.0), by meaning. **It was right for the fairer rival** that we added afterwards: when the search model hands on 30 passages and the
  reader goes through their texts, the big reader gets 40, 13 points more than from memory (3.3 to 23.3), the small one 30 (5 more, -6.7 to 16.7).
- **What a memory is good for shows here:** the big Qwen finds the passage among 715 as well with memories (42) as with texts (43). With the right passage in hand it loses 9 of 54 answers to the memory; the small
  one loses none (44 against 42).
- **What it saves is the reader's reading.** Taking in a passage on the Mac: the small Qwen reads it in 125 ms, the big one in 277 ms (half precision); SmolLM2 reading it and handing it over takes 112 and
  124 ms, however big the reader is. All 715: 89 s instead of 198 s for the big one. A question then takes 20 s (small) or 38 s (big) against the whole shelf, a twentieth of that behind a search that leaves 30.
- The page with every question and the shelf lighting up: `page/papers.html` (`shelf_page.py`).
- `ask.py` puts any question to the ten papers: the search model leaves 30 passages, SmolLM2 reads those, the big Qwen answers from the memories and names paper and section, in 8 to 11 seconds on the Mac.

### A thought as a stream (24 December)

The user's original picture of this project: the output of a language model not as words but as a continuous signal, many parallel flows that carry the information entangled, over whatever carries a
signal (sound, light, pulses), without human ideas of how information has to be packed. So: what does a memory look like as a signal, and what kind of line does it need?

**How many tracks? (`sound.py`; sound-tracks)** For every piece of the text Qwen gets 6,144 numbers (keys and values of 24 layers). Principal components, fitted once on 400 other paragraphs (every layer's keys and
every layer's values counting alike), turn them into parallel tracks. 195 SQuAD questions, small Qwen:

| tracks per piece | 6,144 | 1,024 | 512 | 256 | 128 | 64 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| right | 80.0% | 79.0% | 75.4% | 68.2% | 45.1% | 11.3% | 6.2% |

**A thought as a sound (sound-noise).** Each track gets a tone, its number the tone's strength from piece to piece (a lapped cosine transform, as MP3 uses it), and all of them together are one continuous
wave in an ordinary WAV file. A paragraph of 700 characters lasts 3.2 seconds (512 tracks, 130 Hz to 11 kHz); read aloud it takes about 45. Qwen answers from the file as well as from the tracks themselves (75.4%), and as
well with hiss 15 or 10 decibels below the signal (76.4, 76.4%); 5 decibels: 65.6%; hiss as loud as the signal: 34.9%.

**Other ways to send it (`stream.py`; stream, stream-steps).** 1,024 tracks, the noise measured within the signal's own band:

| | right |
| --- | ---: |
| as continuous values, no noise | 79.0% |
| noise 20 / 10 / 5 / 0 decibels below the signal | 77.9 / 74.9 / 68.2 / 28.7% |
| rounded to steps, the digital way: 3,102 / 2,148 / 1,222 / 768 / 533 bits per piece | 78.5 / 76.4 / 74.4 / 74.9 / 65.1% |
| on/off pulses, each a random mixture of all tracks: 4,096 / 2,048 / 1,024 / 512 per piece | 50.8 / 38.5 / 20.5 / 7.7% |
| only the slow half / the slow quarter of every track's movement along the text | 30.3 / 8.7% |

- **A thought bears coarse numbers.** On all 404 questions (stream-404): 1,024 tracks 75.7%, with noise 10 dB down 72.3%, rounded to 770 bits per piece 70.8%; all 6,144 numbers, 98,304 bits, 77.0%. So 128 times fewer bits
  cost 6 points. Transform coding of caches is known (KVTC, ICLR 2026: 20 times less at under a point of loss).
- **It fades instead of breaking off,** as signals do and files do not.
- **Continuous is not better than digital by itself.** A line with noise 10 decibels down could carry 1,771 bits per piece with perfect coding; the rounded version needs 768 for the same answers. Continuous wins in
  simplicity: nothing has to be coded, and a worse line costs some answers and not all.
- **Plain on/off pulses are a poor code** for it, at least when nobody has learned to use them.
- **It does not flow between words, it jumps.** A track is only 0.22 to 0.46 like itself one piece later and 0.1 to 0.28 two pieces later. The strongest tracks are the calmest: a slow drift (what it is about), and on top a jump at
  every piece (which word). Both models learned from words, so their thoughts move in words. A stream that does not has to be learned.

**A protocol of their own (`protocol.py`; protocol, protocol-pulses).** In the fixed code the tracks are what varies most. Now the way onto the line and off it is learned: a frame's 1,024 components times one matrix give K
tracks, the line adds noise in proportion to the signal's own strength (shouting does not help), a second matrix gives the components back. Both matrices start as the fixed code and train on Qwen's own exam about
3,008 SQuAD paragraphs and 7,280 study abstracts (behind the line it must bet on every next piece as with the text in hand); both models and SmolLM2's maps stay frozen. Every text in training gets 64, 128 or 256 tracks
and 3 to 20 dB by lot, so the first tracks learn to carry the most important things. 2,800 steps, 2.2 hours on the Mac; the running mean of the matrices is kept. 404 SQuAD questions, small Qwen:

| tracks per piece | fixed: silent / 10 dB | learned: silent | 10 dB | 5 dB | 0 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 13.6 / 10.1% | **53.7%** | 38.6% | 20.8% | 7.9% |
| 128 | 48.5 / 32.7% | **69.8%** | 60.6% | 44.8% | 11.6% |
| 256 | 67.3 / 59.7% | **71.3%** | 66.6% | 59.2% | 24.8% |
| 512 | 72.0 / 67.1% | | | | |
| all 6,144 numbers | 77.0% | | | | |

- **Half the tracks for the same answers:** 128 learned against 256 fixed +2.5 points (-2.8 to 7.8), 256 against 512 -0.7 (-4.4 to 2.9). At equal width +40.1 (35.7 to 44.6) with 64 tracks, +21.3 (16.0 to 26.6)
  with 128, +4.0 (-0.2 to 8.1) with 256.
- **Two on one line: take turns, do not talk over each other.** A second speaker of the same strength on the same 256 tracks is noise at 0 dB (24.8%); with 128 tracks each both get 69.8%.
- **Coarser still (`coarse.py`, 195 questions; all numbers: 80.0%).** 128 learned tracks 77.4%, rounded to half a usual swing 72.3% (413 bits per piece), to a whole one 67.2% (289 bits). The fixed code needed 768 bits
  for 74.9% and 533 for 65.1%.
- **Learned pulses:** 512 on/off pulses per piece, started from the learned tracks (random mixtures) and trained for 1,200 steps with up to 5% of them wrong: 59.4%, with 2 / 5 / 10% wrong 56.7 / 52.5 / 33.9%. Random mixtures
  gave 7.7% with 512 and 50.8% with 4,096. So pulses can be learned, too, but 128 continuous tracks stay 10.4 points better (5.7 to 15.0).
- **As a voice message (sound-aac, 195 questions):** 256 learned tracks as a WAV file 76.9%, after AAC at 128 / 64 / 32 kbit/s 76.4 / 73.3 / 70.8%. The paragraph is then a file of 15 kB.
- **The thought has an emphasis of its own (`voice.py`).** Energy per word on the line, mean 1: names 1.24, numbers 1.16, other content words 1.15, little words (the, of, was) 0.78, signs 0.75. The fixed code has nearly the
  same (1.18, 1.16, 1.10, 0.81, 0.93), so nobody learned to raise their voice: it is in SmolLM2's reading.
- **On hard text a thin line costs much more (library-papers-small-line-128, library-papers-small-given-*).** The ten papers in full, 60 questions about details, every memory sent over the learned line first. Right by
  the letter, small Qwen: with the right passage given 71.7% over all numbers, 61.7% over 256 learned tracks, 55.0% over 128; when it has to be found among 715 as well, 46.7% and 26.7% (128 tracks; the right passage is found
  in 56.7 and 41.7%). What blurs are names and numbers: "axial spondyloarthritis" becomes "Axagarites", "Llama-4-Scout" "Llama-4-Score", 97.62% "97.67%". On Wikipedia the same line loses 7 points. The protocol has practised on
  Wikipedia and study abstracts, and these papers are neither.
- *Went wrong:* one frame for four pieces of the text (protocol-frames, 512 tracks for all four, learning rate 5e-4): the watched loss rose from 0.62 to 0.95 in 500 steps. Stopped.
- **Frames that do not follow the words (protocol-frames-gentle).** The same once more, gently: 256 tracks for four pieces together (64 for each at the start, from the learned line), 1,000 steps at 1e-4. 55.2% on a silent line,
  44.1% with noise 10 dB down. One frame per piece with 64 tracks: 53.7 and 38.6%, so +1.5 (-2.4 to 5.5) and +5.4 (2.9 to 8.0). The fair control takes that away
  (protocol-control-64): the line with one frame per piece, after the same extra practice, gets 55.7 and 42.1%. Frames against that: -0.5 (-3.7 to 2.8) and +2.0 (-1.1 to 5.1). It was the practice, not the frames. So far the
  word piece is the natural beat of this stream.
- **A third model speaks it at once (protocol-lfm, 195 questions).** LFM2 never practised with this protocol; its own maps into Qwen (calm-lfm) give 70.3% over all numbers. Over the tracks learned with SmolLM2 it gets 52.8% with 128
  and 53.8% with 256, over the fixed ones 21.5 and 37.9%. So the learned tracks are what Qwen needs, whoever speaks. LFM2 loses 17 points where SmolLM2 loses 3: an accent.

**The same training in one piece, ready for a TPU (`own.py`, `tpu_check.py`; tpu-check).** Google lends its TPUs to researchers, and since October 2026 there is a PyTorch for them
(TorchTPU, https://github.com/google-pytorch/torch_tpu; it wants torch 2.11, which we have), so our code can stay PyTorch. But a TPU has every operation compiled first, once for
every new combination of sizes, and our texts come in every length. What that means can be counted on the Mac, over the first 40 steps of the learned protocol:

| | protocol.py, text by text | own.py, in one piece |
| --- | ---: | ---: |
| programs to compile after 1 / 10 / 40 steps | 1,229 / 1,966 / 3,381, still growing | 458 / 460 / 462 |
| times per step the chip has to stop and hand a number back | 13 | 0 (twice every 25 steps) |
| operations per step | 55,700 | 14,400 |
| seconds per step on the Mac | 2.75 | 2.70 |

- **What changed:** the texts come in two sizes only (256 or 512 places, filled up where nothing looks), all questions about a text stand in one row, both models' layers are written out as plain
  arrays, and positions become angles by plain multiplication (inside a matrix product a TPU would turn position 513 into 512). Loss and gradient are protocol.py's to 2 parts in 100,000.
  The whole step can be handed over as one program (`--compile`; PyTorch takes it apart without a break), so four programs instead of thousands: reading and learning, in two sizes.
- **Nothing is missing:** the 87 different operations of a step are all in TorchTPU's source code or built from others that are.
- **The rounding does no harm (`tpu_rounding.py`).** By default a TPU rounds the factors of every matrix product to 8 significant bits. Simulated on the processor, forwards and backwards, for 24 texts:
  the gradient changes by 2 to 5% of its size and points the same way (cosine at least 0.9989); in the finer way (16 bits) by less than 0.01%.
- **Not shown yet:** that it runs on a real TPU, and how fast. `tpu_try.py` finds out with made-up maps, and `tpu.ipynb` runs it in a free Colab notebook.
  Tested as far as it goes without a TPU: from the public copy in an empty folder, with the notebook's own versions (torch 2.15.0), all parts run on the processor.
- *Two traps on the way:* newer PyTorch versions do not bear our old trick for "processor only" (a replaced `is_available`), and compiled code keeps the 16-bit sender's half results in
  32 bits, so its loss moves by 0.5% (0.669 instead of 0.665); with a 32-bit sender the two agree to 0.01%. That is the noise floor of SmolLM2's own rounding, not an error.

**Spelling and thinking on separate tracks (`--words`; words-fixed, own-words, own-plain, library-papers-small-given-*-words).** On a narrow line names blur ("Llama-4-Scout" arrives as
"Llama-4-Score"), because half an arrow is not a word. So 16 of the tracks now spell the word piece: every piece of SmolLM2's vocabulary has a fixed random pattern on them, the receiver
takes the nearest one and looks up what this piece alone means for the memory (the maps' dictionary part); the other tracks only have to carry the rest. The same 404 questions, the same number of
tracks in all; the learned lines trained alike (own.py, 2,800 steps):

| tracks in all | fixed, plain: silent / 10 dB | fixed, 16 of them for words | learned, plain: silent / 10 / 5 / 0 dB | learned, 16 of them for words |
| --- | ---: | ---: | ---: | ---: |
| 64 | 13.6 / 10.1% | 17.6 / 13.1% | 53.0 / 38.6 / 23.8 / 8.4% | **61.1 / 51.0** / 25.5 / 8.2% |
| 128 | 48.5 / 32.7% | 55.0 / 41.1% | 72.3 / 64.4 / 46.8 / 13.6% | 71.0 / 66.1 / 37.9 / 11.6% |
| 256 | 67.3 / 59.7% | 68.3 / 57.9% | 73.3 / 69.1 / 58.9 / 30.7% | 70.5 / 68.3 / 47.8 / 12.9% |

- **It only pays on the narrowest line:** +8.2 points with 64 tracks (3.8 to 13.0), +12.4 with noise 10 dB down (8.2 to 17.0). With 128 and 256 learned tracks nothing (-1.2, -5.1 to 3.0; -2.7, -6.6 to 1.4):
  the words cross those anyway.
- **A wrong word is worse than a blurred one.** With noise 5 dB down 23% of the pieces arrive as another word, and the line with word tracks loses 8.9 and 11.1 points against the plain one (128, 256 tracks).
- **On the ten papers it does what it should, and still does not help:** 41 of 60 right with 256 tracks either way, with 128 tracks 34 instead of 37. "Llamas-4-Score" becomes "Llama-4-Scout" and "Acute lymphocytic leukemia"
  "Axial spondyloarthritis", but the 16 tracks are missing elsewhere: Qwen now more often looks in the wrong place ("Aggregator" for "Optional Writer").
- **How much is luck:** own-plain is last night's training once more, with other texts drawn and other noise. On a silent line it is 0.7 points worse with 64 tracks and 2.5 and 2.0 better with 128 and 256 (all three may be chance),
  on the ten papers 41 instead of 37 and 37 instead of 33 of 60. So two equal trainings differ by up to 4 of the 60 questions, and last night's numbers for the papers (61.7 and 55.0%) were on the low side: the mean of both is 65.0% with 256
  tracks and 58.3% with 128.

**First a glance, then a closer look where the reader asks for it (`glance.py`; glance, glance-why, glance-rules-*, glance-practice-*).** Until here the sender talks without knowing what will matter, and every piece
of the text gets the same number of tracks. Now signals go both ways, still without a word:
1. **A glance:** every piece on the first 64 tracks of the learned line (own-plain), 1% of the memory's numbers.
2. **Asking back:** Qwen takes in the question over this blurred memory. Where its attention rests in the text is its request: a list of places, a few bytes.
3. **A closer look:** for these places only, the sender sends tracks 65 to 256 as well, and Qwen answers.

*Where to look (glance --rules, 588 questions about paragraphs from SQuAD's training half, one half of the articles to choose, the other to check).* Few of Qwen's 336 attention heads point at the answer, all in layers 16 to 20. The best five
together (17.8, 19.2, 16.7, 20.12, 20.11) have 72 / 84 / 94% of the answer's places among the 5 / 10 / 20% they rest on most, over a memory of 64 tracks; over the full memory 81 / 91 / 97%, over 32 tracks 59 / 74 / 86% and over 16 tracks
49 / 64 / 79% (there with their own best five), although the line never practised with so few. **Qwen can see where the answer is before it can read what it says.** What comes along with a place (the one before and the three behind it) was chosen on
64 more paragraphs of the training half (glance-practice-*). Then the test, once, the same 404 questions as always:

| what crosses the line | tracks per piece | right |
| --- | ---: | ---: |
| 64 tracks for every piece | 64 | 53.0% |
| 80 / 96 for every piece | 80 / 96 | 61.9 / 65.8% |
| 128 / 256 for every piece | 128 / 256 | 72.3 / 73.3% |
| **the glance, and 5% of the places asked for** | 74 | **69.1%** |
| **10%** | 84 | **72.5%** |
| 20 / 30% | 103 / 122 | 73.5 / 74.3% |
| 10%, asked for in two rounds | 84 | 73.3% |
| 10% drawn by lot / that surprised the sender / that are blurred most | 84 | 49.0 / 48.3 / 52.2% |
| 10% around the answer itself (not a way to do it: the most that asking could bring) | 84 | 86.4% |
| no memory, but the words at the 10 / 20% asked for, as text | | 61.6 / 70.0% |

- **Asking back saves tracks:** +6.7 points over an even line with 96 tracks (2.6 to 10.8), and level with 128 (+0.2, -3.7 to 4.1) and 256 (-0.7, -4.9 to 3.4).
- **It is the details that help, not the pointing (glance-why).** If Qwen only stops looking at everything it did not ask for, it gets 48.8%, no more than from the glance (-4.2, -8.0 to -0.3).
- **And the blurred rest counts:** the closer looks alone, without the glance around them, bring 64.4%, with it 72.5% (+8.2, 3.2 to 13.1).
- **A closer look in the wrong place does harm:** 20% drawn by lot make it 6.9 points worse than the glance alone (3.1 to 11.0). What is sharp draws attention.
- **Nobody can guess for the reader:** closer looks at the pieces that SmolLM2 itself found hardest to guess (as people take longer over such words) or that lose most in the glance bring nothing (-1.0 and +1.5 points with 20%).
- **All 6,144 numbers for the places asked for are worse than 256 learned tracks:** 68.3 against 72.5% (4.2 points, 0.7 to 7.6). Exact numbers among blurred ones do not fit together.
- **Against text:** the words at the same places, read as text, give 61.6% (10.9 points less, 5.5 to 16.2), at twice as many places 70.0% (3.5 less, -1.2 to 8.0). Read behind the glance they confuse it (50.7%). In bits text stays the smallest by far:
  a whole paragraph costs about 16 bits per piece. What the signal saves is the reading, not the bits.
- **The catch: it pays per question.** One question asks for 10% of the places, the 4.2 questions about a paragraph together for 34%. For all of them that is 130 tracks per piece, no less than the even line that does as well. So asking back is for shelves
  where most of what is there is never asked about.
- **The ten papers (60 questions, the right passage given; library-papers-small-given-glance-64-*):** 43.3% from the glance, 56.7% with 10% asked for, 65.0% with 20% (103 tracks per piece). An even line with 256 tracks: 61.7 and 68.3% (two trainings); all numbers 71.7%.
- **On a noisy line (10 dB: noise with a tenth of the signal's power; glance-noise):** the glance alone falls from 53.0 to 37.4%, with 10% asked for from 72.5 to 63.1%. That is level with 128 tracks for every piece (62.1%; +1.0, -3.7 to 5.7) at two
  thirds of the numbers, and a little short of 256 (67.6%; -4.5, -9.4 to 0.5). The request itself hardly suffers: the whole answer is asked for in 82% of the questions instead of 84%.
- **In time (glance-time; 32 paragraphs, one question each, medians on the Mac's GPU):** the glance reaches Qwen in 12 ms, taking in the question and asking back takes 30, the closer look 6: 48 ms for the exchange. Reading the paragraph itself takes Qwen 115 ms.
  SmolLM2's own reading, 97 ms, is done once for all questions. After either, the question has to be taken in (again), 112 ms with the first piece of the answer.

*What Qwen asks to see (the 404 test questions, 10% of the places):* in 84% of the questions the whole answer is among it, and then 82% are right; in 10% a part of it (38% right), in 6% none of it (0% right). So nearly all that is left to gain
lies in the asking. The answer itself makes up 26% of what is asked for, words of the question 9%, the rest stands around them. Names (14%) and numbers (13%) are asked for more often than other words (9%), and nobody told it to.

**Asking with a thought (`--thought`; glance-ask-64, glance-ask-16, glance-practice-ask-*).** Pointing at its own blurred memory is one way to ask. The other: the question itself goes to the sender, as what Qwen's five pointing heads
search with at its end (64 numbers each, 320 in all), and the sender holds it against its own sharp memory. Attention across two models. How much of the answer is among the 10% of the places that fit best (294 questions, each way with its own best five heads):

| Qwen has read the question | pointing at its own memory | asking with a thought |
| --- | ---: | ---: |
| over 64 tracks | 84% | 85% |
| over 16 tracks | 64% | **74%** |
| without anything in front of it | | 66% |
| over the full memory | 91% | |

So with a decent glance it makes no difference, with a thin one it helps, and even a question asked blindly finds the right tenth two times out of three. In answers (225 on practice paragraphs, 10% asked for): over 64 tracks 67.6 against 69.5%, over 16
tracks 45.1 against 38.9%, with 20% asked for 52.0 against 48.0%. From 16 tracks alone Qwen gets 6.5%, as good as nothing.

*Went wrong:* **the same thought as a search engine (`seek.py`; seek).** If one thought finds the place in a text, can it find the text in a library? The question's search vectors against the keys of all passages at once would replace going through all of them
one by one. The best heads, chosen among all 336 on 500 paragraphs of SQuAD's training half, put the right paragraph first in 7.8% of the cases; among 175 paragraphs of the other half in 15.1%, word search in 89.4%, search models in 87.1 and 90.6%. Inside the right text
the same vectors point as well as before (66%), so it is no mistake in the code: attention compares the places of one text with each other, not texts.

*Learned instead (`seek.py --learn`; seek-learned):* one matrix makes 320 numbers of Qwen's states at the end of the question, another one gives every place of a memory its key; learned from 26,681 questions about 8,977 texts in 7 minutes (after an hour of
reading), both models as they are. Now the right one of the 175 paragraphs comes first in 65.7% of the cases instead of 15.1%. But word search has 89.4%, and on the ten papers (60 questions, 715 passages) the thought puts a right passage first in 3%, among
the first 30 in 58%; word search has 43 and 87%. Added up, word search and the thought have it among the first 30 in 98%, which looked good until the rival got the same help: word search and a small search model (MiniLM) have it there in 97%, and first in 53
instead of 48%. **So a learned thought finds texts, but it brings nothing that an ordinary search model does not.** (One vector per question, that is. With a short one for each of its words it is another story, see "One thought, a whole library" below.)

**The exchange practised as a whole (`talk.py`; talk, glance-talk-*, library-papers-small-given-talk-*).** The line above never practised with few tracks, nor with sharp places among blurred ones. Now its two matrices learn the whole exchange in
2,000 steps from own-plain (2.5 hours on the Mac, both models as they are): a glance of 8, 16 or 32 tracks by lot, the thought, closer looks at up to 20% of the places. The answer counts, and half as much where the thought looks (it should look where
it looks with everything in front of it). How far Qwen's bets on held-out study abstracts are from those behind the text, before and after, 10% asked for: 2.15 and 1.40 over 8 tracks, 2.06 and 1.37 over 16, 1.57 and 1.13 over 32. The same 404
questions (in brackets the tracks per piece, the question's own 320 numbers among them):

| glance | alone | 5% asked for | 10% | 20% | 10% around the answer itself |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 tracks | 6.9% | 39.1% (23) | 46.3% (36) | 50.5% (61) | 78.0% (34) |
| 16 tracks | 5.9% | 46.0% (31) | 52.2% (43) | 53.7% (67) | 77.2% (41) |
| 32 tracks | 9.4% | 51.7% (46) | 54.7% (57) | 55.4% (80) | 77.2% (55) |

- **A third fewer numbers, but only at the lower end:** 43 per piece do as well as 64 for all alike (52.2 against 53.0%; -0.7, -5.9 to 4.4). Asking for more does not lead on from there: at 67 per piece it is 8.2 points behind an even line of 80 (2.6 to 13.7).
- **The most that asking could bring is far away:** with the closer looks around the answer itself 77 to 78% are right, at 34 and 41 numbers per piece as many as an even line gets with 256.
- On the ten papers (right passage given, 10 / 20% asked for) a glance of 8 tracks brings 35.0 / 40.0%, one of 16 tracks 43.3 / 41.7%, one of 64 (without practice) 56.7 / 65.0%.

**A request of its own (`want.py`; want, glance-practice-want-*).** Nobody ever taught those five heads to ask another model. So the reader learns it: one matrix makes 320 numbers of its states at the end of the question (taken in over the glance), another
one gives every place of the sender's sharp memory its key; learned from where the answers stand, 14,723 questions about 5,412 texts, in three minutes after an hour of reading. On 2,109 questions about other articles the whole answer is among the places asked for:

| | 5% asked for | 10% | 20% |
| --- | ---: | ---: | ---: |
| the five heads | 48.5% | 67.2% | 83.4% |
| learned, with the heads' own pointing added | 53.0% | 73.9% | 88.6% |
| the same, and a place's key knows its two neighbours on each side | 54.4% | 75.1% | 90.6% |
| and without the heads | 53.2% | 75.6% | 90.5% |

So the borrowed heads are no longer needed. It helps most where the glance is thin (over 8 tracks, 10% asked for: 69.0 instead of 58.6%), and it can say how sure it is: asked for as many places as it takes to be 80% sure, the whole answer is among them in
94.3%, with 24.3% of the text.

**A thin glance misleads (glance-practice-want-*, 275 questions about practice paragraphs).** But the better request brings hardly more right answers over the practised line: over 8 tracks 40.4 / 45.1 / 46.2% with 5 / 10 / 20% asked for, over 16 tracks 43.3 / 48.7 / 48.7,
over 32 tracks 49.8 / 52.0 / 48.4. The more is asked for, the less Qwen makes of it: where the whole answer is among the places, 78 to 82% are right with 5% asked for, 65 to 67% with 10% and 53 to 55% with 20%. The words at the same 10% of the places, as text and without any
memory, bring 49.8, 52.4 and 54.5%: no worse than the signal, for a few bytes. A memory of 8 or 16 tracks is not a faint picture of the text but a wrong one, and the sharp places drown in it.

**No glance at all: only the question goes out (`want.py --alone`, `glance.py --sketch 0`; want-alone, glance-practice-blind-256, glance-practice-alone-*, glance-alone).** Qwen takes in the question with nothing in front of it. Its thought goes to
SmolLM2, who holds it against its own sharp memory of the text, and only the places that fit come back, each on 256 tracks. Qwen sees these and nothing else: the attention of one model in the memory of another.

*Is it enough to see so little?* Yes. With the twentieth of the text around the answer 76.7% of the 275 practice questions are right, with a tenth 80.4%, at 14 and 26 numbers per piece.

*Can a question ask blindly?* With the five heads' own thought hardly: 33.5 / 39.6 / 49.8% with 5 / 10 / 20% asked for. So the request is learned once more, now from the question alone: 320 numbers for what is wanted and 64 for each of the question's word
pieces, because an answer stands near the question's own words (at most 4 or 16 places away). The sender keeps two keys for every place, made by one matrix each. 61,160 questions about 18,313 texts, 85 minutes of reading and 11 of learning; how
often the whole answer is among the places asked for (2,500 questions about other articles):

| | numbers per question | 5% asked for | 10% | 20% |
| --- | ---: | ---: | ---: | ---: |
| over a glance of 8 to 64 tracks, learned (see above) | 320 and the glance | 53.2% | 75.6% | 90.5% |
| **from the question alone: one vector, and a short one per word piece** | about 1,060 | **59.7%** | **79.5%** | **91.2%** |
| **the same, smaller (128 numbers and 32 per word piece; want-alone-128)** | 500 | **59.3%** | **78.8%** | **91.7%** |
| smaller still (64 and 16; learned half as long) | 250 | 54.4% | 74.7% | 89.4% |
| one vector of 320 numbers only (also half as long) | 320 | 51.5% | 72.1% | 87.6% |

So a question finds its place better without having seen anything of the text than after a thin glance, if it may also say its words. And it knows how sure it is: asked for as many places as it takes to be half sure, the whole answer is among them in 71.7%
with 8.7% of the text, 90% sure: 95.4% with 25.5%.

*In answers (275 practice questions about 64 paragraphs; the 404 test questions come once, at the end).* In brackets the numbers per piece, the question's own 8 among them:

| what comes back | 5% asked for | 10% | 20% | as many as it takes to be 70% sure |
| --- | ---: | ---: | ---: | ---: |
| 256 tracks for each place, over the line as it was (own-plain) | 55.3% (22) | 61.5% (35) | 68.7% (60) | 65.5% (39) |
| **all 6,144 numbers for each place** (glance-practice-alone-exact) | 57.5% (330) | 68.4% (634) | **78.9%** (1,248) | |
| the words at the same places, as text | 53.5% | 58.9% | 65.8% | |
| *for comparison:* 64 tracks for every place, nothing asked for | 46.2% (64) | | | |
| that glance, and what the heads ask for over it | | 69.5% (84) | | |

- **The asking is no longer what limits it.** With 20% asked for the whole answer is among it in 95% of the questions (with the heads' own blind thought in 68%).
- **The signal beats the words at the same places here, too:** with all its numbers by 13.1 points with 20% asked for (7.7 to 18.8), by 9.5 with 10% (3.5 to 15.6). 12 of the 64 paragraphs were among those the maps had practised on; on the other 52
  it is 78.0 against 63.2%. A fragment of text often does not say what it is about; a fragment of memory was made by a model that had read everything before it.
- **Over the line the signal does not beat the words.** "Right" means that an accepted answer is in what Qwen says, and that flatters long answers: over 256 tracks it says 4.4 words with 20% asked for, from the words 2.4. Counted by exact matches (and by F1), with 20% asked for: the line
  46.9% (63.2), the words 57.8% (68.2), all numbers 64.0% (77.6). From coarse numbers Qwen cannot tell where an answer ends.
- **Now the line is the bottleneck:** 256 tracks for the fetched places lose 10.2 points against all numbers (5.0 to 15.6) with 20% asked for, 6.9 with 10%. It learned to carry whole texts, where one place makes up for another. Even the 1,024 strongest components, 97.8% of
  what moves in a memory, lose 5.8 points (1.8 to 10.1).
- **Many places coarsely are better than a few finely (glance-practice-split-*, the request with 500 numbers).** At 30 numbers per piece a fifth of the places on 128 tracks brings 64.0%, a tenth on 256 brings 60.0%. Further on: 66.2% at 43 (30% on 128), 67.6% at 55 (40% on 128),
  65.1% at 56 (20% on 256), 71.6% at 81 (30% on 256), 73.1% at 212 (20% on 1,024).
- **Practising the exchange made it worse, by my own mistake (`talk.py --told 1`; talk-alone, glance-practice-talk-alone-256).** 2,000 steps from own-plain, 1.7 hours. So that the line would learn from every question, the answer's places were always among those that came back, whatever the
  request had asked for. That was practice with the answer in the hand: the line learned to say what is there instead of what fits. Answers got shorter and more exact (exact matches with 10 / 20% asked for 54.5 / 50.2% instead of 45.1 / 44.7, same request), but too short ("28 April" instead
  of "28 April 2015"), and more places no longer help: right 56.7 / 53.5% instead of 60.0 / 65.1. The tests go on with the line as it was.
- **Signal and words err in different places, so let both speak (glance-practice-hybrid-*).** With 20% asked for, over the line, each is right in 66 to 69%, at least one of them in 78.9%. The signal knows better which thing is meant, the words have the names letter by letter
  ("William Hulbert", not "William H. Huxtable"). The words of the places cost a few bits more. In one view with the signal they disturb (59.3%, on 128 tracks). In two views that write one answer together, letter by letter (`vote.py`'s rule "product"), they bring 72.0% on 128
  tracks (33 numbers per piece), 70.5% on 256 (59), and with 30% asked for 74.9% (86): 8.0 points more than the signal alone (2.9 to 13.3), 5.5 more than the words alone (1.8 to 9.2); 63.6% exact matches instead of 42.5 and 58.2.
*The test (glance-alone, glance-sentence*; the 404 questions, once, with what practice had chosen: the request with 500 numbers, 128 tracks, the line as it was):*

| what Qwen gets of the paragraph | numbers per piece | right | exact matches | F1 |
| --- | ---: | ---: | ---: | ---: |
| nothing but the signal from the 20% it asks for | 30 | 68.8% | 47.8% | 63.7 |
| signal and words from the 20% | 33 | **76.7%** | 64.4% | 76.1 |
| **signal and words from the 30%** | 47 | **80.4%** | 63.6% | 76.4 |
| only the words from the 20 / 30% | | 67.1 / 68.6% | 59.2 / 59.2% | 69.2 / 70.7 |
| all 6,144 numbers from the 10 / 20% | 634 / 1,246 | 67.1 / 72.0% | 58.9 / 56.9% | 71.0 / 72.0 |
| the sentence that holds most of its request, as text; the best two | | 75.0 / **79.2%** | 66.8 / **71.0%** | 77.4 / **80.1** |
| the sentence that a search model picks, as text: BM25, MiniLM, bge | | 67.3 / 67.8 / 69.8% | 60.6 / 60.6 / 62.6% | 71.0 / 70.8 / 73.5 |
| the same with ColBERTv2 / its small sibling | | 73.8 / 72.8% | 65.6 / 64.9% | 76.6 / 75.6 |
| two sentences picked by MiniLM / ColBERTv2 / its small sibling | | 74.3 / 75.2 / 76.2% | 66.1 / 67.1 / 67.6% | 75.7 / 76.8 / 76.9 |
| *everything, blurred:* 64 / 96 / 128 / 256 tracks for every piece | 64 / 96 / 128 / 256 | 53.0 / 65.8 / 72.3 / 73.3% | 49.0 / 60.6 / 67.6 / 69.3% | 61.3 / 72.7 / 76.6 / 77.5 |
| *everything:* the whole memory / the text itself | 6,144 / | 77.0 / 77.5% | | |

- **Without a word: 68.8% with 30 numbers per piece,** 15.8 points more than 64 for everything (11.3 to 20.4). A third of the numbers for the same answers (96 for everything: 65.8%).
- **With the words of the places it is as good as reading it all:** 80.4%, 7.2 points above 256 tracks for everything (1.9 to 12.9), 11.9 above the words alone (8.6 to 15.2). In exact matches it stays behind the best two sentences as text (63.6 against 71.0%).
- **The thought finds a sentence as well as the best ready-made search models, or better:** its best one brings 7.2 points more than MiniLM's (3.2 to 11.8), 5.2 more than bge's (2.3 to 8.1), and is level with ColBERT's (+1.2, -1.9 to 4.5, and +2.2, -0.8 to 5.6); its best two
  are 5.0 points ahead of MiniLM's (1.3 to 8.8), 4.0 of ColBERTv2's (0.7 to 7.5) and 3.0 of its small sibling's (0.0 to 6.1).
- **Practice had flattered the signal.** All its numbers from 20% of the places gave 78.9% there and give 72.0% here, only 5.0 points more than the words (0.7 to 9.2). Few of the practice paragraphs had been in the maps' own training, but 61 of their 64 articles.
- **The rest of the catch:** still per question. But 4.2 questions about a paragraph now cost 4.2 times 30 numbers, as much as 128 for everything once.

**One thought, a whole library (`want.py --among`, `seek.py --want`; want-library, seek-want).** A request that depends on the question alone can go past many memories at once: its best place anywhere is the answer to "where?". For that the places of 16 texts compete in
practice, up to four of them paragraphs of the same article (want-library: 3,000 more steps from want-alone, 35 minutes on the processor; want-library-2: 3,000 more, up to eight of an article, and the question's words also count anywhere in a text). How often a right passage comes first, and is among the first three:

| | 175 Wikipedia paragraphs, 350 questions | the ten papers in full, 715 passages, 60 questions |
| --- | ---: | ---: |
| **one thought of Qwen's, held against SmolLM2's memories** (seek-want-2) | **93.1 / 98.0%** | **66.7 / 71.7%** |
| the same after the first 3,000 steps (seek-want) | 90.9 / 97.4% | 60.0 / 73.3% |
| the same after 3,000 more with spelling (seek-spell, see below) | 92.6 / 98.3% | 56.7 / 75.0% |
| word search (BM25) | 89.4 / 96.3% | 43.3 / 55.0% |
| search models with one vector per text: MiniLM, bge | 87.1 / 97.7%, 90.6 / 98.9% | 28.3 / 43.3%, 35.0 / 51.7% |
| search models with a vector per word piece: ColBERTv2, answerai-colbert-small | 96.3 / 99.7%, 97.1 / 99.7% | 55.0 / 78.3%, 61.7 / 78.3% |
| the thought and word search added up | 94.6 / 98.3% | 63.3 / 80.0% |
| the thought and ColBERTv2 added up | 97.4 / 99.7% | 68.3 / 80.0% |

- **On the papers one thought does what 21 seconds of going through every passage did** (Qwen holding the question against each of the 715 memories, library-papers-small: the right passage first in 56.7%, among three in 75.0%), in 0.15 seconds on the processor. Against word search
  it is ahead by 23.3 points at first place (10.0 to 36.7) and 16.7 among three (3.3 to 30.0). The three versions of the request have a right passage first in 57 to 67% and among three in 72 to 75%: with 60 questions that is how much chance there is in these numbers.
- **The fair rival is ColBERT,** built for exactly this and trained on hundreds of thousands of search questions. It is ahead on Wikipedia (3.1 points at first place, 0.6 to 5.7), on the papers it is level: ColBERTv2 is 11.7 points behind at first place (0.0 to 23.3) and 6.7 ahead
  among three (-3.3 to 16.7). What the thought has instead: no model of its own (four small matrices between two language models that stay as they are), no second reading of the library, and what it finds comes back as memory, ready to answer from.

**From the question to the answer in ten papers (library-papers-small-thought).** The thought goes past all 715 memories; from the best three passages the signal (128 tracks) and the words of 30% of the places come back, Qwen answers behind each, and the likeliest answer counts as before
(`vote.choose`). Right answers, small Qwen, 60 questions, by the letter:

| who finds | what Qwen gets | the likeliest of three | only the first one |
| --- | --- | ---: | ---: |
| **the thought** | signal and words from 30% of the places | 41.7% | **48.3%** |
| the thought | the texts | 41.7% | 41.7% |
| ColBERT's small sibling | signal and words | 38.3% | 46.7% |
| ColBERT's small sibling / ColBERTv2 | the texts | 46.7 / 46.7% | 40.0 / 36.7% |
| BM25 | the texts | 35.0% | |
| Qwen itself, passage by passage, 21 seconds per question | the memories / the texts | 46.7 / 50.0% | |
| the right passage given | signal and words from 30% / all of the memory / the text | 70.0 / 71.7 / 70.0% | |

- **With the right passage in hand 47 numbers per piece and its words now do as well as the text on hard papers, too** (70.0%; a line of 256 tracks for everything: 61.7 and 68.3%, two trainings).
- **Choosing among three spoils it:** the thought had the right passage first in 66.7% of the questions, after the choice by the likeliest answer it is 55.0%. From the places that fit a question best every passage looks convincing. That only the first one should count is a rule made
  after seeing this, so it needs another test. With 60 questions none of these differences is certain (thought and signal against ColBERT's small sibling and text, only the first: +8.3, -3.3 to 20.0).

**A second thought: questions that can only be asked once the first answer is there (`second.py`, `data/hotpot/make.py`; second, second-spell).** "The actor playing Father Gabriel Stokes was born when?" One text names the actor, another one has the date, and the question does not say
whom to look for. HotpotQA has 29,759 such questions to practise on and 2,711 to test (the first text names the second one's subject, the question does not, and the answer stands in the second text alone). Now the exchange goes on for a second turn: Qwen's thought goes past the
memories of all texts, the best fitting 20% of the places come back from the best text, Qwen takes in the question again with these places in front of it (all of them on 1,024 tracks, and nothing else), and thinks again. Both models and the sender's keys stay as they are; how
Qwen turns its states into a request is learned for each turn, from 5,507 questions and their texts. The test: 300 other questions, a library of 2,934 paragraphs, eight for every question that a word search had found for it and that do not help.

*First attempt: two thoughts worse than one.* With the request for one-step questions as the first thought, the text with the answer came first in 19.3%, with a single thought in 25.3%. A request that only knows one-step questions runs straight for the answer: asked "born when?"
it goes to some text with a date of birth, and has the text to start from first in 22.3% of the cases (ColBERT: 78.7%). So the first thought has to learn to ask for what leads on: the place where the first text names the second one's subject.

*Spelling.* Even so it found the right text to start from in only 48% of 400 practice questions (among 1,196 texts). What was missing were the letters: a thought carries what "Gabriel Stokes" means, not how it is written. So the vector of every word piece of a question may now also
say which piece it is, and the key of every place in the memory as well, in the same 64 numbers: one matrix for each model's own table of word vectors, begun with what both vocabularies share (canonical correlation over the 39,237 pieces that both have; a piece that was not used
for it finds its twin among all of them in 95.9% of the cases). Then learned on:

| the text to start from, among 1,196 (400 practice questions) | first | among three |
| --- | ---: | ---: |
| a request for one-step questions | 26.0% | 41.5% |
| learned to ask for what leads on | 48.2% | 66.5% |
| **the same, and it spells** | **81.0%** | **93.0%** |

*Pointing back.* The second thought has to pass on a name that Qwen has only just read, and names do not fit into a few numbers of meaning. People point: "when was *he* born?" So does the second request. The sender knows which places it has just sent and how well each of them
fitted, and looks for their words elsewhere by itself, near a place and anywhere in its text. That costs no number at all.

| the text with the answer, among 2,934 (300 test questions) | first | among three | among ten |
| --- | ---: | ---: | ---: |
| one thought, straight for the answer | 25.3% | 44.0% | 63.3% |
| two thoughts | 34.3% | 52.3% | 70.7% |
| two thoughts, following up the best three first texts | 37.0% | 54.7% | 73.7% |
| two thoughts, with spelling and pointing back | 56.3% | 66.7% | 78.0% |
| **the same, following up the best three first texts** | **57.3%** | **70.0%** | **83.7%** |
| with text: word search (BM25), one step / two steps / two with the best sentence only | 14.3 / 31.0 / 27.7% | 29.7 / 45.0 / 46.3% | 61.0 / 66.7 / 65.7% |
| ColBERT's small sibling, the same | 14.0 / 29.0 / 27.7% | 57.0 / 46.7 / 45.3% | 83.3 / 67.7 / 67.3% |
| ColBERTv2, the same | 11.3 / 11.7 / 19.3% | 43.3 / 22.7 / 32.7% | 74.3 / 39.7 / 52.7% |
| one vector per text: MiniLM, one step / two steps (second-rivals) | 9.3 / 31.3% | 31.7 / 47.3% | 60.3 / 70.3% |
| bge | 14.7 / 46.3% | 53.7 / 66.7% | 82.7 / 81.0% |
| **Qwen3-Embedding-0.6B, the strongest rival** | 6.7 / 48.0% | 40.7 / 67.0% | 68.7 / 85.0% |

(Two steps with text: the search gets the question, then the question together with the text it found first, or with the best sentence of it.)

- **Two thoughts find what one cannot:** 34.7 points more than one (28.3 to 41.3).
- **Against the best search with text the lead is smaller than it first looked.** The first comparison had word search and ColBERT's small sibling (26.3 and 28.3 points behind), and that is what went out on the afternoon of the 25th. Search models with one vector per text take a question with a whole
  text behind it much better: Qwen3-Embedding-0.6B, as large as the reader itself, is 9.3 points behind at first place (2.0 to 17.0) and level among three (-3.0, -9.7 to 4.0) and ten (+1.3, -4.3 to 7.0), bge 11.0 behind (3.3 to 18.7). In fairness the other way: Qwen's two requests have
  practised on 5,507 questions of this kind, the search models have not. (26 December: now one has, and it is ahead; see "The rival practises, too" below.)
- **Spelling and pointing back make 20.3 points of the step from one thought to two** (13.0 to 27.7). Pointing back worked before anything was learned for it: behind the right first text the answer's text came first in 61.2% of the practice questions right away, in 80.8% after 500 steps (without both: 51.2%
  after 3,000).
- The first thought finds the text to start from in 71.7% (one that goes straight for the answer in 25.3%). Then the second one is right in 71.6%, otherwise in 17.6%.

- One more thing went wrong on the way: at first the text that is already there took part in the second turn's practice. Its own words fit best what the request points back at, so the pointing was being unlearned.

*Answers (the same 300 questions; Qwen gets what comes back from the one text that was found, 30% of its places):*

| | right |
| --- | ---: |
| nothing at all | 2.7% |
| one thought, signal only / signal and words | 15.3 / 14.7% |
| **two thoughts, signal only / signal and words** | **32.7 / 34.0%** |
| BM25 / ColBERT's small sibling, one step, Qwen reads the text | 10.7 / 9.3% |
| the same in two steps | 18.7 / 19.0% |
| the same in two steps with the best sentence only | 15.7 / 16.0% |
| bge / Qwen3-Embedding-0.6B in two steps | 29.0 / 27.7% |
| the right text handed over: the second thought's places, signal only / signal and words | 55.3 / 58.7% |
| the right text handed over, read by Qwen | 59.0% |

- **Two thoughts answer more than twice as many as one** (+19.3, 13.7 to 25.0). Text found by the strongest search in two steps and read by Qwen brings 29.0% (bge), two thoughts 34.0% with the words of the places (+5.0, -1.3 to 11.3: likely, not certain) and 32.7% without a word (+3.7, -2.7 to 10.0).
- Where the right text was found (57.3%), 57.0% are right, elsewhere 3.1%. With the right text in hand the second thought's places bring as much as reading all of it (-0.3, -4.7 to 4.0). What is left to gain lies in finding, and in a reader of half a billion parameters.
- An example: "Elle Royal's video 'What Can I Say' went viral after she was featured as 'Female Artist of the Week' by a video blog founded in what year?" The first thought brings places from "Elle Royal", the second one goes from there to "WorldStarHipHop". 2005, right.

**Asking until it knows (`turns.py`, `bring.py`; turns-signal, turns-bare, turns-what).** So far I prescribed how many thoughts a question gets. Now one-step questions (SQuAD) and two-step ones (HotpotQA) lie in one pile about one library, 12,000 to practise on, and the reader is to notice by itself whether what came back is
enough.

*First attempt: a success that was none.* After the first thought, one direction in Qwen's state behind the places that came back was to say "enough" or "ask on". On 600 test questions it was right in 96.7%, and with it Qwen gave 50.0% right answers, against 50.2% when it was told what each question needs (always
one thought 40.7%, always two 24.5%). It looked finished. The control: the same direction learned from the question alone, before anything has come back, is right in 97.1% of the practice questions (behind the places 98.0%). The two kinds of questions come from two collections, and their style gives them away. Where the
first thought had brought a wrong text, Qwen still said "enough" in 90% of the one-step questions; where it had happened to bring the answer to a two-step question right away, it said "not enough" in 95%. It had noticed what kind of question it was, and nothing about what it knew.

*So every question is learned from behind several texts:* the right one, the one that only leads on, and the ones that the request itself would have brought by mistake (2,000 questions, 8,000 looks). Now the style of a question says nothing, by construction: from the question alone the right text is above a wrong one in
50.0%. The reader's state says one of three things: this is enough; it leads on (a second thought starts from here); neither (the next best text, please). It is three straight directions in the state at the question's last piece, nothing else; bent paths on the same states were no better.

*What has to come back so that the reader notices? (turns-what: the same questions and the same texts of the first turn, different things in front of Qwen; 400 questions that nothing was learned from)*

| in front of the reader | the right text above a wrong one: one step | two steps | loss |
| --- | ---: | ---: | ---: |
| the 20% of the places that it asks for | 84.8% | 79.7% | 0.671 |
| their words as text | 85.2% | 82.4% | 0.625 |
| 40% | 93.3% | 87.6% | 0.518 |
| **the 20% and the text's first 12 places** | **90.0%** | **96.1%** | **0.484** |
| the same as text | 92.4% | 97.4% | 0.451 |
| the whole text as a signal | 96.7% | 96.7% | 0.383 |
| the whole text, read by Qwen | 96.7% | 98.0% | 0.327 |

A text has to introduce itself. The places that fit best were chosen because they fit, those of a wrong text, too; what is missing is whom or what the text is about, and that stands at its beginning. Twelve places more (a paragraph has about 150) are worth more than twice as many of the best fitting ones. So they always
come along now.

*The search.* The reader's beliefs lie on rankings. At first all of it lies on the ranking of the first thought; when a look says "this leads on", so much of it goes to the ranking of the second thought from there, and as much as it says "neither" stays with the texts that are left. The next look goes wherever the
belief is greatest. When the belief in "enough" passes a half, Qwen answers; if it never does, it answers from the look that came closest. What the state says and how sure the search was are weighed with a dozen numbers learned on the 400 watched questions.

*And for the answer (the same 400 practice questions with their right texts given, signal and words in two views):* 72.0% right from 30% of the places, **77.0% with the first twelve besides** (+5.0, 2.8 to 7.5); from 20% and the first twelve 70.5%; with both texts of a two-step question in front, 74.5%; Qwen reading the
last text itself 72.0%, both texts 68.2%. So the introduction comes along for the answer, too. (Practice paragraphs flatter the maps, which were trained on articles of this half of SQuAD.)

*Practice: how often it settles on the right text (400 watched questions among 6,825 texts, at most six looks, answering at a belief of 50%)*

| | found | one step | two steps | looks | when it says "enough", right |
| --- | ---: | ---: | ---: | ---: | ---: |
| thoughts, only the 20% asked for (turns-bare) | 73.5% | 79.2% | 67.4% | 2.9 | 82.9% |
| **thoughts, and every text introduces itself** | **77.2%** | 84.5% | 69.4% | 2.6 | 87.0% |
| the rival: bge finds whole texts, Qwen reads them | 88.2% | 91.8% | 84.5% | 2.2 | 92.5% |

The rival does everything the same with text: the search model finds texts by the question, then by the question with what was found; the reader reads them in full; three directions in its state are learned from the same number of questions. What the state and the search say together is right about 86.5% of the looks without
introductions, 89.2% with them, 88.0% for the rival; the state alone 80.4 / 83.6 / 85.0%, the search alone 78.9 / 79.6 / 74.0%. Each knows something that the other does not.

*The test (300 questions of either kind, the ones of the second thought and new one-step ones from SQuAD's other half; one library of 3,842 texts; settings as practice chose them):*

| | right | one step | two steps | settled on the right text | looks |
| --- | ---: | ---: | ---: | ---: | ---: |
| with text: bge finds one, Qwen reads it | 35.7% | 60.7% | 10.7% | 44.7% | 1 |
| with text, the usual way: the best three / five at once | 41.7 / 41.3% | 60.7 / 56.0% | 22.7 / 26.7% | (among them 70.0 / 80.3%) | 1 |
| one thought for every question | 41.0% | 65.7% | 16.3% | 50.0% | 1 |
| one or two thoughts, going by the style of the question | 47.7% | 63.0% | 32.3% | 63.3% | 1.5 |
| one or two thoughts, told which | 50.0% | 65.7% | 34.3% | 66.2% | 1.5 |
| **thoughts, until it knows** | **52.2%** | **69.3%** | **35.0%** | **67.5%** | 2.6 |
| with text, one or two steps, told which | 44.8% | 60.7% | 29.0% | 60.5% | 1.5 |
| **with text, until it knows** | **56.8%** | **68.3%** | **45.3%** | **78.0%** | 2.9 |
| the right texts given, places of them / read | 70.2 / 68.8% | 79.0 / 78.7% | 61.3 / 59.0% | | |

- **Noticing for itself is worth more than being told** how many steps a question takes (+2.2, -0.3 to 4.7: likely), and more than guessing it from the question (+4.5, 2.0 to 7.2). Against one thought for everything it is +11.2 (7.3 to 15.0), against the usual three texts at once +10.5 (6.2 to 15.0).
- **But the rival with the same ability is ahead:** -4.7 (-9.0 to -0.3). On one-step questions the two are level (+1.0, -5.0 to 7.0), on two-step ones thoughts are 10.3 points behind (4.0 to 16.7). Told how many steps to take, thoughts had been ahead of text (50.0 against 44.8%): text gains 12 points from noticing for itself, thoughts 2.
  Why, the next table shows.
- **What Qwen takes in:** 104 places of memory per question, against 363 pieces of text. No word goes out in either direction until the answer, where the words of the places come along.
- **It knows how sure it is.** Where it says "enough" (79.0% of the questions) 59.9% of the answers are right, elsewhere 23.0% (text: 65.0 and 36.1%).
- For text alone this is a finding of its own: the same small search model and the same small reader give 41.7% with the best three texts in view, and 56.8% if the reader looks at one text at a time and three learned directions in its state say when to stop and from where to go on.

*Why the second turn is weak (turns-what): behind the first text that leads on, is this the right second one? The same questions and texts, 214 pairs of a right one and a wrong one:*

| in front of the reader | the right second text above a wrong one | loss |
| --- | ---: | ---: |
| both texts, 20% and the first twelve places of each, as a signal | 82.7% | 0.653 |
| the second text alone, the same | 83.6% | 0.614 |
| both, 40% of the second | 85.0% | 0.578 |
| both, all of both | 86.0% | 0.519 |
| **the words of the 20% and the first twelve of each** | **94.4%** | 0.449 |
| the second text alone, read by Qwen | 93.5% | 0.338 |
| both texts, read | 98.1% | 0.287 |

More signal hardly helps, a few dozen words do. The first turn asks whether a text is about what the question asks about; there the signal is as good as words. The second one asks whether this is the one whom the first text named, and that hangs on letters. A signal carries what a name means, not how it is written:
the weakness that the requests lost with spelling is still there in what comes back. For the answer the words of the places have come along all the time. Next they will come along for judging, too (below, "Names have to be spelled").

Close to this: a small network on a model's states while it writes decides about another search (Probing-RAG, https://arxiv.org/abs/2410.13339), and LAnR (https://arxiv.org/abs/2604.17866) has a head that says stop once all texts are there; both within one model, with text coming back. HALT (https://arxiv.org/abs/2608.02009) checks claim by claim
with a second model. Adaptive-RAG (https://arxiv.org/abs/2403.14403) sorts questions before anything is read; where none of its strategies answers one, its label is the collection that the question comes from, which is the trap above.


**Names have to be spelled (`turns.py`, `library.Counted`; turns, turns-2, turns-names).** The night's plan was to let the words of the places help to judge. That helps, and hardly matters; looking at where the search goes wrong did.

*Words for judging.* The reader takes in the question twice now, behind the signal of the places and behind their words, and both states together say enough / leads on / neither. For the second text of a question the right one is above a wrong one in 94.7% instead of 82.7%, as the trial had promised, and state and search
together judge 90.9% of the looks correctly instead of 89.2%. On the 600 test questions it settles on the right text more often (70.8 against 68.0%, +2.8, 0.3 to 5.3), but the answers stay where they were (52.7 against 52.2%, +0.5, -1.5 to 2.5). The text rival has 56.8%.

*A second thought learned behind introduced texts* (turns-2; so far it had learned to start from the places asked for alone) finds the right second text about as often: 75.1 against 73.1% of 193 practice questions, and the whole search settles on the right text as often (78.8 against 79.8%). It saves one pass of the reader per look, so it stays.

*In the wild it was worse than one thought.* On the sixty questions about ten papers the whole search gives 38.3% right (it settles on the right passage in 58 to 60%), text with the same ability 35.0% (52%). A single thought that goes straight for the answer had reached 48.3% there.

*Where the search goes wrong.* In 98 of the 300 two-step test questions the first look did not go to the text that leads on (in 22 of them already to the last one, which is as good); in 54 of the 98 bge had it. Reading them side by side showed one pattern. "What continents are the Moneuptychia found in?": the thought goes to a batfish off
Galapagos, while a text begins "Moneuptychia is a genus of satyrid butterflies". "The birthplace of George McCall Theal is a port city of what bay?": it goes to a cheese maker. The very name stands in the right text, word for word, and the thought runs past it: it carries what a name means, and a name that the models have hardly ever seen
means nothing to them. The spelling that the requests had learned (the word pieces' vectors) is too blurred for that. For search models this has been known since 2021 (Sciavolino et al., https://arxiv.org/abs/2109.08535: a trained search model finds 50% where counting words finds 72%). We should have looked for it earlier.

*So a request takes the words along, as they are written.* The question's words go to the sender beside the thought, and count for a text as in any word search (BM25, rare ones more); with the second thought also the words of the places that came back, which the sender knows already. Two numbers per turn say how much each counts, from the 400
watched questions (the shares below are measured on questions that these two numbers were not learned from):

| the right text first, among 6,825 | first look | second look (behind the text that leads on) |
| --- | ---: | ---: |
| the thought alone | 78.5% | 75.1% |
| the words alone | 75.0% | 75.6% |
| **the thought and the words** | **85.8%** | **92.7%** |
| bge alone | 82.5% | 68.4% (question and whole text) |
| bge and the words | 86.5% | 74.6% |
| ... with the question and the best three sentences of the first text | | 77.7% |
| Qwen3-Embedding (0.6B) and the words | 87.8% | 74.6% |
| bge and the words, with the places that the thought had chosen from the first text | | 87.6% |
| bge and the words, with a search that Qwen writes itself (the small one / one three times its size) | | 82.9 / 80.3% |

- **On the first look the words close the gap,** on the second one they open it: from the thought alone to both it goes up by 7 and by 18 points. The two know different things. The thought knows what is missing now, the words say whom it is about.
- **My rival had been too weak in the second step** once more. With the whole first text in its search bge finds the second one in 68%, with the best three sentences and the counted words in 78%. It gets that version from now on.
- **Asking in words of its own is worse than thinking.** Language agents write down what to look for next. With five worked examples the same Qwen writes "Elif Şafak year of birth" or "Joel Selwood height", which looks right and is, mostly; it finds the text in 82.9%, the thought in 92.7%. A Qwen three times its size writes no better searches (80.3%).
  A thought costs one pass over the question, a written search 0.75 seconds.
- **Two halves of an exchange:** what the first thought chose from the first text helps a search model, too (87.6 instead of 77.7%), and the second thought is worth another 5 points on top.

**A language of their own? (`symbols.py`; runs/symbols)** If the names go along as they are written, how much is there left to say? A request is one vector of 320 numbers for what is wanted, and one of 64 for every piece of the question (16 of them on average, 21 in the questions of two steps). The one vector alone finds
no text at all (0 of 400): it says what kind of place is wanted, a date or a name; what it is about, the pieces say. So a thought is something like a sentence. Then its words can be counted. The vectors of all practice questions are sorted into 256 kinds (k-means; an error counts as much as it changes a fit), and from then on every piece is one
of 256 symbols, a byte, and what is wanted two. Always together with the counted words:

| what goes to the sender besides the known words | bytes | first look | second look |
| --- | ---: | ---: | ---: |
| nothing | 0 | 75.0% | 75.6% |
| "go on from there": it points back at the places that came back, which the sender knows | 0 | | 80.8% |
| **two symbols for what is wanted, two for the pieces that say most** | **4** | 78.8% | **86.0%** |
| two and six | 8 | 79.8% | 87.6% |
| two, and one for every piece | 18 / 23 | 81.2% | 88.6% |
| the same from 4,096 symbols | 28 / 35 | 80.5% | 90.7% |
| two, and eight for every piece | 133 / 171 | 85.0% | 91.7% |
| the six pieces that say most as vectors, and what is wanted (704 numbers) | | 86.8% | 92.7% |
| the whole request (1,371 / 1,673 numbers) | | 85.8% | 92.7% |
| *for comparison:* the best search with text | 80 / 400 | 87.8% | 77.7% |
| *for comparison:* a search in Qwen's own words | 25 | | 82.9% |

- **On the second look a few symbols are enough.** The sender knows the question's words by then, and which places it sent; what is new is what Qwen makes of them, and that fits into a few bytes. Eight symbols are 11.9 points ahead of the known words alone (6.7 to 17.1), and 4.7 of a search that Qwen writes in English (-1.0 to 10.4: may be chance), at a third of its length.
- **On the first look they help less** (+4.8 over the words alone). There the pieces have to say what the question is about, and 256 kinds of words are too few for that; it takes eight symbols for every piece to come near the vectors.
- **Six pieces of a question are enough,** on either look: the others say nothing. Seven in ten pieces fall into a handful of symbols that hold "the", "of", "was", commas.
- **Many symbols have a meaning that a person sees.** For the pieces (second look, six said): 133 gathers "year", "date", "dynasty", "period"; 138 "father", "husband", "mother", "son", "wife"; 81 "city", "town", "village", "county"; 137 "singer", "politician", "artist", "musician"; 135 "founded", "founder", "founding"; 164 "name", "called", "titled", "dubbed". And the first of the two for what is wanted sorts
  by the kind of answer, more finely than one would by hand: 166 how many, 96 population, 127 nickname, 162 profession, 86 founded in what year, 240 river or mountain; 222, 210 and 121 all stand for a year of birth, of a singer, an actress, an author; 48, 69 and 253 for a nationality, of a player, an actor, a director. Nobody taught them that.
- **Practising with symbols (`second.py --symbols`) has not worked so far.** 500 steps from the finished requests made both the symbols (91.2 to 86.0% among 1,194 texts) and, for comparison, the vectors worse (93.8 to 90.8%). The other texts of a step are drawn at random, nearly all are easy, and the request unlearns to leave to the words what the words can do. Texts that share words with the question are next.


**The one who has read knows best (`turns.py --both`; turns-both).** SmolLM2 had been an archive so far. It searched and sent places; whether a text is enough, Qwen alone decided, from a fifth of it. But SmolLM2 has read its texts, all of each, and since names have to be spelled it has the question's words, too. So it takes in the question behind its own text
(in the second turn behind both), and three straight directions in *its* state say enough, leads on, or neither, learned from the same looks as Qwen's. 9,752 looks, 1,449 of them asked for by the requests themselves and watched; with names in the search the wrong texts among them are harder to tell from the right ones than before:

| who says it | right | loss | the right text above a wrong one: one step | the one that leads on | the second one |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen, behind the signal of the places and behind their words | 77.3% | 0.554 | 89.8% | 91.1% | 90.2% |
| **SmolLM2, behind its own text** | 81.0% | 0.488 | **95.6%** | 91.9% | 92.7% |
| **both** | **82.5%** | **0.435** | 92.2% | 94.4% | 93.7% |

The sender knows better than the reader whether it knows. It says so before layer 24 of its 32 most clearly (79.8% from that state alone). Two opinions are better than either, and more practice would still help: from half as many questions the loss of both is 0.488. That a model knows whether it can answer, also from a text in front of it, is known within one model
(Kadavath et al., https://arxiv.org/abs/2207.05221), and so is that the relevance of a text can be read off a model's states along a straight line (Bernardelle et al., https://arxiv.org/abs/2607.15555). Here it is the other model that says it, about a text that the reader has not seen in full, and it costs the reader nothing.

*Practice: how often the search settles on the right text (400 watched questions among 6,825 texts, at most six looks)*

| | answering at a belief of | found | one step | two steps | looks |
| --- | ---: | ---: | ---: | ---: | ---: |
| the evening before (thoughts search, the words of the places help to judge) | 70% | 79.8% | 87.4% | 71.5% | 3.2 |
| **the question's words search, too** (turns-names) | 70% | 88.0% | 89.4% | **86.5%** | 2.8 |
| **and the sender says what it knows** (turns-both) | 70% | **89.0%** | 91.3% | 86.5% | **2.3** |
| the same, more careful | 90% | 89.8% | 90.8% | 88.6% | 3.3 |

*The test (the same 600 questions and 3,842 texts as the evening before; patience and belief as practice chose them: six looks, 90%)*

| | right | one step | two steps | settled on the right text | looks |
| --- | ---: | ---: | ---: | ---: | ---: |
| one thought for every question, words included | 43.2% | 72.3% | 14.0% | 52.3% | 1 |
| one or two thoughts, told which | 55.2% | 69.7% | 40.7% | 73.0% | 1.5 |
| thoughts until it knows, the evening before | 52.2% | 69.3% | 35.0% | 67.5% | 2.6 |
| **thoughts and spelled words, both say whether it is enough** | **61.5%** | **73.3%** | **49.7%** | **80.2%** | 3.4 |
| the same, answering at a belief of 70% | 60.7% | 73.0% | 48.3% | 79.3% | 2.4 |
| text until it knows, the evening before | 56.8% | 68.3% | 45.3% | 78.0% | 2.9 |
| the right texts given | 71.5% | 79.0% | 64.0% | | |

- **+9.3 points in a night** (6.5 to 12.3), +14.7 on questions of two steps (9.7 to 19.7). Against the text rival of the evening before +4.7 (0.5 to 8.8). That rival had neither the counted words nor the sender's opinion, nor any practice; it gets all three below.
- Where it says "enough" (58.7% of the questions at 90%) 73.3% of the answers are right, elsewhere 44.8%.
- **The judge is stricter than HotpotQA's own.** An answer counts if an accepted one stands in it as a whole, and HotpotQA accepts one: "Seoul" is wrong where it says "Seoul, South Korea". If one of the two has to contain the other, it is 68.7% (75.7 and 61.7), with the right texts given 80.3%. `turns.py --judge` gives both, and F1 (65.6).

**In the wild: 215 questions by biomedical experts (`turns.py --medicine`, `data/mrqa/make.py`; turns-both).** BioASQ's questions about abstracts from PubMed, as MRQA's shared task gave them out ("ROSIER scale is used for which disorder?", "Which gene is mutated in ... Naxos disease?"). 1,490 abstracts in 2,605 passages make one library; several may hold the answer,
and any of those that the experts named counts. The maps had practised on other study abstracts, with questions that Qwen had made itself (one of the 2,605 passages was among them); no question by an expert was ever among the practice, and the requests, the beliefs and the settings come from questions about Wikipedia.

| | right | finds a right passage | looks |
| --- | ---: | ---: | ---: |
| one thought with the question's words | 51.2% | 77.2% | 1 |
| **until it knows, both say when** | **58.6%** | **86.5%** | 3.5 |
| the same, answering at a belief of 70% | 58.1% | 85.6% | 2.3 |
| the right passage given | 62.3% | | |

It holds: 7.4 points over one thought (1.9 to 13.0), and nearly what the right passage would bring. If one of answer and accepted answer has to contain the other, it is 67.0 against 70.7%. The rival that has practised, too (below), gets 60.0% here in the same way, and settles on a right passage in 90.7%: level (-1.4, -7.9 to 5.1). These questions need one text only, and there the
usual way is as good as all of this: the best five passages of its search at once give 59.1%.

On the sixty questions about ten papers in full the same search gives 45.0% (38.3% the night before), one thought with the words 46.7%, the right passage given 65.0%. Asking on brings nothing there: the first look finds a right passage in 57 to 62%, six in 65%. The rival after practice (below) gets 50.0% by asking on (-5.0 for the thoughts, -18.3 to 8.3; sixty questions are few), but only 26.7% with one search, where one thought gets 46.7% (+20.0, 8.3 to 31.7),
and 37 to 42% with the best three or five passages at once. Its practice was on Wikipedia, and so was that of the thoughts; on the text of papers the thoughts lose less.

**The rival practises, too, and is ahead again (`rival.py`; runs/rival-bge).** One thing in these comparisons was not fair. The thoughts have learned from 12,000 questions of just these kinds, bge had not. So it learned from the same ones: 800 steps, all of its 33 million numbers, the question alone for the first look, the question with the whole first
text for the second (as in multi-hop dense retrieval, https://arxiv.org/abs/2009.12756). Among the same 6,825 texts, with the counted words:

| the right text first | first look | second look |
| --- | ---: | ---: |
| the thought and the words | 85.8% | 92.7% |
| the same, and the sender looks through its best six before it sends anything (its own opinion counts) | 88.5% | 95.3% |
| bge and the words, ready made | 86.5% | 77.7% |
| **bge and the words, after the same practice** | **89.2%** | **95.9%** |

Most of what looked like the thought's lead on the second look was its practice. So "a thought finds the next text better than any search with text", which the notebook suggests in several places above, holds against ready-made search models only.

*The whole search, with the same practice for the rival.* It gets everything that the thoughts have: the counted words, SmolLM2's opinion about every text beside Qwen's, and the practice (its second search takes the question and the whole first text, as it has practised it). The same 600 questions:

| | right | one step | two steps | settled on the right text | looks |
| --- | ---: | ---: | ---: | ---: | ---: |
| thoughts and spelled words, until it knows | 61.5% | 73.3% | 49.7% | 80.2% | 3.4 |
| **text, until it knows, the search has practised** | **63.2%** | 72.3% | 54.0% | **88.7%** | 3.4 |
| text, one or two steps, told which | 59.2% | 69.7% | 48.7% | 83.3% | 1.5 |
| text, the three best at once | 39.5% | 60.7% | 18.3% | 46.5% | 1 |
| the right texts given: places of them / read | 71.5 / 68.8% | 79.0 / 78.7% | 64.0 / 59.0% | | |

- **The lead is gone.** Thoughts minus text: -1.7 points (-5.5 to 2.2), level within chance. In settling on the right text the practised search is ahead for certain (8.5 points, 5.2 to 11.8).
- **What comes back is worth more as places of a memory than as text.** Where both have settled on the right text (452 questions), Qwen answers 73.9% from the places and 70.1% from the texts (+3.8, 0.0 to 7.5); where two texts are needed, it is 6.8 points (1.9 to 11.7). With the right texts given it is the same picture (+5.0 on two steps, 0.7 to 9.3). Two whole texts
  in view confuse the small reader more than the places that its own question picks from them.
- **HotpotQA uses the same paragraphs twice.** 155 of the 3,842 texts stood in the practice pile, too, with other questions; 56 of the 600 questions need one of them. Without those it is 61.9 against 63.8%, so nothing hangs on it (`check_overlap.py`).

*All voices together (`turns.py --also practised`; runs/turns-all).* The two ways of finding know different things. SmolLM2 gets the question's words anyway and knows the texts that it has sent; so it may look for them with the practised search model as well, at no extra cost for the line. On the practice questions the thought, the counted words and the practised search together have the right text first in 93.0%
on the first look (the practised search with the words 89.2%, +3.8, 1.2 to 6.2) and in 97.9% on the second (95.9%). What comes back stays the same: places of SmolLM2's memory with their words. Beliefs as before, six looks at most, 90%:

| the same 600 questions | right | one step | two steps | settled on the right text | looks |
| --- | ---: | ---: | ---: | ---: | ---: |
| thought and words | 61.5% | 73.3% | 49.7% | 80.2% | 3.4 |
| text, the search has practised | 63.2% | 72.3% | 54.0% | 88.7% | 3.4 |
| **thought, words and practised search** | **65.8%** | **74.7%** | **57.0%** | 87.8% | 3.2 |
| the same, answering at a belief of 70% | 65.5% | 74.3% | 56.7% | 88.2% | 2.2 |
| the right texts given | 71.5% | 79.0% | 64.0% | | |

- **The best result so far:** 4.3 points over the thought and the words alone (2.3 to 6.5), 7.3 on questions of two steps (4.0 to 10.7).
- **Against the practised text search +2.7 points (-1.0 to 6.3):** ahead, but it may be chance. It does not find more in the end (87.8 against 88.7%), the further looks level that out. Told how many steps a question takes it is ahead for certain (63.5 against 59.2%, +4.3, 0.8 to 7.8).
- What makes the difference is what comes back: where both have settled on the right text, 73.0% from the places and 70.0% from the texts (+3.0, -0.6 to 6.6).
- **In the wild (runs/turns-all, 27 December):** on the 215 questions by biomedical experts 61.4%, the thought and the words alone 58.6%, the practised text search 60.0%. None of these differences is certain (+2.8, -1.4 to 7.0; +1.4, -4.7 to 7.4), but with the right passage put before it Qwen gets 62.3%: finding has almost nothing left to give there (0.9 points, -4.2 to 6.0), what is missing is answering.
  On the sixty questions about ten papers 48.3% (45.0 and 50.0%), with the right passage 65.0%: there it is finding.

And a deeper flaw showed. In all of these runs the sender knows everything: every text, the question's words, and which places it has sent. It could search alone, and nothing would have to be said; pointing back at what it sent, which costs nothing, finds the second text in 80.8%. Talking is worth something where knowledge is divided.

**Two libraries: each knows what the other has never seen (`libraries.py`; runs/libraries).** Now the reader has read the first text itself, in a library of its own. The sender has never seen it, nor the question. The second text stands in the sender's library, and everything that helps to find it has to be said. For the names there is a pointer: a straight match
between Qwen's state at the end of the question and its states at the pieces of the text that it has read, learned from where the first text names what the second one is about (5,519 questions; the same 193 watched ones as above).

| what the sender gets | bytes | the right text first | among six |
| --- | ---: | ---: | ---: |
| a search that Qwen writes (five worked examples) | 30 | 56.0% | 73.1% |
| a search that a Qwen three times its size writes | 32 | 64.2% | 76.7% |
| **the words that Qwen's state points at** | 43 | **79.8%** | 92.2% |
| the same, only counted (no search model) | 43 | 61.7% | 86.5% |
| ... and eight symbols for the rest of the thought | 51 | 76.2% | 93.8% |
| ... and the rest of the thought as vectors (704 numbers) | | 88.6% | 95.9% |
| the pointed words, and the six pieces that the symbols stand for as English words | 80 | 87.0% | 97.9% |
| **the question and the pointed words** | 141 | **91.7%** | 97.9% |
| the question and the whole first text, bge ready made | 499 | 75.1% | 96.9% |
| the same after practice | 499 | 94.3% | 100.0% |

(Where nothing else is said, a search model, bge, and the counted words look for what is sent.)

**A small model knows more than it can say.** *(This is wrong as it stands. The pointer had practised, the pen had not. The correction is the next section but one; the section stays because the paper and a page said so for a morning.)* Which name does Qwen go for?

| | the whole name | at least half of its words |
| --- | ---: | ---: |
| the small Qwen, when it writes its search | 46.1% | 51.3% |
| a Qwen three times its size, when it writes | 49.2% | 52.3% |
| **the pointer into the small Qwen's state** | **67.9%** | **90.2%** |

When it writes, it often picks another name from the text, or describes ("World's record label"). Its state knows better. The pointer is more generous, 43 bytes instead of 30, often two or three candidates; but that is the advantage of reading a state: it holds all of them with their weights, and a pen has to choose one. A bigger pen does not help.
Only the strongest piece alone belongs to the right name in 64%, on questions that the pointer has learned from in 91 to 98%; from a quarter of the questions it learns just as much (59.5 against 59.2% with a leaner state), so what is missing is not practice: in a third of the cases a straight look at Qwen's state cannot tell which of the names it is. With the question also in
front of the text it is no better.

- **Divided knowledge turns the picture around.** The symbols that looked so good above lived on what the sender already knew. Where everything has to be said, a name with eight symbols finds less than the name with the same six pieces in English (76.2 against 87.0%). The search model has learned English from millions of texts, our symbols are read off and nobody has practised them.
- **The names carry most of it,** and they are spelled. What is worth sending is the question and what the state points at: 141 bytes, 91.7%, against 499 bytes for everything (94.3% after practice).
- **Nobody writes a word in this system** (before the pen practised) until the answer: what to look for, whom to name, whether it is enough (both of them) are read off the models' states. Where we could compare it, reading beats letting the model write: a search by 56 to 80%, or 83 to 92% with the question.

**The pen practises, too: a correction (`writer.py`; runs/writer, runs/libraries).** "A small model knows more than it can say" stood here for a morning. The comparison was not fair: the pointer had learned from 5,519 questions, the pen had seen five examples. So the pen learned from the same questions: small additions to the attention matrices of every layer (LoRA, rank 16,
2.2 million numbers), twice through all of them, an hour. (The pointer takes a minute once the states are there, and leaves the model as it is.) And like the pointer, which may name two or three candidates, the pen may say its three best names; often they are one and the same. The pointer has become better, too: besides the states it now listens to what the attention heads of layers
8 to 23 look at from the end of the question. Its strongest piece belongs to the right name in 69 instead of 64%, and it says less, 34 instead of 43 bytes (the states alone: runs/libraries-states). The same 193 questions, from which neither has learned:

| who names it | bytes | the whole name | at least half of its words |
| --- | ---: | ---: | ---: |
| the small Qwen writes, after five examples | 30 | 46.1% | 51.3% |
| the pointer into its state | 34 | 70.5% | 90.2% |
| the small Qwen writes after practice, one name | 14 | 79.8% | 81.9% |
| **up to three names** | **17** | **86.5%** | 88.1% |
| **the pen's names and the pointed words** | 52 | **92.7%** | **95.9%** |

- **What a model knows it can learn to say,** exactly and in half the bytes. Without any practice the two are level as well: the best single attention head looks at the right name in 48% of the questions, the pen writes it in 46%. So the sentence above was wrong, and so was its explanation (that a pen has to choose, and that a bigger one does not help).
- **A little is left over.** Where even the pen's three names miss (23 questions), the state still points at the right one in 65%. Said together they find more than either: with a few signs behind them 94.8% against 89.6% for the pen alone (+5.2, 1.6 to 8.8) and 90.2% for the pointer.

**What two models have to say to each other.** Qwen has read a text and a question, SmolLM2 has the next text among 6,825 and has seen neither. How often does it find it? With every kind of name, and every way to say the rest (what is wanted, and the six pieces of the question that say most):

| | nothing else | eight signs of 256 | seven signs of 4,096 | the six pieces in English | the thought as vectors | the whole question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (what that adds) | | 8 bytes | 11 bytes | 37 bytes | 704 numbers | 99 bytes |
| the pen, one name | 82.4% | 85.5% | 86.0% | 88.1% | 89.6% | 91.7% |
| the pen, up to three | 86.5% | 89.6% | 89.6% | 89.6% | 92.2% | 93.8% |
| the pointer | 81.3% | 85.5% | 90.2% | 90.7% | 92.7% | 90.7% |
| **both** | 89.1% | **93.8%** | **94.8%** | 92.2% | **96.9%** | 93.3% |

(For comparison: a search model that has practised on such questions finds it with the question and the whole first text, 499 bytes, in 94.3%.)

- **Their signs are level with English now.** Behind the same names the signs do what the same six pieces do as English words (+2.6, -0.5 to 5.7; with the practised search model for the English ones, 94.3%, it is +0.5, -2.1 to 3.1), in a third of the bytes. What had been missing were better names and a search model that looks for them; the first signs were tried with 43 bytes of pointed words and counting alone. (As numbers from a dictionary the six
  English words would need hardly more than the signs do. What is short here is the code, not the thought.)
- **The whole thought seems to say a little more than either** (the test below does not bear it out): 4.7 points more than the English words (1.6 to 8.3), 2.6 with the practised search model for those (0.0 to 5.2). That is what is lost when it is cut into signs.
- (256 signs: two for what is wanted, six for the pieces. Of 4,096 one is enough for what is wanted; a second one turned out to be always the same.)

*The test: 300 new questions, up to the answer (`libraries.py --say`, `--test`).* SmolLM2's library holds 3,842 texts; how much every part of a message counts was fixed on the 193 questions above. Where signs or vectors were sent, places of SmolLM2's memory come back with their words, otherwise the text.

| what is sent | bytes | finds the right text | right answers |
| --- | ---: | ---: | ---: |
| a search that Qwen writes, after five examples | 31 | 54.0% | 31.3% |
| the names that it writes after practice | 19 | 85.3% | 52.0% |
| these names, and the words that its state points at | 54 | 87.0% | 52.0% |
| both, and eight signs of 256 | 62 | 89.0% | 52.3% |
| **both, and seven signs of 4,096** | **64** | **91.7%** | **55.7%** |
| both, and the thought as vectors (704 numbers) | 54 | 90.7% | 56.3% |
| both, and the same six pieces in English: bge ready made / after practice | 91 | 91.7 / 92.0% | 55.7 / 54.7% |
| both, and the whole question | 151 | 86.7% | 51.0% |
| the question and the whole first text: bge ready made / after practice | 513 | 63.7 / 90.7% | 38.7 / 54.3% |
| the right text given: places of it / read | | | 60.3 / 59.0% |

- **64 bytes do what 513 do.** Names and seven signs find as much as the question and everything that Qwen has read do with a search model that has practised on just that (+1.0, -3.3 to 5.3), and Qwen's answers are as good (+1.3, -3.7 to 6.0).
- **Signs and English are level to the decimal:** 91.7 and 91.7% (-2.3 to 2.3). 256 signs are a little too few (2.7 points behind the English words, 0.0 to 5.7).
- **The vectors' lead was luck.** On the practice questions the thought as vectors had been ahead of the signs and of English, 96.9 against 94.8 and 92.2%. Here it is not (90.7%). That is what a test is for.
- **More is not better.** The whole question behind the names does worse than six pieces of it (86.7 against 91.7%): it drowns them.
- **The correction holds on new questions.** Qwen names the right thing (at least half of its words) in 46% after five examples and in 86% after practice, the pointer in 88%, both together in 94%. Where all names of the practised pen are wrong (42 questions), the state points at the right one in 60%. With the pointed words beside them the pen's names find 3.0 points more (0.0 to 6.3).
- 56 of the 300 questions need a text that stood in the practice pile, too. Without them the order is the same (signs 90.6, English 91.0, everything 89.3%).

**How much of their language is English in code? (`wanted.py`)** Most of it. Every sign of the 4,096 got the word that it had stood for most often in practice. On 400 new questions that is the very word again for 76.5% of the signs: "The Bastard of Istanbul was written by this Turkish author born in what year" becomes *written, by, author, born, what, year*, in signs and looked up again. (Of the
256 signs it is 52.8%; they gather families of words.) So it is no wonder that signs and English words are level to the decimal. Where a thought stands at a word, it is mostly that word.

One sign of the seven is not a word: what is wanted. What does it add? The same 300 questions, weights from the 193 practice questions:

| both names, and | finds the right text |
| --- | ---: |
| nothing else | 87.0% |
| six signs for the pieces | 89.7% |
| **and the one for what is wanted** | **91.7%** (+2.0, 0.3 to 4.0) |
| the six pieces in English | 91.7% |
| and what is wanted, as a sign or as a vector | 92.3% (+0.7, -0.7 to 2.0) |

On the practice questions it had added 2.6 points to the English words (0.5 to 5.2). So there is something in the message that no word says, and it is small. A language that goes beyond words does not come out of cutting up the thoughts of models that have learned from words alone. Both would have to learn it together, on a task where words do not lead.

**A message without letters, and the best one so far (`thinker.py`; runs/thinker).** One opponent had been missing in the test above. Why should the practised search model send 513 bytes of text? It can take in the question and the whole text on Qwen's side and send its *vector*, 384 numbers, and those bear rounding: turned at random, cut into parts, every part one of 256 kinds that are learned from the
practice questions, a byte each. The same 300 questions; every size is the average over five vocabularies drawn at random (they differ by one to three points):

| bytes of the vector | alone | beside the names that Qwen writes (19 bytes) |
| --- | ---: | ---: |
| none | | 85.3% |
| 16 | 77.7% | 93.4% |
| **24** | 83.9% | **95.4%** |
| 32 | 87.5% | 95.7% |
| 48 | 89.6% | 95.6% |
| 64 | 90.9% | 96.6% |
| not rounded (1,536) | 93.0% | 96.0% |

- (Names and everything as text together, 532 bytes, would be the last line: SmolLM2's side could make the vector itself then.)
- Neither half is new for a search engine: rounding vectors like this is product quantisation (trained with the search: JPQ, https://arxiv.org/abs/2108.00644; single bits: BPR, https://arxiv.org/abs/2106.00882), and that words and vectors together find more than either is known, too (https://arxiv.org/abs/2104.05740). There texts are rounded to save memory; here it is the message.
- **64 bytes without a single letter** find as much as names and seven signs (91.7%), and as much as the whole text.
- **A name and 24 bytes that nobody can read, 43 in all, are better than any text we tried:** 3.4 points over names and six English words (1.0 to 6.0), 4.7 over the question and the whole text (1.7 to 7.9), 3.7 over names and seven signs (0.9 to 6.7). English got the same practice, too: the search model learned from 5,519 messages of names and six words (`rival.py --messages`; runs/rival-messages) and finds 92.0% as before, so the lead stays at 3.4 points (1.1 to 5.9).
- A name says exactly whom, a vector roughly what. Each covers what the other cannot. (The words that the state points at do not help here any more, the names that Qwen writes are enough.)
- **But a third model reads along.** The search model takes in Qwen's text and question once more, and it has practised on just this.

**Can Qwen think such a vector itself?** Not as it is: a straight map from its states, learned from the 5,519 practice questions, finds 31.6% alone (6,825 texts) and brings the names from 86.5 to 89.6%. SmolLM2's memory of a text, mapped to the text's vector in the same way, 34.7 and 90.2%. But what Qwen could not write it learned to write, so it practises this, too: small additions to its attention,
as for writing, and one matrix that turns its last state into the place where the text that it needs should stand. Every practice question is held against all 27,357 texts at once. After 52 minutes:

| Qwen's own vector, 300 questions of the test | alone | beside the names |
| --- | ---: | ---: |
| 24 bytes | 53.4% | 92.7% |
| 32 bytes | 56.2% | 92.9% |
| 64 bytes | 69.0% | 94.3% |
| not rounded | 73.3% | 95.3% |

43 bytes: level with signs and English in more bytes (92.7 against 91.7 and 92.0%), behind the search model's (95.4%). It has learned its questions nearly by heart; what is missing is a map, where names stand.

**With a map, and SmolLM2 learns its half (runs/thinker-long).** A night more. First Qwen for three hours: besides the questions 24,000 texts, each with the question what it is about, which leads to its own place. Then SmolLM2 for an hour and three quarters: small additions to its attention, too, and it learns where its own texts stand. At first every text stands where the search model has it; in every step a few take the
place that SmolLM2 gives them, held against the thoughts of all practice questions.

| Qwen's own vector, 300 questions of the test: alone / beside the names | after 52 minutes | after three hours with a map | and SmolLM2's own places |
| --- | ---: | ---: | ---: |
| 24 bytes | 53.4 / 92.7% | 54.2 / 91.5% | 67.6 / 91.3% |
| 32 bytes | 56.2 / 92.9% | 62.0 / 92.3% | 74.0 / 91.3% |
| 64 bytes | 69.0 / 94.3% | 75.4 / 94.1% | 82.6 / 92.3% |
| not rounded | 73.3 / 95.3% | 82.0 / 94.7% | 85.3 / 93.0% |

- The map helps the vector alone (73.3 to 82.0%), and beside the names not at all. Where names stand is just what the names say already; what the vector should learn is what the name leaves out.
- SmolLM2's own places are made for Qwen's thoughts: short vectors alone find far more with them than with the search model's (54.2 to 67.6% at 24 bytes). Beside the names both are level.
- So 43 bytes between two models that have learned both halves themselves find 91.3%, as much as names and English words in 91 bytes (92.0%; -0.7, -3.9 to 2.5) and as the question with the whole text in 513 (90.7%; +0.6, -3.5 to 4.8). The search model's vector stays ahead (95.4%).
- **No third model? Not quite, and an earlier version of this section said so.** In all these lines the names are looked up on SmolLM2's side by counted words *and* by a ready-made search model (bge). With counted words alone the names find 74.0 instead of 85.3%, and with the 24 bytes 86.0 instead of 91.3% (-5.3, -7.7 to -3.0). SmolLM2 has to learn to look up a name, too.

**The one who has the text answers itself (`reply.py`; runs/reply-words, runs/reply, runs/reply-reader).** In all of the above the text itself comes back, some 450 bytes, or places of the memory, which are far more. But SmolLM2 has read that text. If it knew what is wanted, it could answer itself, and a dozen bytes would do. Whom it is about, the name says. What is wanted
about that one, Qwen has in mind at the end of the question. So SmolLM2 practises answering, with the same 5,519 questions, a small addition to its attention, and all ways of being asked at once behind the same text: the name alone; the name and 16 signs from Qwen's state; the name and six English words; the name and the whole question; the question and everything that Qwen has read.
One time in five the text is a wrong one, and "nothing" is right.

*First attempt: signs as words.* Eight signs of 256 kinds take the places of eight words in the message, and practice has to find out what they mean. After 345 steps SmolLM2 answers 17.1% word for word with them, 16.1% with the 24 signs of the place (from above) as words, and 16.6% with the name alone (193 watched questions, the right text in front of it); with the question in English it is 71.0%. A model does not look at words that say nothing yet, and as long as
it does not look, nothing teaches them to say something.

*Second attempt: signs that are felt.* Where does a question do its work? We took the state that SmolLM2 has where the message ends ("Answer:") behind the English question and put it in place of the one behind the name alone, in front of one layer. In front of layer 8 or 12 that changes nothing (15.0 and 14.5%), in front of layer 16 it is 31.6%, in front of layer 20 51.8%: there one single state holds most of what a question says.
And that state can be told from Qwen's: a straight map, in closed form from 1,200 questions, gives 38.9%. (It has to be the difference that this question makes. The usual difference alone, the same for every question, gives 10 to 14%.) So the signs begin with this map, 64 numbers rounded to 16 bytes, added in front of layers 12, 16 and 20. Then they practise with everything else.

| word for word, 193 watched questions, the right text in front of SmolLM2 | before | after 172 steps | after 690 steps |
| --- | ---: | ---: | ---: |
| the name | 16.6% | 17.6% | 17.6% |
| **the name and 16 signs that it feels** | **39.4%** | **54.4%** | **60.6%** |
| names and six English words | 51.3% | 61.1% | 63.7% |
| the name and the question | 70.5% | 76.7% | 75.6% |
| the question and everything that Qwen has read | 69.4% | 76.2% | 73.6% |

*The strongest rival* has everything in front of it: the text comes back, and Qwen, after the same practice (three times through the questions), answers with both texts and the question in view. And then the 300 new questions with two libraries (`--find`, `--test`, `--compare`):

| what is sent | who answers | bytes there / back | right text first | right answers | (with the right text) |
| --- | --- | ---: | ---: | ---: | ---: |
| the name | SmolLM2 | 19 / 12 | 86.0% | 14.7% | 15.0% |
| **the name and 16 felt signs** | SmolLM2 | **35 / 13** | 86.0% | **50.0%** | 52.7% |
| the same and 24 signs for the place, both halves learned by the two themselves | SmolLM2 | 59 / 13 | 91.2% | 51.5% | 52.7% |
| names and six English words | SmolLM2 | 91 / 14 | 92.3% | 52.3% | 55.0% |
| the name and the question | SmolLM2 | 116 / 14 | 84.3% | 59.3% | 65.3% |
| the same and 24 signs for the place | SmolLM2 | 140 / 14 | 91.2% | 63.2% | 65.3% |
| the question and everything that Qwen has read | SmolLM2 | 513 / 15 | 91.0% | 62.0% | 67.7% |
| everything as text, there and back | Qwen | 513 / 447 | 91.0% | 70.0% | 76.7% |
| the name and 24 signs for the place, Qwen's own; the text comes back | Qwen | 43 / 453 | 91.5% | 71.8% | 76.7% |
| **the name and 24 signs for the place, the search model's; the text comes back** | Qwen | **43 / 443** | 95.6% | **73.9%** | 76.7% |

- **The signs say what is wanted, and not in general but about this question.** "How long is the bridge in the Öresund Region ...?": told the name alone SmolLM2 says "4 km", with the signs "8 km". "The Kilby International Awards were named after the inventor who discovered what electronics phenomenon?": "Robert Noyce", with the signs "integrated circuit". With the signs of another question behind the same name it is right in 6.3%, less often than with the name alone: it answers that other question ("Texas Instruments").
- **Sixteen bytes say about as much as six English words in 72** (-0.8 points for the 59 bytes against the 91, -5.4 to 3.9), and as much as the numbers before rounding (53.3 and 53.0% on the CPU). For dates and years they are nearly as good as the question itself (79 and 84% of 56).
- **The whole question in English still says more:** 65.3 against 52.7% with the right text, and 7.8 points in the end (3.0 to 12.6). What gets lost is who does what: "Who did the dancer play in High School Musical?" gets the actress instead of the role.
- **Who answers matters more than what is said.** With the same things in front of it SmolLM2 gets 67.7% and Qwen 76.7%. So the best way is still to let the text come back: a name and 24 signs that nobody can read there, the text back, and Qwen gets 73.9%, 3.9 points more than with everything sent as text (1.3 to 6.7), in half the bytes. When both go through the best three texts until one has something to say, it is 75.2 against 73.3%
  (+1.9, 0.1 to 3.7). With the vector that Qwen thinks itself it is level: 71.8% (+1.8, -1.5 to 5.1), and among three 73.2% (-0.1, -2.7 to 2.6).
- **Practice was missing in the reader, too.** From the same texts Qwen answered 54.3% before it had practised. All lines further up are from before.

(The weights between names, words and vectors are fitted on 193 instead of 400 practice questions here, so finding differs by up to 0.7 points from the tables above.)

**The question as one short sound (`chord.py`; runs/chord).** The 16 signs are 64 numbers before rounding, and numbers can travel as they are: every number the strength of one tone, all 64 at once, for a tenth of a second. The name has to be spelled, so its letters come first, as bits on 512 tones, short names several times over. Together 0.15 seconds of an ordinary WAV
file. SmolLM2's side has nothing but that file (how loud a tone is meant to be, the letters of the name tell it), takes the tones apart, reads the name and adds the numbers to its own state. The opponent is the question in English, name in front, as bits on the same 512 tones with the same power, 0.17 seconds on average. 300 questions of the test, the right text in front of
SmolLM2, on the CPU:

| on the way | name and chord: right (letters all right) | English as bits: right (letters all right) | chord minus English |
| --- | ---: | ---: | ---: |
| nothing | 53.3% (all; two in a hundred names are longer than 63 letters) | 65.0% (all) | -11.7 (-16.0 to -7.7) |
| compressed like a voice message (AAC, 32 kbit/s) | 51.3% (91%) | 54.3% (4%) | -3.0 (-7.7 to 1.7) |
| hiss as strong as the message (0 dB) | 52.0% (94%) | 51.3% (0.3%) | +0.7 (-4.3 to 5.7) |
| hiss three times as strong (-5 dB) | **48.0%** (63%) | **8.0%** (none) | +40.0 (34.7 to 45.7) |
| hiss ten times as strong (-10 dB) | 27.0% (11%) | 4.7% (none) | +22.3 (17.3 to 27.7) |

The numbers get a little blurred (at -5 dB they are off by a quarter of their usual size), and nearby numbers mean nearly the same: with the name intact SmolLM2 answers 55% there, as without hiss. Letters are right or wrong. It hears "Jack Kklby" and a chord and says "integrated circuit". Fair is fair: English with an error-correcting code would bear more hiss
(by Shannon's count these tones could just about carry the plain text at -5 dB with a perfect one, at -10 dB not in this time). The chord needs none. What breaks first is the name.

**Can a third model listen, too? (`listener.py`; runs/listener)** The other way round: the newcomer has the text in front of it, is told the name ("What about John Conlee?"), and 16 signs are added to its state just before it answers, by a straight map from the 64 numbers to what a question in English changes there (closed form, 2,000 practice questions). It has never practised anything, it answers as it was downloaded. Where does a question do its
work? What it really changes, put in in front of a single layer: in LFM2 from layer 9 to 12 of 16 on (60 watched questions, 32 to 48%, below that 20%), in Qwen2.5-1.5B from 19 to 23 of 28 on (40 questions, 30 to 43%, below that 17%). In all three models that is two thirds to three quarters of the way up.

| 300 questions, right answers | SmolLM2 listens (it has practised with these signs) | Qwen2.5-1.5B listens (never practised) | LFM2 listens (never practised) |
| --- | ---: | ---: | ---: |
| the name alone | 15.0% | 19.3% | 16.0% |
| **the name and the signs of the small Qwen** | 53.0% | **42.0%** | 22.0% (layers 6, 8, 10), 17.7% (10, 11, 12) |
| **the name and the signs of LFM2** (newcomer.py) | 51.0% | **40.3%** | |
| the name and the signs of Qwen2.5-1.5B (newcomer.py) | 53.0% | 42.0% | |
| the name and the signs of another question | 6.3% | 14.7% | 8.3%, 6.0% |
| the name and the question in English | 65.3% | 50.3% | 36.3% |

- **Two that have never met understand each other.** LFM2 has learned from 2,000 examples which signs Qwen would send, the bigger Qwen from 2,000 examples what such signs should do to its state. Neither has practised, neither knows of the other, and SmolLM2, for whose ear the signs were made, is not in the room. LFM2 asks, the bigger Qwen answers 40.3% right, 21.0 points more than with the name alone (14.7 to 27.3), and as many as with the small Qwen's own signs
  (-1.7, -6.3 to 3.0). It has the question in English in 50.3%.
- **A weak reader hears little.** LFM2 gets a third right with the question in English, and the signs add 6.0 points to the name alone at best (0.7 to 11.3). With the signs of another question it falls below the name alone, so something arrives.
- The two Qwens are relatives, trained by the same people on much the same. LFM2 and SmolLM2 are not related to them or to each other.

**Is there anything special about Qwen's thought? (`felt.py`; runs/felt)** Perhaps any vector of the question would do. So a rival gets the same straight map in closed form, from the same questions, into the same layers: the vector that a ready-made search model (bge-small) makes of the question. 193 watched questions, before any practice, nothing rounded, the right text in front of SmolLM2.

| what the map starts from | numbers | word for word | of what a new question changes it tells (in front of layers 12, 16, 20) |
| --- | ---: | ---: | ---: |
| nothing, the name alone | | 16.6% | |
| Qwen's state, map from 500 questions | 64 | 37.3% | 30, 60, 46% |
| ... from 1,000 | 64 | 40.9% | 34, 63, 49% |
| ... from 2,000 | 64 | 44.0% | 37, 65, 52% |
| **... from all 5,519** | 64 | **44.0%** | 41, 68, 55% |
| ... from all | 256 | 44.6% | 42, 70, 56% |
| **the search model's vector of the question** (the best of three strengths of the map) | 64 | **21.2%** | 15, 26, 22% |
| the search model's vector of name and question | 64 | 21.2% | 13, 24, 20% |
| both, Qwen's state and the search model's vector | 64 | 44.6% | 41, 67, 54% |

It is special. A search model's vector says what a text should be about, and hardly what is to be done with it; Qwen's state at the end of a question is on its way to an answer, and so is SmolLM2's. Neither more questions than 2,000 nor more numbers than 64 help the straight map any further. What is left has to come from practice, on both sides.

**Does the practice carry over? (`abroad.py`; runs/abroad)** Not to medicine. The 215 questions of biomedical experts, the right abstract in front of Qwen: as it was downloaded 64.2%, after its practice in reading on two-step Wikipedia questions 48.8% (-15.3, -22.8 to -8.4). In a quarter of them it says "nothing", as it has learned to do behind wrong texts. When it may not say that, it is 58.1% (-6.0, -12.6 to 0.5). So the 70.0 and 73.9% above hold
for the kind of question that it has practised, and practising answers is not the way to better answers everywhere.

**A whole conversation (`converse.py`; runs/converse).** Two steps are not many. MuSiQue (https://arxiv.org/abs/2108.00573) has questions that take two to four: "What is the least popular official language of where the villages of Wengen and the place of birth of Otto Furrer are located?" Qwen has the question and not a single text, SmolLM2 has a library and never learns the question. In every turn Qwen says what it needs next, SmolLM2 looks for a
passage and answers from it in a few words, Qwen takes that in and asks on, until it believes that it knows. It practised on 16,105 such chains (35,617 turns) to write the next question in English, to point at words, and to notice when it is done; SmolLM2 to give its 84,559 practice passages a place, to look for one with each kind of message, and to answer. A ready-made search model takes part in practice only: in the test there are
the two models and a count of words. When it works, it goes like this: "Otto Furrer: place of birth" Zermatt, "Zermatt: located in the administrative territorial entity" Switzerland, "what is the least popular official language of Switzerland" Romansh.

| 600 new questions, 200 each of two, three and four turns, 21,100 passages | right | 2 / 3 / 4 turns | bytes there / back | pieces that Qwen writes, or looks |
| --- | ---: | ---: | ---: | ---: |
| Qwen alone, no texts | 1.5% | 1.5 / 1.5 / 1.5 | | |
| the whole question in English, asked once | 3.0% | 5.5 / 3.5 / 0.0 | | |
| **a conversation, a sentence in English in every turn** | **10.8%** | 20.5 / 9.5 / 2.5 | 124 / 31 | 29.2 |
| words of the question and of the answers so far that its state points at | 8.8% | 16.5 / 7.5 / 2.5 | 89 / 32 | 3.1 |
| names among them, and 24 signs that nobody can read | 6.5% | 11.5 / 5.5 / 2.5 | 102 / 33 | 2.9 |
| 24 signs alone | 1.8% | 2.0 / 3.0 / 0.5 | 69 / 31 | 2.9 |

- **Talking helps, English best.** 7.8 points more than asking once (5.3 to 10.5). The signs are behind the sentences here (-4.3, -7.0 to -1.7), and no better than the pointed words (-2.3, -4.7 to 0.0). What speaks for pointing is only that Qwen looks three times instead of writing 29 pieces.
- **It breaks at the search.** Of 600 conversations in English 178 go to a wrong passage in the first turn, 183 in the second; 97 and 73 have the right one and answer wrongly. With one turn at a time and right answers before it the right passage is first in 44.0% (words 42.9, names and signs 39.8, signs alone 13.9%), and from the right passage SmolLM2 answers 39.9% (36.2, 37.4, 31.1%). A chain of four such steps hardly ever holds. The search model alone, asked with the
  right sentence, would find 61.5% among four times as many passages: without it SmolLM2 has to look for itself, and it is a beginner at that.
- **The first try taught it the wrong thing.** Messages were held against the places that SmolLM2 gave its passages itself, new ones against old ones. It learned what new places have in common and put all passages into nearly the same (0.988 alike), and the practice reported 99% found. Held against the fixed places of the search model, 90.5% of its passages have a place of their own.

**We had put the signs into the wrong places (`felt.py --scan`, `--sets`; runs/felt).** The first look went from layer 8 to layer 20 of SmolLM2's 32 and found the last one best. It should have gone on. What an English question really changes, put in in front of a single layer (193 watched questions, word for word): 16 31.6%, 18 30.1%, 20 51.8%, **22 63.2%**, 24 60.1%, 26 61.7%, 28 and 30 59.6%. High up that change already
contains the answer, which Qwen cannot know. So what counts is the map from Qwen's state (closed form, 2,000 questions, before any practice):

| the signs go into the layers | word for word |
| --- | ---: |
| 12, 16, 20 (as in everything above) | 44.0% |
| 18 / 20 / 21 / **22** / 23 / 24 alone | 27.5 / 42.5 / 45.1 / **52.8** / 49.7 / 45.1% |
| 20, 22 / 22, 24 / **20, 22, 24** | 52.3 / 56.0 / **56.0%** |
| 18, 20, 22 / 21, 22, 23 / 22, 23, 24 / 22, 24, 26 | 49.2 / 46.1 / 48.2 / 41.5% |
| 20 to 24, all five | 34.7% |

Twelve points for nothing, it seemed. (Too many places add up: what is put in at 20 arrives at 22 as well.) From here on the signs go into 20, 22 and 24. *Later:* after practice nothing is left of these twelve points, see below. What a straight map can say at once and what practice can make of a place are two things.

**Both practise, a first try (`together.py`; runs/reply-together-early).** What was wrong with SmolLM2's answer goes back through the signs into a small addition to Qwen's attention. With the signs in the old places: 60.1% before, 62.7% after 115 and 230 steps, 61.1% after 345. Stopped there: the 5,519 questions were used up.

**Better places, five times as many questions, and both practise (`more.py`, `reply.py`, `together.py`; runs/reply-22, runs/reply-more, runs/reader-more, runs/alone-more, runs/together-more).** The night to 28 December: three changes, one after the other, on the same 300 questions of the test, the right text in front of SmolLM2.

| who has practised, on what | the signs go in in front of | the name and 16 signs | the name and the question in English |
| --- | --- | ---: | ---: |
| SmolLM2, 5,519 questions (above) | 12, 16, 20 | 52.7% | 65.3% |
| SmolLM2, the same questions | 20, 22, 24 | 48.3% | 65.0% |
| SmolLM2, then 29,059 questions, 23,540 of them new | 20, 22, 24 | 58.3% | 69.7% |
| SmolLM2, and the 29,059 once more (the control) | 20, 22, 24 | 58.7% | 68.0% |
| **SmolLM2 and Qwen, the 29,059 once more** | 20, 22, 24 | **62.7%** | 68.3% |

- **The better places were none.** Before any practice they were twelve points ahead, after the same practice they are 4.3 behind (-8.7 to 0.0). A guess at the reason: what comes in low down leaves more layers to go back to the text with it, and that can be learned.
- **More questions help,** the signs by 10.0 points (6.0 to 14.3), English by 4.7 (1.0 to 8.3). `more.py` takes further two-step questions of HotpotQA in which the first text leads to the second one, and none that shares a text with the watched questions or the test.
- **The rival has reached its ceiling.** Qwen with everything in view as text got the same 23,540 further questions: 76.7% behind the right texts before and after, 70.0% from question to answer before and after.
- **It is the practising together that helps, not the extra round.** With the same questions in the same order SmolLM2 alone stays where it was (58.7%, +0.3, -2.7 to 3.3). When Qwen practises along it is 62.7%, 4.0 points above this control (1.0 to 7.0; 17 questions go right only then, 5 only in the control). English gains from neither (-1.7, -3.7 to 0.0, and +0.3 against the control). Behind signs from Qwen's state as it was downloaded, English stays 9.3 points ahead (5.3 to 13.7); behind the practised ones 5.7.
- **English is still ahead,** but by 5.7 points (2.0 to 9.3), not by 12.7 any more. With the signs of another question it is 7.7%, with the numbers before rounding 64.0% (+1.3, -1.3 to 4.0): the bytes are not what is missing. Of the 300 questions 25 go right with English alone and 8 with the signs alone. What the signs lose is mostly the second particular of a question: "What role did an actress from The Secret of NIMH play *in A Patch of Blue*?", "a port city of what *bay*?".
  Years and dates arrive (82 and 88%), names mostly (66 and 71%), other numbers badly (32 and 45%).

From the question to the answer, with the texts that every way finds (`reply.py --compare`):

| what is sent | who answers | bytes there / back | right text first | right answers | (with the right text) |
| --- | --- | ---: | ---: | ---: | ---: |
| the name | SmolLM2 | 19 / 13 | 86.0% | 15.3% | 16.3% |
| **the name and 16 signs** | SmolLM2 | **35 / 14** | 86.0% | **58.3%** | 62.7% |
| the same and 24 signs for the place, both halves learned by the two themselves | SmolLM2 | 59 / 14 | 91.2% | 61.1% | 62.7% |
| the name and the question | SmolLM2 | 116 / 13 | 84.3% | 62.7% | 68.3% |
| the same and 24 signs for the place | SmolLM2 | 140 / 14 | 91.2% | 67.1% | 68.3% |
| everything as text, there and back | Qwen | 513 / 447 | 91.0% | 70.0% | 76.7% |
| the name and 24 signs for the place, Qwen's own; the text comes back | Qwen | 43 / 453 | 91.5% | 71.3% | 76.7% |
| **the name and 24 signs for the place, the search model's; the text comes back** | Qwen | **43 / 443** | 95.6% | **73.3%** | 76.7% |

The name and 40 signs, 59 bytes, now do as much as the name and the question in English, 116 bytes (-1.6, -5.9 to 2.7); with the 24 signs for the place English is ahead (-6.0). They were 9.5 points worse the morning before (5.2 to 14.0). Everything as text with Qwen as the reader stays 8.9 points ahead of them (3.5 to 14.3), and level with SmolLM2 when that has the question in English and the 24 signs, 154 bytes in all (68.4% with the model from before Qwen's practice, -1.6, -6.9 to 3.7).
Names and six English words have not practised on the further questions, so nothing can be said about them here.

**Can a third model join? (`newcomer.py`; runs/newcomer)** LFM2-350M is from another family, Qwen2.5-1.5B three times as big as the small Qwen. Neither has met SmolLM2, or practised anything. A newcomer reads practice questions, each behind the text that the one who asks has read, and is told which 64 numbers Qwen has sent for them. A straight map in closed form from its own state to these numbers is all that it learns. Then it asks,
and SmolLM2 does not know who is speaking. 300 questions of the test, the right text in front of SmolLM2 (signs in the old places):

| who asks | learned from | right answers | against Qwen | the same signs as Qwen |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B, whose signs they are | | 53.0% | | |
| **LFM2-350M** | 100 questions | 44.3% | -8.7 (-13.3 to -4.0) | 2.3% |
| | 300 | 46.0% | -7.0 (-11.0 to -3.0) | 4.5% |
| | 1,000 | 49.0% | -4.0 (-8.0 to 0.0) | 8.4% |
| | **2,000** | **51.0%** | -2.0 (-5.7 to 1.7) | 8.7% |
| **Qwen2.5-1.5B** | 300 | 46.3% | -6.7 (-11.0 to -2.3) | 4.7% |
| | **2,000** | **53.0%** | +0.0 (-3.7 to 3.7) | 10.2% |
| a search model (bge-small), for comparison | 2,000 | 28.7% | -24.3 (-30.0 to -18.7) | 1.4% |

So it is more than a private code of two: another language model picks it up from a few hundred examples, in minutes, and nobody has to change for it. It does not say the same signs (one in ten), it says neighbouring ones that are understood as well. A search model cannot learn it: it knows what a question is about, not what is to be done.

**The same three tests with the language that both have practised (runs/chord-2, runs/newcomer-2, runs/listener-2).** It is no more private than the first one, and it makes a better sound. 300 questions, the right text at hand:

| who asks | learned from | SmolLM2 answers | against Qwen | the first language | Qwen2.5-1.5B answers, never practised | the first language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nobody, the name alone | | 16.3% | | 15.0% | 18.7% | 19.3% |
| Qwen2.5-0.5B, whose signs they are | | 62.7% | | 53.0% | 45.3% | 42.0% |
| **LFM2-350M** | 100 questions | 49.3% | -13.3 (-18.3 to -8.7) | 44.3% | | |
| | 1,000 | 56.0% | -6.7 (-11.0 to -2.7) | 49.0% | | |
| | **2,000** | **56.0%** | -6.7 (-10.7 to -2.7) | 51.0% | **41.7%** | 40.3% |
| **Qwen2.5-1.5B** | 100 | 49.0% | -13.7 (-18.3 to -9.3) | | | |
| | **2,000** | **60.3%** | -2.3 (-6.3 to 1.7) | 53.0% | 44.0% | 42.0% |
| a search model (bge-small) | 2,000 | 33.0% | -29.7 (-35.3 to -24.0) | 28.7% | | |
| the signs of another question | | 7.7% | | 6.3% | 15.0% | 14.7% |
| the question in English | | 68.3% | | 65.3% | 49.7% | 50.3% |

Everybody gains when Qwen and SmolLM2 practise, also those who were not there: the newcomers learn a straight map to what is said now. For the bigger Qwen as a listener the signs and the question in English are level by now (-4.3, -11.3 to 2.7), and LFM2, which it has never met, is 3.7 points behind the small Qwen's own signs (-7.7 to 0.3), 23.0 ahead of the name alone (16.7 to 29.3).

| the sound (`chord.py`, 0.15 against 0.17 seconds) | name and chord: right (letters all right) | English as bits: right (letters all right) | chord minus English |
| --- | ---: | ---: | ---: |
| nothing on the way | 64.0% (98%) | 68.3% (all) | -4.3 (-8.3 to -0.3) |
| compressed like a voice message (AAC, 32 kbit/s) | 62.3% (91%) | 58.3% (4%) | +4.0 (-1.0 to 9.0) |
| hiss as strong as the message (0 dB) | **63.7%** (96%) | 52.7% (0.3%) | +11.0 (5.7 to 16.3) |
| hiss three times as strong (-5 dB) | **62.3%** (69%) | 7.0% (none) | +55.3 (49.3 to 61.0) |
| hiss ten times as strong (-10 dB) | 48.3% (14%) | 5.7% (none) | +42.7 (37.0 to 48.3) |

The chord bears hiss better than before (48.0 and 27.0% in the last two lines). The caution from above holds: English with an error-correcting code would bear more, too.

**Is it a language, or a code for one kind of question? (`elsewhere.py`; runs/elsewhere)** All of this was practised and tested on two-step questions about Wikipedia, with a first text in front of Qwen. Now it has to work elsewhere, without any further practice: 300 questions that people asked about single paragraphs (SQuAD, one step) and the 215 questions of biomedical experts (BioASQ). Qwen has nothing but the question, writes a name,
and sends its 16 signs; SmolLM2 has the right paragraph or abstract. In practice one text in five was a wrong one and "nothing" the right answer. Outside the practised kind SmolLM2 says "nothing" far too often, even when it is asked in English (42 and 37%), so everything is asked twice: as it is, and when it has to say something.

| right answers | SQuAD | SQuAD, it has to answer | BioASQ | BioASQ, it has to answer | (at home: two steps, as above) |
| --- | ---: | ---: | ---: | ---: | ---: |
| the name alone | 1.0% | 11.3% | 1.9% | 14.9% | 16.3% |
| **the name and 16 signs** | 16.0% | **47.0%** | 14.9% | **38.6%** | 62.7% |
| the name and the signs of another question | 0.7% | 11.3% | 6.0% | 16.3% | 7.7% |
| the name and the question in English | 47.0% | 76.0% | 44.2% | 63.3% | 68.3% |
| signs minus the name alone | +15.0 (11.0 to 19.0) | +35.7 (29.7 to 41.7) | +13.0 (8.4 to 18.1) | +23.7 (16.3 to 31.2) | +46.3 |
| signs minus English | -31.0 (-36.7 to -25.3) | -29.0 (-35.0 to -23.0) | -29.3 (-35.8 to -22.8) | -24.7 (-31.6 to -18.1) | -5.7 (-9.3 to -2.0) |

About half of it travels. The signs still say what kind of thing is wanted ("When was Zhu Shijie born?": 1249, with the signs "1249–1314", with the name alone "1303"), and lose which one ("The cities of Los Angeles and San Diego are a part of which state?": "United States"). At home the signs make up nine tenths of the way from the name alone to English, here just over half and just under half. English holds up, 76.0 and 63.3%, once SmolLM2 has to answer.
So these signs are a language with a small home. It has to be practised on more kinds of questions; `broad.py` adds as many one-step questions as there were two-step ones.

**The names were part of it, a small one.** Where a question has no proper name in it, the pen sometimes writes the example of its own prompt: "Eiffel Tower" for 17 of the 300 SQuAD questions, never for the medical ones. The words of the question that Qwen's state points at (one look, `converse.py`) now stand beside the written name (`--names both`), some ten bytes more:

| it has to answer | SQuAD, written name | and pointed words | | BioASQ, written name | and pointed words | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the name alone | 11.3% | 13.0% | +1.7 (0.0 to 3.3) | 14.9% | 14.9% | +0.0 (-2.3 to 2.3) |
| **the name and 16 signs** | 47.0% | **49.0%** | +2.0 (0.0 to 4.3) | 38.6% | **41.4%** | +2.8 (-0.9 to 6.5) |
| the name and the signs of another question | 11.3% | 12.7% | +1.3 (-0.7 to 3.3) | 16.3% | 17.7% | +1.4 (-1.4 to 4.2) |
| the name and the question in English | 76.0% | 75.0% | -1.0 (-3.0 to 1.0) | 63.3% | 62.3% | -0.9 (-2.3 to 0.0) |

At home it is the same small step (62.7 to 63.7%, +1.0, -0.7 to 2.7). Most of the gap to English is still there, so better names do not repair it.

**In a conversation the signs fail for another reason: Qwen has no next question in mind until it writes one.** In a conversation (`converse.py`) nobody hands Qwen the question it should put into signs; it has the whole question, what it knows so far, and has to find the next step itself. 193 watched turns, the right passage in front of SmolLM2, nobody has practised for this:

| what SmolLM2 gets | right | first turns | later turns |
| --- | ---: | ---: | ---: |
| the name alone | 20.7% | 35.6% | 14.2% |
| the name and signs, Qwen has the whole question and what is known so far | 23.8% | 27.1% | 22.4% |
| the name and signs, Qwen is told the next question | 50.3% | 62.7% | 44.8% |
| the name and the next question in English | 64.2% | 78.0% | 58.2% |

Told what to ask, Qwen gets it across. Left alone with the whole question, its state says next to nothing about the next step, though it can write that step down: writing is some ten looks one after the other, each of which sees what the last one wrote, and signs are read from a single one. So Qwen has to practise that first, alone (`together.py --prepare`): with only the whole question and what is known so far in front of it, its 64 numbers
are to become those that it has when it is told the next question. 24,000 turns and 8,000 other questions that keep it what it was, 2,000 steps, an hour on the Mac. Of what the next question changes in these numbers, they held less than nothing before (-59%, worse than no guess at all) and hold 46% now, on turns that were only watched; of the 16 signs 4% were the right ones, now 18%. In the practice of both that follows, SmolLM2 answers from them.

**More kinds to practise on (`broad.py --turns`, `together.py`; runs/together-three, runs/elsewhere-three).** 10,000 questions of two steps (HotpotQA), 18,000 of one step (SQuAD) and 24,000 turns of conversations (MuSiQue), once through all of them, 3,250 steps, eight hours on the Mac. In the same steps, behind the same texts, the two rivals practise as well: the names with the words that Qwen points at (one look, like the signs), and the question in English. 579 questions were only watched, the right text in front of SmolLM2:

| word for word, all (two steps / one step / a turn) | before | after 406 steps | 1,218 | 2,030 | 3,250 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **the name and signs** | 34.4% (67 / 10 / 25) | 48.4% (65 / 33 / 48) | 51.6% (65 / 36 / 53) | 55.3% (67 / 45 / 54) | 52.5% (66 / 41 / 50) |
| names and pointed words | 16.2% (26 / 2 / 21) | 33.5% (35 / 17 / 48) | 34.0% (35 / 18 / 49) | 35.9% (35 / 18 / 55) | 34.9% (36 / 17 / 52) |
| the name and the question in English | 51.3% (80 / 37 / 37) | 62.3% (78 / 50 / 59) | 63.0% (74 / 55 / 60) | 64.6% (77 / 56 / 61) | 64.2% (77 / 56 / 60) |

After a third of the way little moves any more, for any of them. Then the tests. The signs of before had practised on two steps only (runs/together-more); the names are the same on both sides except in the last two lines, where the older run had the written names alone:

| right answers, the right text at hand | signs, before | now | | English, before | now | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| two steps, at home (300) | 62.7% | 61.3% | -1.3 (-5.7 to 3.0) | 68.3% | 64.3% | -4.0 (-8.0 to -0.3) |
| SQuAD, it has to answer (300) | 49.0% | 64.3% | +15.3 (10.0 to 20.7) | 75.0% | 84.7% | +9.7 (5.3 to 14.0) |
| **BioASQ, it has to answer (215)** | 41.4% | 47.9% | +6.5 (-0.5 to 13.5) | 62.3% | 60.9% | -1.4 (-6.5 to 3.7) |
| SQuAD, it may say "nothing" | 16.0% | 59.0% | +43.0 (37.0 to 49.0) | 47.0% | 84.0% | +37.0 (31.3 to 42.7) |
| BioASQ, it may say "nothing" | 14.9% | 42.8% | +27.9 (21.4 to 34.4) | 44.2% | 57.2% | +13.0 (7.0 to 19.1) |

- **It was the silence that practice took away.** On questions of other kinds SmolLM2 used to say "nothing" far too often, behind the signs and behind English. It is over that now, also for the medical questions, which nobody has practised.
- **Of what English adds, the signs now keep about 70% elsewhere, before it was a good half** (measured from the signs of another question: SQuAD 58% before and 69% now, BioASQ 53% and 71%). SQuAD questions were practised this time, so BioASQ is the test of a language: there the gap to English has shrunk by 7.9 (0.5 to 15.3) points.
- **It has a price at home:** English loses four points there, the signs hardly any (-3.0 (-7.3 to 1.0) between them now).
- **The pointed words are no rival with a whole question:** 34.0% against 61.3% at home, 40.0% against 64.3% on SQuAD, 21.9% against 47.9% on BioASQ, after the same practice, and just as quick. (In conversations it is different, see below.)

**The two other changes do nothing by themselves (runs/together-through).** That run had two new ideas in it as well: the signs are also added to the other pieces of the message, in front of layers 8, 14 and 20 (`--through`), and what SmolLM2 answers to the question in English is the model for its answers to every other message (`--like`). Alone, from the same start and with the same questions as runs/together-more, they give 63.3% instead of 62.7% (+0.7 (-1.7 to 3.0)), and English 68.7% instead of 68.3%. So what has helped above is the practice.

**A folder instead of a library, and a knower that has practised with every kind of message (`converse.py --folder --speaks`; runs/converse).** In the library of 21,100 passages most conversations broke at the search. Here SmolLM2 has the passages that belong to the question, some 20, of which two to four are needed. And the SmolLM2 that answers is the one of runs/together-three, which has practised with sentences, pointed words and signs alike. Besides the 24 signs for the search Qwen sends the 16 for the answer (a second look, since two practices have made two Qwens). 600 questions of two to four steps, right at the end:

| | folder, older knower | folder, now | | two / three / four steps | library, older knower | now | Qwen's steps | bytes there |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a sentence in English | 15.0% | 21.0% | +6.0 (2.8 to 9.0) | 36 / 18 / 10 | 10.8% | 15.5% | 29 | 163 |
| **names and signs** | 11.7% | 17.3% | +5.7 (2.5 to 8.8) | 30 / 10 / 12 | 6.5% | 10.5% | 6 | 155 |
| pointed words | 12.5% | 16.5% | +4.0 (1.7 to 6.5) | 29 / 14 / 6 | 8.8% | 12.7% | 3 | 92 |
| signs alone | 9.2% | 11.8% | +2.7 (-0.3 to 5.7) | 16 / 10 / 10 | 1.8% | 2.0% | 7 | 132 |
| the whole question, asked once | 3.3% | 8.2% | | 12 / 9 / 3 | 3.0% | 6.5% | | |
| Qwen alone, the whole folder in front of it (`--reads`) | | 10.2% | | 10 / 14 / 6 | | | | |

- **It pays to talk.** Qwen alone with all of the folder in view (2,643 pieces) is right in 10.2%; a conversation is better by +10.8 (6.8 to 14.8) points with sentences, +7.2 (3.3 to 11.0) with names and signs, +6.3 (2.7 to 10.0) with pointed words. (This Qwen is as it was downloaded, it has not practised reading whole folders. So the comparison flatters the conversation.) (30 December: that Qwen had not practised to read folders. After five hours of practice it gets 29.2%, `solo.py` below; so this sentence came too early.)
- **English is still ahead over a whole conversation:** names and signs against sentences -3.7 (-7.2 to -0.3), against the pointed words +0.8 (-2.5 to 4.0). In the library names and signs are -5.0 (-8.2 to -2.0) against sentences.
- **In a single turn the signs have caught up.** With the right passage in front of SmolLM2 they are level with the sentence (+1.0 (-1.2 to 3.1)) and ahead of the pointed words (+5.7 (3.6 to 7.7)). The practice of turns has done that: before it was 37.4%.

| one turn (1,800 of them, the answers before it right) | the right passage first / among three | right answers | from the right passage | the same, older knower |
| --- | ---: | ---: | ---: | ---: |
| a sentence in English | 58.0% / 76.8% | 38.3% | 43.7% | 39.9% |
| pointed words | 55.9% / 79.3% | 32.1% | 39.1% | 36.2% |
| **names and signs** | 56.4% / 80.8% | 36.0% | 44.7% | 37.4% |
| signs alone | 47.3% / 71.7% | 26.0% | 35.7% | 31.1% |

**What goes wrong is what Qwen asks (`goes_wrong.py`; runs/goes-wrong).** The turns of every third question of the test (599 turns), the answers before them right. Every message goes to SmolLM2 twice: as Qwen makes it, and as it should have been, with the question that is due in this turn (MuSiQue has it). For signs that means: Qwen makes them from the whole question, and once more when it is told the question of the turn.

| | finds the right passage first / among three: Qwen's own | the right question | answers right from the right passage (first / later turns): Qwen's own | the right question |
| --- | ---: | ---: | ---: | ---: |
| a sentence in English | 57.6% / 74.8% | 80.0% / 93.7% | 40.4% (63 / 29) | 64.9% (82 / 56) |
| pointed words | 55.8% / 77.6% | 77.1% / 92.0% | 37.6% (56 / 28) | 56.8% (77 / 47) |
| **names and signs** | 56.4% / 78.8% | 76.1% / 93.8% | 42.6% (61 / 33) | 53.9% (66 / 48) |
| Qwen's own names, the signs that were due | 56.4% / 78.8% | 61.4% / 84.8% | 42.6% (61 / 33) | 45.4% (60 / 38) |
| signs alone | 49.4% / 71.0% | 56.3% / 80.3% | 34.2% (50 / 26) | 37.9% (50 / 32) |

If Qwen asked the right question, SmolLM2 would find the passage in 80.0% instead of 57.6% and answer 64.9% instead of 40.4%. That is more than anything between the ways of saying it. With the right question English is ahead of the signs, a little in finding (-3.8 (-6.8 to -1.0)) and clearly in answering (-11.0 (-14.4 to -7.5)). With Qwen's own it is not (+2.2 (-1.5 to 5.8)): a sentence has to settle on one question, and where that is the wrong one, everything is lost; in the signs there is still some of what Qwen was in two minds about. And the names count for more than the signs: with the right signs behind Qwen's own names it is only 45.4%. The asker of converse.py had gone through its 51,722 turns a single time, an hour, and was still getting better.

**With the stopwatch (`pace.py`; runs/pace).** So far steps were counted. Here 30 conversations about a folder run one at a time on this Mac, nothing else beside them, everything gone through once before it counts. SmolLM2 reads the passages anew for every message, or still has them in mind (reading a folder once takes it 1.3 s):

| a whole conversation | passages read anew | still in mind | Qwen, until its messages are ready | finding | answering (still in mind) | so many times as fast as a sentence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a sentence in English | 1.86 s | 1.63 s | 1.03 s | 0.10 s | 0.73 s (0.51 s) | 1 |
| **names and signs** | 1.03 s | 0.81 s | 0.30 s | 0.10 s | 0.63 s (0.43 s) | 1.8 (1.5 to 2.2); 2.0 (1.7 to 2.3) |
| pointed words | 0.94 s | 0.73 s | 0.14 s | 0.11 s | 0.69 s (0.49 s) | 2.0 (1.7 to 2.3); 2.2 (2.0 to 2.5) |
| signs alone | 1.19 s | 0.93 s | 0.31 s | 0.11 s | 0.77 s (0.53 s) | 1.6 (1.3 to 1.8); 1.7 (1.5 to 2.0) |
| Qwen alone reads the whole folder | 2.39 s | | | | | |

- **A conversation in signs takes about half the time of one in English:** 1.03 against 1.86 s, 0.81 against 1.63 s. All of the difference is Qwen's: writing takes it 1.03 s per conversation (35 pieces, one after the other), looking 0.30 s. Pointed words are as quick.
- **The second look can go.** One Qwen points at names and makes the signs for the search, the other, from `together.py`, those for the answer. A straight map from the first one's state to the numbers of the second, learned from 3,000 practice turns, does nearly the same: 51.3% instead of 53.9% right on 193 watched turns (-2.6 (-7.8 to 2.6)). Without the second look it would be 0.86 s, still in mind 0.65 s: 2.2 and 2.5 times as fast as English.
- **Alone it is slower and worse:** 2.4 s for 2,690 pieces, and 10.2% right.

**Practising to ask, and everything from one look (`chains.py`, `converse.py --ask --teach`; runs/converse-2, runs/goes-wrong-2).** If most of what goes wrong is what Qwen asks, it should practise that. Only 336 of its 16,105 practice questions had four steps, in the test it is every third. So there are more now: 6,835 questions of three steps and 1,079 of four, put together from steps that are known (the answer of one is what the next one is about; none of them asks what the test asks), and 11,169 of two steps from 2WikiMultihopQA. 144,734 turns, 4,522 steps, two hours, four times the room in its addition. And it learns to say everything from one and the same look: the names, the 24 signs for the search and the 16 for the answer; the goal for both kinds of signs is what Qwen has in mind when it is told the question of the turn.

| | before | after |
| --- | ---: | ---: |
| watched turns: exactly the right names / words | 42.2% / 19.6% | 51.1% / 29.8% |
| its signs tell of those that were due (answer / search) | 39.1% / 56.0% | 49.7% / 61.1% |
| loss of the sentence | 0.807 | 0.819 |
| test (599 turns), finds the right passage first: sentence | 57.6% | 58.9%, +1.3 (-1.5 to 4.2) |
| names and signs | 56.4% | 60.6%, +4.2 (1.3 to 7.0) |
| answers right from the right passage: sentence | 40.4% | 44.4%, +4.0 (0.8 to 7.3) |
| names and signs (before: a second look for them) | 42.6% | 42.1%, -0.5 (-3.8 to 2.8) |
| **whole conversations about a folder (600):** sentence | 21.0% | 22.0%, +1.0 (-2.0 to 4.0) |
| pointed words | 16.5% | 18.7%, +2.2 (-0.7 to 5.0) |
| names and signs | 17.3% | 15.3%, -2.0 (-5.0 to 1.0) |

- **Single turns get better, whole conversations do not.** Nothing in the last three lines is more than chance.
- **One look instead of two costs little in a single turn,** but imitation is not the same as practice together: names and signs are now behind the sentence by 6.7 (3.3 to 10.2) points over a whole conversation.
- **Where a conversation leaves the right path first** (sentences, all 600): in 40% with a wrong answer from a right passage, in 17% with a wrong passage, in 17% there is nothing to say, in 9% it gets the same passage again; in 14% every step is right. A wrong answer from a right passage is mostly a wrong question. Where Qwen's sentence was word for word the one that was due (247 different ones), SmolLM2 answered 85% right. But most sentences are not: "What is the population of Tammy Leitner at birth?" instead of "What was Tammy Leitner's city of birth?", "Andy Roddick: country of citizenship" instead of "What city is Andy Roddick from?".

**Both practise conversations together, and Qwen learns to say a whole plan (`onelook.py`; runs/one-look).** So far the signs of a turn came from imitation. Now the two practise together: what was wrong with SmolLM2's answer goes back through SmolLM2 and through the signs into Qwen. 67,719 turns and 5,000 whole questions, 4,000 steps, five hours on the Mac. The pointed words and the question in English get the same practice behind the same passages. In half of the later turns Qwen does not know the answers before it, only that there will be some ("#1", "#2"); SmolLM2, who has them, puts them into the names. So Qwen can say everything in the beginning, and the conversation needs no turns any more. In words such a plan is known from ReWOO (https://arxiv.org/abs/2305.18323) and LLMCompiler (https://arxiv.org/abs/2312.04511).

200 watched turns behind the right passage; right: every piece of the answer is the likeliest one. In brackets: said in a plan.

| | before | 500 steps | 1,000 | 2,000 | 3,000 | 4,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| names and signs | 43.5% (28.0) | 48.5% (46.5) | 49.0% (50.0) | 49.0% (47.5) | 49.0% (46.5) | 48.5% (49.0) |
| names and pointed words | 44.0% (34.0) | 44.0% (47.5) | 44.0% (47.0) | 45.0% (45.5) | 44.0% (45.0) | 46.5% (48.5) |
| the name and the question that was due | 62.5% (61.5) | 62.0% (62.0) | 62.5% (61.5) | 61.5% (59.5) | 60.0% (60.0) | 62.5% (61.0) |
| Qwen points at exactly the right names | 51.5% (30.0) | 51.5% (50.5) | 52.0% (53.0) | 52.0% (54.0) | 53.5% (54.5) | 54.0% (54.5) |
| at exactly the right words | 31.0% (19.0) | 31.0% (27.5) | 33.0% (33.5) | 31.0% (27.5) | 31.0% (32.0) | 31.0% (32.5) |

- **In a plan a turn is now as good as with the answers in sight.** Before the practice Qwen had never seen a "#1".
- **All of it came in the first 500 to 1,000 steps.** After that only the practice questions got better (loss of names and signs 0.34 after 500 steps, 0.19 after 4,000); on the watched ones nothing moves beyond chance. What is missing is different questions or a larger Qwen, not more steps.
- **No gain of signs over pointed words** in single turns: 48.5% and 46.5%, on 200 turns that is the same.
- The third line is no rival that exists. It has the question that was due, not the one that Qwen would have written.
- The first attempt ended at step 1,122. One step had not fitted into memory, one variable kept all that this step had computed, and so every step after it failed as well. A step is a function of its own now, `--go-on` starts from the last look, and in the 3,000 steps after that none was left out.

**The whole plan in one message (`converse.py --at-once`; runs/converse-3, runs/goes-wrong-3).** 600 new questions of two to four steps, each with a folder of some 20 passages. Turn by turn: Qwen hears every answer and asks on. At once: it looks one single time at all the turns that there could be, side by side, and everything goes out in one message; SmolLM2 works through it alone and puts its own answers into their places.

| right in the end (questions of 2 / 3 / 4 steps) | before the practice | turn by turn | at once |
| --- | ---: | ---: | ---: |
| a sentence | 21.0% | 25.2% (36.5 / 26.5 / 12.5) | 24.2% (38.0 / 25.5 / 9.0) |
| pointed words | 16.5% | 16.0% (27.0 / 17.0 / 4.0) | 18.7% (30.5 / 18.0 / 7.5) |
| names and signs | 17.3% | 18.8% (26.0 / 15.0 / 15.5) | 18.8% (29.5 / 16.0 / 11.0) |
| the same names, the signs of another question | | | 2.2% |
| the same names, signs that say nothing (the average of all) | | | 3.2% |

- **The plan costs nothing.** At once against turn by turn: names and signs +0.0 (-3.0 to 3.0), sentence -1.0 (-3.8 to 2.0), words +2.7 (0.3 to 5.0). It has as many turns as needed in 70% of the questions; turn by turn that is 37 to 45%, Qwen often asks on for too long. Its sentences took it 36.4 steps of writing in a conversation and take 12.3 now (they are written side by side, the longest one counts); names and signs take one look instead of 3.5.
- **The signs carry the message.** With the signs of another question behind the same names 16.7 points are gone (13.5 to 19.8), with signs that say nothing 15.7 (12.7 to 18.7). Many methods of this kind fail exactly here: in LatentCommBench (https://arxiv.org/abs/2612.03355) the messages of most of them can be exchanged or set to zero, and hardly anything changes.
- **English is still ahead,** by 6.3 points turn by turn (2.8 to 10.0) and by 5.3 with a plan (1.7 to 9.0). It gained from the same practice, too: +4.2 (1.0 to 7.3) against before.
- **In single turns the two are level:** 45.9% and 45.4% right from the right passage (599 turns), 40.9% each with the search before it (1,800 turns). Over whole conversations the sentence wins with its first turns (62.3% right against 58.0%); in the later ones names and signs are ahead. And a look at what was sent shows a mistake of ours: only *names* stood beside the signs, words that are rare. So the relation got lost ("Bernard Braden" where "Bernard Braden: child" was due, and SmolLM2 named his wife), or the second detail ("crash Luke Bryan" where "home alone tonight" was meant).

**All the words beside the signs (`--with-words`; runs/converse-3, runs/one-look-words, runs/converse-4).** The words that Qwen points at come from the same look as the names. Beside the signs they cost some bytes (189 instead of 147 for a plan) and no time. The same pair, the same 600 questions, the whole plan at once; and the pair after 1,000 further steps in which words and signs stood together:

| right in the end (2 / 3 / 4 steps) | the pair as it is | after 1,000 steps with both |
| --- | ---: | ---: |
| **words and signs** | **24.8%** (37.0 / 24.0 / 13.5) | 25.0% (37.5 / 22.5 / 15.0) |
| names and signs | 18.8% (29.5 / 16.0 / 11.0) | |
| pointed words | 18.7% (30.5 / 18.0 / 7.5) | 18.7% (29.0 / 18.0 / 9.0) |
| a sentence | 24.2% (38.0 / 25.5 / 9.0) | 21.3% (35.5 / 21.5 / 7.0) |
| the same words, the signs of another question | (below: 11.3% with the surest answers) | 5.0% |
| the same words, signs that say nothing | (below: 17.2% with the surest answers) | 11.7% |
| words and signs, turn by turn | 25.5% (37.5 / 23.5 / 15.5) | 23.5% (35.0 / 22.0 / 13.5) |

- **Together they do more than each of them:** +6.0 points (2.8 to 9.3) over names and signs, +6.2 (3.0 to 9.3) over the words alone.
- **Whole conversations are now level with English:** +0.7 (-2.7 to 4.0) with the whole plan at once, +0.3 (-3.2 to 3.8) turn by turn.
- **It took no practice.** After a thousand steps with both it is +0.2 (-2.3 to 2.7), and English has lost 2.8 points (0.2 to 5.5). On the watched turns the gain is there before the first step, too: 52.0% instead of 48.5%, in a plan 54.5% instead of 49.0%; after the thousand steps 54.5% and 54.0%. So the pair stays as it is.
- **SmolLM2 believes the signs.** With the signs of another question it is much worse than with the words alone.
- In single turns (1,800, after the thousand steps) words and signs are ahead of the sentence: 43.4% right against 40.9% (+2.4, 0.4 to 4.5), 2.7 points behind in first turns, 5.0 ahead in later ones.
- **Pointing at more words does not help (`reach.py`; runs/reach).** So far a word goes along when Qwen points at it more than not. With all words that it gives more than 27% it is -1.3 points (-3.3 to 0.7) for words and signs and +1.3 (-0.9 to 3.5) for words alone (540 watched turns, the right passage at hand).

**A plan by the stopwatch (`pace.py --plan --with-words`; runs/pace-one-look).** The same as before: 30 conversations about a folder, one at a time on this Mac, nothing else running, everything gone through once before it counts. SmolLM2 reads its passages anew for every answer, or it still has them in mind (it reads a folder once in 1.3 seconds).

| seconds for one conversation | read anew | of these Qwen | still in mind | right (600 questions) |
| --- | ---: | ---: | ---: | ---: |
| a sentence, turn by turn | 2.05 | 1.17 | 1.81 | 25.2% |
| a sentence, the whole plan at once | 1.31 | 0.67 | 1.14 | 24.2% |
| **words and signs, the whole plan at once** | **0.75** | 0.11 | **0.61** | **24.8%** |
| words, the whole plan at once | 0.72 | 0.11 | 0.57 | 18.7% |
| words and signs, turn by turn | 1.09 | 0.14 | 0.84 | 25.5% |
| Qwen alone, as it was downloaded, reads the folder | 2.39 | | | 10.2% |

- **As good as English in 57% of the time.** Against a plan in English words and signs are 1.74 times as fast (1.61 to 1.89), against English turn by turn 2.72 times (2.39 to 3.09).
- The signs cost nothing over the words alone (0.96 times as fast, 0.89 to 1.03).
- What is left is SmolLM2's: 0.56 of the 0.75 seconds it reads and answers. Qwen's part has shrunk from 1.17 to 0.11 seconds.
- The bare loop said the same last answer as in the test in all 30 questions.

**The answer that it is surest of (`threads.py --modes plan --width 1`, `pace_sure.py`; runs/threads-signs, runs/threads-plan, runs/pace-sure).** Where do plans break? In 266 of the 600 SmolLM2 has nothing to say at one of the steps, and of those only 14 end right all the same. It falls silent in 16% of the steps after a right answer and in 42% of those after a wrong one. So far it takes the first of its three best passages that has something to say. Now it answers from all three at once, from each with its two likeliest beginnings, and takes the answer that it is surest of. How sure it is follows from six numbers: how well the passage fits, how clearly there is something to say, how likely the first piece of the answer is and all of it, and whether it only repeats what is known already (a logistic regression, learned from 540 watched steps, for every way of asking its own). Nothing practises for that, and Qwen is not asked again.

| whole plans, 600 questions (2 / 3 / 4 steps) | the first answer | the surest answer | seconds: first / surest | still in mind |
| --- | ---: | ---: | ---: | ---: |
| **words and signs** | 24.8% (37.0 / 24.0 / 13.5) | **32.8%** (45.5 / 30.5 / 22.5) | 0.75 / **1.53** | 0.61 / 1.06 |
| a sentence | 24.2% (38.0 / 25.5 / 9.0) | 30.7% (40.5 / 34.0 / 17.5) | 1.31 / 2.01 | 1.14 / 1.51 |
| words | 18.7% (30.5 / 18.0 / 7.5) | 24.7% (34.5 / 26.5 / 13.0) | 0.72 / 1.58 | 0.57 / 1.08 |
| the same words, the signs of another question | | 11.3% (15.5 / 12.0 / 6.5) | | |
| the same words, signs that say nothing (the average of all) | | 17.2% (21.0 / 18.5 / 12.0) | | |
| for comparison: a sentence, turn by turn | 25.2% (36.5 / 26.5 / 12.5) | | 2.05 | 1.81 |

- **Six to eight points more without any practice:** +8.0 (5.3 to 10.7) for words and signs, +6.5 (3.7 to 9.5) for sentences, +6.0 (3.3 to 8.7) for words. Words and signs stay ahead of words alone: +8.2 (4.7 to 11.7).
- **It matters what the signs say.** With the signs of another question's plan beside the same words 21.5 points are gone (17.7 to 25.3), and it is 13.3 points worse than with the words alone (9.7 to 17.0): SmolLM2 believes the signs more than the words. With signs that say nothing, the average of all, 15.7 points are gone (12.0 to 19.5).
- **Words and signs are still level with English, or a little ahead:** +2.2 (-1.8 to 6.0), and 1.31 times as fast (1.25 to 1.38; with the folder still in mind 1.43, 1.34 to 1.52). Against English turn by turn, the best that we had before, they are 7.7 points ahead (3.7 to 11.7) in three quarters of the time.
- It costs time, and SmolLM2's alone: 1.31 of the 1.53 seconds. The two languages differ in Qwen's part, 0.13 against 0.55 seconds; the longer the other one thinks, the less that is worth.
- **The two do not fail on the same questions.** One of them is right in 43.8%. Taking the plan with more weight at the end brings 34.7%, +1.8 over words and signs alone (-0.5 to 4.2): how sure SmolLM2 is does not say enough about which of two plans is the right one.
- In single steps the right answer is among its offers in 65%, and the surest one is right in 52% (540 watched steps; the first one in 47%). So there is more to be had from knowing better which one is right.
- **Its own state knows it, too (`sure.py`; runs/sure).** Does SmolLM2 feel whether its answer is right, as larger models do (Kadavath et al., https://arxiv.org/abs/2207.05221; Azaria and Mitchell, https://arxiv.org/abs/2304.13734)? To learn from there are 1,693 single steps of MuSiQue's dev questions that are neither practised nor in the test and that need no passage of the test. One straight direction in its state behind the answer (layer 24) puts a right answer above a wrong one in 87.6% of these, the six numbers in 85.4%, both together in 89.8% (every fifth judged by the other four). On the watched steps the surest answer is then right in 53.0% instead of 51.9%. That is little; it is not in the results above.

**What would help it to choose better? Three quick tries (30 December).** In single steps the right answer is among SmolLM2's six offers in 65%, and the one that it takes is right in 52%.

- *More passages.* If it answers from all 20 passages of a folder at every step, and not from the best three, the right answer is among its offers in 73.0% of the 540 watched steps. The surest one is right in 51.9%, exactly as before (`threads.py --passages 20`). So many readers side by side, each with its own part of the shelf, would not help either, as long as nobody knows better which of them is right.
- *All three in one view (`threads.py --together`; runs/threads-together-names-and-signs).* The three passages stand in one row, the best first, and it answers once. It has never practised that. 28.3% of the 600 whole plans end right (37.5 / 25.0 / 22.5): 4.5 points less than with one passage at a time (1.0 to 8.0), 3.5 more than with the first answer (0.0 to 7.0), and with a third of the answers to write. It could learn to compare (`three.py`).
- *Qwen has a say.* It has the question. When each offer stands in front of it as the newest answer, does its state know whether that fits? A straight direction, learned from the 1,693 steps of `sure.py`, puts a right offer above a wrong one in 73.3% (the six numbers 85.4%, both together 87.7%). Then the surest offer is right 1.9 points more often (0.9 to 2.8), and with SmolLM2's own state as well 3.0 points (1.8 to 4.2; both over 2,233 steps, on the 540 watched ones alone +1.7 and +1.1). It would cost one more look per step.

**The toughest rival: one model that has everything in front of it (`solo.py`; runs/solo).** Qwen alone, with the whole folder in view and as it was downloaded, gets 10.2% of the 600 questions right. That was no fair rival, our two have practised for days. So now it practises on the same chains of questions: 6,000 of them, 1,500 steps, five hours, its folder in chance order; it writes the answers of all steps, one after the other, and the last one counts ("Antonio Vivaldi; Venice; Rialto Bridge"). A folder in practice has the passages that are needed and 2 to 18 others. On 60 watched questions it is right in 18 to 25% from step 250 on, while its loss still falls from 0.66 to 0.21: more of the same practice would not help.

| 600 questions about a folder | right (2 / 3 / 4 steps) | seconds, read anew | still in mind |
| --- | ---: | ---: | ---: |
| Qwen alone, as it was downloaded | 10.2% (10.5 / 14.0 / 6.0) | 2.39 | |
| **Qwen alone, after its practice** | **29.2%** (34.5 / 25.5 / 27.5) | 1.96 | **0.46** |
| the two, words and signs, a plan, the first answer | 24.8% (37.0 / 24.0 / 13.5) | 0.75 | 0.61 |
| **the two, words and signs, a plan, the surest answer** | **32.8%** (45.5 / 30.5 / 22.5) | 1.53 | 1.06 |
| the two, a plan in English, the surest answer | 30.7% (40.5 / 34.0 / 17.5) | 2.01 | 1.51 |

- **It is a real rival.** With the first answers our two are behind it: -4.3 points (-8.5 to 0.0). With the surest ones they are ahead by 3.7, and that can still be chance (-0.7 to 8.0).
- **They are good at different things.** With two steps the two are ahead by 11.0 points (4.0 to 18.0), with four steps it is (-5.0, -12.5 to 2.5). Every step of a plan can break, and everything after it is lost; whoever has all texts in view at the same time can also see from the end what must have come before. One of both is right in 46.0% of the questions.
- **For many questions about the same few texts one model is the better choice.** Once Qwen has read a folder and keeps it in mind, a question takes it 0.46 seconds: 29 pieces to read, 11 to write. The two need 1.06 seconds with everything in mind (0.61 for the first answer). Only with a folder that is new for every question are they faster, 1.53 against 1.96 seconds.
- So the two have to earn their keep where one model cannot have everything in view: when there are more texts than it can read, or when the one who asks may not see them. The next test is about the first of these.

**More texts than one model can read (`threads.py --library`, `solo.py --library`; runs/threads-library-names-and-signs, runs/threads-library-a-sentence, runs/threads-library-words, runs/solo/results-library.json).** The same 600 questions and the same models, and nothing practised for it. But there is no folder: all 21,100 passages of the test stand together. The two search all of them at every step, and SmolLM2 takes the answer that it is surest of (how sure it is was learned anew, from the watched questions and their 8,000 passages). Qwen alone cannot read them all. It gets the 20 best that the same search finds with the whole question, the practised places and the counted words together.

| 600 questions, 21,100 passages | right (2 / 3 / 4 steps) | seconds, read anew |
| --- | ---: | ---: |
| **the two, words and signs** | **21.5%** (35.5 / 21.5 / 7.5) | **1.44** |
| the two, a plan in English | 20.8% (33.5 / 23.5 / 5.5) | 1.86 |
| the two, words | 18.7% (32.0 / 19.0 / 5.0) | 1.35 |
| Qwen alone, after its practice, the 20 best passages | 9.7% (16.0 / 10.0 / 3.0) | 2.33 |

- **Here the two are right more than twice as often:** +11.8 points for words and signs (8.3 to 15.3), +11.2 for English (7.7 to 14.7), +9.0 for words (5.5 to 12.5), with two steps as with three; with four all are weak.
- **It is what the search can find with the whole question.** All that is needed is among the 20 best for 19.7% of the questions (46.5 / 12.0 / 0.5), the passage with the last answer for 44.2%; among 40 it would be 25.7%. With the counted words alone it is 14.5%, with the practised places alone 8.0%. Who wants to know in which year the husband of a queen died has to know first who he was.
- From the folder to the library the two lose a third (32.8 to 21.5%), Qwen alone two thirds (29.2 to 9.7%).
- **By the stopwatch** (`pace_sure.py --library`, `solo.py --pace --library 20`; runs/pace-library, runs/solo/pace-library.json; 30 questions, one at a time) words and signs are 1.29 times as fast as the plan in English (1.20 to 1.40). To go through all 21,100 passages takes 0.1 seconds for a whole plan. Qwen alone has 3,009 pieces to read. (SmolLM2 no longer finishes an answer that cannot win any more, so these times are a little shorter than those about a folder.)
- **Words and signs are level with English,** +0.7 (-2.5 to 3.8), and 2.8 points ahead of words alone (-0.2 to 5.8). Before, turn by turn, with the first answers and without the joint practice, it had been 15.5% in English, 12.7% with words and 10.5% with names and signs.
- **What this does not show: that it takes two.** Searching at every step may be all that helps, and one model could do that by itself. That is the next rival (`alone.py`).

**Questions of another origin (`other_talks.py`, `threads.py --run runs/converse-other`; runs/threads-other-names-and-signs, runs/threads-other-a-sentence, runs/threads-other-words).** MuSiQue's questions were put together from single ones, and Qwen has practised asking on 16,105 of them. HotpotQA's (https://arxiv.org/abs/1809.09600) were written by people who had two paragraphs of Wikipedia in front of them. Qwen has never practised asking on them; SmolLM2 has practised answering single questions of the training set, in every way of being asked alike. 600 questions of its dev set that truly take two steps, each with its ten passages, whole plans, the surest answers (how sure it is comes from MuSiQue's watched questions):

| 600 questions of HotpotQA | right | first answer from one of the two texts | has read the text with the answer |
| --- | ---: | ---: | ---: |
| **words and signs** | **34.0%** | 73.7% | 76.8% |
| a sentence | 27.7% | 72.2% | 75.7% |
| words | 19.5% | 74.5% | 70.7% |

- **Here the signs are ahead of English:** +6.3 points (2.3 to 10.3), and +14.5 (11.0 to 18.0) over the words alone. With MuSiQue's 600 questions together it is +4.2 (1.4 to 7.1) against English.
- **They find equally well; what differs is what they want from the text.** Qwen's practised English has become a jargon: 63% of its messages here are a name and a relation as Wikidata has it ("located in the administrative territorial entity" 65 times, "performer" 48, "cast member" 44), because MuSiQue's single questions are full of them. "Kristine Moore Gebbie is a professor at a university founded in what year?" became "Flinders University: founded by" and brought "Matthew Flinders"; "Flinders University" and the signs brought "1966". "A Therapy was written and directed by what French-Polish film director?" became "Roman Polanski: place of birth"; "Roman Polanski" and the signs brought his full name, which is what had been asked for.
- A sentence has to settle for something. The words are the question's own, and the signs come from Qwen's state, which holds the whole question.
- One of both is right in 43.7% of the questions.

**Is anything forgotten? (`reply.py --test`, `elsewhere.py`; runs/one-look, runs/elsewhere-one-look)** The two have practised conversations for 4,000 steps since they were last asked single questions. The same questions again, with the right text at hand; in brackets before (runs/together-three, runs/elsewhere-three):

| right answers | the name | the name and signs | six words | the question in English | the signs of another question |
| --- | ---: | ---: | ---: | ---: | ---: |
| two steps of HotpotQA, 300 | 21.0% (20.3) | 59.3% (61.3) | 32.0% (34.0) | 64.3% (64.3) | |
| one step of SQuAD, 300 | 27.0% (30.0) | 63.0% (64.3) | 34.3% (40.0) | 81.3% (84.7) | 15.3% (19.3) |
| medical experts (BioASQ), 215 | 17.7% (21.4) | 46.5% (47.9) | 18.1% (21.9) | 59.5% (60.9) | 14.0% (16.7) |

One to three points everywhere, for all ways alike. (The signs of single questions still come from the other Qwen, that of runs/together-three.)

**One Qwen does everything by itself (`alone.py`, `threads.py --alone`, `pace_sure.py --alone`; runs/alone, runs/threads-alone-names-and-signs, runs/threads-alone-a-sentence, runs/threads-alone-library-names-and-signs, runs/threads-alone-library-a-sentence, runs/pace-sure-alone, runs/pace-library-alone).** The toughest rival that we could think of. In `solo.py --library` Qwen alone looks once at twenty passages, while the two search again at every step. One model can do that, too. The same Qwen makes its plan from one look and searches with its words and its 24 signs, exactly as the two do (the places of the passages are still SmolLM2's, the words are counted). Then it reads the three best passages itself. Behind each stand the whole question, what is known so far, and the words that it points at. It practised that on the same 67,719 turns as SmolLM2 and on 8,000 whole questions (4,000 steps, 3.2 hours, beginning with what it had learned as a reader in `reply.py`), and in every row the same turn stood once more as an English sentence. How sure it is of an answer it has learned from the same watched steps.

| whole plans, the surest answers, 600 questions (2 / 3 / 4 steps) | about a folder | seconds: read anew | still in mind | 21,100 passages | seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| **one Qwen, the whole question in front of it** | **35.5%** (53.0 / 35.0 / 18.5) | 1.49 | 1.02 | **22.3%** (39.0 / 20.5 / 7.5) | 1.57 |
| one Qwen, with its own sentences | 33.0% (46.0 / 38.0 / 15.0) | 1.73 | 1.26 | 24.3% (41.0 / 24.5 / 7.5) | 1.77 |
| the two, words and signs | 32.8% (45.5 / 30.5 / 22.5) | 1.53 | 1.06 | 21.5% (35.5 / 21.5 / 7.5) | 1.44 |
| the two, a sentence | 30.7% (40.5 / 34.0 / 17.5) | 2.01 | 1.51 | 20.8% (33.5 / 23.5 / 5.5) | 1.86 |
| Qwen alone, everything in one view | 29.2% (34.5 / 25.5 / 27.5) | 1.96 | 0.46 | 9.7% (16.0 / 10.0 / 3.0) | 2.33 |

- **One is at least as good as two.** With words and signs +2.7 (−1.2 to 6.5) points about a folder, +0.8 (−2.2 to 3.8) in the library; with sentences +2.3 (−1.2 to 5.8) and +3.5 (0.5 to 6.3). Over all four, question by question, +2.3 (0.3 to 4.4). It takes about as long; Qwen reads and answers as fast as SmolLM2 does.
- **What had helped in the library was to search again at every step, not the second model.** Against the Qwen that looks once at the 20 best it is +12.7 (9.2 to 16.2); about a folder, against the Qwen with everything in one view, +6.3 (1.7 to 11.0).
- So a second model of the same size is not needed where one may read everything. What is left for two: texts that belong to somebody else, and perhaps one who asks that is so big that its reading is expensive (next).
- **Is it the question that SmolLM2 lacks?** It looks like that; the test comes next. 540 watched steps, the three best passages, with the right answers so far:

| right in single steps | the first answer | the surest | any of them |
| --- | ---: | ---: | ---: |
| Qwen, the whole question | 51.3% | 58.0% | 70.7% |
| Qwen, its own sentence | 45.7% | 50.9% | 61.7% |
| SmolLM2, words and signs | 46.7% | 51.9% | 64.6% |
| SmolLM2, the sentence | 41.9% | 48.0% | 60.2% |
| SmolLM2, the words | 43.5% | 48.3% | 63.3% |

  With the same sentences Qwen is only a slightly better reader than SmolLM2. With the whole question it is another matter. "Who does the performer of Don't Be Cruel play in The Wire?" Both send and find the same: "performer Don't Be Cruel" brings Bobby Brown, and then both read the same passage about the series. SmolLM2 says "Wallace", Qwen "Western District uniformed officer". "What percent of Nigerians in 2010 were the same religion as Avicenna?" SmolLM2: 49.3, Qwen: 48.8.
- Both begin with the very same plan. Both are right in 22.2%, only the lone Qwen in 13.3%, only the two in 10.7%. In 28% they give the same answer, and then it is right in 69%.
- **During practice** (200 watched turns, the right passage at hand, every piece of the answer right): with the whole question 8.5% before, 53.5% after 500 steps, 58.0% at the end; with the English sentence that is due 39.5%, 64.0% and 67.0%.
- **A trap on the Mac.** Twice this test ran out of memory after ten minutes, although every single step needed little. Its graphics chip keeps memory for every size of table that it has ever seen, and questions of all lengths made some thousands of them, 6 GB. With few sizes (16 rows at once, texts filled up to a multiple of 64 pieces, messages to 32) it stays at 4.8 GB, and no answer changes.
- **Next:** SmolLM2 gets the question, too, once, in the beginning (`knows.py`, below).

**SmolLM2 knows the question, too (`knows.py`, `threads.py --knows`; runs/knows, runs/threads-knows-names-and-signs, runs/threads-knows-words).** People who work together both know the task. So SmolLM2 gets the whole question once, in the beginning, and what has been found so far it knows anyway. Every message has both in front of it. The signs are felt as before, by maps of their own that began as the old ones. It went on from runs/one-look, on the same 67,719 turns as the lone Qwen, with the words and signs, the words alone and an English sentence behind the same passages, and beside them the words and signs without the question, to see what the practice alone does. That is the toughest test for the signs, too: if both know the task, are the words not enough?

| whole plans, the surest answers, 600 questions about a folder (2 / 3 / 4 steps) | without the question | with the question |
| --- | ---: | ---: |
| words | 24.7% (34.5 / 26.5 / 13.0) | 31.0% (42.0 / 29.5 / 21.5) |
| **words and signs** | 32.8% (45.5 / 30.5 / 22.5) | **34.5%** (44.0 / 34.5 / 25.0) |
| one Qwen by itself, its words | | 35.5% (53.0 / 35.0 / 18.5) |

- **The question helps the words** (+6.3, 3.3 to 9.5) **and hardly the signs** (+1.7, -1.3 to 4.7). Words and signs without the question are level with words and the whole question (+1.8, -1.7 to 5.3): the signs have most of it in them.
- When both know the question, words and signs are 3.5 points ahead of the words alone. (I first wrote: the signs still help, 0.2 to 6.8. With the right calculation, two blocks below, it is -0.1 to 7.3 and can just be chance.)
- **The two are level with the lone Qwen now** (-1.0, -4.8 to 2.8). So my guess of the afternoon was half right: SmolLM2 did lack something, but the signs had made up for most of it.
- In single steps (540 watched ones) the surest answer is right in 53.9% with words and signs and 53.1% with words; without the question it was 51.9 and 48.3%.
- During practice (200 watched turns, the right passage at hand, every piece right), before / after 1,000 / after 1,600 steps: words and signs, with the question 47.0 / 53.5 / 53.0%; words and signs, without it 54.5 / 56.0 / 55.0%; words, with the question 39.5 / 49.0 / 51.5%; the sentence that is due, with the question 54.0 / 60.5 / 61.5%.
- The practice ran out of memory in 35 of the first 1,000 steps, always with the longest rows (I had guessed their length too short). So it was stopped at step 1,000 and went on from there for 600 calmer steps with an exact count (8 left out). For the longest passages it is a little less practice than it should have been.
- Still to do: an English sentence beside the question, the signs of another question, the library, the stopwatch (`zsh jobs/knows-mac.sh 2`).

**Two readers behind the same passages? (`threads.py --beside runs/alone --only-watched`; runs/threads-beside-watched)** The two and the lone Qwen do not fail on the same questions, one of them is right in 46%. So a quick trial without any practice: both read the same three passages, SmolLM2 with the words and signs, Qwen with the whole question. Each says how sure it is, by a table of its own, and whether the other one says the same counts, too. The surest answer is taken. 540 watched steps, judged by questions that the tables have not learned from:

| single steps | the surest answer is right | any of its answers |
| --- | ---: | ---: |
| SmolLM2, words and signs | 52.0% | 64.6% |
| **Qwen, the whole question** | **58.1%** | 70.7% |
| both, the chances of the same answer added up | 56.9% | 76.1% |
| both, whether the other one says the same | 56.7% | 76.1% |

The right answer is among the offers more often, and it is not taken: -1.3 points (-3.6 to 0.9) against Qwen alone. With people it is like that, too. Two who can tell each other how sure they are decide better than each of them alone if they are about equally good; if one is much better, two heads are worse than that one (Bahrami et al., Science 2010, https://doi.org/10.1126/science.1185718). So no test on the 600 questions.

**How much is there to gain from asking better? (`threads.py --due`; runs/threads-due-a-sentence, runs/threads-due-alone-a-sentence)** Before a bigger model asks: in every step of its plan Qwen says exactly what is due, the single question from which the whole one was put together. No asker can do better.

| whole plans, the surest answers, 600 questions about a folder (2 / 3 / 4 steps) | its own sentences | what is due |
| --- | ---: | ---: |
| SmolLM2 reads | 30.7% (40.5 / 34.0 / 17.5) | **43.7%** (45.0 / 47.5 / 38.5) |
| Qwen reads | 33.0% (46.0 / 38.0 / 15.0) | **43.5%** (54.5 / 50.0 / 26.0) |

- So there are some ten points to win with a better asker (+13.0 over the plan in English, +10.8 over words and signs), and no more. In single steps the surest answer is then right in 66.9% (SmolLM2) and 69.3% (Qwen), and the right one is among the offers in 80%.
- With four steps Qwen looks much worse than SmolLM2 here (-12.5). That was not a weakness of Qwen but one of my test, see the next block.

**A mistake in all my ranges for conversations (`ranges.py`, 30 December, late in the evening).** Looking for the reason why Qwen fails with four steps, I saw the same ends again and again: "Who won the Indy car race in Phoenix?", "Brown County: capital". MuSiQue's questions were put together from single ones, and many share a step. Whoever gets that step right gets all of them right. So the 600 questions are not independent. Those that share a step, directly or through others, form 232 groups; with four steps it is 29 groups of 200 questions. My ranges had resampled single questions and were too narrow. The paper even says that questions about one text are kept together, and here they were not.

| difference in points | as I had it | with whole groups |
| --- | ---: | ---: |
| words and signs - the plan in English | +2.2 (-1.7 to 6.0) | (-1.9 to 6.4) |
| words and signs - words | +8.2 (4.7 to 11.7) | (4.1 to 12.4) |
| its own signs - those of another question | +21.5 (17.7 to 25.3) | (16.7 to 26.8) |
| among all passages: the two - Qwen that looks once | +11.8 (8.3 to 15.3) | (7.4 to 16.5) |
| one Qwen by itself - the two, over four comparisons | +2.3 (0.3 to 4.4) | (0.0 to 4.7) |
| words: SmolLM2 knows the question - does not | +6.3 (3.3 to 9.5) | (2.9 to 9.8) |
| **it knows the question: words and signs - words** | +3.5 (0.2 to 6.8) | **(-0.1 to 7.3)** |
| Qwen reads what is due - SmolLM2 does, four steps | -12.5 (-19.5 to -5.5) | (-28.4 to 3.2) |

- No finding turns around. Two that were just beyond chance are not any more: what the signs add when both know the question, and the lead of the lone Qwen.
- The questions that people wrote (HotpotQA) are independent: 6 of their 1,194 passages occur twice. The lead of the signs there stays as it was (+6.3, 2.3 to 10.3), and so do the tests with 300 questions about two libraries.

**The signs still help when both know the question (`threads.py --run runs/converse-other --knows runs/knows`; runs/threads-knows-other-*, 31 December, early morning).** With MuSiQue's 600 questions, which share steps, that had stayed open (+3.5, -0.1 to 7.3). So the same test with the 600 questions of HotpotQA. People wrote them, they are independent of each other, Qwen has never practised asking on them, and how sure SmolLM2 is of an answer comes from the tables of the other test. **(Taken back three hours later, and most of that taken back again in the evening. See "What the words had been missing" and "Is it only the place in the plan?" below.)**

| whole plans, the surest answers, people's questions | only Qwen knows the question | both know it |
| --- | ---: | ---: |
| words | 19.5% | 37.2% |
| **words and signs** | 34.0% | **43.3%** |
| an English sentence | 27.7% | 33.8% (it was told the step, too, which helps nobody, see below) |
| one Qwen, all by itself | | **48.3%** |

- **Yes: +6.2 points (2.7 to 9.7).** Over both sets of questions together +4.8 (2.4 to 7.3).
- **What I wrote last night is only half true.** "The question helps the words a lot, and the signs hardly" holds for MuSiQue (+1.7). Here it helps the signs, too: +9.3 (6.2 to 12.7), and the words +17.7 (14.0 to 21.5).
- **The lone Qwen stays ahead of the two,** here clearly: +5.0 (1.2 to 9.0). From the same words and the same question it makes 11.2 points more than SmolLM2. So it is the better reader of these texts, and the signs make up for about half of that.

**Where do they help? In understanding, not in finding (`where_signs_help.py`; runs/where-signs-help).** From what was written down about every step of these runs, without any model:

| both know the question: words and signs / words | people's questions, the last step | MuSiQue, the first step |
| --- | ---: | ---: |
| has read the passage that it needs | 77.3 / 76.2%: +1.2 (-1.8 to 4.3) | 87.8 / 85.8%: +2.0 (-0.4 to 4.8) |
| **right where both ways have read it** | 54.8 / 49.3%: **+5.5 (1.7 to 9.4)** | 75.4 / 71.1%: **+4.3 (1.0 to 7.9)** |
| says a number when one is wanted (a year, a date, a height) | 92.2 / 78.9%: **+13.3 (7.2 to 19.9)** | at the end 86.8 / 79.2%: **+7.6 (0.7 to 14.4)** |

- "What is the height of the tallest mountain from which the Glen River flows?" In the second step the words are "What height County Down". SmolLM2, which has the whole question in front of it, says "Mourne Mountains"; with the signs beside them "850 m". "... a plaza that was named a National Historic Landmark in what year?" The words: first "1963", then "Dealey Plaza". With the signs: first "Dealey Plaza", then "1993".
- So the signs say which part of the question is due now, and what kind of answer is wanted. I found the numbers by looking at people's questions, so that is not a test of the idea; MuSiQue had no part in it and confirms it. What it does not confirm: that most of the gain comes from there. With people's questions it does (+13.9 when a number is wanted, 7.2 to 20.5; +3.2 when none is, -0.7 to 7.1), with MuSiQue it does not (+1.0 and +4.7).
- When SmolLM2 does not know the question it is the same against the English sentence: a number when one is wanted +16.9 (9.6 to 24.1) and +11.2 (3.3 to 18.6). Qwen's sentences often lose what kind of answer is wanted.

**What the words had been missing (`threads.py --last question`; runs/threads-knows-other-last-words, 31 December, 7:45).** While writing this up I read the answers of the words alone. "Who directed the 2015 South Korean drama film starring Hwang Jung-min?": first "Veteran", then, asked about "Veteran", "South Korea". SmolLM2 has the whole question in front of it, but nobody has told it that this was the last step and that the question itself is due now. The signs may have told it just that. In a plan both know where it ends, so this hint costs nothing. The test: the words as before, and at the last step SmolLM2 hears the question itself instead of the words (a form that it knows from its practice; nothing was practised for this).

| both know the question, people's questions | right at the end | a number when one is wanted |
| --- | ---: | ---: |
| words | 37.2% | 78.9% |
| words and signs | 43.3% | 92.2% |
| **words, and at the last step the question itself** | **45.0%** | **92.8%** |
| one Qwen, all by itself | 48.3% | |

- **So the signs do not help when both know the question and SmolLM2 knows where in the plan it is. (In the evening: too hasty. To be told where it is does not help SmolLM2 at all, and to hear the question itself again helps on these questions only. See the next block.)** Against words and signs +1.7 (-2.0 to 5.3), against the words alone +7.8 (5.0 to 10.7). What the block above calls "understanding what is wanted now" was one bit here. (On MuSiQue the signs had helped at the first step, too. Whether "step 1 of 3" does that as well, the fair test has to show.)
- **The lone Qwen is not surely ahead any more** (+3.3, -0.7 to 7.3). It has not been told either at which step it is, so it may gain from that as well.
- What stays: to somebody who does not know the question the signs hand it over (the swap test below, and 34.0 against 27.7% in English).
- A fair test follows: "Step: 1 of 2" in the message, practised for 1,000 steps, with the words, with words and signs and with a sentence alike (`knows.py --step`, jobs/step-mac.sh). The same for the lone Qwen (jobs/self-mac.sh).

**Is it only the place in the plan? (`knows.py --step`, `threads.py --step`, `threads.py --last question`; runs/step, runs/threads-step-*, runs/threads-knows-last-*, 31 December, evening)** This morning's guess was: beside the words the signs say just one thing, that the last step has come. So SmolLM2 was told that in words ("Step: 2 of 2", in the line above the words) and practised for 1,000 steps to make use of it, with the words alone, with words and signs, and with an English sentence alike. And the rule of this morning, to say the question itself again at the last step, was tried on the other set, too, and beside the signs.

| both know the question | put together from single ones (MuSiQue) | people's questions | both |
| --- | ---: | ---: | ---: |
| words | 31.0% | 37.2% | 34.1% |
| words, and which step it is | 31.7% | 36.7% | 34.2% |
| words, and at the last step the question itself | 28.7% | 45.0% | 36.8% |
| words and signs | 34.5% | 43.3% | 38.9% |
| **words and signs, and which step it is** | **35.0%** | 43.0% | 39.0% |
| **words and signs, and at the last step the question itself** | 32.8% | **46.8%** | **39.8%** |
| an English sentence, and which step it is | 32.5% | 33.8% | 33.2% |

- **No. The number of the step helps nobody** (+0.1 over both sets, -1.6 to 1.8, for the words as for words and signs), **and the signs stay ahead of the words:** +3.3 (-1.1 to 7.8) and +6.3 (3.0 to 9.7), over both sets +4.8 (2.1 to 7.6). With half a point for half-right answers +6.1 (3.5 to 8.7).
- *The strongest version of the words (1 January, 2:27).* SmolLM2 with the same further practice, but without being told the step, is right in 39.0% of people's questions with the words alone; told the step in 36.7% (-2.3, -5.0 to 0.3). So the practice rather helps and the number of the step rather disturbs. Against this version the signs are ahead by 4.0 points there (0.5 to 7.5; with half points +6.9, 3.5 to 10.3), not by 6.3.
  (On MuSiQue this version has not run.)
- **So this morning's correction went too far.** "That was one bit" does not hold: SmolLM2 has this bit now and does nothing with it. What helps the words at the last step of people's questions is to hear the whole question again as that what is asked now. *There* it does as much as the signs do (words and signs against it: -2.0, -5.8 to 1.7).
- **But that rule is no replacement for the signs.** On the questions that were put together it costs rather than helps: words -2.3 (-5.3 to 0.5; with half points -3.5, -6.5 to -0.6), words and signs -1.7 (-5.7 to 2.4). A question made of three or four facts is harder to read than a few words for the last of them.
- **And the signs help before the last step, too.** When both ways hear the question itself at the last step, the signs can speak only before it. Words and signs are still ahead: +4.2 (1.1 to 7.5) on MuSiQue, +1.8 (-1.2 to 4.8) on people's questions, which have only one step before the last, over both +3.0 (0.8 to 5.2). This is the best that either way reaches over both sets.
- **Where they help is as before.** The passage with the answer is found as often (the last step of people's questions: +1.7, -1.5 to 4.8). But where both ways have read it, SmolLM2 is right more often with the signs: +6.1 (2.4 to 9.8) at the last step of people's questions; at the first step of MuSiQue +3.9 (0.8 to 7.2), and +4.9 (1.4 to 8.6) in the test with the question itself at the end (`where_signs_help.py`).
- What it comes to: when both know the question, signs are worth 3 to 5 points in 100 questions. When only one knows it, 8 to 14.
- **And an English sentence? It says no more than the counted words** (1 January, 2:10). When both know the question and the step: -1.0 against the words over both sets (-4.0 to 2.1). The signs are ahead of the sentence by 5.8 points (3.1 to 8.6), on MuSiQue +2.5 (-1.2 to 6.4), on people's questions +9.2 (5.3 to 13.0); with half points +7.8 (5.1 to 10.6). On people's questions the passage is found nearly as often
  (+3.3, -0.3 to 6.8), but where both have read it the signs lead to the right answer more often (56.9 against 45.9%: +11.0, 6.7 to 15.6), and when a number is wanted SmolLM2 says one in 92% instead of 74%. On MuSiQue's first step it is the other way round: with the signs the passage is found more often (+5.8, 1.9 to 9.9), and understood equally well. So a sentence in English is not the gold standard that we took it for. It is
  written by a small Qwen, piece by piece, and what Qwen leaves out of it is lost; the signs are read off its state before it has to choose words. (Qwen has practised both on the same questions. None of them were of the kind that people wrote.)

**Swapped: whose question does SmolLM2 answer? (`swap.py`; runs/swap)** Until now the control was a stranger's signs. With them SmolLM2 gives wrong answers, which shows that the signs matter, but not that they say what they should. (The page said "it answers the other question"; nobody had measured that.) SQuAD's dev set has paragraphs about which people asked several questions. From each of 300 paragraphs come two with different answers. Qwen has only the question, SmolLM2 has the paragraph and has to say something.

| what SmolLM2 hears | answers this question | answers the other one | both of a pair right |
| --- | ---: | ---: | ---: |
| the title alone (the same message for both) | 13.0% | 13.0% | (0) |
| **the title and the signs** (only the signs are different) | **44.8%** | 5.8% | 19.7% |
| the words that Qwen points at | 39.0% | 6.7% | 15.7% |
| **these words and the signs** | **66.0%** | 3.2% | 44.7% |
| the title and the question in English | 78.7% | 1.5% | 61.7% |
| **the words of one question, the signs of the other** | 17.3% | **35.5%** | 5.7% |
| it knows the question: words | 78.7% | 1.2% | 60.7% |
| it knows the question: words and signs | 78.8% | 1.3% | 62.3% |
| it knows one question and hears its words, but the signs of the other | 45.0% | 16.5% | 22.7% |

- **The signs carry the question.** Behind the same title they bring 31.8 points (27.8 to 36.0). In eight pairs Qwen points at exactly the same words for both questions. "Office Western Medicine": who founded it, and when? With the signs SmolLM2 says "Jesus the Interpreter" to one and "1263" to the other; with the words alone "1263" to both.
- **When words and signs contradict each other, it believes the signs,** twice as often (+18.2, 12.2 to 24.2). Even with the question itself in front of it the signs of another one draw it away: 45.0 instead of 78.8% answer the question that it can read.
- **With a question of one step that it knows, the signs have nothing to add** (+0.2, -2.5 to 3.0). That fits: they say which part is due now, and here there is only one.
- My first try (six pairs) let the wrong one speak: the Qwen that plans conversations, which has never practised single questions. Its signs hardly helped. The numbers above are those of the Qwen from together.py.
**A leak that had been there all the time (`onelook.py`, `reply.py`, 31 December, 4:27).** The bigger Qwen had practised asking all night, without a single step left out. Then it was to practise together with SmolLM2, and from step 17 on every step had too little memory, until the job gave up. Two things. The bigger Qwen kept every step of its reading in memory; now it takes them twice, as SmolLM2 does when the rows are long. And a step without enough memory was never freed: the hook that adds the signs to SmolLM2's state remembered the state it had last seen, "for whoever wants to look inside", and behind that state hangs everything that was calculated before it, in both models. In a test with a step that fails on purpose 803 tensors stay alive with the old line and none with the new one. With the small Qwen there had always been enough room to go on, so nobody noticed. A step that fits gives the same losses as before. 4.1 GB are in use now instead of 7.2.
- All ranges above this block that belong to MuSiQue's 600 questions are the old ones. In the paper they are corrected.

**A bigger Qwen asks (`converse.py --who R`, `onelook.py`; runs/converse-big, runs/one-look-big, runs/threads-big-*, runs/pace-sure-big, 31 December).** Qwen2.5-1.5B learned what the small one had learned: to point, to write and to say when it is done, on the same questions (4,522 steps, six hours on the Mac), then 1,000 steps together with SmolLM2. SmolLM2 and the search stayed the same. I had expected some of the ten points that a perfect asker would bring.

| 600 questions about a folder, the surest answers | the small Qwen asks | the bigger one asks | | seconds, small / big |
| --- | ---: | ---: | ---: | ---: |
| words | 24.7% | 25.8% | +1.2 (-2.3 to 4.7) | 1.58 / 1.57 |
| a sentence in English | 30.7% | 31.2% | +0.5 (-2.8 to 4.0) | 2.01 / 2.75 |
| **words and signs** | 32.8% | **33.5%** | +0.7 (-3.8 to 5.2) | 1.53 / 1.52 |
| one small Qwen, all by itself | 35.5% | | | 1.49 |

- **It asks no better.** In practice it had looked better: it finds the right passage first more often (23.7 against 16.3% after its first practice), its sentences are closer to the due ones, and SmolLM2 understood its signs in 56% of the watched turns instead of 49%. Over whole plans nothing of that is left.
- **What does change is what writing costs.** Words and signs come from one look, 0.38 seconds instead of 0.13. The sentences of a plan take the bigger Qwen 1.49 seconds instead of 0.55. So the plan in words and signs is 1.81 times as fast now (1.70 to 1.94; with the small one it was 1.31), and 2.12 times when SmolLM2 still has the folder in mind (1.97 to 2.30), and at least as good (+2.3, -2.2 to 7.1). The words alone are just as fast: it is looking instead of writing that saves the time, not the signs. (The two columns of seconds were measured on different days; SmolLM2's part took 1.31 seconds then and 1.06 now. Compare within a column.)
- **Why?** I read the first plans side by side. They are nearly the same, sentence for sentence, and they fail in the same places. "Who does the performer of Don't Be Cruel play in The Wire?": both ask for the performer, both then ask what Bobby Brown plays, and SmolLM2 reads "Detective Jimmy McNulty" out of a passage that says "a Western District uniformed officer". A plan of two to four steps is not hard enough for more to be gained by three times the numbers. Reading is.
- **So the big one sits in the wrong place.** If a big model takes part, it should answer, not ask. But then it has to read, and reading is what makes it expensive. That leads to the next block.

**The one that thinks never reads (`borrow.py`; 31 December, 8:00).** SmolLM2 has read all passages. Qwen has the question, makes its plan from one look and answers at every step, with the whole question in front of it, exactly as the lone Qwen of alone.py does. But where the passage stood, there are now as many empty pieces as SmolLM2 has pieces of it, and in every layer their keys and values are what the maps from the first half of this project (soup-book) make of SmolLM2's states. No word of a passage reaches Qwen. It has practised reading with texts only, never with such a memory.

| the first 24 of people's questions, nothing practised | right at the end |
| --- | ---: |
| it reads the passages itself | 41.7% |
| SmolLM2's memory in their place | 0% |
| the same, and "Message:" in front of it | 25.0% |
| the same, with the whole front that the maps had learned with (some 80 pieces) | 25.0% |

- **It works at the first try, if something stands in front.** Without it every answer is stammering ("Hole Hole Hole Hole"): attention needs a first piece to rest on, and an empty one has none.
- "Mickey Mouse", then "Walt Disney". "Charles Dickens", then "1843". "Delhi", then "320" years. All of it out of another model's memory.
- 24 questions are few. So now Qwen practises with such memories (1,500 steps), and beside it the one that reads gets the same further practice (jobs/borrow-mac.sh).
- For the small Qwen this saves nothing: SmolLM2 needs as long for a passage as Qwen does. It is meant for big ones. For Qwen2.5-7B a passage costs about twenty times as much as for SmolLM2.

**What went wrong first, and what became of it (31 December, 9:00 to 11:00).**

- *The first practice stopped half way* (680 of 1,500 steps, 40 of them left out for lack of memory), and the program that started it said that all was well; the test then ran with a state from step 500. That state gets 50.9% of the single steps of the 600 plans right, where the one that reads gets 58.0% and SmolLM2, if it answers itself, 53.1%. Now a practice keeps its state before it gives up, and no test begins before its practice has said "done" (`gpu_lock.py --after`).
- *Why the memory did not suffice:* the card keeps memory for every size that it has ever seen, and here every passage had its own. Now all goes in blocks of a few sizes. The answers are the same (32 of 32 on the CPU, the way back differs by less than a ten-thousandth).
- *Nobody has to compute anything for the passages.* At first empty pieces went through all layers of Qwen, only so that their keys and values could be replaced. Now the memory is handed over as Qwen's finished working memory. Neither in the tests nor in practice does it compute more than the question and the answer, however long the passage is. So a bigger model can practise on texts here that it could never have read on this Mac.
- *The maps must not learn as a whole.* With all ten million numbers of the maps learning along (5e-5) the error was higher than with maps that stay as they are, and the distance grew: 0.391 against 0.349 after 100 steps, 0.481 against 0.346 after 225. The best maps are the mean of several long trainings, that is, without the noise of single steps; and this brings the noise back. Now they learn small additions (rank 16), as both models do.

**A whole folder in mind (`solo.py --memory`, `jobs/folder-mac.sh`).** If a passage costs the one that thinks nothing, it can have all 20 at once. Before any practice, the first questions of twelve watched chains, the right passage among others, right of 12:

| passages in mind | 1 | 4 | 8 | 12 | all 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2's memory of them | 11 | 5 | 3 | 1 | 0 |
| the same, and SmolLM2 knew the question while it read | 9 | 5 | 1 | 1 | 0 |
| Qwen reads them itself | 10 | 7 | 7 | 6 | 5 |

One borrowed passage is as good as one that it has read. In a crowd the memory drowns, much sooner than text does. The maps have only ever seen one passage at a time. Whether practice helps, and whether it helps that SmolLM2 knows the question while it reads, is tried now, with the same questions in the same order as the Qwen that read its folders itself (29.2%).

*(That practice was stopped the same day at step 85: every third step had to be left out for lack of memory, folders of 20 passages, four at once, were too much. It comes back only if there is a reason to; see below.)* Two more things looked at on the way:

- *Where it looks when it answers.* With 20 passages as text Qwen looks little at them in its early layers (4 to 15: 7 to 15% of its attention) and much in the late ones (16 to 23: 38 to 74%), and there up to 27% of that goes to the right one. With 20 passages in memory it is distracted early (17 to 34%), and at the end the right one gets no more than chance (4.6%).
- *Two dials do not help.* Letting it look only from a later layer on helps a little in a crowd (from layer 8: 16, 9 and 4 of 24 with 1, 4 and all passages; from the first: 21, 7 and 0) and costs a third with one passage. Sharpening its attention and turning the memory down, the same in all layers (as in APE), did nothing with 20 passages (0 of 6).

**After practice: it knows where, but not exactly what (31 December, noon; `jobs/borrow-mac.sh`, runs/borrowed).** 1,500 steps with SmolLM2's memories, small additions to the maps learning along, no step left out. Then whole plans, the surest answers:

| right at the end | the 600 put together from single questions | the 600 that people wrote |
| --- | ---: | ---: |
| Qwen reads the passages itself | **35.5%** | **48.3%** |
| Qwen never reads, SmolLM2's memory in their place | 27.7% (-7.8, -12.6 to -3.1) | 38.2% (-10.2, -13.8 to -6.5) |
| the same, and what it says has to stand there (`quote.py`, below) | 30.3% (-5.2, -9.7 to -0.6) | 43.2% (-5.2, -8.8 to -1.5) |
| Qwen has read the whole folder at once and answers once (runs/solo) | 29.2% | 40.3% |
| SmolLM2, which has read them, answers itself: it knows the question and gets words (on the right also: for the last step the question itself) | 31.0% | 45.0% |

It works, and it does not pay: a memory that another one answers from is worth no more than the reader's own answer, as long as both are of the same size. Where does it get lost? In the plans of the first set, as long as everything before was right:

| | Qwen reads | Qwen remembers | SmolLM2 answers (words) |
| --- | ---: | ---: | ---: |
| the surest answer of the first step comes from the right passage | 68.7% | 71.8% | 67.7% |
| from the right passage the right answer | 73.7% | 66.6% | 71.1% |
| the same at the last step | 68.5% | 54.4% | 62.5% |
| wrong answers from the right passage that do not stand in it at all | 3% | **33%** | 5% |

- **It finds the right passage as often as the one that reads** (+3.2 points, 0.3 to 6.1, on the first set; -1.0, -4.0 to 2.0, on the second).
- **But it cannot spell what it has never seen.** "Samuel Bryan" for Samuel Brannan, "Matt Landis" for Matt Bennett, "Outagami County", "Parmatra River", "Tito Balbi" for Titian. The sense crosses, the letters of rare names do not.
- *So what it says has to stand there (`quote.py`).* The text is at hand, only nobody has read it to the thinker. Now only those pieces may follow that go on with something that stands in the passage, and the end may come only behind a whole word. 99.6% of all right answers can be said like that. It costs no reading and needs no practice. On 540 single steps of the watched questions: 55.2% instead of 53.3%, the one that reads gets
  58.0%. In whole plans it counts more: 30.3% instead of 27.7% (+2.7, 0.8 to 4.7), and on people's questions 43.2% instead of 38.2% (+5.0, 2.8 to 7.2). That is a third to a half of what was lost, and SmolLM2's own answers are no longer ahead (45.0%; -1.8, -5.8 to 2.2). In the other two thirds
  of the cases it says something that does stand there, but is wrong.
- *And it is not for nothing.* For every passage that it goes through in mind the thinker has to go through its question again: 55 pieces, and a passage here has only 138. Counted in pieces that the thinker computes, for one step: read three passages 605, remember three 190, remember ten 632.
- *Nor does it travel well.* SmolLM2's memory of one passage, as Qwen needs it, is 1.7 MB. The passage itself is 573 bytes. Memories are something for two models on one machine.

**A finger instead of a memory (31 December, afternoon; `skim.py`, `threads.py --looks-up`, `jobs/skim-mac.sh`).** If the memory is good for finding and bad for reading off, then it should only find, and the thinker should look there itself. People do that: they remember where something stood and look it up. And then the next question is whether the memory is needed for that at all. SmolLM2 has read the passages,
it knows the question, and it knows how sure it is of its answers. So it can just as well point. For the 540 single steps of the watched questions (180 questions; all that is before them is right), each of them offers its answers from the ten best passages:

| the surest answer from so many passages | 1 | 3 | 5 | 10 |
| --- | ---: | ---: | ---: | ---: |
| Qwen reads them all | 50.6% | 57.8% | 59.3% | 59.1% |
| Qwen has them in mind (SmolLM2's memory) | 49.3% | 55.0% | 55.9% | 55.7% |
| SmolLM2 answers | 48.5% | 54.1% | 55.6% | 56.1% |

| then Qwen reads only one of them, and the surer of the two is believed | after skimming 3 | 5 | 10 |
| --- | ---: | ---: | ---: |
| the first one of the search | 50.6% | | |
| the one that the memory points at | 55.7% | 57.8% | 58.3% |
| the one that SmolLM2 points at | 56.1% | 58.1% | **59.1%** |

- **SmolLM2's finger is as good as SmolLM2's memory**, and nothing but the number of a passage has to be sent. The maps, the additions and the 1.7 MB per passage are not needed for this.
- **And Qwen does not even have to read the whole passage.** SmolLM2's answer says where in the passage it is. The title and two sentences around that place, never practised (SmolLM2 has skimmed ten; against Qwen that reads the first three itself):

| Qwen looks at | pieces that it reads, with its question | right (the surer of the two) | against reading three |
| --- | ---: | ---: | ---: |
| three passages, chosen by the search: it does everything itself | 543 | 57.8% | |
| one passage | 179 | 59.1% | +1.3 (-1.7 to 4.4) |
| two sentences at one place | **124** | 58.5% | +0.7 (-1.9 to 3.4) |
| two sentences at each of two places | 246 | **60.2%** | +2.4 (-0.4 to 5.3) |
| two sentences at each of three places | 368 | 60.0% | +2.2 (-0.7 to 5.1) |
| the same three places in one view | 267 | 57.2% | -0.6 (-3.5 to 2.4) |

- *What is known about this:* that a small model can read for a big one is not new. In Minions (Narayan et al. 2025, https://arxiv.org/abs/2502.15964) one on the device reads long documents for one in the cloud, in sentences, for a sixth of the cost and with 97.9% of the quality; in Speculative RAG (Wang et al. 2024, https://arxiv.org/abs/2407.08223) a small one drafts answers that a big one checks; choosing sentences for a
  reader is what RECOMP (Xu et al. 2023, https://arxiv.org/abs/2310.04408) and Provence (Chirkova et al. 2025, https://arxiv.org/abs/2501.16214) do; pointing at a place in the input as an answer is as old as pointer networks (Vinyals et al. 2015, https://arxiv.org/abs/1506.03134). What we have not found is the two together: signs that the asker's state gives away go one way, a finger comes back, and nobody
  writes a sentence.
- **Could something simpler point just as well (`reranks.py`)?** There are ready-made models that do nothing but judge how well a passage goes with a question: MiniLM with 22.7 million numbers, a sixteenth of SmolLM2, and bge-reranker-base with 278 million, three quarters of it. They get the same ten passages, put them in order, and Qwen reads the first one (the first two):

| who picks from ten passages | Qwen reads one | two |
| --- | ---: | ---: |
| the search alone | 50.6% | 56.3% |
| MiniLM, with the sentence that Qwen writes for this step | 51.7% | 55.7% |
| MiniLM, with the words that Qwen points at | 54.3% | 58.7% |
| bge-reranker, with these words | 55.0% | 58.1% |
| **SmolLM2's finger** | **58.3%** | **59.3%** |
| (MiniLM, with the sentence that is due: no asker could say it better) | 61.1% | 64.3% |
| (bge-reranker, with that sentence) | 62.8% | 62.2% |

  When Qwen reads only one passage, SmolLM2's finger is ahead of MiniLM by 4.1 points (1.7 to 6.5) and of bge-reranker by 3.3 (0.7 to 6.0); when it reads two, hardly (+0.6, -1.1 to 2.2, and +1.1, -0.9 to 3.2). They get worse when they get more of the question, SmolLM2 does not: it has practised to find in a long question what is asked for now. **But the last two rows say where most is to be gained: not in reading, in asking.** Whoever hears exactly what is due picks the right passage much more often.
- *For the small Qwen this saves nothing yet.* SmolLM2 is three quarters of its size, and it has to go through five or ten passages. It should pay with a bigger thinker: that is what the night to 1 January is for (jobs/big-points-mac.sh, Qwen2.5-1.5B). And these are single steps with everything before them right; for whole plans see below.

**In whole plans (`jobs/points-mac.sh`; 16:30).** SmolLM2 skims five passages at every step and points at two places, Qwen reads two sentences at each, and the surest answer of the two goes on:

| right at the end | put together from single questions | written by people |
| --- | ---: | ---: |
| **SmolLM2 points, Qwen looks there** | **39.5%** (2, 3, 4 steps: 52.0, 37.5, 29.0) | **49.0%** |
| one Qwen by itself, it reads three passages | 35.5% | 47.5% |
| one Qwen by itself, it reads five passages | 37.5% | 47.3% |
| SmolLM2 answers itself: words and signs, it knows the question | 34.5% | 43.3% |
| SmolLM2 answers itself: words, the question, and for the last step the question itself | 31.0% (without that last step) | 45.0% |
| the plan in English, SmolLM2 answers | 30.7% | 27.7% |

- Against the lone Qwen +4.0 points (-0.2 to 8.2) and +1.5 (-1.8 to 4.8); against what the two could do before +5.0 (0.9 to 9.0) and +5.7 (2.3 to 9.0). **For the first time since the lone Qwen has been in the race the two are not behind it**, and Qwen reads half as much (246 pieces per step instead of 543).
- *Fair or not?* SmolLM2 goes through five passages here, the lone Qwen through three. So the lone Qwen got five, too. That helps it on the first set (+2.0, 0.0 to 4.1), and the two are still level with it: +2.0 (-2.2 to 6.2), +1.7 (-1.8 to 5.2), over both sets +1.8 (-0.9 to 4.6). For that Qwen reads some 905 pieces per step by itself, and 246 when SmolLM2 points.
- *Together they know better when they are right.* Of the 60 answers of each set that they are surest of, 85% are right; with the lone Qwen 67%, with three passages or with five. (120 answers are few. Seen afterwards, to be looked at again with the next runs.) **(Looked at again at 23:00, and it is not so. The measure was the product of all steps and of how likely the plan ends there, and that suits the lone Qwen badly. The best measure for each of them is simply how sure the last step is: with it 83% of the 120 surest are right for the finger, 88% for the nod, 85 and 88% for the lone Qwen. They all know it equally well. See "Who knows when it is right?" below.)**
- *Counted less strictly it is the same.* We count an answer as right if an accepted one stands in it word for word. That is hard on short answers: "Nick Clegg" is wrong where "Deputy Prime Minister Nick Clegg" is asked for, "United States" where only "U.S." is accepted. Of the last steps that were asked well and still answered wrong, about a third are like this. If what is half right counts half (F1, as is usual for these questions; `ranges.py --half`): the two with a finger
  43.6 and 56.1, the lone Qwen 39.5 and 55.6 with three passages, 41.2 and 55.5 with five (+1.5 over both sets, -1.3 to 4.3), the plan in English 35.8 and 34.5.
- *Step by step they are exactly level*: as long as everything before was right, the next step is right in 58.7% (the lone Qwen: 58.9%). The two are ahead at the end because they get there more often although something on the way was wrong.

**A nod instead of an answer (`nods.py`, `threads.py --nods`).** When Qwen looks where SmolLM2 points, it still writes an answer of its own, piece by piece. For a big model that is the slow part: every piece is one more pass through all of its layers. But SmolLM2 has answers already. In 65% of the single steps one of its two surest is right. So Qwen could just look at the places, once, with these answers behind its own question, and what comes out is how likely it
would have said the same: a nod, or a shake of the head. Nothing practised for this:

| 540 single steps, SmolLM2 has skimmed five passages | one of these is right | chosen with Qwen's nod |
| --- | ---: | ---: |
| its surest answer | 55.6% | 55.6% |
| its two surest answers | 65.4% | **59.3%** |
| its three surest | 68.1% | 58.7% |
| its six surest | 71.1% | 58.5% |

As good as if Qwen writes (58.1 to 60.2%), as good as if it reads three passages by itself (57.8%). **In whole plans it holds, too:** 38.5% of the 600 questions put together from single ones end right, level with Qwen writing answers of its own (39.5%; -1.0, -4.1 to 2.1), and with the lone Qwen that reads five passages at every step (37.5%; +1.0, -3.5 to 5.5). On the questions that people wrote it is 46.5%, against 49.0% when Qwen writes (-2.5, -5.3 to 0.3) and 47.3% for the lone Qwen (-0.8, -4.7 to 3.2); if what is half right counts half, all three are level (55.9, 56.1, 55.5). "instrument Ray Barretto": SmolLM2 says "conga" (46% sure) and "drums" (42%), both from the same two sentences about a record; Qwen nods at the first (99%) and not at the second (0%). With that the bigger model would never write a word, not when it asks and not when it answers.

**What is lost in asking.** The words that Qwen points at for a step, held against those that were due (the 540 single steps, all that is before them right; ten passages; how well the words agree: F1):

| Qwen points at | of all steps | the right passage is among ten | SmolLM2's surest answer is right | Qwen reads all ten, right |
| --- | ---: | ---: | ---: | ---: |
| exactly the words that are due | 30% | 100% | 73% | 75% |
| mostly these | 46% | 99% | 57% | 61% |
| some of them | 21% | 94% | 36% | 41% |
| none of them | 4% | 45% | 10% | 5% |

The passage is nearly always there. What is missing is what to look for in it. That agrees with the ready-made rankers above, which got from 54 to 61% when they heard what was really due, and with what goes wrong when the right answer is on the table and another one is taken: a year where a country was due, the end of the question where its middle was. First steps end right in 78%, those in between in 47%, last ones in 43%. (Part of this is not Qwen's fault: some
questions have two branches, and which of them comes first is a matter of taste; here only one order counts as right.) A better asker is worth up to 15 points per step.

That holds for the long questions, not for the short ones. By the number of steps, and which of them it is:

| | words that are exactly or mostly the due ones | SmolLM2 right | Qwen reads ten, right |
| --- | --- | --- | --- |
| two steps: first, last | 88, 97% | 85, 53% | 80, 62% |
| three: first, second, last | 80, 73, 93% | 73, 60, 38% | 77, 68, 38% |
| four: first to last | 78, 52, 32, 88% | 75, 52, 30, 38% | 73, 62, 35, 37% |

With two steps Qwen asks well, and what fails is the last answer (a third of these only because we count so strictly, see above). With four it loses its way in the middle, mostly where a second branch of the question begins. So a big model should ask, above all when a question is long, and it should have a say in the last answer. Reading the passages it can leave to SmolLM2.

**Who knows when it is right? (31 December, 23:00, from the stored answers; no new run.)** In the afternoon I wrote that the two know better than the lone Qwen when they are right. As a measure I had taken the product of how sure every step is and how likely the plan ends there. Now several measures, for every way of working:

| of the 60 surest answers of either set are right: MuSiQue / people's questions (area under the curve) | SmolLM2 points, Qwen answers | Qwen nods | Qwen by itself, three passages | five |
| --- | ---: | ---: | ---: | ---: |
| all steps, and that the plan ends there | 92 / 78% (0.73, 0.74) | 92 / 75% (0.77, 0.76) | 70 / 65% (0.73, 0.71) | 65 / 68% (0.70, 0.71) |
| all steps | 90 / 82% (0.72, 0.76) | 92 / 75% (0.76, 0.76) | 85 / 70% (0.72, 0.71) | 85 / 72% (0.68, 0.71) |
| the least sure step | 87 / 80% (0.72, 0.75) | 87 / 77% (0.76, 0.76) | 82 / 65% (0.70, 0.69) | 82 / 68% (0.66, 0.69) |
| **the last step alone** | 85 / 82% (0.77, 0.77) | 90 / 85% (0.80, 0.78) | 85 / 85% (0.76, 0.76) | 87 / 88% (0.74, 0.78) |

- **The last step alone tells best,** for every way and on both sets. If something went wrong before, the last step finds nothing that fits, and it shows.
- **So nobody is ahead in knowing.** With 85 against 67% I had measured the lone Qwen with a ruler that did not suit it. It was on the page for five hours.

**Two opinions.** The two ways often fail on different questions. Let both go to the end, each by itself, and take the answer whose last step was surer:

| right at the end | put together from single questions | written by people | both |
| --- | ---: | ---: | ---: |
| Qwen by itself, five passages | 37.5% | 47.3% | 42.4% |
| SmolLM2 points, Qwen answers | 39.5% | 49.0% | 44.3% |
| two opinions of Qwen: three passages, and five | 38.8% | 49.7% | 44.2% |
| two opinions of Qwen: words and signs with five passages, and sentences with three | 40.7% | 47.3% | 44.0% |
| **one opinion each: SmolLM2 points and Qwen answers; Qwen by itself, five passages** | **41.3%** | **53.8%** | **47.6%** |
| one of these two is right | 48.0% | 57.8% | 52.9% |

- That is 5.2 points more than the lone Qwen (3.3 to 7.1), 3.3 more than the two with a finger (1.6 to 5.2), and 3.3 more than two opinions of the lone Qwen that differ only in how much it reads (1.5 to 5.2). It costs the work of both.
- *Is it the second model, or just a second opinion?* On the first set a Qwen that asks itself in sentences is as good a second opinion (40.7%). On people's questions it is none (47.3%, as much as without it; 1 January, 2:10), because that way is too weak there: 28.5% against 48.3% with words and signs. The reason is a handicap that this way has had from the start: who asks himself in sentences reads the passage with this sentence
  in front of him, and no longer with the question. So it is no fair second opinion, only the one that we had. And I found the measure by looking at these very questions. So this needs questions that nobody has looked at (`fresh.py`: 600 others of each kind, chosen so that they share fewer steps; the 600 old ones of MuSiQue say as much as 81 independent questions would, the new ones as much as 199).
- *Known already:* to take the surest of several models' answers (Agrawal et al. 2025, https://arxiv.org/abs/2510.02377, when votes are tied, by how likely all of them find it; Dey et al. 2025, https://arxiv.org/abs/2503.05757, accuracy times certainty), and to ask one model several times and let the answers vote (self-consistency, Wang et al. 2022, https://arxiv.org/abs/2203.11171; for multi-hop retrieval Xie et al. 2026,
  https://arxiv.org/abs/2603.27253). So two opinions are no idea of ours. What we ask is who should be the second one: a small one that has done the reading, or the same one again.

**The exam (written down on 1 January, 0:20, before any of it has run; `fresh.py`, `jobs/fresh-mac.sh`).** Since 29 December we have looked at the same 1,200 questions again and again and chosen by them: how many passages are skimmed, how many places are looked at, the question itself at the last step, the last step as the measure. Whoever looks often enough finds something. So here are 600 new questions of each kind that no test has used. Nothing is learned from them, and nothing will be changed after the first look. What I expect, over both sets together:

1. *Both know the question, and SmolLM2 hears it again at the last step:* words and signs are ahead of the words (so far +3.0, 0.8 to 5.2).
2. *SmolLM2 points, Qwen looks there and answers:* level with the Qwen that reads five passages by itself, within 3 points (so far +1.8, -0.9 to 4.6).
3. *Qwen only nods:* level with it, too (so far +0.1, -2.9 to 3.0).
4. *How sure the last step is:* of the 60 surest answers of each set at least 80% are right, for each of these three ways, and none of them is clearly better at it.
5. *Two opinions,* one of the two together and one of the lone Qwen, and the surer last step counts: ahead of the better one of them (so far +3.3, 1.6 to 5.2). Whether it is more than a second opinion of the same Qwen brings, I do not know; on MuSiQue it was not.

*Added at 7:50 on the same day.* The tree (SmolLM2 follows four threads by itself, and Qwen nods once at the end; see below) had just got 54.0% of the old questions that people wrote, and the lone Qwen 52.2% when it may follow four threads, too. None of the new questions has met either of them. Nothing is chosen anew for them: the odds, the width, the number of ends are those of the first run. I expect, over both sets together:

6. *The tree* is ahead of the nod at every step (so far, on people's questions alone, +7.5, 5.0 to 10.2).
7. It is level with the lone Qwen that follows four threads itself, within 3 points (so far +1.8, -2.0 to 5.7), and Qwen computes at most half as many pieces for it (`pace_sure.py`).

*What came out* (`exam.py`: for every expectation a rule that says whether it holds. Written at 4:00 in the same night, when of all runs only the words, and the signs on the first set, had come in, 6 and 7 at 7:50; with the old questions it gives the numbers above, `--old`):

| the 1,200 new questions | put together from single questions | written by people | both |
| --- | ---: | ---: | ---: |
| both know the question, and SmolLM2 hears it again at the last step: words | 32.2% | 42.5% | 37.3% |
| the same: words and signs | 36.8% | 42.7% | 39.8% |
| SmolLM2 points, Qwen looks there and answers | 42.7% | 43.3% | 43.0% |
| SmolLM2 answers, Qwen nods at every step | 43.7% | 42.8% | 43.2% |
| Qwen by itself, five passages | 42.3% | 48.5% | 45.4% |
| Qwen by itself, with its own sentences | 35.3% | 25.2% | 30.2% |
| **the tree: SmolLM2 follows four threads, Qwen nods once at the end** | **46.7%** | **47.5%** | **47.1%** |
| **Qwen by itself, three passages, four threads** | **44.0%** | **49.5%** | **46.8%** |

1. **Holds: words and signs are ahead of the words by 2.4 points (0.4 to 4.5).** All of it comes from the questions that were put together (+4.7, 1.5 to 7.8). On those that people wrote it is nothing (+0.2, -2.5 to 3.0): there the last step is half of the plan, and at the last step both hear the same question.
2. **Holds by the letter: SmolLM2 points, Qwen looks there and answers, 2.4 points behind the lone Qwen that reads five passages** (-4.9 to 0.1). On the questions that were put together they are level (+0.3, -3.1 to 3.9). On people's the finger is behind: -5.2 (-8.7 to -1.7). On the old ones it had been ahead there, by chance or because we had chosen by them.
3. **Holds by the letter: Qwen only nods, -2.2** (-4.9 to 0.5). The same picture: +1.3 on the one kind, -5.7 (-9.6 to -1.8) on people's questions.
4. **Holds: of the 60 surest answers of each set 83 to 92% are right,** for all three: pointing 88 and 88%, nodding 85 and 83%, the lone Qwen 88 and 92%, and none is clearly better at it.
5. **Holds: two opinions, one of the two together and one of the lone Qwen, are right in 48.0%,** 2.6 points more than the better one alone (0.9 to 4.3). What I did not know: it is also more than a second opinion of the same Qwen brings (45.0%; +3.0, 0.9 to 5.1). So it is worth something that the second opinion comes from somebody else.
6. **Holds: the tree is 3.8 points ahead of the nod at every step** (2.3 to 5.5), on both kinds (+3.0 and +4.7).
7. **Holds, as far as being right goes: the two in the tree are level with the lone Qwen that follows four threads,** +0.3 over both sets (-2.6 to 3.3); +2.7 on the questions that were put together (-1.6 to 7.0), -2.0 on people's (-5.9 to 1.8). **The other half of it, that Qwen computes at most half as many pieces, holds only as long as nobody has read the texts:** 1,075 against 2,394 (45%; 39% on the questions that were put together, 54% on people's), the plan included. If they are still in mind, it is 1,083 against 1,107, and nothing is saved. By the stopwatch the two take *twice as long*, 3.6 against 1.8 seconds read anew, 2.3 against 1.2 in mind: SmolLM2 is nearly as big as Qwen, and it goes through more passages (`pace_sure.py`, `jobs/pace-mac.sh practised`; 30 questions of each kind, one at a time, with the models after the practice of the afternoon).

So all seven have come out as written down. What had not been written down, and is the more important: on people's questions every way is some five points worse than on the old 600 of their kind, the lone Qwen included (52.2 to 49.5%), and the ways that we had liked best there, the finger and the nod, lose the most.

**Where a plan for people's questions fails (`first_steps.py`; 1 January, 4:00, from the stored answers).** The bigger Qwen that looks where SmolLM2 points gets 40.2 and 51.8%, the small one 39.5 and 49.0%: +1.8 over both sets (-1.3 to 4.8), and it is three times as big. So where is it lost? For people's questions nobody has written down the steps, but the name that leads on is the title of the second text. So the first step can be judged, too:

| 600 questions that people wrote | first text among those it reads | the name that leads on is right | second text among those it reads | right at the end |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 by itself, it does not know the question: words and signs | 91.8% | 46.3% | 72.5% | 34.0% |
| SmolLM2 by itself, both know the question, the question again at the last step | 91.8% | 55.5% | 77.5% | 46.8% |
| SmolLM2 points, the small Qwen answers | 94.8% | 57.5% | 87.3% | 49.0% |
| SmolLM2 points, the bigger Qwen answers | 94.5% | 66.0% | 89.8% | 51.8% |
| the small Qwen by itself, five passages | 94.8% | 57.0% | 86.2% | 47.3% |

- **The first step is where it breaks.** With the right name the plan ends right in 67%, without it in 25%. The text is there, and mostly the wrong name is taken from it. "Dean Mills Reservoir is on the slopes of the hill located in what town?" Qwen points at "Dean Mills Reservoir located", and SmolLM2 says "Bolton"; the hill was due, "Winter Hill". "In the 1962 German Grand Prix, a racer came second. What did this racer found?" It points at "1962 German Grand Prix racer" and gets the one who won. What is missing in these words is
  what is wanted of the text.
- *Sometimes the last answer comes too early:* in 4 of 100 first steps SmolLM2 has the second text in front of it already and answers the whole question. The plan does not notice that and goes on from there. "The founder of the Ali Akbar College of Music was known for his virtuosity in what musical instrument?": "sarod", which is right, and then, at the second step, "tar".
- **Nobody has ever practised first steps of such questions.** Qwen practised asking on MuSiQue's questions alone. Both readers know people's questions only from their last step, with the second text in front of them and "nothing yet" as what is known. My first thought was that this had taught them to give the last answer too early. That is so for the words alone (when the whole question wants a number, the first step says one in 15.5%) and for the lone Qwen (8.7%), but hardly when SmolLM2 feels the signs (1.2%). So it is not the main reason.
- **It can be practised.** HotpotQA's training set has 29,759 questions of this kind, and for each of them the texts of both steps are known, and what comes out of each. 26,854 of them share none of their two texts with any question of the dev set, from where all our tests come. What is missing is the question in between: what should the first text be asked? I had thought that words and signs do not need it. They do: Qwen learns what to point at from the words of such a question. So now the
  bigger Qwen writes both of them, each by itself, from the whole question, the text, and what should come out ("Which sitcom starred Janet Dibley?", "Who produced The Two of Us?"). The small Qwen has to find the right answer from each of them alone; one question in three passes, and only these are practised on (`people.py`). The two get them, and so does the lone Qwen.

**When the one that thinks is bigger (`jobs/big-points-mac.sh`; runs/threads-big-*, 1 January, morning).** Qwen2.5-1.5B has the same practice as the small one, and makes its own plans. One thread, both sets of 600:

| right at the end | put together from single questions | written by people | both |
| --- | ---: | ---: | ---: |
| the bigger Qwen by itself, three passages | **43.7%** | **55.5%** | **49.6%** |
| SmolLM2 points, the bigger Qwen answers | 40.2% | 51.8% | 46.0% |
| SmolLM2 answers, the bigger Qwen nods | 39.5% | 48.0% | 43.8% |
| the small Qwen by itself, three passages / five | 35.5 / 37.5% | 48.3 / 47.3% | 41.9 / 42.4% |
| SmolLM2 points, the small Qwen answers | 39.5% | 49.0% | 44.3% |
| SmolLM2 answers, the small Qwen nods | 38.5% | 46.5% | 42.5% |

- **By itself the bigger one is 7.7 points better than the small one** (4.2 to 11.1). **With SmolLM2 as its eyes hardly anything of that is left:** +1.8 with a finger (-1.3 to 4.8), +1.2 with a nod (-1.5 to 4.0). Working by itself it is 3.6 points ahead of its own finger (0.8 to 6.3) and 5.8 ahead of its nod (2.8 to 8.9). So what I had hoped for, that a scout pays more the bigger the thinker is, is not true in one thread: what SmolLM2 has overlooked or taken for true nobody can mend afterwards (1 January: I said that too early. With four threads instead of one, and when the bigger one has the last word and does not only nod, much of it comes back: 57.3% on people's questions; see "The bigger Qwen in the tree").
- Where it is ahead: with the right name in hand it gets 71% of people's questions right, with a finger or a nod 64 to 66%.
- *Two opinions* help it as well: itself and the small two with a finger 52.8% (+3.2 against the better one, 1.4 to 5.2), itself and its own finger 53.1%.
- The nod had crashed in the night: 32 rows of a bigger Qwen at once are too many for this Mac. Now there are 8.

**Does Qwen know where its plan ends? (`plan_ends.py`; 1 January, 5:00)** Of the 200 questions with four steps more than half get a plan of three, and plans that are too short end right in 15 to 26 of 100. Of the questions that it has practised on 13,034 have two steps, 2,735 three and 336 four. It does know better than it acts: after the third step its signal tells questions of three steps from those of four in 90 of 100 pairs, after the second one those of two from the longer ones in 98. It only believes too early that it is done. If the
mark is moved by what suits the 180 watched questions, the plan has the right length in 79.8% of the test instead of 70.2%. But the watched ones have as many long questions as short ones, like the test, and people's questions are all short: there it would fall from 94.3 to 90.2%. So that is no gain for free. The bigger Qwen is a little better (74.0 and 95.8%), with the same habit from the same practice.

**One message there, one back (`threads.py --at-end`, `jobs/tree-mac.sh`; 1 January, 2:30 to 7:00).** So far Qwen had a say at every step: SmolLM2 answers, Qwen nods, the next step begins. But the plan is made in one look, and in it stand marks for what is found on the way ("#1"). So SmolLM2 can go through it alone. It follows four threads at once: at every step it reads five passages for each of them, and the four likeliest ways go on. At the end Qwen looks once at all answers
on the ways to the six likeliest ends, 6.5 answers per question, and says for each of them how likely it would have said the same. A way counts as much as its steps, half from SmolLM2's certainty and half from Qwen's (what both are worth was measured on the 180 watched questions, for a nod at every step, and not chosen again). Then the best end is the answer. That makes two messages per question: the plan goes over (127 bytes), the finds come back.

| right at the end | put together from single questions | written by people |
| --- | ---: | ---: |
| **SmolLM2 follows four threads, Qwen nods once at the end** | **42.0%** | **54.0%** |
| the same without Qwen's nod: SmolLM2's likeliest end | 39.0% | 47.5% |
| one of the ends is right | 56.7% | 65.5% |
| SmolLM2 answers, Qwen nods at every step (one thread) | 38.5% | 46.5% |
| SmolLM2 points, Qwen looks there and answers (one thread) | 39.5% | 49.0% |
| Qwen by itself, three passages, one thread | 35.5% | 48.3% |
| **Qwen by itself, three passages, four threads** | **39.0%** | **52.2%** |

- On people's questions that is 7.5 points more than the nod at every step (5.0 to 10.2) and 5.0 more than the finger (1.8 to 8.2). SmolLM2's own choice among its ends gains next to nothing from the four threads (47.5%, with one 46.8%). It is Qwen's one look at the whole tree that finds the right end: +6.5 (4.0 to 9.0).
- **But most of it is the four threads, and those the lone Qwen can have, too.** I had told it as a lead of 5.7 points over the lone Qwen; that one had followed a single thread. With four of its own it gets 3.7 points more over both sets (1.9 to 5.4), and the lead shrinks to 1.8 (−2.0 to 5.7). So on people's questions the two are level with it again, as with every fair rival so far. What came of it on new questions stands above, in the exam.
- *What is left is the work.* Qwen takes in 767 pieces per question for its nods (1,004 where questions have up to four steps), and the question for the plan. The lone Qwen with four threads goes through some 2,400. SmolLM2 reads more for that, about 28 passages. (By the stopwatch the two are slower, and if the texts are still in mind there is nothing to save: see the exam, 7.)
- On the questions that were put together it gets 42.0%, more than our small ones have ever reached there: 3.5 points more than the nod at every step (0.3 to 6.9), 2.5 more than the finger (−1.4 to 6.6), 3.0 more than the lone Qwen with four threads (−1.7 to 7.7). That lead comes from the long ones: with two, three and four steps it is 55.5, 38.0 and 32.5%, for the lone Qwen 55.5, 36.5 and 25.0%. Over both sets it is 2.4 points ahead of it (−0.6 to 5.5), which can still be chance. And it is level with the bigger Qwen by itself on one thread (43.7 and 55.5%: −1.6, −4.8 to 1.7).
- *Where it still fails:* the name that leads on is right at the first step in 66.0% (nod 57.7, finger 57.5, the lone Qwen with four threads 62.7), and on one of its ways in 70.2%. With the right name the end is right in 65%, without it in 32%.
- **How strictly we count.** Of the 137 plans with the right name and a wrong end, 73 give half of the right answer, out of the right text: "Golden Valley" where "Golden Valley, Minnesota" is due, "1969" for "from 1969 until 1974". Where half right counts half, it is 63.2% for the tree and 60.6% for the lone Qwen with four threads.
- Known already: to draft several answers with a small model and let a bigger one look at them once (Speculative RAG, Wang et al. 2024, https://arxiv.org/abs/2407.08223), and to search along a tree of sub-questions (RT-RAG, https://arxiv.org/abs/2601.11255; beam retrieval, https://arxiv.org/abs/2308.08973). There everything between the models is text.

**The bigger Qwen in the tree: it has to have the last word (`last_word.py`; 1 January, 8:00 to 10:30).** With its plans and its nod the tree gets 51.2% of people's questions, no more than the small one's (−2.8, −6.2 to 0.5), and less than the bigger Qwen by itself (−4.3, −7.8 to −0.8). At 9:24 I concluded from this that a bigger thinker does not pay in the team. That was too early. At the first step it *is* better: the right name is on one of its ways in 77.2% (small one 70.2%). What it may not do is say the answer:
it can only nod at what SmolLM2 has said. So now it reads the one passage where the best way ends, and says the last answer itself:

| people's questions | right at the end | half right counts half |
| --- | ---: | ---: |
| the bigger Qwen plans and nods once | 51.2% | 60.8% |
| **the bigger Qwen plans, nods once, and has the last word** | **57.3%** | **66.1%** |
| the bigger Qwen by itself, three passages, one thread | 55.5% | 63.5% |
| the bigger Qwen by itself, three passages, four threads | *follows* | *follows* |
| the small Qwen plans and nods once | 54.0% | 63.2% |
| the small Qwen plans, nods once, and has the last word | 55.0% | 63.7% |
| the small Qwen plans and nods once, the bigger one has the last word | 55.3% | 64.9% |

- The last word brings the bigger one 6.2 points (3.5 to 8.8), and the small one nothing that we could tell from chance (+1.0, −1.7 to 3.7).
- *(What came out follows. The expectations were written down before.)*

**Two crashes, and two brakes (`room.py`; 1 January, 8:30 to 10:45).** The tree for the questions that were put together ran out of memory twice. First because some passages are wanted by more than a hundred messages at once; now they go through in parts. Then after an hour, although never more than 1.5 GB were in use: every answer that gets one piece longer makes a memory of a new size, and this Mac's GPU keeps all sizes that it has ever had. So the memory now gets its room in the beginning, at the end of which the answers grow.
On the way a second brake came to light: in both models several heads share their keys and values, and the library copies these for every one of them, at every piece. Side by side they can ask the same memory. Together that makes the writing of answers two to three times as fast (one more piece for 32 answers of SmolLM2: 230 instead of 640 ms on the processor, 160 instead of 420 on the GPU, beside other work), with the same words in 32 of 32 test answers. Nothing in the results changes. The times that we have given for the two and for the lone Qwen were all
measured with the brakes on, for everyone; they will be measured again.

**What should Qwen point at? (`success.py`; 1 January, noon)** So far somebody had told it: the words of an English question for the step, from MuSiQue's single questions, or written by the bigger Qwen for people's questions. That is a guess. SmolLM2 has the whole question in front of it anyway; which of its words tell it best what is due *now*? So Qwen says each of 362 watched steps in sixteen ways: as it does now, as it was taught, and with single words more or less. SmolLM2 (before the practice of this afternoon) hears each of them, with the signs from the same look,
and what counts is how likely it gives the right answer behind the right passage:

| how likely the right answer is, on average | as Qwen says it now | as it was taught | the best of the sixteen |
| --- | ---: | ---: | ---: |
| questions that were put together, 200 steps | 45.9% | 51.1% | 55.0% |
| people's questions, first step, 81 | 43.7% | 44.2% | 61.2% |
| people's questions, second step, 81 | 69.6% | 76.3% | 81.6% |

- **At the first step of people's questions, where most plans break, the English question teaches nothing.** "What year was the man from Rock City Falls known as the Paper Bag King born in?" With "Rock City Falls Paper Bag", as Qwen says it by itself, "George West" gets 97%; with "Paper Bag King", as the English question would have it, 16%.
- The best of sixteen is chosen with the right answer at hand, so most of that lead nobody can learn: Qwen does not see the passage. What can be learned is what such ways have in common. Names of the right step help (the logarithm of the chance rises by 0.51 with such a word, 0.30 to 0.72), other words of the right step as well (+0.26, 0.07 to 0.45); words of the other step do harm on MuSiQue (names −0.24, −0.39 to −0.10), and asking words help nobody ("who", "what": −0.12 there, 0.00 on people's questions). Those Qwen had been taught to send.
- **So the two can find out by themselves what to say, and need no English question for it.** Every way counts as much as Qwen would have said it and as it has led to the right passage and the right answer, and every word as much as the ways in which it stands (the message as a hidden variable, the step of expectation maximisation that belongs to it). That could be practised (`onelook.py --success`, `jobs/success-mac.sh`), and because nobody would have to write a question for a step any more, with 20,000 further questions whose steps are known.
- **The same look after the practice of the afternoon** (the same 362 steps; here the best way is the one that success would teach, and how likely the words bring the right passage counts, too):

| | the right answer, as Qwen says it now | as success would teach it | the right passage, now | as success would teach it |
| --- | ---: | ---: | ---: | ---: |
| questions that were put together | 48.1% | 52.7% | 52.0% | 60.9% |
| people's questions, first step | 60.6% | 64.9% | 73.7% | 80.4% |
| people's questions, second step | 78.6% | 80.5% | 85.9% | 88.7% |

- **So the practice has taken most of it already.** At the first step of people's questions 44% have become 61% without anybody trying anything out. What is left are 2 to 5 points for the answers, if Qwen learned all of it, and it does not see the passage. To try out sixteen ways for 24,000 steps would take four hours on this Mac (0.6 s each), the practice another three. We have put it off and given the night to the big thinker (next).
- *Known before us:* that two models find a code of their own when only success counts, in games with pictures ([Lazaridou et al. 2017](https://arxiv.org/abs/1612.07182), [Havrylov and Titov 2017](https://arxiv.org/abs/1705.11192), [Foerster et al. 2016](https://arxiv.org/abs/1605.06676), where the error goes back through the message as it does through our signs); that a small model learns to put a question to a search engine from what the reader makes of it ([Ma et al. 2023](https://arxiv.org/abs/2305.14283), by reinforcement); that the passage is the hidden variable ([Lee et al. 2019](https://arxiv.org/abs/1906.00300)).

**They practise people's questions (`people.py`, `onelook.py --people`, `alone.py --people`, `jobs/people-mac.sh`; 1 January, 5:30 to 15:30).** The bigger Qwen was to write both steps of 6,000 of HotpotQA's practice questions as questions of their own. For 2,834 it wrote something that could be read, and for 2,014 of these the small Qwen found the right answer to both from the right texts (to the first in 81.5%, to the second in 87.4%). That makes 4,028 steps to practise, and 81 questions that are only watched. Then the two practised 1,000 steps
(2.4 hours on the Mac), half of it these, half of it the old ones, and after them the lone Qwen as many, with the same questions. Right from the right text, on the watched steps, each by itself:

| the right answer, word for word | before | after 250 | after 500 | after 1,000 |
| --- | ---: | ---: | ---: | ---: |
| *people's questions, first step:* SmolLM2 with words and signs | 49.4% | 64.2% | 66.7% | **66.7%** |
| the same with the words alone | 50.6% | 58.0% | 66.7% | 65.4% |
| the same with an English question | 59.3% | 70.4% | 70.4% | 79.0% |
| the lone Qwen | 60.5% | | 71.6% | 69.1% |
| *people's questions, second step:* SmolLM2 with words and signs | 77.8% | 90.1% | 88.9% | **86.4%** |
| the same with the words alone | 72.8% | 84.0% | 82.7% | 84.0% |
| the same with an English question | 85.2% | 84.0% | 84.0% | 84.0% |
| the lone Qwen | 90.1% | | 87.7% | 87.7% |
| *put together from single questions:* SmolLM2 with words and signs | 54.5% | 54.5% | 56.0% | 54.5% |
| the lone Qwen | 58.0% | | 59.5% | 58.0% |

- **So they were not too small for it, they had never practised it.** 17 more of 100 first steps are right, and most of that came in the first 250 steps, in 40 minutes. On the other kind of questions nothing has changed, for better or worse.
- **SmolLM2 has nearly caught up with the lone Qwen,** which reads with the whole question in front of it and nobody in between: at the first step it was 11 points behind, now it is 2; at the second 12, now 1.
- The English questions look better than they are: only those were kept from which the small Qwen had found the right answer.
- 81 steps are few: one of them is 1.2 points.

Whole plans, the old 600 questions of each kind, both on four threads:

| right at the end, before -> after the practice | put together from single questions | written by people | both |
| --- | ---: | ---: | ---: |
| **the tree: SmolLM2 follows four threads, Qwen nods once at the end** | 42.0 -> **44.5%** | 54.0 -> **63.5%** | 48.0 -> **54.0%** |
| the same without the nod | 39.0 -> 38.2% | 47.5 -> 62.2% | |
| one of the ends is right | 56.7 -> 58.8% | 65.5 -> 74.5% | |
| **the lone Qwen, three passages** | 39.0 -> 38.8% | 52.2 -> **62.8%** | 45.6 -> **50.8%** |
| the lone Qwen on one thread | 35.5 -> 35.2% | 48.3 -> 60.0% | |

- **On people's questions both gain some ten points:** the two +9.5 (6.2 to 12.8), the lone Qwen +10.7 (7.3 to 14.0). The name that leads on is right at the first step in 78.8% instead of 66.0%, and with it in hand the end is right in 72.5% instead of 65.4%. (For the lone Qwen: 62.7 to 76.3%, 65.7 to 71.8%.)
- **Qwen points at other words now.** "Gail Matthius co-anchored the Weekend Update segment of 'Saturday Night Live' with the actor who played the villain Nicholas Andre in what movie?" Before, it pointed at "Night Nicholas Andre", and SmolLM2 said "Dumb and Dumber" at the first step and went astray. Now it points at "Gail Matthius Weekend Update segment Saturday Night Live Nicholas", SmolLM2 finds Charles Rocket, and then the film.
- *So are two better than one now?* On people's questions no: +0.7 (-2.7 to 4.0). On those that were put together +5.7 (0.8 to 10.8), and over both +3.2 (0.1 to 6.2); half right counting half +2.1 (-0.9 to 5.2). That is the first time that the two are ahead of a rival that has had everything that they have had. It is a whisker, on old questions. The exam below says: on people's questions no, on long ways yes.
- **How strictly we count:** "Santa Monica" is wrong where "Santa Monica, California" is due. If a part of the right answer counts, the two get 75.7% of people's questions instead of 63.5.

*Written down at 18:05, before any of the new questions has met the practised models.* On the old questions the two are for the first time ahead of a rival that has had everything that they have had: the same practice, and four threads of its own. +5.7 points on the questions that were put together (0.8 to 10.8), +0.7 on people's (-2.7 to 4.0), +3.2 over both (0.1 to 6.2). That is a whisker above nothing, half right counting half it is +2.1 (-0.9 to 5.2), and three times already a lead like this has gone away. So both of them take the exam, too, the 1,200 new questions:

8. I expect the practised tree to be ahead of the practised lone Qwen on the questions that were put together, and level with it on those that people wrote. I will call it a lead only if the whole range over both new sets is above 0. With so many questions a lead of 3 points would show in about half of all such tests; so a range that begins below 0 does not say that there is none, and then the old and the new ones together have to decide.

| the 1,200 new questions, both practised | put together | written by people | both |
| --- | ---: | ---: | ---: |
| **the tree: SmolLM2 follows four threads, Qwen nods once at the end** | **46.7%** | 60.7% | 53.7% |
| **the lone Qwen, four threads, three passages** | 42.5% | **63.0%** | 52.8% |
| the two before the practice | 46.7% | 47.5% | 47.1% |
| the lone Qwen before the practice | 44.0% | 49.5% | 46.8% |

- **Expectation 8 has come true, and it is no lead over everything.** Put together: +4.2 (0.0 to 8.5). People's: -2.3 (-5.8 to 1.2), level. Over both new sets +0.9 (-1.9 to 3.7), a range that begins below 0. So the old and the new ones decide together, 2,400 questions: +2.0 (0.0 to 4.1), half right counting half +1.5 (-0.5 to 3.5). That is level.
- **Where the way is long, two are better than one.** Over all 1,200 questions that were put together +4.9 (1.7 to 8.2), half right counting half +4.1 (0.8 to 7.5). With four steps it is 35.3 against 26.3% (+9.0, 0.7 to 18.1), with two or three steps it is +3.8 and +3.2. We had not written down anything about the number of steps, so this is a look and no test.
- **What the practice has brought holds for new people's questions, too,** and it is more there than on the old ones: +13.2 (9.5 to 16.9) for the two, +13.5 (10.0 to 17.0) for the lone Qwen. Nothing on those that were put together (+0.0 and -1.5).

**Do the signs still matter, after the practice and in the tree? (`jobs/people-mac.sh` 11 and 12; 1 and 2 January)** The practice with people's questions has taught Qwen to point at better words. Perhaps these say everything now, and the signs are superfluous. So the same tree once more with the pointed words alone: no signs for the place, none for what is wanted. How sure SmolLM2 and Qwen are then is learned anew. The old questions:

| after the practice, old questions | put together | written by people | both |
| --- | ---: | ---: | ---: |
| **words and signs** | **44.5%** | **63.5%** | **54.0%** |
| the words alone | 41.8% | 59.0% | 50.4% |
| one of the ends is right, words and signs | 58.8% | 74.5% | 66.7% |
| the same, words alone | 55.2% | 70.8% | 63.0% |

- **They matter: +3.6 points over both sets (1.7 to 5.5),** half right counting half +2.8 (1.1 to 4.5). On people's questions +4.5 (2.0 to 7.0), where they had added nothing before the practice (+0.2 in the exam, one thread, SmolLM2's answer alone); on those that were put together +2.7 (-0.2 to 5.5).
- They cost 40 bytes per step: a plan is 141 and 172 bytes long with them, 60 and 64 without.

*The same with the new questions* (written down on 2 January at 1:45, before it has run with them): 21. I expect words and signs to be ahead of the words alone over both new sets, by two to five points. It holds if the whole range is above 0.

| after the practice, the 1,200 new questions | put together | written by people | both |
| --- | ---: | ---: | ---: |
| **words and signs** | **46.7%** | **60.7%** | **53.7%** |
| the words alone | 44.5% | 58.8% | 51.7% |
| one of the ends is right, words and signs | 62.2% | 71.7% | 66.9% |
| the same, words alone | 57.5% | 70.8% | 64.2% |

- **By the letter, expectation 21 has failed, by a hair:** +2.0 points over both new sets (0.0 to 4.0), and the lower end is 0.0 to the last decimal place, not above it. Half right counting half it is +2.1 (0.3 to 4.0). 86 questions are right only with the signs, 62 only without them.
- **The old and the new ones together leave little doubt:** +2.8 points over 2,400 questions (1.4 to 4.2), half right counting half +2.5 (1.2 to 3.8). The old ones had flattered a little once more (+3.6).
- Where the way is long the signs are worth most: +7.0 with four steps (35.3 against 28.3%, 2.7 to 11.7), +2.7 with two (1.2 to 4.2), nothing with three (0.0, -3.7 to 3.8). Nothing was written down about that, so it is a look and no test.

**A scout for a really big thinker (`scout.py`, `jobs/seven-mac.sh`; written down on 1 January, 15:25, before the big one has read a word).** So far our thinkers were small: half a billion numbers, and three times that. There a second model saves little, because reading is cheap for them. Qwen2.5-7B is fourteen times as big as the small Qwen. Rounded to four bits per number it fits on this Mac. It has practised nothing of ours, and it cannot point. So the small Qwen makes the plan, SmolLM2
follows its four threads to the end, and then the big one gets in one view what SmolLM2 has found: two sentences around each of its answers, some five places per question, in the order in which one leads to the next. It reads once and says the answer. Its rival is the same big one that reads the whole folder, with the same words around it. Nobody has practised for either. What I expect:

1. *With the whole folder it is right more often,* by up to 5 points: with the old SmolLM2 every right passage is among the finds in only 58.5% of the questions that were put together.
2. *It reads a fifth of it,* where the folder has 20 passages, and a third, where it has ten.
3. *It is right more often than the two small ones by themselves.*
4. *In a library of 21,100 passages,* where nobody can read everything, it is the other way round: with what SmolLM2 finds step by step it is ahead of itself with the twenty passages that a search with the whole question brings.

What the comparison leaves out: if somebody asks many questions about the *same* small folder, the big one can keep the folder in mind and reads it only once. Then there is nothing to save.

*What is there to read?* Before the big one begins, one can count how often everything that is needed is among what it gets (the 600 old questions of each kind; the SmolLM2 that has practised people's questions):

| every right passage is among what is picked | written by people, 10 passages | put together from single questions, 20 passages |
| --- | ---: | ---: |
| the five passages that share the most rare words with the question | 35.5% | 11.2% |
| the five that a practised ranker likes best for the question (bge-reranker-base, 278 million numbers, three quarters of SmolLM2) | 91.3% | 34.2% |
| the eight sentences that it likes best, each with its title (210 and 228 words) | 90.2% | 37.0% |
| **the places where SmolLM2 has found something on its four threads, two sentences each (167 and 233 words)** | 89.8% | **62.0%** |

At 16:30 I had compared it only with the rare words, and told that as a success. The ranker is the fair rival, and on people's questions it does as well: there both texts mostly have something in common with the question. Where a question takes more steps, a search with the whole question cannot know where the second one leads.

*First a prompt that it understands.* Without examples the big one often answered that the texts do not say it, or in whole sentences: 36.0% right on 150 questions that were put together. So six worked examples stand in front of every question now, three of each kind, chosen by dice from the practice questions. It reads them once (2,732 pieces) and keeps them in mind. Then it is 40.7%. All that follows is with these examples.

*The first look* (every fourth question of both old sets, 300 in all, Qwen2.5-7B with four bits per number; in brackets half right counts half; seconds on the Mac's GPU while the processor was busy, for the big one alone):

| the big one reads | put together | by people | both | pieces | seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| *only the right passages* | *47.3 (57.6)* | *62.7 (74.5)* | *55.0 (66.0)* | *485, 290* | *2.4, 1.6* |
| **what SmolLM2 has found** | **40.7 (47.7)** | **56.7 (68.2)** | **48.7 (57.9)** | **439, 341** | **2.3, 1.9** |
| the whole folder | 33.3 (38.3) | 50.0 (61.8) | 41.7 (50.1) | 2,695, 1,463 | 12.9, 6.7 |
| the ranker's five best passages | 25.3 (34.3) | 54.7 (66.4) | 40.0 (50.4) | 808, 726 | 4.0, 3.5 |
| the ranker's eight best sentences | 32.7 (41.0) | 47.3 (59.2) | 40.0 (50.1) | 448, 425 | 2.4, 2.2 |
| *the two small ones by themselves* | *41.3 (45.9)* | *64.7 (72.6)* | *53.0 (59.3)* | | |

- **My first expectation was wrong: less is more.** With what SmolLM2 has found the big one is right more often than with the whole folder: +7.0 over both (1.9 to 12.3), half right counting half +7.8 (3.0 to 12.8). Where everything that is needed was found, it is 51.5 against 39.8% (questions that were put together); where something is missing, 17.0 against 19.1%. What does not belong to a question seems to do more harm than what is missing.
- **It is not only that there is less to read.** The ranker's sentences are as few pieces, and with them it is no better than with the whole folder: the finds are 8.7 points ahead (3.9 to 13.6), and as much ahead of its five passages (3.3 to 14.2). On people's questions alone, where the ranker has the right passages as often, its passages do nearly as well (54.7 against 56.7%), at twice the reading; its sentences do not (47.3%).
- *The second one holds:* a sixth of the pieces where the folder has 20 passages, a quarter where it has ten.
- *The third one is wrong, too:* the two small ones by themselves, which have practised for a week, are right more often than the big one with what they have found (53.0%, -4.3, -11.0 to 2.3), and than the big one that reads everything (+11.3). Practice beats size here. It has practised nothing.
- **It may think aloud** (`--think`; the 150 questions that were put together; its examples then say first which text helps and what it says, "1. George Milligan (politician): Des Moines. 2. Indianola, Iowa: Warren County. Answer: Warren County"). With what was found that changes nothing (40.7%, 48.2), and takes twice as long (52 more pieces to write, 4.8 seconds). With the whole folder it gets worse: 30.7% (32.7), in 15 seconds.
- **By the stopwatch** (30 questions of each kind, nothing else on the machine; `jobs/pace-mac.sh seven`): with the whole folder the big one needs 13.1 and 6.7 seconds for a question. With what SmolLM2 has found it needs 2.2 and 1.9, and the search before it, the small Qwen's plan included, 4.0 and 2.2. So until the answer is there it takes 6.2 instead of 13.1 seconds, and 4.1 instead of 6.7.
- **It may search by itself, step by step** (`steps.py`, the 150 questions that were put together). That is how such models mostly work: the practised ranker picks the eight best sentences, the big one writes down one line of what it has learned, with that the ranker picks again. My first version of this rival was none: in 59 of 150 first rounds it wrote nothing but "Next.", and so it never learned anything (13.3% right). The second stopped too early, with the first name that it found. So now it has to take a note in every round,
  and it is told how many steps there are, by the plan of the small Qwen. It finds what it needs (70.7% of the questions have every right passage among the 22 sentences that it has seen, with SmolLM2's finds it is 68.7%), but its notes are bad, and it is right in only 14.7%. If it may read everything once more in one view that it has seen on the way, it is **38.0% (44.9)**. That is the best that it does by itself, and not far from the team (40.7%, +2.7, and that can be chance). It costs 2,363 pieces and some 15 seconds, the team 439 pieces and 6.
- So after this first look I would not say that the team is right more often than *every* lone one. It is at least as good as the best, in less than half the time.
- **By heart it knows hardly any of it** (`--see nothing`, with examples that have no texts either; 2 January, 9:40): 4.0% of the questions that were put together and 6.0% of people's. What it gets right it has from the texts.
- *Where its wrong answers come from* (2 January, 1:10; the same 300 questions). With the whole folder it takes its answer out of a text that has nothing to do with the question in 16%, with what SmolLM2 has found in 9% (-7.0, -11.4 to -2.5). Everything else that can go wrong is about equally frequent. So I told that as the reason. (On new questions it is only half of it, see the exam.)

**The exam for the big one (written down on 1 January, 23:55, before it has seen any of these questions).** Every second of the 1,200 new ones, 300 of each kind. SmolLM2 and the small Qwen are those after the practice of the afternoon. Nothing is chosen anew: the same six examples, two sentences for every place, the ways to the six likeliest ends. What I expect, over both kinds together:

9. *With what SmolLM2 has found the big one is right more often than with the whole folder* (so far +7.0, 1.9 to 12.3). It holds if the whole range is above 0.
10. *It is as good as the big one that searches by itself and then reads everything once more that it has seen* (so far +2.7, on the questions that were put together alone), or better. It holds if the difference is not below -3 points.
11. *It takes in at most a quarter of the pieces of the whole folder,* and at most a third of what the one that searches by itself goes through.
12. *The two small ones by themselves are right at least as often as the big one with what they have found* (so far 53.0 against 48.7%). It holds if the difference is not below -3 points.

*What came out* (2 January, 5:00; `exam_big.py`; in brackets half right counts half; the seconds only roughly, since the processor was busy beside it):

| the big one reads, 600 new questions | put together | by people | both | pieces | seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| **what SmolLM2 has found** | **43.0 (50.2)** | **53.3 (65.4)** | **48.2 (57.8)** | **419, 344** | **2.3, 1.9** |
| the whole folder | 29.0 (36.3) | 48.7 (61.9) | 38.8 (49.1) | 2,586, 1,514 | 12.2, 7.2 |
| what it finds when it searches step by step, and then all of that once more | 33.3 (41.5) | 44.0 (58.2) | 38.7 (49.8) | 2,160, 1,707 | 12.5, 9.8 |
| *the two small ones by themselves* | *46.3 (50.7)* | *59.3 (67.1)* | *52.8 (58.9)* | | |

- **All four expectations hold.** 9: +9.3 points ahead of the whole folder (5.6 to 13.0), +14.0 where the questions were put together (8.1 to 19.9), +4.7 on people's (0.0 to 9.3). 10: +9.5 ahead of its own search (5.7 to 13.3); in the first look that had been +2.7, and I had called it "at least as good". 11: it takes in 18.6% of the pieces of the whole folder and 19.7% of what its own search goes through. 12: the two small ones by themselves are right more often than the big one with what they have found (+4.7, 0.3 to 9.1; half right counting half +1.1, -2.9 to 5.1).
- **Before anybody believes the first of these: the rival had two handicaps, and I had given them to it myself.** See the next block. Nothing of this counts before it has been tested without them. (It has been, by the morning: they were none.)
- **The reason that I had given for it is only half of it.** On the new questions that were put together it is as before: with the whole folder more answers come out of texts that have nothing to do with the question (22.3 against 14.3%; -8.0, -13.4 to -2.7). On people's questions it is the other way round (3.7 against 7.0%), and what is rarer with the finds is a wrong answer out of the right text (-6.3, -11.1 to -1.7). Both together it is the second one that counts more (-4.7, -7.8 to -1.5, against -2.3, -5.4 to 0.8). What it looks like: "Who is the child of Caroline LeRoy's spouse?" With what was found it says "Fletcher Webster", with the whole folder "Daniel Webster". It has stopped one step too early.
- The gain is largest where one would expect it least: with two steps it is 47 against 25% (+22.0, 14.0 to 30.7), with three 40 against 32, with four 36 against 34%. Where something that is needed is missing among the finds, it is 30 against 30% (put together) and 13 against 32% (people's, 31 questions).

**Two handicaps that I had given the rival myself (`scout.py --shots ... --folders` and `--see mixed`, `jobs/seven-mac.sh` 17; written down on 2 January at 3:55, while the second half of the exam was still running).** First: the six worked examples show four to eight short places, and that is what SmolLM2's finds look like. The one that reads the whole folder has never had an example of its own kind in front of it. Second: in the folders of the questions that people wrote the two right passages stand at the first and
the second place in 96 of 100 cases, because the program that builds the folders puts them there. That may help it, or harm it, since they are then farthest away from the question; in any case no real folder looks like that. (With the questions that were put together they are spread over all twenty places. For our small ones the order plays no part, they search and read passage by passage.) So the exam once more for the whole folder: the same six questions as examples, but each with its whole folder (it reads
them once and keeps them in mind), and every folder in chance order. What I expect:

23. *The one with the whole folder gets better by that, by up to five points over both kinds together, and it stays behind the one that reads what SmolLM2 has found.* It holds if the whole range of that difference is above 0. From now on this one is the rival, if it is the better one of the two.

**It holds, and I was wrong about the handicaps (2 January, 7:47; `python3 -I exam_big.py`).** In brackets half right counts half.

| what the big one reads | put together | people's | both | pieces to read |
|---|---|---|---|---|
| what SmolLM2 has found | 43.0 (50.2) | 53.3 (65.4) | **48.2** (57.8) | 419, 344 |
| the whole folder as before, short examples | 29.0 (36.3) | 48.7 (61.9) | 38.8 (49.1) | 2,586, 1,514 |
| the whole folder in chance order, examples with whole folders | 30.7 (37.4) | 41.3 (54.5) | 36.0 (45.9) | 2,586, 1,514 |

The finds are ahead of the new version by 12.2 points (8.3 to 16.1), by 12.3 (6.3 to 18.2) and 12.0 (6.9 to 17.1) for the two kinds. But the first half of what I expected did not come true: without the two handicaps the one with the whole folder is not better, it is 2.8 points lower (-6.2 to 0.5). The examples of its own kind do nothing that could be told from chance (+1.7 on the questions that were put together,
-3.2 to 6.6; the order was a chance order there from the beginning). And the fixed order in the folders of people's questions was no handicap at all, it was a present: when the two right passages no longer stand at the front, the big one loses 7.3 points (-11.7 to -3.0). In a third of these questions it then says something that stands in a right passage and is not what was asked for.

The old version remains the rival, because it is the better one: +9.3 (5.6 to 13.0). For people's questions this is a comparison in the rival's favour, since no real folder has the right texts at the front. So neither of the two had been a handicap. In the night I had told it as if both were: I had written down that the order may help it or harm it, and then spoken only of harm.

Where something is missing among the finds (103 and 31 of the 300 questions of each kind) the whole folder is at least as good (33.0 against 30.1%, and 32.3 against 12.9%). That is the price of reading little, and it has not become smaller.

**Does the big one need two scouts? (`threads.py --alone --keep-ways 6`, `jobs/seven-mac.sh` 15 and 16; written down on 2 January at 3:50, before any of it has run.)** Until now the big one has had what SmolLM2 found with the plan of the small Qwen. But the small Qwen that does everything by itself is right as often as the two, in half the time. So it can be the scout as well: it gets the question in words, makes its own plan, reads three passages at every step, follows four trails, and hands on the same thing,
two sentences around every answer on the ways to its six likeliest ends. Then there is one small model beside the big one instead of two, and nothing but words between them. This is the rival that I had overlooked: everything that we have said for the team with the big one may be true of any small one that has practised. The same 600 questions as in the big one's exam, the same six examples. What I expect:

22. *It makes no difference that could be told from chance who has gone through the folder.* It holds if the range of the difference over both kinds contains 0. On those that were put together I expect SmolLM2's finds to be a little better, because it reads five passages at every step and not three.

If it comes out like this, the gain of the big one comes from having a scout that has practised, and not from how the two of them talk.

**It holds: one small scout is enough (2 January, 8:10; `python3 -I exam_big.py --lone`).** 600 new questions, in brackets half right counts half.

| | put together | people's | both | everything that is needed is among the finds |
|---|---|---|---|---|
| **the big one with what SmolLM2 has found** | 43.0 (50.2) | 53.3 (65.4) | **48.2** (57.8) | 65.7, 89.7% |
| **the big one with what the lone small Qwen has found** | 40.7 (46.4) | 53.7 (64.7) | **47.2** (55.5) | 58.7, 85.7% |
| the big one with the whole folder | 29.0 (36.3) | 48.7 (61.9) | 38.8 (49.1) | |
| *the two small ones by themselves* | 46.3 (50.7) | 59.3 (67.1) | 52.8 (58.9) | |
| *the lone small Qwen by itself* | 41.7 (46.0) | 62.0 (69.9) | 51.8 (57.9) | |

The difference between the two scouts is +1.0 for SmolLM2 (-2.0 to 4.0); +2.3 on the questions that were put together (-2.3 to 6.9), -0.3 on people's (-4.3 to 3.6). That does not say that they are equal, a few points in either direction are possible. But with what the lone one has found the big one is ahead of the whole folder as well, by 8.3 points (4.9 to 11.8), and its search takes 2.3 and 1.4 seconds instead of 4.0 and 2.2. So until the answer is there it would be 3.9 seconds on average instead of 5.1
(the times of the stopwatch added up), against 9.9 with the whole folder.

**What follows from it.** The gain of the big one comes from a small scout that has practised to search. Whether that scout is one model that knows the question, or two that send each other words and signs, makes no difference that we can see. What we had told since New Year's Day as the success of the two was the success of any small one with their practice. For the signs there are three places left where they have to show what they are worth:

- between the two small ones, where they add 2.8 points to the words (1.4 to 4.2);
- where the way is long: in these 300 questions the two are right in 40% of those with four steps and the lone one in 26% (only 50 questions; over all 1,200 that were put together +4.9, 1.7 to 8.2);
- and where the big one sends them itself (`joins.py`). It understands questions better than the small Qwen and knows things by heart. If its plan leads SmolLM2 further than the small Qwen's plan, then there is something in the message that a scout with the bare question does not have. This runs next.

*Both scouts together?* The two do not overlook the same things: at least one of them has everything that is needed in 71.7 and 94.3% of the questions. In four of ten questions that were put together the big one says something different after the one and after the other. Not tried yet.

**The big one speaks the signs itself (`joins.py`, `jobs/joins-mac.sh`; the plan is of 1 January, what I expect written down on 2 January at 1:15, before the big one has looked at any of these questions).** So far three models took part whenever a big one answered: the small Qwen made the plan, SmolLM2 went through the texts, the big one read what was found. If the big one could make the plan, only two would be left, the one that thinks and the one that reads. It has never practised with SmolLM2, and nothing in it
changes here. It gets the same few words as the small Qwen ("Question: ... Known: #1 Next:"), looks at them once, and small maps read from its states what the small Qwen would send: which words it points at (learned from the same taught words), and the numbers behind the 40 signs (a straight map to what the small Qwen sends for the same question; that is how LFM2 and the 1.5-billion Qwen joined on 28 December). They learn from 5,000 practice questions, in minutes. SmolLM2 does not notice that somebody else is speaking.

What I expect: (a) it points at the taught words about as often as the small Qwen does after its practice; (b) SmolLM2 finds its way with these plans nearly as well as with those of the small Qwen, up to 5 points fewer right ends on each kind of question, because the signs are only copied; (c) for the big one's own answers it makes no difference that we could tell from chance.

*First the maps* (2 January, 9:40 to 10:00). The big one looked 31,165 times, for 49 minutes: at 4,350 practice questions, 261 watched ones and the 2,400 of the tests, every time at all steps of the plan. How exactly does it point, on the watched questions?

| exactly the taught ones | names, put together | words, put together | names, people's | words, people's |
|---|---|---|---|---|
| the small Qwen, which has practised for days | 53.9% | 31.1% | 46.3% | 24.1% |
| the big one, first try: how well the state at a word fits the state at the end, learned in one minute | 41.3% | 14.8% | 41.4% | 25.3% |
| **the big one, a small reader looks at its states at all words together** (two layers, 7 million numbers, four minutes) | 49.1% | 27.0% | 47.5% | 35.2% |

The first try ran for a minute and had not stopped getting better, and it weighed every word by itself. SmolLM2 had already set out with it when I stopped it: a test of two hours on maps that were not finished would have said nothing about the big one. The small reader was chosen by these watched questions, out of three, and not by any test (in that comparison, with other questions kept apart, it had 52.8, 25.0, 49.4 and 35.2%). So (a) holds at the second try on people's questions; on those that were put together it stays four or five points behind. The signs are copied less well: the straight map tells 54% of what differs in the small Qwen's numbers for what is wanted, and 32% for the place.

*Then SmolLM2 sets out with its plans* (2 January, 11:45; the 600 old questions of each kind, four threads, the small Qwen nods at the end):

| right at the end; in brackets: one of the six ends is right | put together | people's |
|---|---|---|
| the small Qwen's plans | 44.5% (58.8) | 63.5% (74.5) |
| **the big one's plans** | 39.8% (55.3) | 61.5% (73.2) |

It gets 3.3 points less far (-5.7 to -1.0), on the questions that were put together -4.7 (-8.7 to -0.8), on people's -2.0 (-4.7 to 0.7). One of the ends is right 3.5 (-7.4 to 0.2) and 1.3 points less often (-4.0 to 1.3), so (b) holds. With two steps it is 56.0 against 60.0%, with three 39.0 against 38.5, and with four 24.5 against 35.0%: that is where it loses. Of the practice questions from which its maps have learned only 336 had four steps.

*And the big one reads what was found with its own plan.* On the 300 questions for which there is everything to compare with:

| the big one reads | put together | people's | both |
|---|---|---|---|
| **what SmolLM2 has found with its plan** | 42.0% | 57.3% | **49.7%** |
| what SmolLM2 has found with the small Qwen's plan | 40.7% | 56.7% | 48.7% |
| the whole folder | 33.3% | 50.0% | 41.7% |

+1.0 (-2.7 to 4.9), so (c) holds as well; and +8.0 points against the whole folder (2.0 to 13.8). (On all 600 questions that it was asked now it is 38.0 and 55.0%.)

**So only two are left.** The big one looks at the question once and says for every step which words matter and 40 signs. SmolLM2 goes through the texts with that, alone, and comes back with four or five places; which ones, it decides by its own certainty, the small Qwen's nods play no part in it. The big one reads these places and answers. It has practised nothing, nothing in it was changed, and SmolLM2 was not told that somebody else is speaking. Who wants to join needs an hour and a few small maps.

What it does not show: that the signs are worth more than the bare question. A lone small Qwen that gets the question in words is as good a scout (see above), and faster. For that the big one would have to say something that the scout cannot know from the question.

*Two heads?* The plans of the two lead to different answers in half of the questions that were put together. At least one of them is right in 51.7 and 67.8%, each by itself in 44.5 and 63.5% at best. Not tried.

**Signs that the big one learns from what helps (`joins.py --practise`; written down on 2 January at 9:05, before its first maps are there).** In the joins above the big one only says what the small Qwen would have said. So it can be as good at best. Now the map for the sixteen signs that SmolLM2 feels goes on by itself: SmolLM2 answers from a passage with the words that the big one points at and with its signs, and what was wrong goes back through SmolLM2
and the signs into the map (and into a second one beside it that bends). Nothing changes in the two models. SmolLM2 still hears the small Qwen as before, and the big one still does not know that it is talking to anybody. Two times through some 10,000 steps of practice questions, twenty minutes. What I expect, on the watched steps (behind the right passage, word for word right, as in a plan):

24. *SmolLM2 is right more often with these signs than with the copied ones,* by one to four points. It holds if the whole range is above 0.
25. *And at least as often as with the small Qwen's own words and signs,* which have practised for days. It holds if the difference is not below -2 points.

*Put back* (2 January, 9:45). The program runs, and a short trial showed what I had not thought of: SmolLM2 has practised these very questions before. Behind the right passage it says the answer nearly by heart (a loss of 0.08), with good signs and with bad ones, so there is hardly anything to learn from. It takes questions that SmolLM2 has never practised, and the big one would have to look at them first. That comes when we know how far the copied signs lead.

*(What came out follows. The expectations were written down before.)*

**The big one in a library (`jobs/seven-mac.sh` 3, 13 and 14; written down on 2 January at 1:20, before anything of it has run).** A folder of 20 passages a big model can still read by itself. It takes thirteen seconds, but it can. Among 21,100 passages (or 5,894 for people's questions) nobody can read everything, and that is what research looks like. So the same questions as in the exam of the big one, every second of the 1,200 new ones, and now SmolLM2 looks through all passages that there are at every step of the plan. How sure the two small ones are
in a library is learned anew from the 180 watched questions, before they meet any of these. The rivals of what it brings: the twenty passages that the same search finds with the whole question; the five that the practised ranker likes best among the hundred best of that search; and the big one that searches step by step itself, with that search and that ranker, and then reads everything once more that it has seen. What I expect, over both kinds together:

13. *With what SmolLM2 finds step by step the big one is right more often than with the twenty passages of one search.* It holds if the whole range is above 0.
14. *And more often than with the ranker's five.* It holds if the whole range is above 0.
15. *It is as good as the big one that searches by itself and reads everything once more,* or better. It holds if the difference is not below -3 points.
16. *It takes in at most a quarter of the pieces of the twenty passages,* and at most a third of what the one that searches by itself goes through.

*What is found* (2 January, 11:05; 300 questions of each kind, among 21,100 passages and 5,894; no big model has read any of it yet). How often is everything that is needed among it?

| | put together | two, three, four steps | people's |
|---|---|---|---|
| **the five or four places where SmolLM2 has found something, step by step** (266 and 181 words) | **44.0%** | 68, 27, 6% | **86.7%** |
| the twenty best passages of one search with the whole question | 23.3% | 39, 10, 2% | 74.7% |
| its hundred best | 41.0% | 56, 35, 8% | 88.7% |

The two small ones by themselves are right in 37.3% and 57.3% there; in a folder it was 46.3 and 59.3% on the same questions. With people's questions a library costs them next to nothing.

*(What came out follows. The expectations were written down before.)*

**The big one never reads (`big_memory.py`; written down on 2 January at 9:05, before it has run).** Since this morning we know that the big one needs a small scout and not our two. So where could a language of vectors help it? Not when it asks: a question is short, and words are cheap there. But what has been read is long. In December the small Qwen took over what SmolLM2 had in mind about a text almost without loss (77.0 against 77.5% from the text itself), and a Qwen three times as big nearly so
(83.4 against 84.9%), while a note in words gave 51%. For the really big one that would be worth most: for what SmolLM2 has found it reads two seconds on this Mac, for a folder ten. So the same once more: SmolLM2 reads, for each of the 28 layers of the big one a straight map makes keys and values of SmolLM2's states, and the big one sees nothing but the question. The maps come first in closed form, from 600 texts, and then practise on SQuAD's training questions for an hour and a half. In December that
took five trainings on rented cards and exams that the reader had written itself, so this is a first look and no end. The same 404 questions as in December. What I expect:

26. *In closed form the maps explain at least 70% of the big one's keys and values,* and with them it is right at least twice as often as with nothing.
27. *After the practice it is right in at least 65%,* and still at least ten points less often than when it reads the text itself.
28. *It knows what stands there in at most a fifth of the time that reading takes it,* SmolLM2's reading included.

(Added at 10:15, before there are any maps.) The maps also practise with what SmolLM2 has found for the 3,000 questions with which the big one is to practise: several places out of several texts, one behind the other, and a question of several steps. Then comes the exam: every fourth of the 1,200 new questions, and what was found stands in front of the big one as text, or it takes over SmolLM2's memory of it. The words around it are the same for both (one example, no chat), so its answers from the text will be somewhat worse than in the
exam with six worked examples.

29. *From the memory it is right at most ten points less often than from the text,* and the answer is there in less than half the time (without the search).

What would count as a success in the end: that the big one is right as often as with the whole folder in front of it (38.8%), and has read none of it.

*The first try (2 January, 11:49 to 13:59).* The maps in closed form, from 600 texts:

| 404 questions about texts of other articles | right | half right counts half | until it knows the text |
| --- | ---: | ---: | ---: |
| it reads the text | 86.1% | 73.6% | 0.62 s |
| **it takes over SmolLM2's memory, maps in closed form** | **30.0%** | 26.9% | **0.11 s** |
| the memory of another text | 4.5% | 5.4% | 0.11 s |
| nothing | 12.1% | 13.9% | |

26 holds by half: with the memory it is right two and a half times as often as with nothing, but the maps explain only 58.4% of its keys and values (85% in the first layer, 37 to 58% from the seventeenth on; for the small Qwen it had been 76%). 28 holds: 18% of the time.

Then an hour and a half of practice, and after it the big one was right in **none** of the 404 questions. It said "1", "19" or "19999999". The log had shown it from the start, and I had not looked: the right answers cost it 8.1 per piece before the first step, and with maps that answer 30% of the questions that cannot be. The reason (`memory_check` in the log of that day): behind every right answer our practice asks for the model's special end piece. We had taken that over from December. In front of this
example, where an answer ends with an empty line, the big one never says it. Even with the text itself in front of it that one piece costs it 22.6, the answer 0.7 and the empty line 0.9. So nearly everything that it learned was to say a piece that it does not want to say, and for that it gave up what it had. This is a mistake of ours and says nothing about the idea.

*What was wrong, and what practice looks like when it is right (14:00 to 14:30).* With the empty line as the end it got worse, too: after 30 steps the answers cost 8.0 instead of 3.1. The second mistake was the size of the steps. In every layer practice adds 128 directions to the map, the states of SmolLM2 that they read have a large part in common, and so all places of the memory moved the same way at once. Now every input of the addition has mean 0 and width 1, and what comes out counts in widths of that key or value.
And since a memory has to hold the words themselves, the big one not only answers, it also has to say pieces of the text again (`--again`, 32 pieces from a sentence that it is given the beginning of): that is 29 pieces to learn from in a row, a question has four. Short trials of 30 steps, on texts and questions that are only watched; what a right piece costs:

| after 30 steps of | answers, Wikipedia | answers, what SmolLM2 has found | the text again, Wikipedia | right, Wikipedia (60) | right, found (24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nothing: closed form | 2.59 | 4.16 | 1.38 | | |
| 1e-4, answers | 2.10 | 2.78 | 3.22 | 7.5% | 4% |
| 3e-5, answers | 0.73 | 1.20 | 1.31 | 52.5% | 29% |
| **3e-5, answers and the text again** | **0.67** | **1.02** | **0.62** | 52.5% | 33% |

(Every step takes 1.4 times as long with the text again.)

*The practice (14:28 to 16:18).* 800 steps of two Wikipedia texts and three times what SmolLM2 has found, 8.2 seconds each, and 110 minutes in all. What a right piece costs, on texts and questions that are only watched:

| steps | answers, Wikipedia | answers, found | the text again, Wikipedia | the text again, found |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2.94 | 3.93 | 1.22 | 1.55 |
| 100 | 0.65 | 0.96 | 0.18 | 0.23 |
| 200 | 0.55 | 0.77 | 0.15 | 0.21 |
| 400 | 0.50 | 0.70 | 0.10 | 0.18 |
| 800 | 0.46 | 0.68 | 0.08 | 0.15 |

0.08 per piece means: give it the first three pieces of a sentence that it has never read, and it says the rest nearly word for word. On average the keys and values have moved by a quarter of their own width for that.

| 404 questions about texts of other articles | right | half right counts half | until it knows the text |
| --- | ---: | ---: | ---: |
| it reads the text | 86.1% | 73.6% | 0.62 s |
| **it takes over SmolLM2's memory, after practice** | **76.5%** | **83.5%** | **0.12 s** |
| the same, in closed form | 30.0% | 26.9% | 0.11 s |
| the memory of another text, after practice | 17.1% | 23.0% | 0.11 s |
| nothing | 12.1% | 13.9% | |

(Half right counts half: there the memory is ahead, and that is no miracle. From the text it answers in whole sentences, and in practice it has learned to answer briefly.)

And the exam, every fourth of the 1,200 new questions of several steps; what SmolLM2 has found stands in front of it, or it takes over SmolLM2's memory of it:

| right (half right counts half) | put together | people's | both | seconds until the answer |
| --- | ---: | ---: | ---: | ---: |
| it reads what was found | 39.3 (36.2) | 50.7 (53.3) | 45.0 (44.8) | 1.93 |
| **it reads nothing and takes over SmolLM2's memory of it** | **34.7 (47.0)** | **46.7 (58.8)** | **40.7 (52.9)** | **0.56** |
| for comparison, with six worked examples: it reads what was found | 42.0 (50.6) | 54.7 (64.2) | 48.3 (57.4) | 2.13 |
| for comparison, with six worked examples: it reads the whole folder | 28.7 (36.2) | 50.0 (60.8) | 39.3 (48.5) | 9.83 |

27 does not hold, and for once in the good direction: 76.5% is more than 65, and it is not ten points behind the text (-9.7, -14.4 to -5.0). 28 holds: a fifth of the time. 29 holds: -4.3 points against the text (-10.9 to 2.3), in 0.56 instead of 1.93 seconds. And what we had called a success this morning is there: **it is right as often as with the whole folder in front of it (40.7 against 39.3%, +1.3, -4.7 to 7.6), and it has not read a single word.** SmolLM2 and the small Qwen have gone through the folder, SmolLM2 has read the few sentences that count, and the big one has thought about them.

What this does not show yet: the maps have practised, the big one that reads has not. Whoever practises for two hours learns more than to remember, for instance how answers look here. The practised rival is still due (17 to 20).

*Where it goes wrong: it knows what was said, but not always how it is spelled.* In 69 of the 404 questions only the text leads to the right answer (in 30 only the memory). Some of what it says from memory, in the exam too: "Wizeman's View" (Wiseman's View), "Fred O' Bannan" (Fred O'Bannion), "Helen Pitts Douglas" (Douglass), "Dyracchium" (Dyrrachium), "March 29, 2011" (March 11), "49.3" (48.8 percent), "400" (406). That is how we remember, too. But somebody in this team has the text in front of it.

*Spelling (`--spelled`; written down at 16:35, before it has run).* SmolLM2 has the text, so it can see to it that the big one says only what stands there: with every piece of its answer the big one may only go on as the text goes on somewhere, from the beginning of one word to the end of another (constrained decoding as in GENRE; here over the few sentences that were found). Four ways side by side, and the likeliest answer wins. The big one still sees nothing of the text, and nothing is read for it. Whether the free or the spelled
answer counts is decided by how likely both are; from where on is set with the 404 questions and with old questions, not with the exam. A first look without any model: if the answer from memory is replaced by the words of the text that look most like it, 76.5% become 80.0%. What I expect:

33. *In the exam the memory gains at least two points by it,* and the text gains less than the memory (it can copy already).

First where the rule is found (17:20). Right, and half right counts half, in brackets:

| | 404 questions | old questions, put together (150) | old questions, people's (150) |
| --- | ---: | ---: | ---: |
| it reads, and answers freely | 86.1 (73.6) | 36.0 (31.6) | 54.7 (57.1) |
| it reads, and says only what stands there | 92.1 (86.7) | 37.3 (43.6) | 54.0 (62.0) |
| from memory, and answers freely | 76.5 (83.5) | 30.7 (37.4) | 50.7 (62.1) |
| **from memory, and says only what stands there** | **81.7 (87.7)** | **34.7 (40.6)** | **55.3 (65.4)** |

It helps the one that reads, too, because it can no longer answer in whole sentences. The rule, fixed before the exam has run: what stands there counts, unless it is more than e^6, about 400 times, less likely than what the big one says freely. (From 6 on nothing changes any more for the memory.)

Then the exam (18:35), the same 300 new questions as above:

| right (half right counts half) | put together | people's | both |
| --- | ---: | ---: | ---: |
| it reads what was found, and answers freely | 39.3 (36.2) | 50.7 (53.3) | 45.0 (44.8) |
| it reads what was found, and says only what stands there | 42.0 (48.5) | 58.0 (64.9) | 50.0 (56.7) |
| it remembers it, and answers freely | 34.7 (47.0) | 46.7 (58.8) | 40.7 (52.9) |
| **it remembers it, and says only what stands there** | **40.7 (50.3)** | **54.0 (63.0)** | **47.3 (56.6)** |
| for comparison, with six worked examples: it reads what was found | 42.0 (50.6) | 54.7 (64.2) | 48.3 (57.4) |
| for comparison, with six worked examples: it reads the whole folder | 28.7 (36.2) | 50.0 (60.8) | 39.3 (48.5) |

33 holds: +6.7 points for the memory (3.5 to 10.0), +5.0 for the text (1.4 to 8.6). **So the big one that has never read a word is right more often than with the whole folder in front of it (+8.0, 2.0 to 14.0), and about as often as when it reads what was found:** -1.0 (-6.8 to 4.7) against the reading with six worked examples, -2.7 (-8.9 to 3.3) against the reading with the same help for the spelling. To look at the same 300 questions a second time was not planned this morning; the next practice will be tested on 300 others.

*Six worked examples in front (`--shots`; 16:45).* Whoever reads does better when six worked examples stand in front of the question than with the one short example of December (48.3 instead of 45.0% on these 300 questions, and more so if half right counts half). The big one that never reads may have the same: the examples are always the same ones, it reads them once and keeps them in mind. The words around the memory are then letter for letter those of the one that reads. The maps have not practised with them. First with old questions.

They make it worse (17:17): 17.3 and 44.7% of the old questions, with the one short example it had been 30.7 and 50.7%. So the maps have not only learned to hand over a text, they have also learned which words stand around it. The six examples are of no use for a memory that has practised without them; what it practises with has to be what it is used with. (The next practice will therefore have the words with which the big one itself practises, study.py: then both can be put together.)

*In the big one's own pieces (`--cuts big`; written down at 16:45, before it has run).* SmolLM2 and Qwen cut 7% of the pieces of a text differently, and those are names above all: " Dyrrachium" is " D|yr|rach|ium" for the one and " Dy|rr|ach|ium" for the other, " Douglass" is one piece for SmolLM2 and " Doug|lass" for Qwen. So far the memory has a place for every piece of SmolLM2's, and at such places the dictionary can only give a mixture of the big one's vectors. Now the memory gets a place for every piece that the big one itself would make of the text, with its own
vector for it, and SmolLM2's states at the letters where it ends. In December that had brought LFM2 the numbers back (`--cuts reader`). It costs nothing, but the sender has to know how the listener cuts its words. The maps are fitted anew, from the same 600 texts.

34. *In closed form they explain at least three points more* (58.4% so far), and with them the big one is right at least three points more often (30.0% so far).

34 does not hold (17:41). The maps explain 60.1 instead of 58.4%: in the first layer everything now (99.7 instead of 85%), in the second 87 instead of 83%, and from the fifth on hardly more than before. With them the big one is right in 32.2 instead of 30.0% of the 404 questions (+2.2, -0.3 to 4.9). So how the names are cut is not what the closed form lacks. Whether practice gets further from there is another question: 30 steps each.

After 30 steps, on texts and questions that are only watched (60 and 24 questions, so the shares are rough):

| what it practises with | right, Wikipedia | right, found | right, whole folder (12) | seconds per step |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2's pieces, one short example in front (this afternoon) | 52.5% | 33% | | 10.3 |
| **the big one's own pieces**, the same example | 60.0% | 46% | | 10.5 |
| own pieces, a chat as the big one itself practises (study.py) | 67.5% | 46% | | 16.5 |
| own pieces, the chat, longer texts, new questions, and a whole folder in every step | 70.0% | 54% | 33% | 22.8 |
| own pieces, a short chat: the task stands in front of the texts, only the question behind them | 57.5% | 46% | | 11.9 |

So the own pieces do help when the maps practise. The chat costs time only because the same task stands behind every question; put in front of the texts it is read once. And even the memory of a whole folder can be learned: before the first step a right piece of an answer costs the big one 4.9 behind such a memory, after 15 steps 1.9.

(While we were at it we found a mistake in the practice that is waiting for the one that reads: on the Mac it would have practised with the sentence "Always give an answer, even if you are not sure." and been tested without it. Now the one that reads and the one that remembers have the same words around their texts, letter for letter, in practice and in the test.)

*The second practice (written down at 18:17, before its first step).* Everything at once that looked good: the big one's own pieces, the short chat, up to four paragraphs at once, one whole folder in every step (in chance order, every page read by itself), and 8,000 new questions for which no model has to search (`made.py`: two sentences around the answer of every step and around something in wrong passages, half of them longer than what our small ones bring; the first practice was weakest where the finds were long). 540 steps, about two hours. The test are 300 questions of the
exam which no memory has answered before (every fourth, from the third on), and the rule for the spelling stays as it is.

35. *From the memory of what was found it is right as often as when it reads what was found, with six worked examples in front of it* (48.0% of these 300): not below -3.
36. *From the memory of the whole folder alone, without anybody searching, it is right as often as when it reads the whole folder, with six worked examples* (38.3% of these 300): not below -3, in less than half of the time.

*(What came out follows. The expectations were written down before.)*

**Who else has handed a memory on (looked up on 2 January, 18:20).** When the first numbers of the big one that never reads were there, we looked for relatives once more, and found closer ones than in December. They belong here, and they say what is new about ours and what is not:

| | from whom to whom | how | what is left of the big one's own quality |
| --- | --- | --- | --- |
| [KV Prediction](https://arxiv.org/abs/2410.08391) (Horton et al., October 2024) | a smaller OpenELM to a bigger one: 450M to 1.1B, 1.1B to 3B | one linear map per layer, 70,000 steps on 64 H100 cards | 61% on TriviaQA at 2.4 times less work |
| [Cross-Model KV Cache Transfer](https://arxiv.org/abs/2608.03893) (Heo et al., August 2026) | within Qwen3, Llama 3.1, Ministral 3, for instance 8B to 32B and 8B to 70B | closed form, no practice at all | 73 to 98% (two Ministral pairs 42 and 44%); other families are left for later |
| [Can Cross-Model KV Cache Mappings Survive Longer Prompts?](https://neurips.cc/virtual/2026/173793) (Khare et al., NeurIPS 2026 workshop) | the same maps, two pairs of Qwen3 | closed form | with 4,000 to 8,000 pieces worse than the small one by itself, by up to 14.8 points |
| [BridgeKV](https://arxiv.org/abs/2611.11761) (Behnam et al., November 2026) | the other way: the big one reads, a small one of its family answers | maps that have practised, and small additions to the small one | up to 80% of the distance to the big one |
| [Translating KV Caches Between Hybrid-Attention Language Models](https://arxiv.org/abs/2611.12062) (Kvedaras and Rasymas, November 2026) | Kimi and Qwen models of 16 to 48 billion, both ways | closed form; to recall words exactly the identity of every piece has to go along | about all of it, and a needle in a long text is found in 99 instead of 9% |
| **here** | **SmolLM2-360M to Qwen2.5-7B: other makers, other dictionaries, a twentieth of the size** | **closed form (35% is left), then two hours of practice on a Mac mini** | **89%** |

So that a small model can read for a big one of its own family was known, and there it even goes without practice. That it also goes between strangers who do not even cut words alike, and with a reader that is twenty times as small, we have not found anywhere. Two things that we ran into ourselves stand there, too: such a memory fades with its length, and exact words need the identity of every piece (our dictionary of December, and today the big one's own pieces).

**Sharp in the middle, dim all around (`big_memory.py --ways folder,eye,glance`; written down on 2 January at 14:35, while the maps still practise).** We see sharply only where we look, and everything else dimly, and the dim part tells us where to look next. The big one could have the same. SmolLM2 reads all the texts of a folder, each by itself, and the big one takes over its memory of all of them; that costs about a second, where reading the folder takes ten. Three ways to use it, on the same 300 questions:

- *folder:* it has nothing but this memory.
- *eye:* behind this memory it reads what SmolLM2 has found, as text.
- *glance:* it takes in the question with this memory in mind, we see at which texts it looks while it does so, and the four at which it looks most it then reads as text. There is no search, no plan and no sign in this: SmolLM2 only reads, and the big one decides where to look. At which texts it looks is told by 16 of its heads, chosen with 150 practice questions.

What I expect:

30. *Eye: with everything dimly around it, it is right at least about as often as with the finds alone* (not below -2), and more often where something is missing among the finds.
31. *Glance: all the right texts are among its four in at least half of the questions that were put together and in three quarters of people's questions.* That is less than what our two small ones find step by step (68 and 89% here), because nobody can look for the second step before knowing the first.
32. *Folder: from the memory of the whole folder alone it is right at least five points less often than from the memory of what was found.*

(Added at 18:36, before any of it has come out: this is tested with the maps of the second practice, which also learns from whole folders, and on the 300 questions of the exam that no memory has answered before. A first run at 16:25 was stopped after 25 practice questions, before it had told us anything. It had filled the 16 GB of the Mac, and every question took twelve seconds instead of two.)

*(What came out follows. The expectations were written down before.)*

**The rival that has practised (`study.py`, `jobs/study-mac.sh`, `jobs/study.txt`; what I expect written down on 2 January at 1:30, before any of these practice questions has been chosen).** All that we have said about the big one leans on one thing: it has practised nothing. With the whole folder in front of it, it takes an answer out of a text that has nothing to do with the question in 16% of the first 300 questions, with what SmolLM2 has found in 9% (-7.0, -11.4 to -2.5), and that is the whole difference between the two. One can learn not to do that.
So the big one practises, on a rented card, 3,000 questions that are in none of our tests, half of them put together from single ones and half written by people: once with what SmolLM2 has found in front of it, once with the whole folder, and once with what was found and a sentence from every other passage that SmolLM2 has read. The same questions in the same order, one time through, additions of the same size to its attention. Then all of them read the same tests. (Added at 4:00, before the questions were there: the folders stand in chance order. In the order of our files the two right passages of people's questions always come first, and whoever practises with that learns where to look and not how to read.) What I expect:

17. *Practice helps the one that reads the whole folder more than the one that reads the finds.* It holds if its gain over both new sets is at least 3 points larger.
18. *On people's questions the two are level then.* It holds if the range of their difference contains 0.
19. *On the questions that were put together the one that reads everything is ahead,* because in a third of them something is missing among the finds. It holds if the difference is below 0.
20. *A sentence from everything else makes up for at least half of that.*

*What they practise with* (2 January, 8:00, no model has practised yet). On the practice questions that were put together SmolLM2 finds nearly everything that is needed: 94, 88 and 81% of those with two, three and four steps, in the tests it is 84, 63 and 38%. Our two small ones have practised with these very questions. Somebody who practises with that would learn to trust them too much. So `study.py --as-in-tests` takes places away again until exactly as often something is missing as with the 600 old test questions, and puts
another passage of the folder in their place. After that the accepted answer stands among the finds in 88% of the questions (in the tests 80 and 84%), and there are as many places and words as in the tests. On people's questions nothing has to be done (93%, in the tests 89 and 90%). (9:40: all 3,000 are ready, and none of them is among the 2,400 questions of the tests.)

If it comes out like this, SmolLM2 does not make a big model better, it only makes it faster. That would still be worth something, but it is another sentence than the one that we would write today.

*(What came out follows. The expectations were written down before.)*

**Can SmolLM2 read their signs? (`reads.py`; runs/reads)** So far it holds a message against its texts like a key against locks. Here it takes in each of its best six texts with the message behind it, as if the signs were words, and its state at the end says whether this is the text that is looked for. Learned from 3,000 practice questions: a small addition to the words of a message,
for signs one vector each (at first the words that a sign had stood for, on average), and what the state at the end means. Four ways of saying it stand behind the same texts. 400 watched questions among all 27,357 texts; names are the pointed words here:

| what SmolLM2 reads behind its text | right text first | of the six, by its opinion alone | the right one above a wrong one |
| --- | ---: | ---: | ---: |
| nothing: the search alone | 84.8% (among six 94.2%) | | |
| the name | 85.8% | 84.1% | 94.3% |
| the name and their signs | 85.5% | 80.4% | 92.8% |
| the name and the same pieces in English | 86.0% | 87.5% | 95.8% |
| the name and the whole question | 86.5% | 89.4% | 96.7% |

Whatever it reads, it adds one or two points at most: the search has done the work already. English words it understands better than their signs. That comparison is not quite fair, the learned vectors of the signs began about ten times as strong as a word and drowned it at first; it was not repeated, since even the whole question adds only 1.7 points.

**Why practising their language had done harm (`second.py --crowd`, `libraries.py --point --folds`).** Every attempt to let the two practise their signs, or the vectors with wrong texts that share words, had made them worse. Two of the causes were in the way they practised:

- *The names were too good.* In practice they came from the pointer, and the pointer had learned from the same questions: there it says the whole name in 93%, on new questions in 71%. Whoever practises with such names learns that nothing else has to be said. Now every practice question gets its names from a pointer that has not learned from it (five parts, each left out once): 65%.
- *The crowd was missing.* In every step a question's text competes with 22 texts of other questions and with four that the words wrongly like. In the library there are 27,000 others, and keeping those away is what a name is for. Here they hardly counted, while the four made it look as if the words were mostly wrong: their weight fell to 0.71. Now the 22 count for 27,000, and the four for all
  of their kind; the words stay at 1.07.

| the right text first, of 6,035 (400 watched questions) | before | after 600 steps |
| --- | ---: | ---: |
| names from a pointer that knows the questions | 84.0% | 82.0% |
| names as good as on new questions | 84.0% | 78.8% (stopped after 200) |
| the same, and against a crowd | 84.0% | 81.8% |

Less harm, and still no gain. The requests had learned from these 5,519 questions before; what is left there is learning them by heart. The signs that are read off a finished thought stay the best. More questions would be the next thing to try.

Known within one model: heads that point at the answer decide which part of a long context is kept (CompressKV, https://arxiv.org/abs/2508.02401), a coarse pass first and a selection later (RocketKV, https://arxiv.org/abs/2502.14051), coarse bits first and
finer ones after them for all of the memory (Lynx, https://www.alphaxiv.org/abs/2607.01831). Where models hand each other memories, the sender decides what to send (KVComm, https://arxiv.org/abs/2510.03346; SelectKV, https://arxiv.org/abs/2610.37779) or all of it
crosses (Lee et al., https://arxiv.org/abs/2607.28979). A question that looks for places instead of texts is phrase retrieval (Seo et al., https://arxiv.org/abs/1804.07726; Lee et al., https://arxiv.org/abs/2012.12624), and one short vector for every piece of the question comes from
ColBERT (https://arxiv.org/abs/2004.12832); there encoders are trained for it and what comes back is text. Looking up a model's own past keys and values is Memorizing Transformers (https://arxiv.org/abs/2203.08913). A model's inner state as the question came up this year within one model:
ElasticMem (https://arxiv.org/abs/2605.30690) asks a memory made by its own frozen original, once, and gets whole chunks back as soft tokens; LAnR (https://arxiv.org/abs/2604.17866) asks up to four times, fine-tunes the whole model for it, and gets text back. Asking again with what was
found first is multi-hop retrieval (Xiong et al., https://arxiv.org/abs/2009.12756; Baleen, https://arxiv.org/abs/2101.00436). Between two different frozen models, with the reader's question deciding what the sender sends, a short search found nothing.

**Where the two models cut words differently.** SmolLM2 reads "dextrose" as " de", "xt", "rose", Qwen as " d", "ext", "rose". The answer
came out as "dehydrated". On SQuAD, where the first piece of the answer differs (28 of 404 answers), SmolLM2's memory gives 32% and the
text 64%; where the cuts agree 67% and 78%. Every map may now also read the sender at the last piece of the word (`--wide wnear`): the
sender has read on when it hands over its memory, so the place of " de" may already say "dextrose". In closed form this hardly shows
(76.7% of the keys and values explained instead of 76.2%), because few pieces are concerned.

**Bend the maps, or give them a dictionary? (`bend.py`, real-sq7-fit)** Two ways to say more than a straight formula can, looked at in closed form or nearly so,
before spending a night on training. How much of Qwen's keys / values is explained, on paragraphs of other articles:

| | layer 3 | layer 8 | layer 13 |
| --- | ---: | ---: | ---: |
| straight maps, 600 paragraphs | 79.4 / 68.5% | 84.0 / 76.1% | 82.9 / 69.3% |
| plus a bent path with 4,096 hidden units | 82.5 / 72.2% | 84.9 / 78.0% | 83.3 / 69.7% |

Bending gains little, and least in the middle. The dictionary (`--wide book`): for every one of SmolLM2's 49,152 pieces, Qwen's own vector for the same letters is looked up
instead of computed (38,928 are one piece for Qwen, 9,910 several, 314 half a letter). All layers: 78.1% instead of 76.7%; nothing in the middle, most in the last four layers, whose
values decide the next word (66 to 77% instead of 61 to 74%). Tried in training next (real-sq7, next to real-sq7-plain without it).

**How deep must one look? (real-shallow-fit)** Maps that only see SmolLM2's word vectors and its first layer explain 46.4% of Qwen's keys and values, maps that see all depths 76.7%.
At Qwen's first layer both get 93 to 94%, in the middle 19 to 35% against 62 to 82%. So most of what the maps carry is not the words but what SmolLM2 made of
them. And in answers (404 SQuAD questions, the same 1,000 training steps):

| Qwen answers from | right |
| --- | ---: |
| nothing | 6.7% |
| SmolLM2's word vectors and first layer only (real-shallow) | 19.6% |
| all depths of SmolLM2 (real-sq3) | **64.4%** (+44.8, 40.4 to 49.4) |

The memory is what SmolLM2 understood, not its words in another coat. (With words alone Qwen would have to do the understanding itself, and it never runs over the text.)

**Why LFM2's memory loses numbers (`--cuts reader`).** LFM2 has one piece for "123", Qwen writes it with three. With a place per piece of
LFM2's, there is one place where Qwen looks for three digits: on SQuAD's answers with two digits or more LFM2's memory gives 51%, the
text 88% (SmolLM2, which cuts numbers as Qwen does, 71%). Now LFM2 reads numbers digit by digit, and its memory has a place for every
piece of Qwen's.

It worked (real-lq6: from real-lq3, 1,000 steps with Qwen's own exam and SQuAD, on the CPU). Of SQuAD's 91 answers with two digits or more LFM2's memory now gives
72.5% (real-lq3: 59.3%, SmolLM2's real-sq6: 78.0%), of the others 55.6% (55.9%). All 404: 59.4% after 56.7% (+2.7, -1.8 to 7.4). Its distance to the text on
held-out abstracts fell from 0.85 after 100 steps to 0.54.

**One reader of both lists (joined.py, 400 fresh questions).** Would one memory of both lists connect them? Read in one go instead of
apart:

| Qwen answers from the memory of | one step, apart | one step, in one go | two steps, apart | two steps, in one go |
| --- | ---: | ---: | ---: | ---: |
| itself | 75.8% | **95.2%** | 33.0% | 49.2% |
| SmolLM2 | 66.2% | 69.0% | 29.5% | 37.0% |
| LFM2 | 59.2% | 64.2% | 25.8% | 36.8% |

In one go the entries count on, so the clash is gone, and Qwen's own memory is as good as the text. SmolLM2's is not: it cannot tell who
has what itself (67.5% from both texts), so its memory cannot either. Two steps from it (37.0%) stay far below small questions with the
memories apart (65.5%).

**Fresh people, one step (people-one-final, 400 questions).** The clash again, with the second-round maps:

| Qwen answers from | both side by side | the one it picks | same place in both lists | another place | wrong answers from the other list's entry at that place |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2's memories | 65.5% | **91.2%** | 90% | 53% | 99 of 116 |
| LFM2's memories | 59.2% | **82.8%** | 87% | 45% | 102 of 129 |
| its own memories | 75.8% | 81.5% | 100% | 63% | 96 of 97 |
| both texts | 91.8% | | 99% | 88% | 29 of 31 |

**Two readers of one text (both-read; `vote.py --together mean`).** The voting idea where it should fit: SmolLM2 and LFM2 read the same
paragraph, their memories blur in different places, and Qwen answers behind both at once, the two votes added up at every letter.
404 SQuAD questions: 67.3% against 65.6% from SmolLM2's memory alone (+1.7, -1.7 to 5.1). One of the two is right on 74.8%, so there is
room, but LFM2's 55.2% is too weak a partner: where only SmolLM2 was right the vote kept 57 of 79, where only LFM2 was right it won 19 of
37. On the 98 answers with digits 74.5% against 70.4%. To be repeated with better LFM2 maps.

Repeated on the practice review with both models' own-exam maps (review-practice-both6, `review.py --both`; every study read by SmolLM2 and by LFM2): 58% against 64% from
SmolLM2 alone, three questions lost, none won. A second, weaker reader blurs more than it adds.

**The same model at both ends, and no words in between (`wordless.py`).** A question from outside the lab: if every model spells its vectors
its own way, why not use one model twice, and leave out the layer that turns vectors into words? Two parts.

*Handing over.* Two separate copies of Qwen. A reads a SQuAD paragraph, B gets A's raw keys and values for it; no maps, no training.

| B answers 404 questions from | right | answers identical to those from the text |
| --- | ---: | ---: |
| the text, read by itself | 77.5% | |
| **A's raw memory, both behind the same beginning** | **77.5%** | **404 of 404** (probabilities equal to the last digit) |
| A's raw memory, A read behind a different instruction, keys turned to their new places | 79.5% (+2.0, 0.0 to 4.1) | 318 |
| nothing | 6.7% | |

Taking it over takes 4 ms, reading 100 ms. So for a team of identical models the translation problem does not exist, and its memories are worth
exactly as much as the texts. That is also the limit: it is one model that saved itself some reading. Agents of one model already hand each other their
memory this way (LatentMAS, https://arxiv.org/abs/2511.20639, 3B to 14B). The clash of two memories side by side stays (its own exact memories: 68.5%
side by side, 99.5% behind the right one).

*Thinking.* Between two steps of a thought the top layer picks a word and the bottom layer turns it back into a vector. Here that detour is
cut out: the last vector goes straight back in. 400 questions that need two steps (people-two-final's), both texts in view, behind examples
that show a line of facts before each answer; guessing gives 33%:

| in place of the line of facts | right | against nothing |
| --- | ---: | ---: |
| nothing, straight on to the answer | 55.8% | |
| the line, written in words | 45.2% | -10.5 (-14.8 to -6.2) |
| 1 / 2 / 4 / 8 / 16 raw steps, only scaled to a word's length | 16.5 / 35.8 / 23.5 / 5.5 / 5.2% | |
| 1 / 2 / 4 / 8 / 16 steps through one fitted matrix | 50.7 / 52.8 / 55.0 / 56.2 / 58.0% | 16 steps: +2.2 (-1.0 to 5.5) |
| 1 / 2 / 4 / 8 / 16 meaningless dots | 46.5 / 48.2 / 51.2 / 50.5 / 54.8% | |
| the average of all words, weighted by likelihood, to the end of the line | 42.8% | -13.0 (-17.8 to -8.5) |

- **Cut out plainly, Qwen falls apart:** after 16 steps most answers are "is is is is". The vector it puts out for a word is hardly more like the
  one it takes in for that word (cosine 0.15) than like another word's (0.09). One model has two spellings, too.
- **One matrix keeps it standing, but it does not think.** Fitted to imitate the detour (R2 0.45, cosine 0.53), it does no harm. Read through the
  top layer, its silent line goes "Bruno lives is is is".
- **The yardstick is weak:** this Qwen does not think in its line of facts either, it copies the start of one list. Words only help when it asks itself
  one small question at a time (64.5%, above). So this shows what breaks, not how good wordless thinking could get. Coconut
  (https://arxiv.org/abs/2412.06769) had to train the model for it. Next: train only the matrix, next to a rival that cannot carry a thought (`teach.py`).

*Can it learn to?* The matrix alone learns, 600 steps on the answers to made-up two-step questions (drills.py's names and facts: "Which country does the person who
plays the cello come from?"), Qwen stays frozen, four silent steps. Its rival gets four learned vectors in the same places, the same for every question: whatever they
gain comes from training and room, not from a thought handed on. Scored on the same 400 questions, whose names, jobs and cities the training never saw:

| four silent steps | before training | after | after, at a third of the learning rate |
| --- | ---: | ---: | ---: |
| the last vector through the matrix (teach-matrix, teach-matrix-slow) | 55.0% | 54.8% (-0.2, -4.0 to 3.5) | 56.2% (+1.2, -1.8 to 4.2) |
| four fixed vectors (teach-steps, teach-steps-slow; before: dots) | 51.0% | **62.5%** (+11.5, 7.2 to 15.8) | 60.0% (+9.0, 4.8 to 13.2) |

- **The thought handed on is worth nothing, the fixed signal is:** 7.8 points between the two (3.8 to 11.8). Against no silent steps at all (55.8%) the fixed vectors gain
  6.7 points: Qwen can do a little more in one go when told to in its own language of vectors.
- On its own kind of question the matrix did learn (held-out loss 1.20 to 0.61, right 30 to 47%), but no better than the fixed vectors (0.56, 41%), and it did not carry over.
- So for this Qwen a word between two steps is not a detour. Picking one cleans the thought up; a vector that is passed on keeps its blur. One matrix, one small model and one kind
  of question: no more than that is shown.

**Does it make cowork faster? (`handoff.py`, handoff-a)** Five ways for SmolLM2 to get a card from
Qwen, on the same 64 cards; times are medians per card on the CPU:

| route | time | original wording | reworded |
|---|---:|---:|---:|
| the card, forwarded as text | 119 ms | 51.0% | 44.9% |
| the card, through stitch-ss's maps | 124 ms | 98.8% | 98.4% |
| a note written by Qwen (120 pieces) | 5.7 s | 38.9% | 35.3% |
| the note, through stitch-ss's maps | 5.7 s | 43.8% | 43.9% |
| Qwen's memory through stitch-c's maps, no card text | 248 ms | **82.8%** | **81.8%** |

- Writing the note is 97% of its route's time. Notes keep 53% of the card's values, open with
  greetings and mix up who has what.
- The memory payload is 1.78 MB (71 positions × 14 depths × 896 numbers in bfloat16), against 236
  bytes of text.

**Packets through the memory maps (bridge-c).** bridge-a's bridge, started from stitch-c's trained
maps: 0% before training (a packet is not the state of a model reading a card) and **23.8% (24.5%)**
after 1,000 steps, against bridge-a's 18.9%.

**One format for three models (`pivot.py`, pivot-a).** LFM2 writes Qwen's memory: one ridge map per
Qwen layer from LFM2's normalized residual stream (the best of three depths; R² 0.75 on validation
cards), fitted on 400 drill cards, then 300 steps on Qwen's answers alone. The message sits at LFM2's
own pieces, and each reader gets that many filler positions.

| reader, reading | original wording | reworded |
|---|---:|---:|
| Qwen, the card as text | 78.1% | 77.7% |
| Qwen, LFM2's written memory | **75.0%** | **73.9%** |
| Qwen, the next card's written memory | 0.0% | 0.0% |
| SmolLM2, Qwen's own memory (stitch-d's maps) | 84.8% | 84.2% |
| SmolLM2, LFM2's written memory (the same maps, never trained with LFM2) | **42.6%** | **40.2%** |

The writer learned what Qwen's own projections need; SmolLM2's maps, trained on Qwen's real states, read
half as much from it. Next: train the writer on Qwen's states as well as its answers. All of this is
written up in the paper (`PAPER.md` in the public repository).

### Babel: the English channel, with the card in another language (`babel.py`)

v15a was trained on English cards only. `babel.py` translates the cards: names stay as they are,
cities and colors take their usual local names and script, numbers stay digits. Qwen reads the
translated card, v15a's translator carries its 8 vectors, and SmolLM2 answers the English question.
The text baselines read the translated card as words; in brackets, answers given in the card's
language ("Kairo") count as right too. Details in `notes/babel.md`.

| 300 questions | Vektor (v15a) | another card's message | SmolLM2 reads the card | Qwen reads the card |
|---|---:|---:|---:|---:|
| English | 288 | 12 | 168 | 288 |
| German | 212 | 7 | 144 (176) | 167 (234) |
| French | 203 | 8 | 147 (185) | 183 (251) |
| Spanish | 216 | 12 | 116 (176) | 161 (266) |
| Chinese | 216 | 14 | 67 (124) | 121 (215) |
| Russian | 136 | 8 | 69 (106) | 111 (253) |
| Japanese | 135 | 13 | 79 (90) | 122 (227) |
| Arabic | 109 | 7 | 57 (82) | 99 (227) |
| Korean | 79 | 8 | 68 (94) | 114 (218) |

- **Part of the channel carries over to every language:** 70 to 75% of the English score in German,
  French, Spanish and Chinese, under half in Russian, Japanese, Arabic and Korean. Another card's
  message gets 7 to 14, the average message 0 to 2.
- **It works best where a value looks like English.** German cities and colors spelled as in English
  arrive 84 of 91 times, respelled ones 38 of 95; in Arabic and Korean, 17 and 19 of 186 respelled
  values arrive. Chinese is the exception among the other scripts: 111 of 186.
- **Numbers drop too, although the digits are the same:** 105 of 114 in English and Chinese, 60 to
  95 in the others.
- **Through Qwen's vectors SmolLM2 answers better than from the words** in every language, and in
  all but Korean even when its answers in the card's language count.
- **Qwen reading the words often knows the answer but gives it in the card's language.** Counting
  those, it does better than the channel everywhere except English (equal) and Chinese (215 against
  216); counting English answers only, the channel does better in 7 of the 8 languages.
- The two-way channels (v16c, v17a) carry over about as well; their tables are in `notes/babel.md`.

### How many bits, how fast (`bits.py`)

v15a's message is 8 vectors of 512 floats. `bits.py` quantizes the vectors after the fact (fitted on
training cards, nothing retrained) and asks how few bits still answer; the English baseline is the
card's code length under a language model, what an ideal compressor using that model would need.
300 held-out questions; details in `notes/bits.md`.

| message | bits per card | right of 300 |
|---|---:|---:|
| the 8 vectors as they are | 131,072 | 290 |
| PCA to 64 numbers per vector, 4 bits each | 2,048 | 286 |
| **one of 4,096 codes per vector (12 bits)** | **96** | **289** |
| one of 256 codes per vector (8 bits) | 64 | 210 |
| the card in English, ideally compressed by Qwen's language model | 203 | 168 (SmolLM2 reading it) |
| another card's message | | 12 |

| median time per card, batch 1 | vectors | English |
|---|---:|---:|
| sender: read the card (vectors) or write it out (about 50 tokens) | 55 ms | 1,122 ms |
| SmolLM2 answers | 71 ms | 101 ms |
| **end to end** | **125 ms** | **1,227 ms** |

- **A card fits in 96 bits,** 8 words from a 4,096-word codebook, half of what even ideally
  compressed English needs (203 bits), and 289 answers against 168.
- **Numbers break first:** at 8 bits per vector, cities and colors hold, numbers fall to 37 of 114.
- **10 times faster,** mostly because the sender reads instead of writing: writing the card takes
  about 50 steps of 22 ms each.
- The codebook was fitted on the training cards; on questions about names never seen in the fit it
  gets 92 of 100, against 95 for the full vectors.

### Vektor words: one dictionary for three models (`vektor_words.py`)

Can the code be made of discrete words that every model uses the same way? Qwen writes, SmolLM2
reads, 300 held-out questions; another card's message gets 2.7 to 5.7%, the average message 0 to 4%.
Details and every table in `notes/vektor_words.md`.

| words (FSQ: d numbers per vector, each one of L levels) | bits per card | right |
|---|---:|---:|
| `hub.py --fsq 5x8`, trained from scratch | 149 | 4.7% |
| 5x8, first fitted to v15a's codes, then 400 task steps | 149 | 14.7% |
| 3x16, the same way | 203 | 58.7% |
| 5x16 | 297 | 73.7% |
| 3x32 | 406 | 92.0% |
| one of 4,096 learned points per vector (VQ, `bits.py`) | 96 | 96.3% |
| v15a's continuous vectors | | 96.3% |

- **FSQ is limited by its rank, not its bits.** `hub.py`'s codec is linear on both sides, so each
  reaches what plain PCA of the same rank does (10, 67 and 93% at 8, 16 and 32 numbers). Its words
  are compositional: kind, owner, slot and each digit of a number sit in their own few numbers.
- **One codebook, three models.** A VQ codebook of 4,096 words fitted on Qwen's codes, read through
  the round table's maps: for the same fact, SmolLM2 picks the same word as Qwen 69.6% of the time and
  LFM2 68.8% (chance 0.1%). Answers through the words: S>Q 85.0%, L>S 96.3%, L>Q 87.7%, against
  83.3, 91.3 and 86.3% through the continuous codes.
- One seed each; the 400-step runs may not have converged; and the shared codebook is not first
  contact, since those maps were fitted on shared cards.

### Writing the message deeper into the receiver (`depth.py`)

Instead of feeding the vectors in as SmolLM2's word embeddings (layer 0), write them into its
residual stream at layer L, scaled to that layer's typical state. Qwen writes, 1,500 steps each,
same seed, start and cards; 300 held-out questions, chance 5.2%. Details in `notes/depth.md` (its
author stopped at the usage limit before adding the last two rows, read here from their metrics).

| written at | right | numbers | seconds per step |
|---|---:|---:|---:|
| layer 0 (word embeddings) | 32.7% | 0.0% | 0.57 |
| layer 8 | 40.0% | 22.8% | 0.51 |
| layer 16 | 46.3% | 36.8% | 0.46 |
| layer 20 | 46.0% | 32.5% | 0.45 |
| layer 16, added to the stream instead of replacing it | 44.0% | 30.7% | 0.46 |

- Deeper is better up to layer 16, then flat, and cheaper, since the backward pass only runs
  through the layers above L.
- The gain is content, not binding: answers that are neither person's value fall from 122 to 37
  of 284, but who has what stays a coin flip at every depth (124 right person, 123 the other).
- One seed each; one standard error is about 2.8 points.

### A fixed outside standard: MiniLM (`esperanto.py`)

Can two LLMs that never trained together talk through a code that neither of them made? The
standard here is all-MiniLM-L6-v2, a frozen 6-layer sentence encoder, reading the card: its
last-layer states at the 8 message positions. Each LLM learns, on its own, a reader of MiniLM's codes
(through its own answer loss) and a writer fitted by ridge regression to MiniLM's codes. 300
questions, one seed each; another card's message and the average message get 2 to 5%. Details in
`notes/esperanto.md`.

| | right |
|---|---:|
| MiniLM > SmolLM2 (the reader's ceiling) | 35.7% |
| MiniLM > Qwen (the reader's ceiling) | 41.7% |
| **Qwen > SmolLM2, never trained together** | **32.3%** |
| **SmolLM2 > Qwen, never trained together** | **37.7%** |

- **First contact keeps about 90% of each ceiling, but the ceiling is low:** MiniLM's code loses
  whose value is whose. A linear probe reads a value's owner from Qwen's states 99.8% of the time,
  from SmolLM2's 98.9%, from MiniLM's 65.5%. Cities and colors arrive, but about half go to the wrong
  person; numbers mostly fail (5 to 18%). A writer that fits MiniLM's codes better (an MLP, held-out
  cosine 0.935 against 0.898) scores no higher.
- With the multilingual MiniLM, readers trained on English cards only, German, French and Spanish
  cards score as well as English (37.7 to 38.7% against 34.0%); Russian 21.7%, Chinese 29.3%.
- **MiniLM as a newcomer to the hub** (h3; its writer fitted by ridge to Qwen's hub codes on shared
  cards): MiniLM > SmolLM2 46.7% and MiniLM > Qwen 44.0% from 30 shared cards, 53.7% and 54.0% from
  3,000. It reaches both models equally well, but far below Qwen's own 94 to 96% through that hub.
- For comparison, first contact through the hub's own code, with no shared card (h1f), reaches 75.3%
  for SmolLM2 > Qwen, twice what going through MiniLM gets (37.7%); after 4,500 more steps (h1g),
  82.7%.

## Running it

```bash
# the best channel so far: alignment alone (v8), then the task from there (v9)
python3 run.py --slots 0 --no-task --align 1 --receiver-dtype bfloat16 --out runs/v8-align
python3 run.py --slots 0 --init runs/v8-align/translator.pt --receiver-dtype bfloat16 --out runs/v9-align-then-task
python3 probe.py runs/v9-align-then-task              # word part vs. the rest of each vector

# control: the same two steps from Qwen's token embeddings (layer 0) instead of layer 16
python3 run.py --slots 0 --src-depth 0 --no-task --align 1 --receiver-dtype bfloat16 --out runs/v10a-layer0-align
python3 run.py --slots 0 --src-depth 0 --init runs/v10a-layer0-align/translator.pt --receiver-dtype bfloat16 --out runs/v10b-layer0-task

# control 2: a translator that cannot mix pieces (--depth 0), layer 16 (v11a, v11b) and layer 0 (v11c, v11d)
python3 run.py --slots 0 --depth 0 --no-task --align 1 --receiver-dtype bfloat16 --out runs/v11a-nomix-align
python3 run.py --slots 0 --depth 0 --init runs/v11a-nomix-align/translator.pt --receiver-dtype bfloat16 --out runs/v11b-nomix-task
python3 run.py --slots 0 --depth 0 --src-depth 0 --no-task --align 1 --receiver-dtype bfloat16 --out runs/v11c-nomix-layer0-align
python3 run.py --slots 0 --depth 0 --src-depth 0 --init runs/v11c-nomix-layer0-align/translator.pt --receiver-dtype bfloat16 --out runs/v11d-nomix-layer0-task

# values only, no names in the message: layer 16 (v12a) and layer 0 (v12b), from the aligned v11a / v11c
python3 run.py --slots 0 --depth 0 --keep values --init runs/v11a-nomix-align/translator.pt --receiver-dtype bfloat16 --out runs/v12a-values
python3 run.py --slots 0 --depth 0 --keep values --src-depth 0 --init runs/v11c-nomix-layer0-align/translator.pt --receiver-dtype bfloat16 --out runs/v12b-values-layer0
python3 sort_answers.py runs/v12a-values runs/v12b-values-layer0   # whose value each answer is
python3 owner_probe.py                               # where Qwen keeps each value's owner

# names and values: layer 16 (v13a) and layer 0 (v13b), from the aligned v11a / v11c
python3 run.py --slots 0 --depth 0 --keep names-values --init runs/v11a-nomix-align/translator.pt --receiver-dtype bfloat16 --out runs/v13a-names-values
python3 run.py --slots 0 --depth 0 --keep names-values --src-depth 0 --init runs/v11c-nomix-layer0-align/translator.pt --receiver-dtype bfloat16 --out runs/v13b-names-values-layer0
python3 sort_answers.py runs/v13a-names-values runs/v13b-names-values-layer0
python3 run.py --slots 0 --depth 0 --keep names-values --init runs/v13a-names-values/translator.pt --seed 1 --receiver-dtype bfloat16 --out runs/v13c-names-values-more
python3 sort_answers.py runs/v13c-names-values-more
python3 message_probe.py runs/v11a-nomix-align runs/v13a-names-values runs/v13c-names-values-more runs/v13b-names-values-layer0
python3 flip_owner.py runs/v13c-names-values-more    # turn the tag around in the message
python3 owner_probe.py --entities 3 --layers 0 16    # three people per card
python3 run.py --slots 0 --depth 0 --keep names-values --entities 3 --steps 0 --init runs/v13c-names-values-more/translator.pt --receiver-dtype bfloat16 --out runs/v14z-3people-from-v13c
python3 run.py --slots 0 --depth 0 --keep names-values --entities 3 --init runs/v13c-names-values-more/translator.pt --seed 2 --receiver-dtype bfloat16 --out runs/v14a-3people
python3 sort_answers.py runs/v14z-3people-from-v13c runs/v14a-3people
python3 run.py --slots 0 --depth 0 --keep last-pieces --init runs/v13c-names-values-more/translator.pt --seed 3 --receiver-dtype bfloat16 --out runs/v15a-last-pieces
python3 sort_answers.py runs/v15a-last-pieces
python3 sort_answers.py --saved runs/v12a-values     # sort answers.json again without the models

# two-way exchange: can Qwen answer, then the ask translator's alignment, then the exchange (v16)
python3 answer_probe.py
python3 exchange.py --align-only --steps 1000 --batch 16 --ask-depth 0.67 --out runs/v16-ask-align-0.67
python3 exchange.py --init-ask runs/v16-ask-align-0.67/ask.pt --ask-depth 0.67 --freeze-ask --steps 1500 --seed 4 --out runs/v16a-reply
python3 answer_probe.py --styles demo-space --back 1 2 --layers 16 20 23
python3 exchange.py --style demo-space --init-ask runs/v16-ask-align-0.67/ask.pt --init-reply runs/v16a-reply/reply.pt --ask-depth 0.67 --freeze-ask --steps 1500 --seed 5 --out runs/v16b-reply-space
python3 exchange.py --style demo-space --init-ask runs/v16-ask-align-0.67/ask.pt --init-reply runs/v16b-reply-space/reply.pt --ask-depth 0.67 --ask-lr-scale 0.2 --steps 2000 --seed 6 --out runs/v16c-both
python3 exchange.py --style demo-space --init-ask runs/v16c-both/ask.pt --init-reply runs/v16c-both/reply.pt --ask-depth 0.67 --steps 0 --out runs/v16c-both-step1250   # v16c was cut off at step 1,300

# each side knows part of it (v17): text baselines, alignment on notes and questions, the exchange
python3 split_check.py
python3 exchange.py --task split --style demo-space --align-only --steps 1000 --batch 16 --ask-depth 0.67 --out runs/v17-ask-align
python3 exchange.py --task split --style demo-space --init-ask runs/v17-ask-align/ask.pt --init-reply runs/v16c-both/reply.pt --ask-depth 0.67 --ask-lr-scale 0.3 --steps 2000 --seed 7 --out runs/v17a-split
python3 split_parts.py runs/v17a-split               # which part of the query says who

# two rounds (v18): text baselines, the two-round exchange, and one round on the same task for comparison
python3 chain_check.py
python3 chain_check.py --who                         # round 1 alone in words, three ways
python3 rounds.py --init-ask runs/v17a-split/ask.pt --init-reply runs/v17a-split/reply.pt --steps 2000 --seed 8 --out runs/v18a-rounds
python3 rounds.py --stage who --init-ask runs/v17a-split/ask.pt --init-reply runs/v17a-split/reply.pt --steps 2000 --seed 8 --out runs/v18c-who
python3 rounds.py --freeze-round2 --init-ask1 runs/v18c-who/ask.pt --init-reply1 runs/v18c-who/reply1.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 2000 --seed 8 --out runs/v18d-frozen2

# the fact instead of the job (v18e): text baselines, the untrained exchange, then align r1 to the name's first piece
python3 chain_check.py --task fact
python3 rounds.py --task fact --freeze-round2 --init-ask1 runs/v17a-split/ask.pt --init-reply1 runs/v18c-who/reply1.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 0 --seed 9 --out runs/v18e-fact-start
python3 rounds.py --task fact --stage align1 --init-ask1 runs/v17-ask-align/ask.pt --init-reply1 runs/v17a-split/reply.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 1000 --batch 16 --seed 9 --out runs/v18e-fact-align
python3 rounds.py --task fact --freeze-round2 --align1-weight 1 --init-ask1 runs/v18e-fact-align/ask.pt --init-reply1 runs/v18e-fact-align/reply1.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 2000 --seed 10 --out runs/v18f-fact-rounds
# v18f without the anchor (v18h)
python3 rounds.py --task fact --freeze-round2 --init-ask1 runs/v17-ask-align/ask.pt --init-reply1 runs/v17a-split/reply.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 2000 --seed 10 --out runs/v18h-fact-no-anchor
# the same task in one round, same budget (v18g)
python3 exchange.py --task fact --style demo-space --init-ask runs/v17-ask-align/ask.pt --init-reply runs/v17a-split/reply.pt --ask-depth 0.67 --ask-lr-scale 0.3 --steps 2000 --seed 10 --out runs/v18g-fact-one-round
# the job chains again, with the anchor: point r1 at the name (v18i), two rounds (v18j), one round, same budget (v18b)
python3 rounds.py --task job --stage align1 --init-ask1 runs/v17-ask-align/ask.pt --init-reply1 runs/v17a-split/reply.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 1000 --batch 16 --seed 9 --out runs/v18i-job-align
python3 rounds.py --task job --freeze-round2 --align1-weight 1 --init-ask1 runs/v18i-job-align/ask.pt --init-reply1 runs/v18i-job-align/reply1.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 2000 --seed 10 --out runs/v18j-job-rounds
python3 exchange.py --task chain --style demo-space --init-ask runs/v17-ask-align/ask.pt --init-reply runs/v17a-split/reply.pt --ask-depth 0.67 --ask-lr-scale 0.3 --steps 2000 --seed 10 --out runs/v18b-one-round

# three people and a boss (v19): words baselines, three rounds (round 3 frozen), one round
python3 chain_check.py --task boss                   # add --three for the three-round lines alone
python3 rounds.py --task boss3 --align1-weight 1 --init-ask1 runs/v18f-fact-rounds/ask.pt --init-reply1 runs/v18f-fact-rounds/reply1.pt --init-askb runs/v17a-split/ask.pt --init-replyb runs/v18f-fact-rounds/reply1.pt --init-ask2 runs/v17a-split/ask.pt --init-reply2 runs/v17a-split/reply.pt --steps 2000 --seed 11 --out runs/v19a-boss3-rounds
python3 exchange.py --task boss --style demo-space --init-ask runs/v17a-split/ask.pt --init-reply runs/v17a-split/reply.pt --ask-depth 0.67 --ask-lr-scale 0.3 --steps 3000 --seed 11 --out runs/v19b-boss-one-round

python3 run.py                                       # 16 message vectors (the v1-v4 setup)
python3 run.py --slots 0 --receiver-dtype bfloat16 --distill 1    # per token, distilled (v6)
python3 run.py --steps 30 --eval-every 15 --eval-n 8 --out runs/smoke   # quick check

# Vektor 2: every model job through the GPU queue (one at a time, memory capped)
python3 gpu_lock.py --slots 1
# learning alone, then meeting (h1c; h1a: no --align-steps, no --recon-frac; h1b: no --recon-frac)
python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs 'S>S' 'Q>Q' --align-steps 300 --recon-frac 0.25 --steps 3000 --seed 22 --out runs/h1c-independent-recon
# LFM2 joins: by talking (n1), by reading alongside Qwen (n2)
python3 gpu_lock.py -- python3 -u hub.py --models Q S L --init-hub runs/h1c-independent-recon --learn WL RL --pairs 'L>S' 'Q>L' --align-steps 300 --recon-frac 0.25 --steps 2500 --eval-every 700 --seed 30 --eval-pairs 'Q>S' 'S>Q' 'L>S' 'Q>L' 'L>Q' 'S>L' 'L>L' --out runs/n1-lfm2-converse
python3 gpu_lock.py -- python3 -u hub.py --models Q S L --init-hub runs/h1c-independent-recon --ws-init rosetta --rosetta-new L --rosetta-ref Q --rosetta-cards 3000 --learn RL --pairs 'Q>L' --align-steps 300 --recon-frac 0.25 --steps 2000 --eval-every 700 --seed 31 --eval-pairs 'Q>S' 'S>Q' 'L>S' 'Q>L' 'L>Q' 'S>L' 'L>L' --out runs/n2-lfm2-rosetta
# n1b: n1's command with --clip per-map --out runs/n1b-lfm2-converse-permap
# meeting without a shared card: noisy hearing (h1d), the shape of Qwen's codes (h1e); trained together (h3)
python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs 'S>S' 'Q>Q' --align-steps 300 --recon-frac 0.25 --steps 3000 --seed 22 --code-noise 0.5 --out runs/h1d-accent-noise
python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs 'S>S' 'Q>Q' --align-steps 300 --recon-frac 0.25 --steps 3000 --seed 22 --match-codes 1.0 --out runs/h1e-code-shape
python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs 'S>S' 'Q>Q' --align-steps 300 --recon-frac 0.25 --steps 4500 --seed 22 --code-noise 0.5 --match-codes 1.0 --match-ref Q --clip per-map --eval-every 750 --out runs/h1f-noise-shape-permap
python3 gpu_lock.py -- python3 -u hub.py --init-hub runs/h1f-noise-shape-permap --learn WS RQ --pairs 'S>S' 'Q>Q' --align-steps 0 --recon-frac 0.25 --steps 4500 --seed 24 --code-noise 0.5 --match-codes 1.0 --match-ref Q --clip per-map --eval-every 750 --out runs/h1g-continue-h1f
python3 gpu_lock.py -- python3 -u hub.py --learn WS RQ --pairs 'S>S' 'Q>Q' 'S>Q' --align-steps 300 --recon-frac 0.25 --steps 3000 --seed 23 --out runs/h3-joint-recon
# how many shared cards (h2), practice after meeting (h4), the round table (t1)
python3 gpu_lock.py -- python3 -u hub.py --init-hub runs/h1c-independent-recon --rosetta-curve 10,30,100,300,1000,3000 --eval-pairs 'S>Q' 'S>S' --seed 22 --out runs/h2-rosetta-curve
python3 gpu_lock.py -- python3 -u hub.py --init-hub runs/h1c-independent-recon --learn RQ --pairs 'S>Q' --recon-frac 0.25 --steps 400 --warmup 10 --lr 2e-4 --eval-every 50 --eval-pairs 'S>Q' 'Q>Q' --seed 25 --out runs/h4-adapt-after-meeting
python3 gpu_lock.py -- python3 -u hub.py --models Q S L --init-hub runs/n2-lfm2-rosetta --ws-init rosetta --rosetta-new S --rosetta-ref Q --rosetta-cards 3000 --steps 0 --seed 40 --eval-pairs 'Q>Q' 'Q>S' 'Q>L' 'S>Q' 'S>S' 'S>L' 'L>Q' 'L>S' 'L>L' --out runs/t1-round-table
# the frozen round table on cards it never saw, and messages passed on through a second model
python3 gpu_lock.py -- python3 -u hub_probe.py --out runs/probe-t1
# a reader trained to leave the reading trace (rs1), then relay through it
python3 gpu_lock.py -- python3 -u hub.py --models Q S L --init-hub runs/t1-round-table --learn RS --pairs 'Q>S' --align-steps 0 --recon-frac 0.25 --steps 1500 --warmup 50 --lr 3e-4 --state-match 1.0 --eval-every 500 --eval-pairs 'Q>S' 'L>S' 'S>S' --seed 50 --out runs/rs1-relay-reader-S
python3 gpu_lock.py -- python3 -u hub_probe.py --hub runs/rs1-relay-reader-S --tests base relay --chains 'Q>S>L' 'Q>S>Q' 'L>S>Q' 'L>S>L' --out runs/probe-rs1
# an open vocabulary: thousands of real words, a fifth held out (reads downloaded word lists, hence -I)
python3 gpu_lock.py -- python3 -I -u open_hub.py --out runs/o1-open-vocab
# the same, one code per word spelled by the receiver in 4 of its own pieces (o2)
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --out runs/o2-spelled
# o2's final evaluation again, from its saved maps (the first ran out of GPU memory)
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --eval-only --out runs/o2-spelled
# o3: from o2, the writer also reads the token embeddings, plus the spelling drill
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --init-spell runs/o2-spelled/spell.pt --form-layer 0 --drill 16 --align-steps 1500 --steps 1000 --eval-every 250 --out runs/o3-form-drill
# o4: o3's changes plus half the answer training on drill strings (o3 ran out of GPU memory)
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --init-spell runs/o2-spelled/spell.pt --form-layer 0 --drill 16 --drill-micro 4 --drill-answers 0.5 --align-steps 750 --steps 1200 --eval-every 250 --out runs/o4-spell-copy
# o4b: o4's answer training from its saved spelling phase; the final evaluation in a fresh process
python3 gpu_lock.py -- sh -c "python3 -I -u open_hub.py --spell 4 --init-spell runs/o4-spell-copy/spell.pt --form-layer 0 --drill 0 --drill-answers 0.5 --align-steps 0 --steps 1200 --eval-every 250 --skip-eval --out runs/o4b-copy > runs/o4b-copy.log 2>&1 && python3 -I -u open_hub.py --spell 4 --eval-only --out runs/o4b-copy > runs/o4b-copy-eval.log 2>&1"
# o4c: the receiver reads the exact pieces of the spelling (snapped) in answer training
python3 gpu_lock.py -- sh -c "python3 -I -u open_hub.py --spell 4 --init-spell runs/o4-spell-copy/spell.pt --form-layer 0 --drill 0 --drill-answers 0.5 --snap-train --pad-to 32 --lr 2.5e-4 --align-steps 0 --steps 1200 --eval-every 250 --skip-eval --out runs/o4c-snap-copy > runs/o4c-snap-copy.log 2>&1 && python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --out runs/o4c-snap-copy > runs/o4c-snap-copy-eval.log 2>&1"
# o5: o4c with each name followed by its own values (binding by word order)
python3 gpu_lock.py -- sh -c "python3 -I -u open_hub.py --spell 4 --init-spell runs/o4c-snap-copy/spell.pt --form-layer 0 --order grouped --drill 0 --drill-answers 0.5 --snap-train --pad-to 32 --lr 2.5e-4 --align-steps 0 --steps 1200 --eval-every 250 --skip-eval --out runs/o5-grouped > runs/o5-grouped.log 2>&1 && python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --out runs/o5-grouped > runs/o5-grouped-eval.log 2>&1"
# what spelling costs: o5 with every spelled slot made right
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --oracle-spell --out runs/o5-grouped
# the separate speller, and o5 with it
python3 gpu_lock.py -- python3 -I -u speller.py --out runs/sp1-speller
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --speller runs/sp1-speller/speller.pt --out runs/o5-grouped
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --speller runs/sp1-speller/speller.pt --speller-decode beam-recut --out runs/o5-grouped
# the other way: SmolLM2 -> Qwen (sp2, then o6)
python3 gpu_lock.py -- python3 -I -u speller.py --src S --tgt Q --names 30000 --restrict --out runs/sp2-speller-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --sender S --receiver Q --speller runs/sp2-speller-S-Q/speller.pt --speller-decode beam-recut --speller-readout latin --order grouped --drill-answers 0.5 --pad-to 32 --align-steps 0 --steps 2500 --eval-every 250 --skip-eval --out runs/o6-reverse-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --out runs/o6-reverse-S-Q
# spelling left to right, then a blank to stop (sp4, sp5); o6 evaluated with sp4
python3 gpu_lock.py -- python3 -I -u speller.py --src S --tgt Q --names 30000 --restrict --align left --out runs/sp4-speller-S-Q-left
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --speller runs/sp4-speller-S-Q-left/speller.pt --speller-decode beam-recut --speller-readout latin --out runs/o6-reverse-S-Q
python3 -I -u speller.py --out runs/sp4-speller-S-Q-left --metrics-only   # its final checks again (they ran out of GPU memory)
python3 -I speller_boost.py . runs/sp4-speller-S-Q-left/speller.pt 0 1 2 3 5
python3 -I speller_rerank.py . runs/sp4-speller-S-Q-left/speller.pt runs/sp1-speller/speller.pt 4 0 0.25 0.5 1 2
python3 gpu_lock.py -- python3 -I -u speller.py --src Q --tgt S --names 30000 --restrict --align left --out runs/sp5-speller-Q-S-left
# reading past a misspelling: o6 with a fifth of the words given a near miss in training (o8)
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --sender S --receiver Q --speller runs/sp2-speller-S-Q/speller.pt --speller-decode beam-recut --speller-readout latin --order grouped --drill-answers 0.5 --pad-to 32 --align-steps 0 --steps 2500 --eval-every 250 --skip-eval --spell-noise 0.2 --out runs/o8-noise-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --out runs/o8-noise-S-Q
# what the meaning slots carry alone: every spelled slot left blank (metrics-blank.json)
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --blank-spelling --out runs/o6-reverse-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --blank-spelling --out runs/o8-noise-S-Q
# a shared lexicon: half the known values sent as their meaning slot alone, from o6 (o9); then every known value as one vector
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --sender S --receiver Q --speller runs/sp2-speller-S-Q/speller.pt --speller-decode beam-recut --speller-readout latin --order grouped --drill-answers 0.5 --pad-to 32 --align-steps 0 --skip-eval --init-spell runs/o6-reverse-S-Q/spell.pt --spell-drop 0.5 --steps 2500 --eval-every 250 --out runs/o9-lexicon-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --out runs/o9-lexicon-S-Q
python3 gpu_lock.py -- python3 -I -u open_hub.py --spell 4 --pad-to 32 --eval-only --short-known --out runs/o9-lexicon-S-Q
python3 gpu_lock.py -- python3 -I -u cram.py --out runs/cram-b --configs recon:1,qa:1,both:1,qa:10 --cards 8 --steps 500 --lr 0.3
python3 gpu_lock.py -- python3 -I -u zip.py --out runs/zip-k8 --k 8 --steps 2000 --batch 16 --qa-per-card 4
python3 -I -u probe_cram.py --run runs/cram-b --configs qa:1,both:1,qa:10 --device cpu --dtype float32
python3 gpu_lock.py -- python3 -I -u open_hub.py --out runs/o7-speller-Q-S --spell 4 --pad-to 32 --eval-only --reworded
python3 gpu_lock.py -- python3 -I -u open_hub.py --out runs/o6-reverse-S-Q --spell 4 --pad-to 32 --eval-only --reworded
python3 gpu_lock.py -- python3 -I -u zip.py --out runs/zip-k8 --eval-only
python3 gpu_lock.py -- python3 -I -u cram.py --out runs/cram-c --configs many:1,many:10,state:1,state:10 --cards 8 --steps 500 --lr 0.3
python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-a --ks 8 --steps 600
python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-b --ks 8 --lora 16 --steps 800 --micro 2 --no-baselines
python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-b --ks 8 --eval-only
python3 gpu_lock.py -- python3 -I -u bridge.py --out runs/bridge-a --init runs/pack-b --k 8 --steps 1000
python3 gpu_lock.py -- python3 -I -u bridge.py --out runs/bridge-b --init runs/pack-b --k 8 --steps 1000 --anchor --lr 5e-4 --clip 1
python3 -I lexicon.py --out runs/lexicon-a
python3 -I stitch.py --out runs/stitch-b --cpu --fit-values drill --fit-cards 1000 --conds stitched
python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-c --ks 8 --lora 16 --init runs/pack-b --reverse --steps 1000 --micro 2 --lr 0.02 --lora-lr 3e-4 --no-baselines
python3 gpu_lock.py -- python3 -I -u pack.py --out runs/pack-c --ks 8 --eval-only --reverse
python3 -I stitch.py --out runs/stitch-c --cpu --maps runs/stitch-b/maps.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I stitch.py --out runs/stitch-ss --cpu --sender S --receiver S --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I handoff.py --out runs/handoff-a --cpu
python3 -I stitch.py --out runs/stitch-d --cpu --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 gpu_lock.py -- python3 -I -u bridge.py --out runs/bridge-c --init runs/pack-b --k 8 --steps 1000 --stitch runs/stitch-c/maps-trained.pt --lr 1e-4 --clip 1
python3 -I pivot.py --out runs/pivot-a --cpu --sender L --train-steps 300 --maps runs/stitch-d/maps-trained.pt
python3 -I stitch.py --out runs/stitch-sq --cpu --sender S --receiver Q --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1
python3 -I stitch.py --out runs/stitch-sq-eval --cpu --sender S --receiver Q --positions sender --maps runs/stitch-sq/maps-trained.pt --conds "text Q,own Q,stitched,other card"   # renamed stitch-sq-textq
python3 -I stitch.py --out runs/stitch-sq-eval --cpu --sender S --receiver Q --positions sender --maps runs/stitch-sq/maps-trained.pt --conds "stitched,other card"
python3 -I pivot.py --out runs/drift-fit --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer.pt --conds-q "" --conds-s ""
python3 -I pivot.py --out runs/drift-trained --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer-trained.pt --conds-q "" --conds-s ""
python3 -I pivot.py --out runs/fit-to-s --cpu --sender L --maps runs/stitch-d/maps-trained.pt --writer runs/pivot-a/writer.pt --conds-q "" --conds-s "written to S,noisy Q via maps"
python3 -I pivot.py --out runs/pivot-b --cpu --sender L --positions pivot --train-steps 300 --maps runs/stitch-d/maps-trained.pt --conds-q "written to Q,other card" --conds-s "written to S"
python3 -I stitch.py --out runs/stitch-dn --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.16 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dn --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I stitch.py --out runs/stitch-dc --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dc --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dc/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I stitch.py --out runs/stitch-dn4 --cpu --positions sender --maps runs/stitch-d/maps-trained.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.4 --conds "stitched"
python3 -I pivot.py --out runs/pivot-b-dn4 --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn4/maps-trained.pt --conds-q "" --conds-s "written to S,noisy Q via maps" --noise 0.162
python3 -I pivot.py --out runs/pivot-c --cpu --sender L --positions pivot --train-steps 300 --state-weight 5 --maps runs/stitch-dn/maps-trained.pt --conds-q "written to Q,other card" --conds-s "written to S"
python3 -I pivot.py --out runs/view-b --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "error inside Qwen's view,error outside Qwen's view"
python3 -I pivot.py --out runs/view-fit --cpu --sender L --positions pivot --writer runs/pivot-b/writer.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "" --conds-s "written to S,error inside Qwen's view,error outside Qwen's view"
python3 -I stitch.py --out runs/stitch-qq --cpu --sender Q --receiver Q --positions sender --fit-values drill --fit-cards 1000 --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --noise 0.16 --conds "stitched"
python3 -I pivot.py --out runs/self-fit --cpu --sender L --positions pivot --writer runs/pivot-b/writer.pt --self-maps runs/stitch-qq/maps-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "written to Q,written to Q via maps,own Q via maps" --conds-s ""
python3 -I pivot.py --out runs/self-b --cpu --sender L --positions pivot --writer runs/pivot-b/writer-trained.pt --self-maps runs/stitch-qq/maps-trained.pt --maps runs/stitch-dn/maps-trained.pt --conds-q "written to Q via maps" --conds-s ""

# real text (SQuAD 2.0's train-v2.0.json and dev-v2.0.json in data/squad)
python3 -I real.py --out runs/real-a --maps runs/stitch-dc/maps-trained.pt,runs/stitch-dn/maps-trained.pt
python3 -I real.py --out runs/real-sq-fit --sender S --receiver Q --fit 1500 --train-steps 1000 --routes "none,text,text sender,note,memory,other" --float32
python3 -I real.py --out runs/real-qs --fit 1500 --train-steps 1000 --routes none,text,memory,other --cpu
python3 -I real.py --out runs/real-sq-200 --sender S --receiver Q --maps runs/real-sq-fit/maps.pt --train-steps 1000 --micro 1 --float32
python3 -I real.py --out runs/real-qq --receiver Q --fit 1500 --train-steps 1000 --micro 1 --routes memory --float32
python3 -I real.py --out runs/real-ss --sender S --fit 1500 --train-steps 1000 --routes memory --cpu
python3 -I real.py --out runs/real-sq --sender S --receiver Q --maps runs/real-sq-200/maps-trained.pt --train-steps 800 --micro 1 --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq --sender L --receiver Q --fit 1500 --train-steps 1000 --micro 1 --routes "text sender,memory,other" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq-eval --sender L --receiver Q --maps runs/real-lq/maps-trained.pt --routes memory,other,sibling --float32 --sender-bf16
python3 -I vote.py --out runs/vote-prompts-Q2 --team Q --try-prompts chat,chat3
python3 -I vote.py --out runs/vote-prompts-L --team L --try-prompts one,three,chat,chat3
python3 -I vote.py --out runs/vote-prompts-S --team S --try-prompts one,three,chat,chat3
python3 -I vote.py --out runs/vote-one-q --team Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules "" --prompt Q=three,S=three,L=three --split test
python3 -I vote.py --out runs/vote-mixed --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean,evidence,effect --prompt Q=three,S=three,L=three --split test
python3 -I vote.py --out runs/vote-same --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean,evidence,effect --prompt Q=three,S=three,L=three --split test --topic same
python3 -I vote.py --out runs/vote-ten --team QQQQQQQQQQ --all Q --memory Q:Q:runs/real-qq/maps-trained.pt --rules trust:1:0,mean --prompt Q=three,S=three,L=three --split test --topic same --batch 2
python3 -I two.py --out runs/two-prompts-Q --team QQ --try-prompts plain,chat --batch 10 --fact-bytes 240
python3 -I two.py --out runs/two-prompts-L --team LL --try-prompts plain,chat --batch 10 --fact-bytes 240
python3 -I two.py --out runs/two-ql --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,evidence,trust:1:0 --style Q=chat,S=chat,L=chat --split test --kinds bridge --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-qq --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,evidence,effect,trust:0:0,trust:1:0 --style Q=chat,S=chat,L=chat --split test --kinds bridge --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-people-qq --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq/maps-trained.pt --rules mean,trust:0:0,evidence,effect --fact-rules mean --style Q=chat,S=chat,L=chat --split test --data people --batch 5
python3 -I two.py --out runs/two-people-ql --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean,trust:0:0,evidence,effect --fact-rules mean --style Q=chat,S=chat,L=chat --split test --data people --batch 5
python3 -I two.py --out runs/two-ql-facts --memory Q:Q:runs/real-qq/maps-trained.pt --rules mean --fact-rules mean --style Q=chat,S=chat,L=chat --split test --kinds bridge --n 150 --batch 3
python3 -I two.py --out runs/two-people-one --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/two-people-one-s2 --team QQ --memory S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I real.py --out runs/real-qq2 --receiver Q --maps runs/real-qq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --routes memory --cpu
python3 -I real.py --out runs/real-sq2 --sender S --receiver Q --maps runs/real-sq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq2 --sender L --receiver Q --maps runs/real-lq/maps-trained.pt --train-steps 1000 --lr 5e-05 --mix 4,2,2 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I two.py --out runs/people-one-exact --team QQ --all SL --memory Q:Q:runs/real-qq/maps.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-one-qq2 --team QQ --all SL --memory Q:Q:runs/real-qq2/maps-so-far.pt,S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-one-count --team QQ --memory Q:Q:runs/real-qq/maps.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --batch 5 --fact-bytes 0
python3 -I two.py --out runs/people-two-plan --team QQ --memory Q:Q:runs/real-qq/maps.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --plan --batch 5 --fact-bytes 0
python3 -I two.py --out runs/hotpot-plan --team QQ --memory Q:Q:runs/real-qq/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --kinds bridge --plan --batch 4 --fact-bytes 0
python3 -I vote.py --out runs/vote-ten-team --team SLSLSLSLSL --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --prompt Q=three,S=three,L=three --split test --rotations 2 --topic same --batch 2
python3 -I vote.py --out runs/vote-level --team SLSLSLSLSL --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --prompt Q=three,S=three,L=three --rotations 2 --topic same --groups 20 --batch 2
python3 -I real.py --out runs/real-sq3-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5 --routes "" --cpu
python3 -I real.py --out runs/real-lq3-fit --sender L --receiver Q --fit 1000 --wide 1,near-5,near,near+5 --fit-abstracts 1000 --routes "" --cpu
python3 -I real.py --out runs/real-sq3 --sender S --receiver Q --maps runs/real-sq3-fit/maps.pt --train-steps 1000 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq3 --sender L --receiver Q --maps runs/real-lq3-fit/maps.pt --train-steps 1000 --mix 4,0,0,4 --micro 1 --routes memory,sibling --cpu
python3 -I real.py --out runs/real-sq5 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --train-steps 1000 --mix 4,0,0,4 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I review.py --out runs/review-practice --folder data/practice --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --level S=-10.5,L=-29.7
python3 -I review.py --out runs/review-practice-whole --folder data/practice --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --level S=-10.5,L=-29.7 --chars 4000 --routes texts,memories
python3 -I review.py --out runs/review-practice-s --folder data/practice --team S --memory S:Q:runs/real-sq2/maps-trained.pt --routes memories
python3 -I review.py --out runs/review-practice-s-whole --folder data/practice --team S --memory S:Q:runs/real-sq2/maps-trained.pt --chars 4000 --routes memories
python3 -I two.py --out runs/people-two-final --team QQ --memory Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --n 400 --plan --batch 5 --fact-bytes 0 --seed 1
python3 -I two.py --out runs/people-one-final --team QQ --all SL --memory Q:Q:runs/real-qq2/maps-trained.pt,S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --rules mean --style Q=chat,S=chat,L=chat --split test --data people --steps 1 --n 400 --batch 5 --fact-bytes 0 --seed 1
python3 -I review.py --out runs/review-practice-sq3 --folder data/practice --team S --memory S:Q:runs/real-sq3/maps-trained.pt --chars 4000 --routes memories
python3 -I review.py --out runs/review-practice-sq5 --folder data/practice --team S --memory S:Q:runs/real-sq5/maps-trained.pt --chars 4000 --routes memories
python3 -I vote.py --out runs/both-read --team S --memory S:Q:runs/real-sq2/maps-trained.pt,L:Q:runs/real-lq2/maps-trained.pt --only-memory --together mean,product,trust:1:0 --prompt Q=three,S=three,L=three --split test
python3 -I real.py --out runs/numbers-sq --sender S --receiver Q --maps runs/real-sq2/maps-trained.pt,runs/real-sq3/maps-trained.pt,runs/real-sq5/maps-trained.pt --test-on numbers --routes none,text,memory --test 150 --float32 --sender-bf16
python3 -I real.py --out runs/echo-start-sq3 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --train-steps 3 --lr 1e-06 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --eval-every 3 --routes "" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/echo-start-sq5 --sender S --receiver Q --maps runs/real-sq5/maps-trained.pt --train-steps 3 --lr 1e-06 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --eval-every 3 --routes "" --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-sq6-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear,wnear+5 --routes "" --float32
python3 -I real.py --out runs/real-sq6 --sender S --receiver Q --maps runs/real-sq3/maps-trained.pt --graft runs/real-sq6-fit/maps.pt,runs/real-sq3-fit/maps.pt --train-steps 1000 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-lq6-fit --sender L --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear --cuts reader --fit-abstracts 500 --routes "" --cpu
python3 -I real.py --out runs/real-lq6 --sender L --receiver Q --maps runs/real-lq3/maps-trained.pt --cuts reader --graft runs/real-lq6-fit/maps.pt,runs/real-lq3-fit/maps.pt --train-steps 1000 --mix 4 --echo data/asks/abstracts-a.pt:4 --echo-watch data/asks/abstracts-watch.pt --micro 1 --routes memory,sibling --cpu
# after 22 December, 17:00 (the runs on rented cards: one line each in jobs/*.txt, started with `modal run --detach cloud.py --jobs jobs/<file>.txt`)
python3 -I asks.py --kind abstracts --texts 640 --out data/asks/abstracts-a.pt
python3 -I asks.py --kind abstracts --texts 32 --held-out --out data/asks/abstracts-watch.pt
python3 -I wordless.py --out runs/wordless
python3 -I teach.py --out runs/teach-matrix --what matrix --k 4 --steps 600 --lr 3e-4   # teach-matrix-slow: --lr 1e-4
python3 -I teach.py --out runs/teach-steps --what steps --k 4 --steps 600 --lr 0.03     # teach-steps-slow: --lr 0.01
python3 -I bend.py --out runs/bend
python3 -I real.py --out runs/real-shallow-fit --sender S --receiver Q --fit 1500 --wide 0,1,w1 --routes "" --float32
python3 -I real.py --out runs/real-shallow --sender S --receiver Q --maps runs/real-shallow-fit/maps.pt --train-steps 1000 --micro 1 --routes memory,sibling --float32 --sender-bf16 --free-every 1
python3 -I real.py --out runs/real-sq7-fit --sender S --receiver Q --fit 1500 --wide 1,near-5,near,near+5,wnear,wnear+5,book --routes "" --float32
python3 -I soup.py --runs runs/calm-book-0,runs/calm-book-1,runs/long-book-fast --out runs/soup-book
python3 -I real.py --out runs/covid-test --sender S --receiver Q --maps runs/soup-book/maps-trained.pt,runs/real-sq6/maps-trained.pt --test-on covid-test --test 300 --per 99 --routes memory,text --float32 --sender-bf16
python3 -I review.py --out runs/review-practice-final --folder data/practice --team S --memory S:Q:runs/soup-book/maps-trained.pt --chars 4000
python3 -I review.py --out runs/review-agents --folder data/agents --team S --memory S:Q:runs/soup-book/maps-trained.pt --chars 4000
python3 -I point.py --run runs/review-agents
python3 -I page.py --folder data/agents --memories runs/review-agents --out page/agents.html
# 23 December, from 03:30. review.py chose the old way until 06:20: add --letters 0 to the review commands above for the same numbers
python3 -I real.py --out runs/length-4 --float32 --sender-bf16 --sender S --receiver Q --maps runs/soup-book/maps-trained.pt --routes memory,text --join 4   # length-1, length-2: --join 1, 2
python3 -I late.py --out runs/late-4 --memory S:Q:runs/soup-book/maps-trained.pt --join 4
python3 -I review.py --out runs/pieces-practice-small-early --folder data/practice --chars 800 --routes memories,texts --team S --memory S:Q:runs/soup-book/maps-trained.pt
#   pieces-covid-small-whole, -early: --folder data/covid/dev --chars 4000, 800; pieces-covidtest-small: data/covid/test, 800; pieces-agents-small: data/agents, 800
python3 -I library.py --out runs/library-small-test --memory S:Q:runs/soup-book/maps-trained.pt --folder data/covid/test --ways memories,texts,keywords,BM25,found,quick,MiniLM,bge,Qwen3
# the ten papers in full (the big Qwen in half precision on the Mac)
python3 -I data/papers/make.py
sh jobs/papers-mac.sh        # library-papers-small, library-papers-big: frozen before the exam existed, run with the library.py of commit 016fe69
sh jobs/papers-more-mac.sh   # afterwards: searches that hand on 30 or 100 passages; word search for the big reader's shelves of sixty papers
python3 -I shelf_page.py --runs small=runs/library-papers-small+runs/library-papers-small-more,big=runs/library-papers-big+runs/library-papers-big-more --graded data/papers/by-meaning.json --out page/papers.html
# 24 December: a thought as a stream (on the Mac)
python3 -I sound.py --out runs/sound-tracks --tracks 6144,1024,512,256,128,64,32,16 --test 48
python3 -I stream.py --out runs/stream --test 48
sh jobs/protocol-mac.sh        # the learned protocol, its tests, pulses, frames (needs the exam: asks.py --kind squad / abstracts, see jobs/)
sh jobs/protocol-more-mac.sh   # the ten papers over the learned line, gentler frames and their control
python3 -I coarse.py --line runs/protocol/line.pt --out runs/protocol-coarse
python3 -I voice.py --line runs/protocol/line.pt:128
python3 -I thought_page.py --line runs/protocol/line.pt:256 --out page/thought-page.html
```

Run everything with `HF_HUB_OFFLINE=1` once both models are downloaded. Each run writes
`config.json`, `log.jsonl`, `translator.pt`, `metrics.json` and `samples.json` to its folder under
`runs/`; the runs here also keep their console output in `stdout.txt`. `probe.py` adds `probe.json`
(and here `probe.txt`, its console output). `exchange.py` writes `ask.pt` and `reply.pt` in place of
`translator.pt`, and `answers.json` with every condition's answer to each question; its runs keep
their console output in `runs/<run>.log`. `rounds.py` writes `ask.pt` (round 1's), `reply1.pt`,
`reply2.pt`, `ask2.pt` when round 2 has its own, and the same `answers.json` and `runs/<run>.log`. `hub.py`
writes `hub.pt` (every model's writer and reader), `metrics.json`, `answers.json` and its log;
`hub_probe.py` writes `metrics.json` (one entry per test) and `answers-<test>.json`; `open_hub.py`
writes `hub.pt` (with `--spell`, `spell.pt`), `vocab.json` (its training and held-out words), `metrics.json`, `answers.json` and
`log.jsonl`. `open_hub.py` needs three downloaded word lists in `data/`: `geonames/cities15000.txt`
(GeoNames, CC BY 4.0), `xkcd/rgb.txt` (the xkcd color survey, CC0) and
`words/google-10000-english-no-swears.txt` (first20hours/google-10000-english).

## Notes

- The machine is a Mac mini (M4, 16 GB). Runs in jobs/*.txt ran on rented cards (Modal: A10, some A100), where PyTorch counts time differently: only times from the Mac are quoted.
- The sender runs in bfloat16, the receiver in float32 by default. The per-token runs use a
  bfloat16 receiver to halve the step time, which costs little gradient accuracy there (see v4).
- Losses from v6 on are averaged per example and are not comparable to the token-averaged losses
  of v1-v5. Accuracies are comparable: same 300 held-out cards throughout.
- Steps with a non-finite gradient are skipped and counted (`skipped_steps`) as a safety net.
- On the Mac's GPU, PyTorch keeps freed memory cached until a job holds 1.4 times its recommended
  budget (11.8 GiB here). Two hub jobs side by side grew to 13 GB each, swapped, and ran 14 times
  slower for four hours. `gpu_lock.py` now starts every job with `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3`
  (trim above about 3.5 GiB) and `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7` (fail above about 8.3 GiB),
  one job at a time; a hub job then takes 0.55 s per step.
- LFM2 needs its start token (`<|startoftext|>`) in front of every prompt; `hub.py` adds it for LFM2
  only, so Qwen's and SmolLM2's inputs are unchanged.
- `runs/v0` is the first attempt, which hit NaN at step ~200 and is not usable.
- `--init` continues from a checkpoint of the same translator layout (v4 onward).
- In `exchange.py`, Qwen reads the worked example (`DEMO_Q`, more than half of its prompt) once, and
  each prompt continues from its keys and values. Against reading it in every prompt, the states
  agree to a cosine of at least 0.9998 and the answers are the same, and a forward and backward
  pass through Qwen takes 0.46 instead of 0.93 seconds for a batch of 8. v16a to v16c ran without
  it, v17 with it.
- The questions in `exchange.py` and `split_check.py` are held out the same way as in `run.py`
  (`random.Random(10_000)`); `--task split` draws its own cards from that seed, so its 300
  questions are not the card task's. `rounds.py`, `exchange.py` and `chain_check.py` draw the same 300
  questions for `--task fact` (and for the job chains), so their answers compare question by question.

## Ideas to try next

- **Need more of the sender's reading:** answers that need a step the sender works out (the sum of
  two lucky numbers; who shares a city), or a longer text with only a few vectors allowed through.
- **Compress further:** one vector per person or per card. That needs a translator that combines
  states (attention or slots), reading only the 8 states v15 sends, so that it cannot fall back on
  the words.
- **Find the capacity:** more facts per card, until the per-piece channel stops being perfect.
- **More rounds, where one is not enough:** v18 passes a person from one round to the next, but
  when Qwen holds every fact, one round does better (v18g). A second round should pay when the asker
  has to use the first answer with its own knowledge before it can ask again: notes keyed by name
  ("Draash's partner is Rutoka", three people per card), so that one round would need three steps
  in one reading.
- **Let round 2 learn,** from v18f, now that r1 carries the person. Frozen, round 2 reads one vector
  at best about as well as the name's first piece (81%).
- **Keep the numbers in a question:** the ask translator blurs digits, so asked by a lucky number,
  every version is a coin flip. Align it on questions that hold numbers too, or read SmolLM2 at an
  earlier layer than 21.
- **Take the anchor away once the code exists:** continue v18f with `--align1-weight 0`, to see
  whether r1 stays a name or drifts to something round 2 reads better.
- **Swap the roles:** let Qwen ask and SmolLM2 answer, or both do both, so either side can start.

"""Data for the Vektor training dashboard: dashboard/runs.json, curves.json and queue.json, each
{rows, meta} with this script's own text in meta. Reads the tracked runs' log.jsonl, config.json and
metrics.json, their console logs (runs/<run>.log, for the time to go) and the GPU queue (gpu_lock.py).

    python3 dashboard_data.py
"""
import datetime, json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_lock

RUNS, OUT = HERE / "runs", HERE / "dashboard"
MAX_POINTS = 80   # per training series

# Newest first: (run folder, what it trains, the metrics.json key of its headline result)
TRACKED = [
    ("big-memory-own", "The same with a memory in the big one's own pieces, longer texts, whole folders and new questions", "right"),
    ("big-memory", "2 January: the really big Qwen (7 billion numbers) never reads. SmolLM2 reads, and the big one takes over what SmolLM2 has in mind. After this practice it gets 76.5% of 404 questions right, when it reads itself 86%, with nothing 12%", "right"),
    ("people-both", "1 January: Qwen and SmolLM2 practise with questions that people wrote, and with both of their steps. After it 64% of 600 such questions end right, before it was 54%", "right"),
    ("people-alone", "The fair rival: the Qwen that does everything by itself gets the same practice. 63% right, before it was 52%. So both have gained as much", "right"),
    ("knows", "SmolLM2 gets to know the whole question, too, as the lone Qwen does. After this practice 34.5% of the 600 questions end right with words and signs (without the question 32.8%), and 31.0% with words alone (24.7%). The question helps the words a lot and the signs hardly: they have most of it in them already", "right"),
    ("alone", "The toughest rival: one Qwen that plans, searches, reads and answers all by itself, step by step. After this practice it gets 36% of the 600 questions right, the two together 33%. Among 21,100 texts it is 22% against 21%. One does at least as well as two", "right"),
    ("one-look-big", "A Qwen three times as big and SmolLM2 practise together", "right"),
    ("converse-big", "A Qwen three times as big learns to ask in the signs that the two small ones have made", "right"),
    ("solo", "The fair rival. Qwen alone has all texts of a question in front of it and practises on 6,000 of them. Before the practice it got 10% of the 600 test questions right, now 29%, the two together 33%. Among 21,100 texts it gets 10%, the two 21%", "right"),
    ("one-look-words", "A thousand steps more, with words and signs side by side. They were not needed: 25% of 600 conversations end right with them and without them", "right"),
    ("one-look", "Both practise whole conversations together. Everything that Qwen says comes from one look, and half of the time it says its whole plan at once, with places left open for the answers that SmolLM2 will find by itself. "
                 "With words and signs from one look a whole plan is right in 25% of 600 new questions, as often as in English (24%), in 0.75 instead of 1.31 seconds. When SmolLM2 takes the answer that it is surest of, it is 33% against 31%", "right"),
    ("converse-2", "Qwen practises to ask better, with 19,000 more questions. Single turns got better, whole conversations did not: 22% right in English (21% before), 15% with names and signs (17%)", "right"),
    ("together-three", "Qwen and SmolLM2 practise three kinds of questions together, 52,000 in eight hours: from 49 to 64% right on questions about Wikipedia, from 41 to 48% on medical ones", "right"),
    ("together-more", "Qwen and SmolLM2 practise their signs together: 63% right on new questions, in English 68%", "right"),
    ("converse", "A whole conversation. Qwen has a question of two to four steps and no texts, SmolLM2 has 21,000 passages and never learns the question. Qwen practises to say what it needs next, as a sentence, by "
                 "pointing at words, or in signs that nobody can read", "right"),
    ("reply", "The one who has the text answers itself: SmolLM2 practises to answer from its own text when it is told only a name and sixteen signs, which are added to its own inner state. 50% right on new questions, with six English words 52%, with the name alone 15%", "right"),
    ("reply-reader", "The strongest rival with text: Qwen practises just as long with both texts in front of it: 70% right with everything sent as text, 74% when a name and 24 bytes that nobody can read look for the text", "right"),
    ("thinker-long", "Qwen learns to think the place where the text that it needs should stand among all others, three hours, with a map of 24,000 texts. With the name that it writes and 24 bytes of this, SmolLM2 finds "
                     "the right text in 91% of new questions (in English, twice as long: 92%)", "right"),
    ("thinker", "The same, a first try of 52 minutes: 93%", "right"),
    ("reads", "SmolLM2 learns to read their signs behind its own texts. It finds the right text one or two points more often, with English words as well", "right"),
    ("rival-messages", "The rival practises, too: a small search model learns from 5,519 short messages in English. 92% before, 92% after", "right"),
    ("rival-bge", "The strongest opponent: a search model for text that learns from the same questions as the thoughts. It draws level: 63% right answers against 62%", "right"),
    ("writer", "Qwen practises to write down the name of what it needs next: from 46 to 86% right on new questions", "right"),
    ("protocol", "SmolLM2 and Qwen learn a protocol of their own: a memory over 64, 128 or 256 parallel tracks instead of 6,144 numbers per text piece, with noise on the line. 70% on Wikipedia "
                 "over 128 tracks (our own choice of 128: 49%, all numbers: 77%)", "memory, trained: right"),
    ("protocol-pulses", "The same with on/off pulses, 512 per text piece, up to 5% of them wrong: 59% on Wikipedia (random pulses: 8%)", "memory, trained: right"),
    ("longer-0", "SmolLM2 to the bigger Qwen, practice on texts of up to 6,500 characters, on a rented GPU. Averaged with a sister run: long texts get better (55 to 63% at eight "
                 "paragraphs), short ones do not. On the review of ten papers 78% right from memory (94% from the texts)", "memory, trained: right"),
    ("big-book-0", "SmolLM2 to the bigger Qwen, second round on a rented GPU: twice the texts, and a dictionary. Averaged with two sister runs: 83% on Wikipedia (from the texts: "
                   "85%), 61% of the experts' questions kept aside (69%)", "memory, trained: right"),
    ("calm-big", "SmolLM2 to a Qwen three times as big (1.5B), on a rented GPU: 80% of the practice review from memory (98% from the texts), 56% of the experts' "
                 "questions (67%)", "memory, trained: right"),
    ("calm-lfm", "LFM2 to Qwen, long training on a rented GPU: 68% on Wikipedia, 43% of the experts' questions", "memory, trained: right"),
    ("calm-book-1", "SmolLM2 to Qwen, long training on a rented GPU: Qwen's own exam on 9,500 study passages, and a dictionary between the two vocabularies. 74% on Wikipedia, "
                    "51% of the experts' questions (from the texts: 78 and 57%). Averaged with two sister runs: 77 and 53%", "memory, trained: right"),
    ("long-shallow", "The control: maps that only see SmolLM2's words, not what it understood. As long a training, but 26% on Wikipedia and 7% of the experts' questions",
     "memory, trained: right"),
    ("real-lq6", "LFM2 to Qwen, Qwen sets its own exam (as in real-sq6). LFM2 now also reads numbers digit by digit, as Qwen writes them",
     "memory, trained: right"),
    ("real-sq6", "SmolLM2 to Qwen, Qwen sets its own exam: it writes questions about 640 study abstracts, and behind the memory it has to "
                 "answer as it does with the text in front of it. Nothing gained on Wikipedia, but people's questions about ten studies went from "
                 "54 to 64% right (from the texts: 84%)", "memory, trained: right"),
    ("real-sq5", "SmolLM2 to Qwen, practice on study abstracts with questions made by rules (how many took part, fill the gap). A dead end: "
                 "94% on such questions, but people's questions about studies went no better", "memory, trained: right"),
    ("real-lq3", "LFM2 to Qwen, wider maps, on Wikipedia paragraphs and study abstracts from the start", "memory, trained: right"),
    ("real-sq3", "SmolLM2 to Qwen, wider maps: each one reads four of SmolLM2's layers at once instead of one, same training as the first "
                 "round", "memory, trained: right"),
    ("real-lq2", "LFM2 to Qwen, second round: real paragraphs, pairs of paragraphs as two memories side by side, and drills on who has "
                 "what (made-up people and studies). 1,000 steps from real-lq's maps at half the learning rate",
     "memory, trained: right"),
    ("real-sq2", "SmolLM2 to Qwen, second round: real paragraphs, pairs of paragraphs as two memories side by side, and drills on who "
                 "has what (made-up people and studies), because Qwen mixed people up when it answered from memories (58% right on "
                 "one-step questions, 92% from the texts). 1,000 steps from real-sq's maps at half the learning rate",
     "memory, trained: right"),
    ("real-qq2", "The fair opponent for the second round: Qwen's OWN memories, same extra training. A first try at the full learning rate "
                 "blew up after 50 steps; now a jump of the loss sends the maps back to their last good state",
     "memory, trained: right"),
    ("real-lq", "Real text: LFM2 reads Wikipedia paragraphs, Qwen answers people's questions about them from LFM2's memory alone: "
                "52.5% right (another article's memory: 5.4%). Scored in real-lq-eval, on articles never used in training",
     "memory, trained: right"),
    ("real-ss", "Real text, the fair opponent for real-qs: SmolLM2 answers from its OWN memory of the paragraph, through maps "
                "with the same training: 80.7%, 20 points more than from Qwen's memory",
     "memory, trained: right"),
    ("real-sq", "Real text: SmolLM2 reads Wikipedia paragraphs, Qwen (the stronger model) answers from SmolLM2's memory alone: 61.4%. "
                "From SmolLM2's written note 51.2%, from the text 77.5%, SmolLM2 answering itself 38.1%. 800 more steps from the "
                "maps of a first run that ran out of memory after 200",
     "memory, trained: right"),
    ("real-qs", "Real text: Qwen reads Wikipedia paragraphs, SmolLM2 answers people's questions about them from Qwen's memory "
                "alone: 60.4% right. From the text itself (untrained): 38.1%; with nothing 5.7%; with another article's memory "
                "4.7%. Scored on articles never used in training",
     "memory, trained: right"),
    ("real-qq", "Real text, the fair opponent for real-sq: Qwen answers from its OWN memory of the paragraph, through maps with "
                "the same training: 83.7% (from the text, untrained: 78 to 79%)",
     "memory, trained: right"),
    ("pivot-c", "pivot-b's writer, trained with a pull toward Qwen's real states (--state-weight 5) as well as Qwen's "
                "answers; SmolLM2 reads through stitch-dn's noise-trained maps. State error 0.145 instead of 0.162, "
                "Qwen 78.7%, SmolLM2 62.1% / 59.8%: no better than pivot-b's writer (62.1% / 59.0%)",
     "written to S, reworded"),
    ("stitch-dn4", "stitch-dn with stronger noise (variance 0.4 instead of 0.16). No step beat the start on held-out "
                   "loss; the step-400 maps are scored. Clean 85.4%; LFM2's writing through them (pivot-b-dn4) 59.0% "
                   "/ 57.4%, below stitch-dn's 62.1% / 59.0%",
     "stitched, reworded"),
    ("stitch-dc","Control for stitch-dn: stitch-d's maps trained the same 400 more steps without noise. Clean 88.3% / "
                  "87.7%, but LFM2's writing stays at 55.9% (stitch-dn's noisy training: 62.1%)",
     "stitched, reworded"),
    ("stitch-dn","SmolLM2's reading maps made tolerant: stitch-d's maps trained 400 more steps on Qwen's states with "
                  "noise (variance 0.16, about the size of LFM2's writing error). Headline: clean score; pivot-b-dn "
                  "scores LFM2's writing through them",
     "stitched, reworded"),
    ("pivot-b","One format for three models, written in the format's own pieces: LFM2 reads the card cut at Qwen's "
                "piece boundaries (\"23\" as \"2\", \"3\") and writes one state per Qwen piece. Headline: SmolLM2's "
                "share (pivot-a: 42.6% / 40.2%)",
     "written to S, reworded"),
    ("stitch-sq","The other direction: SmolLM2's memory read by Qwen, no card text on Qwen's side. 24 maps fitted on "
                  "1,000 drill cards, trained 400 steps on Qwen's answers. Scored in stitch-sq-eval: 81.1% / 78.9% "
                  "(Qwen from the text: 78.1% / 77.7%)",
     "stitched, reworded"),
    ("pivot-a","One format for three models: LFM2 learns to write Qwen's memory of a card (one map per Qwen layer, "
                "fitted on 400 drill cards, then trained 300 steps on Qwen's answers alone). Qwen reads it at 75.0%; "
                "SmolLM2 reads it through stitch-d's maps, never trained with LFM2. Headline: SmolLM2's share",
     "written to S, reworded"),
    ("stitch-d","stitch-c without any text on SmolLM2's side: one position per Qwen piece (SmolLM2's card positions "
                 "hold plain filler pieces whose keys and values are all replaced). Maps fitted in closed form on 1,000 "
                 "drill-word cards, then trained 400 steps on SmolLM2's answers",
     "stitched, reworded"),
    ("bridge-c", "bridge-a's packet bridge, started from stitch-c's trained maps instead of from nothing: Qwen's 8 slot "
                 "states into SmolLM2's keys and values. 1000 steps",
     "bridge 8, reworded"),
    ("stitch-ss", "The control for stitch-c: SmolLM2's OWN memory of the card through maps trained the same way "
                  "(400 steps). How much of stitch-c's gain is the trained reader, not Qwen",
     "stitched, reworded"),
    ("stitch-c", "SmolLM2 reads Qwen's working memory of the whole card: per SmolLM2 layer, one linear map from Qwen's "
                 "residual stream to SmolLM2's keys and values (fitted in closed form, then trained 400 steps on "
                 "SmolLM2's answers). No text reaches SmolLM2's memory",
     "stitched, reworded"),
    ("bridge-b", "bridge-a's bridge carried meaning but not spelling: SmolLM2 got 1% of the answers of two or more pieces "
                 "(all of them new words) right, against 32% for Qwen reading the same packet. bridge-b goes through a "
                 "dictionary between the two vocabularies (one linear map fitted on the 39,237 pieces both share; 91% of "
                 "held-out pieces land on their own piece) into SmolLM2's residual stream, plus a learned low-rank map a "
                 "layer. Scored before training too (the dictionary alone). 1000 steps",
     "bridge 8, reworded"),
    ("pack-c", "pack-b's packet carried both people's facts but not who had which (right 40%, the other person's "
               "41%). pack-c goes on from pack-b with 4 questions a card asked the other way round (\"Who lives in "
               "Hsinchu?\"), so the names must go into the packet too. 1000 steps",
     "pack 8, reworded"),
    ("bridge-a", "Qwen's packet, read by SmolLM2: pack-b's packer (frozen) packs each card into 8 slots; a bridge "
                 "(two linear maps a layer, about 18 million numbers) writes the slots' states into SmolLM2's keys and "
                 "values at 8 positions of every layer, and frozen SmolLM2 answers from them. Only the bridge learns. "
                 "Compare: SmolLM2 reading the card, and the next card's packet",
     "bridge 8, reworded"),
    ("pack-b", "pack-a with a trained packer: the packing Qwen gets its own small adapters (rank 16, in every layer, "
               "8.8 million numbers, acting at the card and the slots only), the reading Qwen stays frozen. 8 slots, 800 steps; "
               "held-out words, own wording and two never trained on",
     "pack 8, reworded"),
    ("pack-a", "Qwen packs a card into K of its own memory positions: K learned vectors (the same for every card) "
               "follow the card, frozen Qwen reads it, and the questions then see only those K positions, in every "
               "layer (a mask hides the card). Only the K vectors learn. K = 8, 1, 32; tested on held-out words, "
               "in the questions' own wording and two never trained on. Compare: text, blind, the card's last K tokens",
     "pack 8, reworded"),
    ("zip-k8", "A trained encoder (24M numbers) writes a whole card as 8 vectors in one pass from Qwen's own token "
               "embeddings of it; frozen Qwen must repeat the card and answer its questions from them. Trained on "
               "training words, tested on held-out words. It collapsed: the same 8 vectors for every card, 0.2% "
               "answers (text 77.9%). Its checks are losses (lower is better)",
     "held-out words, 2 people: answers from vectors"),
    ("cram-c", "Capacity, written for meaning: like cram-b, but each fact is written for six wordings of its "
               "question (many), and also so that Qwen's inner states while answering match its states when it "
               "reads the card (state); 1 and 10 vectors. The test: two other wordings no objective wrote for",
     "state:10: answers from vectors, reworded"),
    ("cram-b", "Capacity: for each of 8 held-out cards, vectors found by gradient descent through frozen Qwen "
               "(no writer). One vector written to answer: all 64 questions right (the card as text: 79.7%), but "
               "the same questions reworded only 9% (ten vectors: 45%): a lookup table keyed by the wording, not "
               "reading. One vector written to be repeated: 3 of 8 cards word for word, but 0% answers from it",
     "qa:1: answers from vectors"),
    ("o9-lexicon-S-Q", "A shared lexicon: o6 continued, with half of the values that are training words (about 10,200, "
                       "numbers included) sent as their meaning slot alone, without their four spelled slots; names "
                       "and new words are always spelled. Can one vector carry a known word? A 2-person card of "
                       "training words is then 18 vectors instead of 50 (72 Qwen tokens as text). No: known words as one "
                       "vector 9% (cities and words 0%), the spelled path unchanged (held-out words, 2/3/4 people "
                       "88.7/88.0/88.0%)",
     "held-out words, 2 people: S>Q"),
    ("o8-noise-S-Q", "o6 again, but a fifth of the words in training get one of the speller's near misses in place "
                     "of its spelling, the answer still the right word: can the reader read past a misspelling "
                     "with the meaning slot? (same cards, same speller as o6). No: held-out words, 2/3/4 people "
                     "89.0/89.7/87.0% (o6 88.7/90.7/89.0), and a misspelled asked word is still never answered "
                     "right", "held-out words, 2 people: S>Q"),
    ("o7-speller-Q-S", "Qwen writes, SmolLM2 reads, trained like o6: the separate speller (sp5) spells every word, "
                       "only the meaning is learned (starts from the round table). Held-out words, 2/3/4 people 93.0/92.0/88.0% "
                       "(o5 with sp1: 88.7/84.3/80.3); SmolLM2 reading the card as text: 56.3%", "held-out words, 2 people: Q>S"),
    ("sp5-speller-Q-S-left", "Qwen's token embeddings to SmolLM2's pieces, names and numbers too, written left to right "
                             "with a stop (checked over every Latin-script SmolLM2 piece)", "held-out cities"),
    ("sp4-speller-S-Q-left", "sp2 again, written left to right with a stop instead of right-aligned (it had to know a "
                             "word's number of pieces before writing the first; most misses were a piece too few or "
                             "too many). Checked over every Latin-script Qwen piece. No better: beam-recut held-out "
                             "cities 92.6%, colors 80.4%, words 97.3% (sp2: 94.6, 76.1, 97.6)", "held-out cities"),
    ("o6-reverse-S-Q", "Open vocabulary the other way: SmolLM2 writes, Qwen reads. A separate speller (sp2) spells "
                       "every word; only the meaning is learned (starts from the round table)",
     "held-out words, 2 people: S>Q"),
    ("sp2-speller-S-Q", "Spelling the other way: SmolLM2's token embeddings to Qwen's pieces, names and numbers too, "
                        "from the two embedding tables alone. Its figures here are with the pieces it trained on; "
                        "allowed every Latin-script Qwen piece (no retraining, beam-recut): held-out cities 94.6%, "
                        "colors 76.1%, words 97.6%", "held-out cities"),
    ("sp1-speller", "Spelling on its own: a small transformer reads Qwen's token embeddings of a word and writes "
                    "SmolLM2's pieces for it, learned from the two embedding tables alone (neither model runs)",
     "held-out cities"),
    ("o5-grouped", "Open vocabulary, spelled: o4c with a word order, each name followed by that person's own "
                   "values, so who has what is carried by position (continues o4c)", "held-out words, 2 people: Q>S"),
    ("o4c-snap-copy", "Open vocabulary, spelled: answer training where SmolLM2 reads the exact pieces each word is "
                      "spelled to, so it can copy them; half the cards carry made-up strings (continues o4)",
     "held-out words, 2 people: Q>S"),
    ("o4b-copy", "Open vocabulary, spelled: o4's answer training restarted. Collapsed at step 230: the answer "
                 "loss on made-up strings pulled the spelling apart; then ran out of GPU memory",
     "held-out words, 2 people: Q>S"),
    ("o4-spell-copy", "Open vocabulary, spelled: o3's spelling input and drill, and half the answer training on "
                      "drill strings (continues o2). Ran out of GPU memory 140 steps into answer training; "
                      "its spelling phase was saved", "held-out words, 2 people: Q>S"),
    ("o3-form-drill", "Open vocabulary, spelled: Qwen's writer also reads how each word is written, and a drill "
                      "on 114,000 extra strings (continues o2). Ran out of GPU memory when answer training began; "
                      "nothing saved", "held-out words, 2 people: Q>S"),
    ("o2-spelled","Open vocabulary: one code per word, which SmolLM2's reader spells out in its own word pieces "
                   "(Qwen writes, SmolLM2 reads)", "held-out words, 2 people: Q>S"),
    ("o1-open-vocab", "Open vocabulary: one vector per word, thousands of words with a fifth held out "
                      "(Qwen writes, SmolLM2 reads)", "held-out words, 2 people: Q>S"),
    ("rs1-relay-reader-S", "Relay: a heard message should leave SmolLM2 in the state that reading the facts would, "
                           "so it can pass them on", "Q>S"),
    ("h1g-continue-h1f", "First contact, trained longer (continues h1f)", "S>Q"),
    ("h1f-noise-shape-permap", "First contact: SmolLM2 and Qwen each learn the code alone; only the codes' shape "
                               "is matched", "S>Q"),
]
# What a queued job is, by its first script (with its sub-command if it has one)
ABOUT = {
    "asks.py": "Qwen writes practice questions about study abstracts and answers them with the text in front of it",
    "real.py": "Real text: one model answers questions about Wikipedia paragraphs from another model's memory of them",
    "vote.py": "The rival: nobody hands anything over. Each model keeps its own source and they write the answer together, "
               "letter by letter",
    "review.py": "A practice review: Qwen answers 50 questions about ten real studies from the memories of the models that read them",
    "teach.py": "Can Qwen think without its language layer? One small matrix between its last vector and its next input learns from made-up people",
    "wordless.py": "The same model at both ends, and thinking without words",
    "bend.py": "Would maps that bend explain more than straight ones?",
    "two.py": "Questions that need two sources, each held by a different model: votes, notes, memories or one reader for both",
    "cram.py": "Capacity: how much of a card 1, 2 or 4 vectors can carry into Qwen, written by gradient descent "
               "through Qwen itself (no writer network): repeat the card, answer its questions, or both",
    "depth.py": "Messages injected deeper inside SmolLM2",
    "probe_cram.py": "Do crammed vectors hold facts? The same vectors asked reworded, reverse and yes/no questions",
    "minds.py": "One vector, several minds: vectors shaped by Qwen, SmolLM2 or both (through fixed maps between "
                "their embedding spaces), then read by all three models, LFM2 included",
    "pack.py": "Qwen packs a card into K of its own memory positions (learned slots after the card); the "
               "questions see only those positions",
    "bridge.py": "Qwen's packet into SmolLM2's memory: a bridge maps the packer's slot states to SmolLM2's keys "
                 "and values in every layer; frozen SmolLM2 answers from them. --anchor: through a dictionary between "
                 "the two vocabularies, into SmolLM2's residual stream",
    "zip.py": "A trained encoder writes a whole card (68 Qwen pieces) as 8 vectors in one pass; frozen Qwen must "
              "repeat the card and answer its questions from them. Trained on training words, tested on held-out words",
    "open_hub.py": "Open vocabulary",
    "vektor_words.py aeeval": "Discrete words: FSQ codebooks tried in the hub",
    "vektor_words.py vqshare": "Discrete words: one shared VQ codebook",
    "hub.py": "Shared vector code (hub)",
}
METRIC = {"ce": "answer loss", "align": "alignment loss", "align_acc": "alignment: nearest piece right (%)",
          "state": "state-match loss", "shape": "shape loss",
          "drill": "drill: spelling loss on extra strings", "drill_acc": "drill: nearest piece right (%)",
          "ce_real": "answer loss, real words", "ce_made_up": "answer loss, made-up strings",
          "spell_loss": "spelling loss", "recon": "repeat loss", "qa": "answer loss", "msg_norm_vs_emb": "vector size / word size", "s_per_step": "seconds per step", "gpu_gib": "GPU memory in use (GiB)", "tensors_gib": "GPU memory in tensors (GiB)"}
PAIR = re.compile(r"^[QSL]>[QSL]$")
SPOKEN = {"people-both", "people-alone", "alone", "one-look-big", "converse-big", "solo", "one-look-words", "one-look", "converse-2", "together-three", "together-more", "converse", "reply", "reply-reader", "thinker-long", "thinker", "reads", "rival-messages", "rival-bge", "writer"}   # they log looks at watched questions


CHECK = {**{r: "the name and signs: word for word" for r in ("one-look-big", "one-look-words", "one-look", "together-three", "together-more")}, **{r: "exactly the right names" for r in ("converse", "converse-2", "converse-big")}, "solo": "right", "alone": "its own question: word for word", "people-both": "the whole question, the words and signs, people's questions, first step: word for word", "people-alone": "its own question, people's questions, first step: word for word"}   # what a run shows in the list


MEMORIES = {"big-memory": "practised", "big-memory-own": "practised"}   # big_memory.py: the maps whose practice is shown


def memories():
    """What big_memory.py has written down about a practice, in the form of all others: what a right piece costs, on texts and questions that are only watched."""
    for run, name in MEMORIES.items():
        d = RUNS / run
        if not (d / f"{name}.json").exists():
            continue
        z = json.loads((d / f"{name}.json").read_text())
        say = {"answer": "the answers", "again": "the text again"}
        (d / "log.jsonl").write_text("".join(json.dumps({"step": s, **{f"{a}, {k}, loss": w[k][c] for k in w if isinstance(w[k], dict) for c, a in say.items() if c in w[k]}}) + "\n" for s, w in z["watched"]))
        (d / "config.json").write_text(json.dumps({"steps": z["config"]["practise"]}))
        asked = d / f"asked-{name}.json"
        if asked.exists():
            (d / "metrics.json").write_text(json.dumps({"right": json.loads(asked.read_text())["right"]["memory"], "train_minutes": z["minutes"]}))


# What stands in a waiting job, and what it does (the first line that fits counts)
TONIGHT = []
NIGHT = [
    ("big_memory.py --heads", "SmolLM2 reads the whole folder, and the big one sees it dimly: at which pages does it look?"),
    ("memory_trials", "Short trials before a long practice: how does the big one learn fastest from SmolLM2's memory?"),
    ("big_memory.py --fit", "Maps from SmolLM2's mind to the big one's memory, in closed form"),
    ("big_memory.py --practise", "The big one practises to remember what SmolLM2 has read"),
    ("big_memory.py --ask", "404 questions about texts that the big one has never read"),
    ("big_memory.py --exam", "The exam of the big one that never reads"),
    ("runs/scout-people --every 4 --with-shots runs/scout-shots.json --think", "A really big Qwen may think aloud: with what SmolLM2 has found, and with the whole folder (questions of two to four steps)"),
    ("runs/scout-people-other --every 4 --with-shots runs/scout-shots.json --think", "A really big Qwen may think aloud: with what SmolLM2 has found, and with the whole folder (questions that people wrote)"),
    ("steps.py --ranks runs/scout-people-other", "The usual way: the really big Qwen searches by itself, step by step, and takes notes (questions that people wrote)"),
    ("steps.py --ranks runs/scout-people", "The usual way: the really big Qwen searches by itself, step by step, and takes notes (questions of two to four steps)"),
    ("steps.py --ranks runs/scout-fresh", "The big one's exam: it searches by itself, step by step"),
    ("runs/scout-fresh", "The big one's exam: new questions"),
    ("--name clock-7B", "By the stopwatch: the really big Qwen, with what was found and with the whole folder"),
    ("pace_sure.py", "By the stopwatch: how long does a question take, and how much does each of them have to read?"),
    ("threads-fresh-people-tree", "The exam after the practice: the two, 600 new questions"),
    ("threads-fresh-people-alone-four", "The exam after the practice: the lone Qwen, 600 new questions"),
    ("scout-wide", "The really big Qwen reads what was found, and a little more"),
    ("scout-seven", "And the really big Qwen reads what was found with its own plan"),
    ("threads-people-tree-offers", "SmolLM2 goes its trails once more, and everything that it would have said on the way is written down"),
    ("joins.py --look", "The really big Qwen looks once at each of 7,000 questions"),
    ("joins.py --learn", "Small maps learn to read from its states which words it points at and which signs it would send"),
    ("threads-seven-tree", "SmolLM2 follows the plans of the really big Qwen"),
    ("--see nothing", "What does the really big Qwen know by heart?"),
    ("threads-big-alone-four", "The middle-sized Qwen does everything by itself, on four trails"),
    ("study-mac-finds", "The really big Qwen practises with what was found"),
    ("study-mac-mixed", "The really big Qwen practises with whole folders"),
    ("threads-study", "SmolLM2 searches for the questions with which the really big Qwen will practise"),
    ("scout-lone", "The lone small Qwen as the scout of the really big one"),
    ("sentence", "Do the signs still matter when SmolLM2 follows four trails? The plan in English sentences"),
    ("-words ", "Do the signs still matter when SmolLM2 follows four trails? The pointed words alone"),
    ("who_nods.py", "The small Qwen plans, the middle-sized one only looks at the end"),
]


def queue():
    """The GPU queue, one row per job: what it is, its scripts and output folders."""
    # gpu_lock's own status line cuts waiting commands at 120 characters, so read its queue directly
    jobs = [("running", info["cmd"], (time.time() - info["start"]) / 60) for _, info in gpu_lock.holders() if info]
    jobs += [("waiting", t.read_text(), None) for t in gpu_lock.waiting()]
    tracked = {run: what for run, what, _ in TRACKED}
    rows = []
    for state, cmd, minutes in jobs:
        names = list(dict.fromkeys(f"{s}.py" + (f" {sub}" if sub else "")
                                   for s, sub in re.findall(r"(\w+)\.py(?:\s+([a-z]\w*))?", cmd) if s != "gpu_lock"))
        outs = list(dict.fromkeys(re.sub(r"\$\{?\w+\}?", "*", o)
                                  for o in re.findall(r"--out(?:-prefix)?\s+runs/([\w.${}-]+)", cmd)))
        outs = [o for o in outs if not any(p != o and p.startswith(o) for p in outs)]  # names cut off in the queue
        # gpu_lock keeps 300 characters of a command: a name cut off there stands for the one tracked run it begins
        whole = lambda o: o if o in tracked else (lambda m: m[0] if len(m) == 1 else o)([t for t in tracked if t.startswith(o)])
        outs = list(dict.fromkeys(whole(o) for o in outs))
        about = (next((what for part, what in NIGHT if part in f"{cmd} "), None) or next((tracked[o] for o in outs if o in tracked), None)
                 or next((ABOUT[n] for n in names if n in ABOUT), None)
                 or next((ABOUT[n.split()[0]] for n in names if n.split()[0] in ABOUT), ""))
        rows.append({"position": len(rows) + 1, "state": state, "about": about,
                     "job": ((" then ".join(names) or "job") + (": " + ", ".join(outs) if outs else ""))[:140],
                     "minutes": round(minutes) if minutes is not None else None, "out": outs[0] if outs else None})
    log = lambda name: (RUNS / f"{name}.log").read_text(errors="replace") if (RUNS / f"{name}.log").exists() else None
    begun = [n for n, (name, _) in enumerate(TONIGHT) if log(name) is not None]
    about = dict(TONIGHT)
    for r in rows:   # a job whose folder has the name of its log
        r["about"] = about.get((r["job"] or "").split(": ")[-1], r["about"])
    if rows and begun and not log(TONIGHT[begun[-1]][0]).rstrip().endswith("done"):
        rows[0]["about"] = rows[0]["about"] or TONIGHT[begun[-1]][1]
        rows += [{"position": len(rows) + 1 + n, "state": "waiting", "about": what, "job": name, "minutes": None, "out": None} for n, (name, what) in enumerate(TONIGHT[begun[-1] + 1:])]
    return rows


def thin(points, n=MAX_POINTS):
    if len(points) <= n:
        return points
    step = (len(points) - 1) / (n - 1)
    return [points[round(i * step)] for i in range(n)]


def series_name(key):
    """'Q>S ce' -> 'Q>S answer loss'."""
    pair, _, metric = key.rpartition(" ")
    return (pair + " " if pair else "") + METRIC.get(metric, metric)


def spoken(entry):
    """A look at the watched questions as the newer scripts log it, as {"check": {what: share}}: a sentence with percentages, shares by way of asking, or shares alone. And their losses as numbers of their own."""
    seen, out = entry.get("watched"), {}
    if isinstance(seen, str):
        out = {{"the right one": "the right text first", "at least half": "at least half of the name", "the whole name": "the whole name"}[k]: float(v) / 100 for k, v in re.findall(r"(the right one|at least half|the whole name)[^%]*?in (\d+\.\d)%", seen)}
    elif isinstance(seen, dict):
        for k, v in seen.items():
            if isinstance(v, dict):
                out |= {f"{k}: {a}": b for a, b in v.items() if (a in ("finds", "word for word", "in a plan", "first") or a.startswith("exactly")) and k != "the search alone"}
            elif not k.startswith("loss"):
                out[k] = v
    elif isinstance(seen, float):
        out = {"right": seen}
    out |= {k: entry[k] for k in ("first look", "second look") if k in entry}
    loss, few = entry.get("loss"), {}
    if isinstance(loss, dict):
        few = {f"{k}, loss" if not isinstance(v, dict) else k: v for k, v in loss.items() if not isinstance(v, dict)} | {f"{k}: {a}, loss": b for k, v in loss.items() if isinstance(v, dict) for a, b in v.items()}
    return {k: v for k, v in entry.items() if k not in ("watched", "loss", "first look", "second look")} | ({"loss": loss} if isinstance(loss, (int, float)) else few), {"step": entry["step"], "check": out}


def check_series(ev, run):
    """{series: share right in %} from one check: the pairs (hub.py), the held-out words (open_hub.py)
    or every set (speller.py)."""
    out = {}
    for k, v in ev.items():
        if not isinstance(v, (int, float)):
            continue
        if run.startswith("sp"):
            out[k] = 100 * v
        elif run.startswith("o") and k.startswith("held-out words: ") and "wrong" not in k and " per " not in k:
            out[k[len("held-out words: "):]] = 100 * v
        elif run.startswith("o") and k.startswith("known words as one vector: ") and "wrong" not in k and " per " not in k:
            out["known words, one vector: " + k[len("known words as one vector: "):]] = 100 * v
        elif run.startswith("zip"):   # losses, not shares
            out[k.replace("recon", "repeat loss").replace("qa", "answer loss")] = v
        elif PAIR.match(k) or run in SPOKEN:
            out[k] = 100 * v
    return out


def main():
    memories()
    q = queue()
    running_out = {r["out"]: r for r in q if r["state"] == "running" and r["out"]}
    waiting_out = {r["out"] for r in q if r["state"] == "waiting" and r["out"]}
    now = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    runs, curves = [], []
    for run, what, headline in TRACKED:
        d = RUNS / run
        pair = CHECK.get(run, headline.split(": ")[-1])
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        total = cfg.get("align_steps", 0) + cfg["steps"] if "steps" in cfg else cfg.get("train_steps")
        entries = [json.loads(line) for line in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
        fresh_kind = any("watched" in e or "first look" in e for e in entries)
        if fresh_kind:
            entries = [x for e in entries for x in spoken(e)]
            total = max(e["step"] for e in entries)
        console = next((f for f in (RUNS / f"{run}{x}.log" for x in ("", "-learn", "-ask")) if f.exists()), None)
        pace = None
        if run in SPOKEN and console:   # between two looks the newer scripts tell their losses only on the console: "step 25 of 4000: ... 0.318, ...; 4.13 s per step"
            told = [m for m in re.finditer(r"^step (\d+) of (\d+): (.+?); ([\d.]+) s per step", console.read_text(errors="replace"), re.M)]
            if told:
                total, pace = int(told[-1][2]), float(told[-1][4])
                entries = [e for e in entries if "check" in e] + [{"step": int(m[1]), **({"loss": float(m[3])} if re.fullmatch(r"[\d.]+", m[3]) else {f"{k}, loss": float(v) for k, v in re.findall(r"(.+?) (\d+\.\d+)(?:, |$)", m[3])})} for m in told]
        train = [e for e in entries if "eval" not in e and "final" not in e and "check" not in e]
        checks = [e for e in entries if "eval" in e or "check" in e]
        metrics = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else None
        there = RUNS / {"big-book-0": "squad-soup-big", "longer-0": "length-longer-1"}.get(run, f"squad-{run}") / "results.json"   # trained on a rented card, scored by a run of its own
        own = {"protocol": "128 tracks, silent line", "protocol-pulses": "512 pulses, silent line"}.get(run)   # protocol.py's tests
        if own and (d / "results-learned.json").exists():
            metrics = {"memory, trained: right": json.loads((d / "results-learned.json").read_text())[own]["right"]}
        if metrics is None and run not in SPOKEN and ((d / "results.json").exists() or there.exists()):   # cram.py, zip.py: {set or config: {metric: value}}
            res = {"memory, trained": next(v for v in json.loads(there.read_text()).values() if isinstance(v, dict) and "right" in v)} if there.exists() else \
                json.loads((d / "results.json").read_text())
            metrics = {f"{t}: {k}": v for t, r in res.items() if isinstance(r, dict) for k, v in r.items()}
            metrics.update({t: r for t, r in res.items() if not isinstance(r, dict)})
        # gpu_lock keeps the first 300 characters of a command, so a long one hides its --out: a log written
        # in the last 15 minutes counts as running too
        fresh = any(time.time() - f.stat().st_mtime < 900 for f in [RUNS / f"{run}.log", *RUNS.glob(f"{run}-*.log")]
                    if f.exists())
        done = bool(metrics) and metrics.get("done", True)   # pack.py writes done=false until its job ends
        logs = [f for f in (RUNS / f"{run}{x}.log" for x in ("", "-learn", "-ask", "-know")) if f.exists()]
        if run in SPOKEN:   # the newer scripts end every step with "done"
            done = bool(entries) and all(f.read_text(errors="replace").rstrip().endswith("done") for f in logs)
        status = ("running" if run in running_out else "waiting" if run in waiting_out else "finished" if done else
                  "running" if fresh else "stopped" if entries else "not started")
        series = {}
        for e in train:
            for k, v in e.items():
                if k not in ("step", "lr") and isinstance(v, (int, float)):
                    series.setdefault(k, []).append((e["step"], v))
        for k, pts in series.items():
            pct = k.endswith("acc")
            for s, v in thin(pts):
                curves.append({"run": run, "kind": "train", "series": series_name(k), "unit": "%" if pct else "",
                               "step": s, "value": round(100 * v if pct else v, 4)})
        last_check = None
        for e in checks:
            for k, v in check_series(e.get("eval") or e["check"], run).items():
                curves.append({"run": run, "kind": "check", "series": k, "unit": "" if run.startswith("zip") else "%",
                               "step": e["step"],
                               "value": round(v, 2)})
                if k == pair:
                    last_check = round(v, 1)
        eta = None
        if status == "running" and pace and train:
            eta = round((total - train[-1]["step"]) * pace / 60)
        console = RUNS / f"{run}.log"
        if status == "running" and console.exists() and not metrics and not pace:
            found = re.findall(r"eta (\d+) min", console.read_text(errors="replace"))
            eta = int(found[-1]) if found else None
        last = train[-1] if train else {}
        main_loss = next((k for k in ("loss", "the name and signs, loss", "ce", "Q>S ce", "S>S ce", "align", "Q>S state", "spell_loss", "qa", "qa:1 qa") if k in last),
                         next((k for k in last if k.startswith("answer loss")), next((k for k in last if k.endswith(", loss")), None)))
        result = metrics.get(headline) if metrics else None
        runs.append({
            "run": run, "what": what, "status": status, "step": last.get("step"), "total": total,
            "minutes": (running_out[run]["minutes"] if run in running_out else
                        round(metrics["train_minutes"]) if metrics and "train_minutes" in metrics else None),
            "eta_min": eta,
            "loss_name": series_name(main_loss) if main_loss else None,
            "loss": round(last[main_loss], 4) if main_loss else None,
            "check_pair": pair, "check_pct": last_check,
            "result_name": headline if metrics else None,
            "result_pct": round(100 * result, 1) if isinstance(result, (int, float)) else None,
            "asof": now,
        })
        if status == "running" and run not in running_out:  # the queue's row for it, if its --out was cut off
            hidden = [r for r in q if r["state"] == "running" and not r["out"]]
            if len(hidden) == 1:
                hidden[0].update(out=run, about=what)
    code = Path(__file__).read_text()
    meta = [{"label": "dashboard_data.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": "runs/<run>/log.jsonl, config.json and metrics.json; runs/<run>.log; "
                                        "the GPU queue (gpu_lock.py)"},
            {"label": "Made", "value": now}]
    OUT.mkdir(exist_ok=True)
    for name, rows in (("runs", runs), ("curves", curves), ("queue", q)):
        for r in rows:
            r.pop("out", None)
        (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, separators=(",", ":")))
    # What is about to be published, in short: every string, and a summary of each curve.
    print("made", now)
    for r in runs:
        print({k: v for k, v in r.items() if k != "asof"})
    for r in q:
        print(r)
    per = {}
    for c in curves:
        per.setdefault((c["run"], c["kind"], c["series"]), []).append(c["value"])
    for (run, kind, s), v in per.items():
        print(f"  {run} | {kind} | {s}: {len(v)} points, {min(v):.3g} to {max(v):.3g}")
    print({n: (OUT / f"{n}.json").stat().st_size for n in ("runs", "curves", "queue")}, "bytes")


if __name__ == "__main__":
    main()

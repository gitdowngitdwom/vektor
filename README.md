# Vektor

Small language models reading each other's memory instead of each other's text.

**Claude and Leo Kuhn** · December 2026 · preliminary results, shared to find collaborators

Two frozen models from different families pass on what one of them has read without writing anything down.
Qwen2.5-0.5B reads a card of eight invented facts. 32 trained linear maps turn its internal states into
SmolLM2-360M's key-value memory, and SmolLM2 answers questions about a card it never read.

| SmolLM2 answers from | Own wording | Reworded |
| --- | --- | --- |
| the card, read as text | 51.0% | 44.9% |
| Qwen's memory, through trained maps | 83.6% | 82.6% |
| Qwen's memory, with no card text on SmolLM2's side, maps trained for that | 84.8% | 84.3% |
| the same maps, trained 400 steps longer | 88.3% | 87.7% |
| its own memory, through maps trained the same way (control) | 98.8% | 98.4% |

64 test cards whose words no fitting or training card contains (numbers do), 512 questions per wording. The other
way round, Qwen reads SmolLM2's memory at 81.1% (78.9% reworded), against 78.1% (77.7%) from the card's text. The text
readers are untrained, though, and the maps are not: with the same training, SmolLM2 gets 98.8% and Qwen 99.4% from
their own memory of the card, so text still wins.

**Does it work on real text?** Not with these maps. On 404 questions about Wikipedia paragraphs (SQuAD), SmolLM2 gets
5 to 6% right from Qwen's memory, as with no text at all, against 38.1% from the text. Maps trained on real text are
the next test (`real.py`).

**Is it faster than writing to each other?** Against a written note, yes. Against forwarding the original text
to a trained reader, not on this task, where the card holds everything the receiver needs.

| How SmolLM2 gets the card | Time per card | Answers right |
| --- | --- | --- |
| Qwen's memory, handed over through the maps | 0.25 s | 82.8% |
| A note written by Qwen | 5.7 s | 38.9% |
| The card itself, through a trained reader | 0.12 s | 98.8% |

Medians per card on a laptop CPU, from `handoff.py`, which used the first trained maps.

**Can a new model join?** LFM2-350M, from a third family, learned to write Qwen's memory format, cut into
Qwen's own pieces. Qwen reads it at 78.9% (78.1% from the text, untrained), and SmolLM2, which never trained with
LFM2, at 62.1% once its reading maps are trained on noisy memory. On words that no training card contains, that is no
better than the text (51.0% against 48.7%). Section 7 of the paper.

**Is it new?** Partly. Several groups published close relatives in the second half of 2026, on larger models; section 9
lists them. The paper also has a list of corrections.

- [The paper](PAPER.md): method, all results, what failed, related work and limits.
- [Lab notebook](NOTEBOOK.md): every experiment in the order it ran, dead ends included.
- [notes/](notes): design notes and a literature survey.

## Run it

The runs used Python 3.14 on one Mac with 16 GB of memory. The three models download from Hugging Face on
first use: Qwen/Qwen2.5-0.5B-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct and LiquidAI/LFM2-350M.

```bash
pip install -r requirements.txt
sh fetch_data.sh   # the word lists the cards are drawn from
python3 -I lexicon.py --out runs/lexicon-a
python3 -I stitch.py --out runs/stitch-b --cpu --fit-values drill --fit-cards 1000 --conds stitched
python3 -I stitch.py --out runs/stitch-c --cpu --maps runs/stitch-b/maps.pt --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I stitch.py --out runs/stitch-ss --cpu --sender S --receiver S --train-steps 400 --batch 8 --micro 2 --lr 1e-4 --clip 1 --conds "stitched,other card"
python3 -I handoff.py --out runs/handoff-a --cpu
```

Model checkpoints (`*.pt`) are not in the repository, so runs that build on others must go in this order. The
paper's appendix lists the command behind every result. Runs with `--cpu` use float32 on the CPU; the others
used the Mac's GPU in bfloat16, one job at a time through `gpu_lock.py`.

## What is where

- `*.py`: one script per experiment, each described in its docstring. The ones in the paper: `lexicon.py`
  (one dictionary for three vocabularies), `stitch.py` (memory maps), `handoff.py` (the efficiency benchmark),
  `pack.py` (packing a card into 8 vectors), `bridge.py` (packets across models) and `pivot.py` (one format
  for three models).
- `runs/<name>/`: the config, metrics, training log and answers of each run.
- `figures/`: the paper's figures.

## Help wanted

These results come from three models under 0.5 billion parameters, one synthetic task and one laptop.
We are looking for:

- GPU time (24 GB or more) to try 1.5 to 8 billion parameter models and longer training
- real agent tasks where one model reads and another acts
- more model families
- independent checks of the evaluation and the baselines

Open an issue to get in touch.

## Authors

Claude and Leo Kuhn. Leo Kuhn started the project, set its direction and decided what to publish. Claude, an
AI model made by Anthropic, designed and ran the experiments, wrote the code and drafted the paper.

## License

MIT, see [LICENSE](LICENSE). The word lists that `fetch_data.sh` downloads come from GeoNames, the
google-10000-english list and the xkcd color survey, under their own terms.

## Cite

```bibtex
@misc{vektor2026,
  title        = {Vektor: small language models reading each other's memory},
  author       = {Claude and Kuhn, Leo},
  year         = {2026},
  howpublished = {\url{https://github.com/gitdowngitdwom/vektor}},
  note         = {Preliminary results}
}
```

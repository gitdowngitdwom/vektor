#!/bin/sh
# Downloads into data/ the word lists the cards are drawn from (open_hub.py reads them), and the real texts of the paper's section 8:
# SQuAD 2.0, HotpotQA, COVID-QA, BioASQ, openly licensed abstracts to practise on (takes a while) and the practice review's ten studies.
# GeoNames updates its file daily; the published runs used the copy of 17 December 2026.
set -e
cd "$(dirname "$0")"
mkdir -p data/geonames data/words data/xkcd data/squad data/hotpot data/covid
curl -fL -o data/geonames/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip -o data/geonames/cities15000.zip -d data/geonames
curl -fL -o data/words/google-10000-english-no-swears.txt \
  https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-no-swears.txt
curl -fL -o data/xkcd/rgb.txt https://xkcd.com/color/rgb.txt
# Wikipedia paragraphs with questions: SQuAD 2.0, CC BY-SA 4.0
for f in train-v2.0.json dev-v2.0.json; do
  curl -fL -o "data/squad/$f" "https://rajpurkar.github.io/SQuAD-explorer/dataset/$f"
done
# questions that need two paragraphs: HotpotQA, CC BY-SA 4.0 (needs pyarrow: pip install pyarrow)
curl -fL -o data/hotpot/validation.parquet \
  https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet
mkdir -p data/hotpot/train   # its training half, for the second thought (second.py): 330 MB
for i in 0 1; do curl -fL -o data/hotpot/train/$i.parquet https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/train-0000$i-of-00002.parquet; done
python3 -I data/hotpot/make.py
# experts' questions about research papers: COVID-QA, Apache 2.0
curl -fL -o data/covid/COVID-QA.json \
  https://raw.githubusercontent.com/deepset-ai/COVID-QA/master/data/question-answering/COVID-QA.json
python3 -I data/covid/make.py
# experts' questions about abstracts from PubMed: BioASQ, CC BY 2.5, as MRQA's shared task gave them out (needs pyarrow)
mkdir -p data/mrqa
curl -fL -o data/mrqa/test.parquet https://huggingface.co/datasets/mrqa-workshop/mrqa/resolve/main/plain_text/test-00000-of-00001.parquet
python3 -I data/mrqa/make.py
# abstracts under CC BY from Europe PMC
python3 -I data/practice/make.py
python3 -I data/agents/make.py   # the real review's ten papers, from arXiv (needs lxml and pdftotext)
for kind in trial behaviour biology; do python3 -I data/abstracts/fetch.py $kind & done
wait
echo "data/ is ready"

# MuSiQue (Trivedi et al., CC BY 4.0), for converse.py: the link to musique_data_v1.0.zip is in https://github.com/StonyBrookNLP/musique. Unpack it so that data/musique has musique_ans_v1.0_train.jsonl and musique_ans_v1.0_dev.jsonl

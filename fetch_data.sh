#!/bin/sh
# Downloads into data/ the word lists the cards are drawn from (open_hub.py reads them) and SQuAD 2.0 (real.py).
# GeoNames updates its file daily; the published runs used the copy of 17 December 2026.
set -e
cd "$(dirname "$0")"
mkdir -p data/geonames data/words data/xkcd data/squad
curl -fL -o data/geonames/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip -o data/geonames/cities15000.zip -d data/geonames
curl -fL -o data/words/google-10000-english-no-swears.txt \
  https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-no-swears.txt
curl -fL -o data/xkcd/rgb.txt https://xkcd.com/color/rgb.txt
# Wikipedia paragraphs with questions: SQuAD 2.0, CC BY-SA 4.0
for f in train-v2.0.json dev-v2.0.json; do
  curl -fL -o "data/squad/$f" "https://rajpurkar.github.io/SQuAD-explorer/dataset/$f"
done
echo "data/ is ready"

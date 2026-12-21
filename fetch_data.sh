#!/bin/sh
# Downloads the word lists the cards are drawn from into data/, where open_hub.py reads them.
# GeoNames updates its file daily; the published runs used the copy of 17 December 2026.
set -e
cd "$(dirname "$0")"
mkdir -p data/geonames data/words data/xkcd
curl -fL -o data/geonames/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip -o data/geonames/cities15000.zip -d data/geonames
curl -fL -o data/words/google-10000-english-no-swears.txt \
  https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-no-swears.txt
curl -fL -o data/xkcd/rgb.txt https://xkcd.com/color/rgb.txt
echo "data/ is ready"

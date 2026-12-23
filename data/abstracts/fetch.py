"""Openly licensed (CC BY) abstracts from Europe PMC, to practise on: clinical trials, and research articles on behaviour,
psychology and biology. Nothing about creatine or octopuses (the practice review's topics). Writes one file per kind.

    for kind in trial behaviour biology; do python3 -I data/abstracts/fetch.py $kind & done; wait
"""
import html, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
OPEN = 'OPEN_ACCESS:y AND LICENSE:"cc by" AND HAS_ABSTRACT:y AND LANG:eng NOT creatine NOT octopus NOT octopuses NOT cephalopod'
WANT = {"trial": (f'PUB_TYPE:"Randomized Controlled Trial" AND {OPEN}', 4000),
        "behaviour": (f'(MESH:"Behavior, Animal" OR MESH:"Sleep" OR MESH:"Cognition" OR MESH:"Memory" OR MESH:"Learning") AND SRC:MED AND {OPEN}', 1500),
        "biology": (f'(JOURNAL:"Biology letters" OR JOURNAL:"PeerJ" OR JOURNAL:"Royal Society open science" OR JOURNAL:"Frontiers in psychology" OR JOURNAL:"BMC biology") AND {OPEN}', 1500)}


def clean(s):
    s = re.sub(r"</?(h\d|p|br|title|sec)\s*/?>", " ", html.unescape(s), flags=re.I)
    s = re.sub(r"</?(b|i|u|sup|sub|em|strong|italic|bold)\s*/?>", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


seen, kept = set(), []
for kind in sys.argv[1:]:
    query, most = WANT[kind]
    mark, n = "*", 0
    while n < most:
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": query, "format": "json", "resultType": "core", "pageSize": 200, "cursorMark": mark})
        for go in range(5):
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=40))
                break
            except Exception as e:
                print("again:", e, flush=True)
                time.sleep(5 * (go + 1))
        else:
            break
        got = r["resultList"]["result"]
        for e in got:
            text, title = clean(e.get("abstractText", "")), clean(e.get("title", "")).rstrip(".")
            if e["id"] in seen or not 600 <= len(text) <= 4000 or not title or "<" in text or re.search("creatine|octopus|cephalopod", (title + text).lower()):
                continue
            seen.add(e["id"])
            n += 1
            kept.append({"id": e.get("pmcid") or e["id"], "kind": kind, "title": title, "text": text, "year": e.get("pubYear"), "license": e.get("license"), "doi": e.get("doi")})
        print(kind, "found", r["hitCount"], "kept", n, flush=True)
        with open(here / f"{kind}.jsonl", "w") as f:
            f.write("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
        if not got or r.get("nextCursorMark") in (None, mark):
            break
        mark = r["nextCursorMark"]
        time.sleep(0.2)
print(len(kept), "abstracts,", sum(len(k["text"]) for k in kept) // 1000, "thousand characters")

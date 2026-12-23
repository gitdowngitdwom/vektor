"""The practice review: ten openly licensed (CC BY) trials of creatine, thinking and sleep, and 50 questions about them.
Fetches the abstracts from Europe PMC (they were picked from its answer to: TITLE:creatine AND (TITLE:memory OR TITLE:cognitive
OR TITLE:cognition OR TITLE:brain OR TITLE:sleep) AND OPEN_ACCESS:y AND LICENSE:"cc by") and writes sources.json and
questions.json. The questions were written from the abstracts by Claude before any of the models had answered one.

    python3 -I data/practice/make.py
"""
import html, json, re, urllib.parse, urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
PICK = ["PMC3789718", "PMC3049131", "PMC10902318", "PMC10647179", "PMC10974193", "PMC10526554", "PMC9265371", "PMC12736258", "PMC13119191", "PMC11357324"]
# question, accepted answers, sources that say it (counted from 1)
ASK = [
    ("How many weeks did the study of older women last?", ["24", "24 weeks", "24-week"], [1]),
    ("Which scale was used to measure depression in the older women?", ["Geriatric Depression Scale"], [1]),
    ("What improved the emotional state of the older women?", ["strength training"], [1]),
    ("How many older women were in each group?", ["14", "fourteen"], [1]),
    ("What was the placebo in the study of older women?", ["dextrose"], [1]),
    ("How many elite rugby players took part?", ["Ten", "10"], [2]),
    ("How many hours did the rugby players sleep when they were sleep deprived?", ["3-5", "3-5 h", "between 3-5 h"], [2]),
    ("Which rugby skill was tested?", ["passing", "passing skill", "rugby passing skill"], [2]),
    ("What was collected from the rugby players before each trial?", ["Saliva"], [2]),
    ("How long before each trial did the rugby players take the tablets?", ["1.5 h", "1.5 hours"], [2]),
    ("What high single dose of creatine was given during sleep deprivation?", ["0.35 g/kg"], [3, 9]),
    ("What did a high single dose of creatine prevent from dropping?", ["pH level", "pH"], [3]),
    ("What limits how much creatine reaches the central nervous system?", ["limited exogenous uptake", "exogenous uptake", "limited uptake"], [3]),
    ("How were the brain changes after a single dose of creatine measured?", ["31P-MRS", "31 P-MRS", "1H-MRS", "MRS", "two consecutive 31P-MRS scans"], [3]),
    ("For how many hours were the subjects deprived of sleep after a single dose of creatine?", ["21", "21 h", "21 hours"], [3, 9]),
    ("How many participants were in the largest study of creatine and cognitive performance?", ["123"], [4]),
    ("How much creatine a day did the vegetarians and omnivores take?", ["5 g", "5 g for 6 weeks"], [4]),
    ("Which digit test did the vegetarians and omnivores take?", ["Backward Digit Span", "BDS"], [4]),
    ("For how long did the vegetarians and omnivores take creatine?", ["6 weeks"], [4]),
    ("What was reported more often for creatine than for placebo?", ["Side effects"], [4]),
    ("How much caffeine a day did the resistance-trained athletes take?", ["400 mg", "400 mg/day"], [5]),
    ("Which test improved after creatine nitrate and caffeine together?", ["Stroop Word-Color Interference test", "Stroop", "Stroop Word-Color Interference"], [5]),
    ("How many resistance-trained male athletes took part?", ["twelve", "12"], [5]),
    ("For how many days was creatine nitrate taken?", ["7", "7 days", "seven days"], [5]),
    ("How long after creatine nitrate and caffeine was cognitive function examined?", ["forty-five minutes", "45 minutes"], [5]),
    ("Which part of the brain was measured with near-infrared spectroscopy?", ["prefrontal cortex", "PFC"], [6]),
    ("How many participants were in the dose-response study of young adults?", ["thirty", "30"], [6]),
    ("What was the higher daily dose of creatine for the young adults?", ["20 g/day", "20 g", "20"], [6]),
    ("How long did the young adults take 10 or 20 g of creatine a day?", ["6 weeks", "six weeks"], [6]),
    ("What did creatine change in the cognitive performance of healthy young adults?", ["no significant effect", "nothing", "does not improve"], [6]),
    ("How many military personnel were recruited?", ["Twenty", "20"], [7]),
    ("What did the military personnel take for four weeks?", ["β-alanine", "beta-alanine", "β-alanine supplementation", "BA"], [7]),
    ("Which hormone was higher in the military personnel who took creatine?", ["testosterone"], [7]),
    ("What was the average age of the military personnel?", ["21.5", "21.5 yrs", "21.5 years"], [7]),
    ("Which mental skill improved in the military personnel?", ["mathematical processing"], [7]),
    ("How much creatine a day did the physically active men take?", ["20 g/day", "20 g", "20"], [8]),
    ("How was the sleep of the physically active men monitored?", ["wrist-worn actigraphy", "actigraphy"], [8]),
    ("Which test measured the cognitive function of the physically active men?", ["digit cancellation test", "DCT"], [8]),
    ("How many physically active men took part?", ["14", "fourteen"], [8]),
    ("What did creatine reduce in the physically active men?", ["muscle soreness", "soreness"], [8]),
    ("How many healthy subjects took the lower single dose of creatine?", ["Twenty-nine", "29"], [9]),
    ("What was the lower single dose of creatine?", ["0.2 g/kg"], [9]),
    ("Who benefits more from a single dose of creatine during sleep deprivation?", ["females", "women"], [9]),
    ("Up to how much did the lower single dose improve performance?", ["12%", "up to 12%"], [9]),
    ("Which vigilance test did the sleep-deprived subjects take?", ["Psychomotor Vigilance Test", "PVT"], [9]),
    ("What measured the sleep of the menstruating females every night?", ["ŌURA ring", "OURA ring", "ŌURA", "ring"], [10]),
    ("How many naturally menstruating females took part?", ["Twenty-one", "21"], [10]),
    ("On which days did creatine make the females sleep longer?", ["training days", "resistance training days"], [10]),
    ("How often did the females do resistance training?", ["2x/week", "twice a week", "2x"], [10]),
    ("What was the placebo in the study of menstruating females?", ["maltodextrin", "10 g maltodextrin"], [10]),
]


def clean(s):
    s = re.sub(r"</?(h\d|b|i|u|p|br|sup|sub|em|strong|italic|bold|title|sec)\s*/?>", lambda m: " " if m[1][0] in "hpbt" and m[1] not in ("b", "bold") else "", html.unescape(s), flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


if not (here / "search.json").exists():
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": " OR ".join(f"PMCID:{p}" for p in PICK), "format": "json", "resultType": "core", "pageSize": 100})
    (here / "search.json").write_bytes(urllib.request.urlopen(url, timeout=60).read())
found = {e.get("pmcid"): e for e in json.load(open(here / "search.json"))["resultList"]["result"]}
sources = [{"n": n, "pmcid": p, "title": clean(found[p]["title"]).rstrip("."), "authors": found[p]["authorString"], "year": found[p]["pubYear"],
            "journal": found[p]["journalInfo"]["journal"]["title"], "doi": found[p]["doi"], "license": found[p]["license"],
            "text": clean(found[p]["abstractText"])} for n, p in enumerate(PICK, 1)]
assert len(ASK) == 50 and all(sum(n in s for _, _, s in ASK) >= 5 - (n == 3) for n in range(1, 11))
low = lambda t: re.sub(r"[\s\-]+", " ", t.lower())
for q, a, s in ASK:   # at least one accepted answer stands in each source named
    for n in s:
        if not any(low(x) in low(sources[n - 1]["title"] + " " + sources[n - 1]["text"]) for x in a):
            print("not word for word in source", n, ":", q, a)
(here / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
(here / "questions.json").write_text(json.dumps([{"q": q, "a": a, "sources": s} for q, a, s in ASK], indent=1, ensure_ascii=False))
print(len(sources), "sources,", sum(len(s["text"]) for s in sources), "characters,", len(ASK), "questions")
for s in sources:
    print(s["n"], s["year"], s["authors"][:30], "|", s["title"][:80], "|", len(s["text"]))
    print("    ", s["text"][:90], "...", s["text"][-60:])

"""The review "Do teams of AI agents beat a single one?": ten openly licensed papers (CC BY or CC BY-SA) from arXiv, each as its title, abstract and
conclusion.

How they were picked, on 23 December 2026, before anything was asked: four searches of arXiv (single agent AND multi-agent AND language models AND
outperform; multi-agent in the title AND single-agent AND LLM; "multi-agent debate" in the title; number of agents AND LLM AND single; 207 papers). From
the papers whose main question is whether or when a team of language-model agents beats a single one, and that give numbers, the ten newest under an open
licence. Their results were not a reason to take or leave one. All are from 2026, so none of the models can have learned them.

    python3 -I data/agents/make.py        # writes sources.json (needs lxml, and pdftotext for the one paper without a web version)
"""
import html, json, re, subprocess, time, urllib.error, urllib.request
from pathlib import Path

import lxml.html

here, PICK = Path(__file__).resolve().parent, "2603.06856 2606.02866 2606.30524 2607.01661 2607.09099 2608.00243 2609.04217 2609.35875 2610.06069 2610.13494".split()
MOST = 3800   # characters of abstract and conclusion together
SIGNS = {r"\times": "×", r"\approx": "≈", r"\sim": "~", r"\geq": "≥", r"\leq": "≤", r"\ge": "≥", r"\le": "≤", r"\pm": "±", r"\rightarrow": "→", r"\to": "→", r"\alpha": "α", r"\rho": "ρ",
         r"\Delta": "Δ", r"\kappa": "κ", r"\epsilon": "ε", r"\varepsilon": "ε", r"\%": "%", r"\&": "&", r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ", r"\#": "#", r"\_": "_", "~": " ", "--": "–"}


def get(url, raw=False):
    kept = here / "pages" / re.sub(r"\W+", "-", url.split("://")[1])
    if not kept.exists():
        kept.parent.mkdir(exist_ok=True)
        try:
            page = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"}), timeout=60).read()
        except urllib.error.HTTPError as e:
            assert e.code == 404, e
            page = b"<html><body></body></html>"   # no web version
        kept.write_bytes(page)
        time.sleep(3)
    return kept if raw else kept.read_text(encoding="utf8", errors="replace")


def plain(s):
    """LaTeX and HTML leftovers as plain characters."""
    s = html.unescape(html.unescape(s))
    s = re.sub(r"\\(?:emph|textbf|textit|text|mathrm|mathbf|operatorname|texttt|textsc|mathcal)\s*\{([^{}]*)\}", r"\1", s)
    for a, b in sorted(SIGNS.items(), key=lambda x: -len(x[0])):
        s = s.replace(a, b)
    s = re.sub(r"\{([^{}]*)\}", r"\1", re.sub(r"\$([^$]*)\$", r"\1", s)).replace("^", "").replace("\\", "")
    s = re.sub(r"\s+([,.;:)%])", r"\1", re.sub(r"\s+", " ", s.replace("•", " ").replace("’", "'").replace("“", '"').replace("”", '"')))
    s = re.sub(r"\(\s*[;,\s]*\)|\[\s*[;,\s]*\]", "", s)
    return re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\(\s+", "(", re.sub(r"\s+", " ", s))).strip()


def conclusion(i):
    page = get(f"https://arxiv.org/html/{i}", raw=True)
    doc = lxml.html.parse(str(page)).getroot()
    if not doc.xpath('//section[contains(@class,"ltx_section")]'):   # no web version: from the PDF
        text = subprocess.run(["pdftotext", "-nopgbrk", str(get(f"https://arxiv.org/pdf/{i}", raw=True)), "-"], capture_output=True, text=True).stdout
        m = re.search(r"\n\s*(?:\d+\.?|[IVX]+\.)?\s*(?:Conclusions?|CONCLUSIONS?)[^\n]{0,40}\n(.*?)\n\s*(?:References|REFERENCES|Acknowledg|Appendix|Data Availability|Limitations)", text, re.S)
        return plain(re.sub(r"\[[\d,\s–-]+\]", "", re.sub(r"-\n(?=[a-z])", "", m[1]))) if m else ""

    def drop(x, put=""):
        p, tail = x.getparent(), x.tail or ""
        if p is not None:
            k = p.index(x)
            p.remove(x)
            if k:
                p[k - 1].tail = (p[k - 1].tail or "") + put + tail
            else:
                p.text = (p.text or "") + put + tail
    for x in doc.xpath('//figure|//table|//cite|//*[contains(@class,"ltx_note")]'):
        drop(x)
    for m in doc.xpath("//math"):
        drop(m, f" ${m.get('alttext') or ''}$ ")
    best = ""
    for sec in doc.xpath('//section[contains(@class,"ltx_section") or contains(@class,"ltx_subsection")]'):
        h = sec.xpath('./*[contains(@class,"ltx_title")]')
        if h and re.search(r"conclusion", h[0].text_content(), re.I):
            got = " ".join(p.text_content() for p in sec.xpath('./div[contains(@class,"ltx_para")]//p[contains(@class,"ltx_p")]'))   # not the sections inside it
            if h[0].text_content().strip().lower().endswith(("conclusion", "conclusions", "conclusion and future work")):
                best = got   # the narrowest section of that name
    return plain(best)


def main():
    out = []
    for n, i in enumerate(PICK, 1):
        x = get(f"https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:{i}&metadataPrefix=arXiv")
        g = lambda t: " ".join((re.search(rf"<{t}>(.*?)</{t}>", x, re.S) or ["", ""])[1].split())
        names = [f"{(re.search('<forenames>(.*?)</forenames>', a) or ['', ''])[1]} {(re.search('<keyname>(.*?)</keyname>', a) or ['', ''])[1]}".strip() for a in re.findall(r"<author>(.*?)</author>", x, re.S)]
        licence = g("license")
        assert re.search(r"licenses/by(-sa)?/4\.0", licence), (i, licence)
        text = plain(g("abstract"))
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", conclusion(i)):   # whole sentences, as many as fit
            if len(text) + len(s) + 1 > MOST:
                break
            text += " " + s
        out.append({"n": n, "arxiv": i, "title": plain(g("title")), "authors": ", ".join(names), "year": "2026", "license": "CC BY-SA 4.0" if "by-sa" in licence else "CC BY 4.0",
                    "journal": "arXiv", "doi": f"10.48550/arXiv.{i}", "url": f"https://arxiv.org/abs/{i}", "abstract": len(plain(g("abstract"))), "text": text})
        print(f"{n:2d} {i} {len(text)} characters ({out[-1]['abstract']} abstract), {out[-1]['license']}: {out[-1]['title']}", flush=True)
    (here / "sources.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

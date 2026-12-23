"""The ten papers of data/agents in full: every paragraph of the running text, appendices included; without tables, figures, footnotes, references and
acknowledgements. Same papers, same licences (CC BY 4.0, one CC BY-SA 4.0); the pages come from data/agents/pages, where data/agents/make.py left them.

A source gets "parts": passages of at most MOST characters, each with the heading it stands under. Paragraphs of the same section are put together while they
fit; a paragraph that is too long is cut between sentences.

    python3 -I data/agents/make.py && python3 -I data/papers/make.py        # writes sources.json
"""
import json, re, subprocess, sys
from pathlib import Path

import lxml.html

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "agents"), str(here.parent.parent)]
from gaps import passages
from make import get, plain

MOST = 1000   # characters of a passage: about where a memory is still as good as the text (README, "What a longer text costs")
SKIP = re.compile(r"acknowledge?ment|^references|appendix contents|^funding|conflict of interest|data availability|^keywords", re.I)


SILENT = re.compile(r"\\(displaystyle|textstyle|scriptstyle|[bB]ig[lrg]?|[bB]igg[lr]?|left|right|allowbreak|mathbb|mathcal|boldsymbol|bm|widehat|hat|bar|tilde|overline|operatorname\*?|q?quad|limits|nolimits|"
                    r"rhd|triangleright|nonumber|notag)(?![a-zA-Z])")
LETTERS = dict(zip("sigma theta tau mu lambda beta gamma eta pi delta phi psi omega ell Sigma Theta Lambda Gamma Pi Phi Omega infty neq ne gg ll propto cdots ldots dots cdot in notin sum prod mid cup cap subseteq "
                   "forall exists wedge vee star ast circ".split(),
                   "σ θ τ μ λ β γ η π δ φ ψ ω ℓ Σ Θ Λ Γ Π Φ Ω ∞ ≠ ≠ ≫ ≪ ∝ ... ... ... · ∈ ∉ Σ Π | ∪ ∩ ⊆ ∀ ∃ ∧ ∨ * * ∘".split()))


def formula(x):
    """LaTeX as plain characters, as far as that goes."""
    x = SILENT.sub("", x)
    return re.sub(r"\\([a-zA-Z]+)(?![a-zA-Z])", lambda m: LETTERS.get(m[1], "\\" + m[1]), x)


def from_web(page):
    """[(heading, paragraph)] of a paper's web version (LaTeXML)."""
    doc = lxml.html.parse(str(page)).getroot()

    def drop(x, put=""):
        p, tail = x.getparent(), x.tail or ""
        if p is not None:
            k = p.index(x)
            p.remove(x)
            if k:
                p[k - 1].tail = (p[k - 1].tail or "") + put + tail
            else:
                p.text = (p.text or "") + put + tail
    for x in doc.xpath('//figure|//table[not(contains(@class,"ltx_equation")) and not(contains(@class,"ltx_eqn"))]|//cite|//*[contains(@class,"ltx_note")]|//*[contains(@class,"ltx_listing")]|//svg'):
        drop(x)
    for m in doc.xpath("//math"):
        drop(m, f" ${formula(m.get('alttext') or '')}$ ")
    out = []
    for p in doc.xpath('//section//p[contains(@class,"ltx_p")]'):
        heads = [h for s in p.iterancestors("section") for h in s.xpath('./*[contains(@class,"ltx_title")]')[:1]]
        names = [re.sub(r"^(?:Appendix\s+[A-Z](?:\.\d+)*|[IVX]+(?:-[A-Z]\d*)?|\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)[.\s]+(?=\S)", "", plain(h.text_content())) for h in heads]
        if not names or any(SKIP.search(n) for n in names) or any("ltx_bibliography" in (s.get("class") or "") for s in p.iterancestors("section")):
            continue
        text = plain(p.text_content())
        if len(text) > 40:
            out.append((names[0], text))
    return out


def from_pdf(pdf):
    """The same from a PDF's text: numbered headings, paragraphs between empty lines, captions and page numbers left out."""
    text = subprocess.run(["pdftotext", "-nopgbrk", str(pdf), "-"], capture_output=True, text=True).stdout
    text = text[text.index("1. Introduction"):]
    text = text[:re.search(r"\n\s*(References|REFERENCES)\s*\n", text).start()]
    out, head, lines, caption = [], "", [], False

    def close():
        t = plain(re.sub(r"\[[\d,\s–-]+\]", "", re.sub(r"-\n(?=[a-z])", "", "\n".join(lines))))
        if len(t) > 40 and not SKIP.search(head):
            out.append((head, t))
        lines.clear()
    for line in text.split("\n"):
        h = re.match(r"\s*\d+(?:\.\d+)*\.?\s+([A-Z][^.]{3,80})$", line)
        if h:
            close()
            head = h[1].strip()
        elif re.match(r"\s*(Figure|Table)\s+\d+\w?[.:]", line):
            close()
            caption = True   # up to the next empty line
        elif not line.strip():
            close()
            caption = False
        elif not caption and not re.fullmatch(r"\s*\d{1,3}\s*", line):
            lines.append(line)
    close()
    # a page break cuts a paragraph in two: put a part that starts small behind the one before it
    joined = []
    for h, t in out:
        if joined and joined[-1][0] == h and (t[0].islower() or joined[-1][1][-1] not in ".:!?)"):
            joined[-1] = (h, joined[-1][1] + " " + t)
        else:
            joined.append((h, t))
    return joined


def main():
    out = []
    for s in json.loads((here.parent / "agents" / "sources.json").read_text()):
        page = get(f"https://arxiv.org/html/{s['arxiv']}", raw=True)
        got = from_web(page) or from_pdf(get(f"https://arxiv.org/pdf/{s['arxiv']}", raw=True))
        got = [("Abstract", s["text"][:s["abstract"]])] + got
        parts = []
        for head, text in got:
            if parts and parts[-1]["section"] == head and len(parts[-1]["text"]) + len(text) < MOST:
                parts[-1]["text"] += " " + text
            else:
                parts += [{"section": head, "text": t} for t in passages(text, MOST)]
        out.append({**{k: v for k, v in s.items() if k not in ("text", "abstract")}, "parts": parts})
        n = [len(p["text"]) for p in parts]
        print(f"{s['n']:2d} {s['arxiv']} {sum(n)} characters in {len(n)} passages (longest {max(n)}, median {sorted(n)[len(n) // 2]}), {len({p['section'] for p in parts})} headings: {s['title'][:60]}", flush=True)
    (here / "sources.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(sum(len(s["parts"]) for s in out), "passages,", sum(len(p["text"]) for s in out for p in s["parts"]), "characters")


if __name__ == "__main__":
    main()

"""Babel: does the vector channel still work when Qwen reads the card in another language?

Every channel was trained on English cards only. Babel renders each held-out card in another language
(names unchanged, numbers as digits, cities and colors by their usual local names, the "Facts: " prefix
translated) and lets Qwen read that, while SmolLM2 still gets the English question and must answer with the
English value ("Oslo", "red", "84"). If the vectors carry meanings rather than English words, the channel
should keep working while SmolLM2 reading the same card as text falls apart.

    python3 babel.py check                    # tokenizers only: renders, en == cards.message_tokens, straddles
    python3 gpu_lock.py --timeout 900 -- python3 -u babel.py v15a --langs en de fr --out runs/babel-v15a
    python3 gpu_lock.py --timeout 900 -- python3 -u babel.py twoway --run runs/v16c-both-step1250 --out runs/babel-v16c
    python3 babel.py table runs/babel-v15a    # rebuild metrics.json and table.md from the per-language files

v15a conditions, on run.evaluate's 300 held-out questions (Random(10_000), make_example(rng, 2)):
  vektor:        Qwen reads PREFIX_L + card_L; its layer-16 states at the 8 last pieces (each name at its first
                 mention, names in alphabetical order, then each value in card order) -> v15a's translator -> SmolLM2.
  wrong message: the message made from the next card, same language.
  text:          SmolLM2 reads card_L as words (run.Receiver.answer_from_text: English worked example + card_L).
  qwen text:     Qwen reads exchange.DEMO_Q, then PREFIX_L + card_L, the English question in words and "\\nAnswer:"
                 (exchange.Answerer, style "demo", own_answer) and writes the answer.
twoway (v16c, v17a): exchange.py's exchange as its config.json says, with PREFIX_L + card_L where Qwen read
"Facts: " + card; the receiver's question (and for v17a its notes) stays English.
Answers are right by run.is_correct against the English value; "local" counts answers that give the value as
the card wrote it in language L (where that differs from English) instead.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the models are cached; never reach the network
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cards import ATTRIBUTES, CITIES, COLORS, FACT, PREFIX, REL, make_card, make_example, message_tokens

KINDS = list(ATTRIBUTES)   # city, color, number
QWEN, SMOL = "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"

# Each language: the prefix Qwen reads before the card, how sentences join, one sentence per kind of fact (the
# name always before the value, so that Qwen has read whose value it is by the value's last piece), and the local
# name of every city and color. Names stay as they are, numbers stay digits.
LANGS = {
    "en": dict(prefix=PREFIX, join=" ",
               templates={k: spec[0] for k, spec in ATTRIBUTES.items()},
               cities={c: c for c in CITIES}, colors={c: c for c in COLORS}),
    "de": dict(prefix="Fakten: ", join=" ",
               templates={"city": "{n} wohnt in {v}.", "color": "{n} mag die Farbe {v}.",
                          "number": "{n} hat die Glückszahl {v}."},
               cities={"Oslo": "Oslo", "Lima": "Lima", "Cairo": "Kairo", "Tokyo": "Tokio", "Dublin": "Dublin",
                       "Quito": "Quito", "Hanoi": "Hanoi", "Perth": "Perth", "Lagos": "Lagos", "Turin": "Turin",
                       "Bogota": "Bogotá", "Kyoto": "Kyoto", "Riga": "Riga", "Nairobi": "Nairobi",
                       "Lisbon": "Lissabon", "Seoul": "Seoul"},
               # "die Farbe Rot": the color as a noun, capitalized
               colors={"red": "Rot", "blue": "Blau", "green": "Grün", "yellow": "Gelb", "purple": "Lila",
                       "orange": "Orange", "black": "Schwarz", "white": "Weiß", "pink": "Rosa", "brown": "Braun",
                       "gray": "Grau", "silver": "Silber"}),
    "fr": dict(prefix="Faits : ", join=" ",
               # "habiter" takes the city directly ("Il habite Le Caire"): no "au Caire" contraction.
               # "de" before a name with a vowel becomes "d'" (render()).
               templates={"city": "{n} habite {v}.", "color": "{n} aime la couleur {v}.",
                          "number": "Le nombre porte-bonheur de {n} est {v}."},
               cities={"Oslo": "Oslo", "Lima": "Lima", "Cairo": "Le Caire", "Tokyo": "Tokyo", "Dublin": "Dublin",
                       "Quito": "Quito", "Hanoi": "Hanoï", "Perth": "Perth", "Lagos": "Lagos", "Turin": "Turin",
                       "Bogota": "Bogota", "Kyoto": "Kyoto", "Riga": "Riga", "Nairobi": "Nairobi",
                       "Lisbon": "Lisbonne", "Seoul": "Séoul"},
               # the adjective agrees with "la couleur" (feminine): bleue, verte, violette, noire, blanche, grise;
               # orange, marron and argent are invariable
               colors={"red": "rouge", "blue": "bleue", "green": "verte", "yellow": "jaune", "purple": "violette",
                       "orange": "orange", "black": "noire", "white": "blanche", "pink": "rose", "brown": "marron",
                       "gray": "grise", "silver": "argent"}),
    "es": dict(prefix="Datos: ", join=" ",
               templates={"city": "{n} vive en {v}.", "color": "A {n} le gusta el color {v}.",
                          "number": "El número de la suerte de {n} es {v}."},
               cities={"Oslo": "Oslo", "Lima": "Lima", "Cairo": "El Cairo", "Tokyo": "Tokio", "Dublin": "Dublín",
                       "Quito": "Quito", "Hanoi": "Hanói", "Perth": "Perth", "Lagos": "Lagos", "Turin": "Turín",
                       "Bogota": "Bogotá", "Kyoto": "Kioto", "Riga": "Riga", "Nairobi": "Nairobi",
                       "Lisbon": "Lisboa", "Seoul": "Seúl"},
               # "el color" is masculine: the masculine singular, the dictionary form
               colors={"red": "rojo", "blue": "azul", "green": "verde", "yellow": "amarillo", "purple": "morado",
                       "orange": "naranja", "black": "negro", "white": "blanco", "pink": "rosa", "brown": "marrón",
                       "gray": "gris", "silver": "plateado"}),
    "ru": dict(prefix="Факты: ", join=" ",
               # "в городе Осло": the city in apposition keeps its nominative; "любит красный цвет": masculine
               # nominative (= accusative of the inanimate "цвет"); the number sentence keeps the name the subject
               templates={"city": "{n} живёт в городе {v}.", "color": "{n} любит {v} цвет.",
                          "number": "{n} считает число {v} счастливым."},
               cities={"Oslo": "Осло", "Lima": "Лима", "Cairo": "Каир", "Tokyo": "Токио", "Dublin": "Дублин",
                       "Quito": "Кито", "Hanoi": "Ханой", "Perth": "Перт", "Lagos": "Лагос", "Turin": "Турин",
                       "Bogota": "Богота", "Kyoto": "Киото", "Riga": "Рига", "Nairobi": "Найроби",
                       "Lisbon": "Лиссабон", "Seoul": "Сеул"},
               colors={"red": "красный", "blue": "синий", "green": "зелёный", "yellow": "жёлтый",
                       "purple": "фиолетовый", "orange": "оранжевый", "black": "чёрный", "white": "белый",
                       "pink": "розовый", "brown": "коричневый", "gray": "серый", "silver": "серебристый"}),
    "zh": dict(prefix="事实：", join="",
               templates={"city": "{n}住在{v}。", "color": "{n}喜欢{v}。", "number": "{n}的幸运数字是{v}。"},
               cities={"Oslo": "奥斯陆", "Lima": "利马", "Cairo": "开罗", "Tokyo": "东京", "Dublin": "都柏林",
                       "Quito": "基多", "Hanoi": "河内", "Perth": "珀斯", "Lagos": "拉各斯", "Turin": "都灵",
                       "Bogota": "波哥大", "Kyoto": "京都", "Riga": "里加", "Nairobi": "内罗毕", "Lisbon": "里斯本",
                       "Seoul": "首尔"},
               colors={"red": "红色", "blue": "蓝色", "green": "绿色", "yellow": "黄色", "purple": "紫色",
                       "orange": "橙色", "black": "黑色", "white": "白色", "pink": "粉色", "brown": "棕色",
                       "gray": "灰色", "silver": "银色"}),
    "ja": dict(prefix="事実：", join="",
               # "the color Draash likes is red": the plain color nouns, no "オレンジ" = the fruit ambiguity
               templates={"city": "{n}は{v}に住んでいます。", "color": "{n}の好きな色は{v}です。",
                          "number": "{n}のラッキーナンバーは{v}です。"},
               cities={"Oslo": "オスロ", "Lima": "リマ", "Cairo": "カイロ", "Tokyo": "東京", "Dublin": "ダブリン",
                       "Quito": "キト", "Hanoi": "ハノイ", "Perth": "パース", "Lagos": "ラゴス", "Turin": "トリノ",
                       "Bogota": "ボゴタ", "Kyoto": "京都", "Riga": "リガ", "Nairobi": "ナイロビ",
                       "Lisbon": "リスボン", "Seoul": "ソウル"},
               colors={"red": "赤", "blue": "青", "green": "緑", "yellow": "黄色", "purple": "紫",
                       "orange": "オレンジ", "black": "黒", "white": "白", "pink": "ピンク", "brown": "茶色",
                       "gray": "灰色", "silver": "銀色"}),
    "ar": dict(prefix="حقائق: ", join=" ",
               # "اللون الأحمر": the adjective takes the article of "اللون"; "رقم Draash المحظوظ": "Draash's lucky number"
               templates={"city": "{n} يعيش في {v}.", "color": "{n} يحب اللون {v}.",
                          "number": "رقم {n} المحظوظ هو {v}."},
               cities={"Oslo": "أوسلو", "Lima": "ليما", "Cairo": "القاهرة", "Tokyo": "طوكيو", "Dublin": "دبلن",
                       "Quito": "كيتو", "Hanoi": "هانوي", "Perth": "بيرث", "Lagos": "لاغوس", "Turin": "تورينو",
                       "Bogota": "بوغوتا", "Kyoto": "كيوتو", "Riga": "ريغا", "Nairobi": "نيروبي", "Lisbon": "لشبونة",
                       "Seoul": "سول"},
               colors={"red": "الأحمر", "blue": "الأزرق", "green": "الأخضر", "yellow": "الأصفر",
                       "purple": "البنفسجي", "orange": "البرتقالي", "black": "الأسود", "white": "الأبيض",
                       "pink": "الوردي", "brown": "البني", "gray": "الرمادي", "silver": "الفضي"}),
    "ko": dict(prefix="사실: ", join=" ",
               # "씨" after the name: particles then follow "씨" (vowel), whatever the name's last sound
               templates={"city": "{n} 씨는 {v}에 삽니다.", "color": "{n} 씨가 좋아하는 색은 {v}입니다.",
                          "number": "{n} 씨의 행운의 숫자는 {v}입니다."},
               cities={"Oslo": "오슬로", "Lima": "리마", "Cairo": "카이로", "Tokyo": "도쿄", "Dublin": "더블린",
                       "Quito": "키토", "Hanoi": "하노이", "Perth": "퍼스", "Lagos": "라고스", "Turin": "토리노",
                       "Bogota": "보고타", "Kyoto": "교토", "Riga": "리가", "Nairobi": "나이로비", "Lisbon": "리스본",
                       "Seoul": "서울"},
               colors={"red": "빨강", "blue": "파랑", "green": "초록", "yellow": "노랑", "purple": "보라",
                       "orange": "주황", "black": "검정", "white": "하양", "pink": "분홍", "brown": "갈색",
                       "gray": "회색", "silver": "은색"}),
}
LATIN = {"en", "de", "fr", "es"}   # scripts with word boundaries in the regex sense: match local values as words
# Other spellings of a local value that also count as "the local value" in an answer (matched as words in Latin
# scripts, as substrings elsewhere, case-insensitive).
EXTRA_FORMS = {
    "de": {"white": ["weiss"], "purple": ["violett"]},
    "fr": {"blue": ["bleu"], "green": ["vert"], "purple": ["violet"], "black": ["noir"], "white": ["blanc"],
           "gray": ["gris"], "Cairo": ["Caire"]},
    "ru": {"green": ["зеленый"], "yellow": ["желтый"], "black": ["черный"]},
    "zh": {c: [v[0]] for c, v in LANGS["zh"]["colors"].items()},   # 红 for 红色
    "ja": {"orange": ["オレンジ"], "yellow": ["黄"], "brown": ["茶"], "gray": ["灰"], "silver": ["銀"]},
    "ar": {c: [v[2:]] for c, v in LANGS["ar"]["colors"].items()},   # أحمر for الأحمر
}
CONDS_V15A = ["vektor", "wrong message", "text", "qwen text"]
EXTRA_V15A = ["mean message", "vektor, centered"]   # optional (--conds): the coordinator's extras
CONTROLS = {"wrong message", "wrong reply", "mean message"}


def local_value(lang, kind, value):
    """The English value as the card writes it in this language."""
    if kind == "number":
        return value
    return LANGS[lang]["cities" if kind == "city" else "colors"][value]


@dataclass
class Rendered:
    lang: str
    prefix: str
    card: str
    spans: list   # (start, end, role, key) in card coordinates; role "name" or a kind, key the name or the English value

    @property
    def text(self):
        return self.prefix + self.card

    @property
    def text_spans(self):
        return [(s + len(self.prefix), e + len(self.prefix), role, key) for s, e, role, key in self.spans]


def fill(lang, kind, name, value):
    """One sentence and the spans of its name and value in it."""
    t = LANGS[lang]["templates"][kind]
    i, j = t.index("{n}"), t.index("{v}")
    assert i < j, f"{lang} {kind}: the name must come before the value"
    before, mid, after = t[:i], t[i + 3:j], t[j + 3:]
    if lang == "fr" and before.endswith("de ") and name[0] in "AEIOUY":
        before = before[:-3] + "d'"   # "Le nombre porte-bonheur d'Ashka"
    ns = len(before)
    vs = ns + len(name) + len(mid)
    return before + name + mid + value + after, (ns, ns + len(name)), (vs, vs + len(value))


def render(card, lang):
    """An English card (cards.make_card) in language lang, sentence by sentence in the card's order."""
    L = LANGS[lang]
    facts = list(FACT.finditer(card))
    if " ".join(m.group(0) for m in facts) != card:
        raise ValueError(f"not a fact card: {card!r}")
    parts, spans, pos = [], [], 0
    for k, m in enumerate(facts):
        name, kind, value = m.group("name"), REL[m.group("rel")], m.group("value")
        sentence, (ns, ne), (vs, ve) = fill(lang, kind, name, local_value(lang, kind, value))
        if k:
            parts.append(L["join"])
            pos += len(L["join"])
        spans += [(pos + ns, pos + ne, "name", name), (pos + vs, pos + ve, kind, value)]
        parts.append(sentence)
        pos += len(sentence)
    return Rendered(lang, L["prefix"], "".join(parts), spans)


def offsets(tok, text):
    return tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def pieces(offs, a, b):
    """The tokens that overlap characters a..b (cards.message_tokens's rule)."""
    return [i for i, (s, e) in enumerate(offs) if s < b and e > a]


def message_spans(spans):
    """The spans the message is made from: each name at its first mention, in alphabetical order, then every value
    in card order."""
    first = {}
    for s, e, role, key in spans:
        if role == "name":
            first.setdefault(key, (s, e, role, key))
    return [first[n] for n in sorted(first)] + [x for x in spans if x[2] != "name"]


def last_pieces(tok, text, spans, offs=None):
    """The "last-pieces" positions of cards.message_tokens for any text whose name and value spans are known
    (spans in text coordinates, prefix included): the last piece of each span of message_spans()."""
    offs = offsets(tok, text) if offs is None else offs
    return [pieces(offs, s, e)[-1] for s, e, _, _ in message_spans(spans)]


def straddles(tok, text, spans, offs=None):
    """For each message span: its last piece, and what else that piece covers.

    neighbour: the last piece also covers characters outside the span (a leading space does not count: byte-level
    pieces carry the space before a word). ambiguous: the last piece also covers another name or value, or is the
    last piece of another message span too, or the span has no piece at all."""
    offs = offsets(tok, text) if offs is None else offs
    out, taken = [], {}
    for s, e, role, key in message_spans(spans):
        ps = pieces(offs, s, e)
        if not ps:
            out.append(dict(role=role, key=key, ambiguous=True, neighbour=False, piece=None))
            continue
        lp = ps[-1]
        a, b = offs[lp]
        before, after = (text[a:s] if a < s else ""), (text[e:b] if b > e else "")
        others = [x for x in spans if (x[0], x[1]) != (s, e) and x[0] < b and x[1] > a]
        ambiguous = bool(others) or lp in taken
        taken[lp] = key
        out.append(dict(role=role, key=key, piece=text[a:b], before=before, after=after, ambiguous=ambiguous,
                        neighbour=bool(before.strip()) or bool(after)))
    return out


def held_out(n):
    rng = random.Random(10_000)   # run.evaluate's held-out questions
    return [make_example(rng, 2) for _ in range(n)]


# ---------------------------------------------------------------------------------------------------- check

def cmd_check(a):
    """Tokenizer-only checks: the renderer, the position rule against cards.message_tokens, straddling pieces."""
    from transformers import AutoTokenizer
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    toks = {"qwen": AutoTokenizer.from_pretrained(QWEN), "smollm2": AutoTokenizer.from_pretrained(SMOL)}
    rng = random.Random(a.seed)
    cards = [make_card(rng, 2)[0] for _ in range(a.n)]
    held = [e.card for e in held_out(300)]

    # 1. English: the renderer is the identity, and the positions are exactly cards.message_tokens's
    for card in cards + held:
        r = render(card, "en")
        assert r.card == card and r.text == PREFIX + card, card
    for tname, tok in toks.items():
        for card in cards:
            r = render(card, "en")
            mine = last_pieces(tok, r.text, r.text_spans)
            ref = message_tokens(tok, card, "last-pieces")
            assert mine == ref, (tname, card, mine, ref)
    say(f"en: render(card, 'en') == card on {len(cards)} random cards (seed {a.seed}) and the 300 held-out ones; "
        f"last_pieces == cards.message_tokens(tok, card, 'last-pieces') on all {len(cards)} for both tokenizers")

    # 2. every language: the spans hold exactly the names and local values; no ambiguous last piece
    say()
    say("Last pieces that also cover characters outside their span (a leading space not counted), "
        f"on {len(cards)} random cards: names (first mentions) / values, and how many are ambiguous")
    stats = {}
    for lang in LANGS:
        for card in cards:
            r = render(card, lang)
            for s, e, role, key in r.spans:
                want = key if role == "name" else local_value(lang, role, key)
                assert r.card[s:e] == want, (lang, r.card, s, e, want)
        for tname, tok in toks.items():
            names = values = names_n = values_n = amb = 0
            examples, lens, last_value_pieces = [], [], {}
            for card in cards:
                r = render(card, lang)
                offs = offsets(tok, r.text)
                lens.append(len(offs))
                for x in straddles(tok, r.text, r.text_spans, offs):
                    is_name = x["role"] == "name"
                    names_n += is_name
                    values_n += not is_name
                    amb += x["ambiguous"]
                    if x["neighbour"]:
                        names += is_name
                        values += not is_name
                        if len(examples) < 4:
                            examples.append(f"{x['key']!r}: piece {x['piece']!r} (before {x['before']!r}, after {x['after']!r})")
                    if not is_name and x["role"] != "number":
                        last_value_pieces.setdefault(x["piece"].strip(), set()).add(x["key"])
            shared = {p: sorted(v) for p, v in last_value_pieces.items() if len(v) > 1}
            stats[(lang, tname)] = dict(names=names, names_n=names_n, values=values, values_n=values_n,
                                        ambiguous=amb, mean_tokens=sum(lens) / len(lens), shared=shared)
            say(f"  {lang} {tname:8s}: names {names}/{names_n}  values {values}/{values_n}  ambiguous {amb}  "
                f"({sum(lens) / len(lens):.1f} pieces per card with prefix)" +
                (f"  e.g. {'; '.join(examples)}" if examples else ""))
            if shared and tname == "qwen":
                say(f"      city/color last pieces shared by several values: " +
                    "; ".join(f"{p!r}: {', '.join(v)}" for p, v in sorted(shared.items())))
            assert amb == 0, f"{lang} {tname}: {amb} ambiguous last pieces"
    say()
    say("No ambiguous last piece in any language, for either tokenizer.")

    # 3. one held-out card per language, for reading the translations
    say()
    say("The first held-out card in every language (Qwen's last pieces marked [..]):")
    for lang in LANGS:
        r = render(held[0], lang)
        offs = offsets(toks["qwen"], r.text)
        marks = sorted(offs[i] for i in last_pieces(toks["qwen"], r.text, r.text_spans))
        shown, at = "", 0
        for s, e in marks:
            shown += r.text[at:s] + "[" + r.text[s:e] + "]"
            at = e
        say(f"  {lang}: {shown + r.text[at:]}")
    say()
    say("Every city and color:")
    for lang in LANGS:
        if lang != "en":
            say(f"  {lang}: " + ", ".join(f"{c}={v}" for c, v in LANGS[lang]["cities"].items()))
            say(f"  {lang}: " + ", ".join(f"{c}={v}" for c, v in LANGS[lang]["colors"].items()))
    (out_dir / "check.txt").write_text("\n".join(lines) + "\n")
    with open(out_dir / "cards.txt", "w") as f:   # the first 20 held-out cards in every language
        for card in held[:20]:
            for lang in LANGS:
                f.write(f"{lang}: {render(card, lang).text}\n")
            f.write("\n")
    json.dump({f"{lang} {t}": v for (lang, t), v in stats.items()}, open(out_dir / "straddles.json", "w"),
              indent=1, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------------- scoring

def local_forms(lang, kind, value):
    """Spellings that count as giving the local value; none where it is the English value or a number."""
    if lang == "en" or kind == "number":
        return []
    forms = [local_value(lang, kind, value)] + EXTRA_FORMS.get(lang, {}).get(value, [])
    return [f.lower() for f in forms if f.lower() != value.lower()]


def gives_local(generated, lang, kind, value):
    g = generated.lower()
    for f in local_forms(lang, kind, value):
        if lang in LATIN:
            if re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", g):
                return True
        elif f in g:
            return True
    return False


def some_value(generated, question, kind):
    """Whether the answer names some value of the kind asked about (any of the 16 cities, 12 colors, or a number
    10-99), in English, among run.is_correct's words: a wrong answer that is still a city is not a garbled one."""
    from run import answer_words
    words = answer_words(generated, question)
    pool = {"city": {c.lower() for c in CITIES}, "color": set(COLORS), "number": {str(n) for n in range(10, 100)}}[kind]
    return any(w in pool for w in words)


def score(rows, conds, lang):
    """Per condition: right answers (English value), by kind, the other person's value, the local value, and wrong
    answers that are still a value of the kind asked (another city, color or number)."""
    from run import is_correct
    metrics = {}
    for c in conds:
        if not rows or c not in rows[0]:
            continue
        right = [is_correct(r[c], r["answer"], r["question"]) for r in rows]
        other = [r["other_answer"] != r["answer"] and is_correct(r[c], r["other_answer"], r["question"]) for r in rows]
        local = [not ok and gives_local(r[c], lang, r["kind"], r["answer"]) for r, ok in zip(rows, right)]
        differs = [bool(local_forms(lang, r["kind"], r["answer"])) for r in rows]
        valid = [not ok and some_value(r[c], r["question"], r["kind"]) for r, ok in zip(rows, right)]
        m = dict(right=sum(right), n=len(rows), other_person=sum(other), local=sum(local),
                 wrong_but_a_value=sum(valid),
                 right_where_local_differs=[sum(ok for ok, d in zip(right, differs) if d), sum(differs)])
        for k in KINDS:
            idx = [i for i, r in enumerate(rows) if r["kind"] == k]
            m[k] = [sum(right[i] for i in idx), len(idx)]
            m[k + " local"] = sum(local[i] for i in idx)
            m[k + " wrong but a value"] = sum(valid[i] for i in idx)
        metrics[c] = m
        for r, ok, lo in zip(rows, right, local):
            r[c + " ok"] = ok
            if lo:
                r[c + " local"] = True
    return metrics


def other_answer(e):
    """The other person's value of the kind asked about (cards.make_example questions)."""
    from exchange import other_question
    return other_question(e)[1]


def merge_old(out_dir, lang, rows, conds):
    """Add the answers of conditions an earlier run of the same questions saved (so that conditions can be run in
    separate invocations), and the earlier run's extra fields. Returns the earlier metrics file's extra fields."""
    f = out_dir / f"answers-{lang}.json"
    if not f.exists():
        return {}
    old = json.load(open(f))
    if len(old) != len(rows) or any((o["card"], o["question"]) != (r["card"], r["question"]) for o, r in zip(old, rows)):
        print(f"  {f} holds other questions: not merged", flush=True)
        return {}
    for o, r in zip(old, rows):
        for c in conds:
            if c in o and c not in r:
                r[c] = o[c]
    g = out_dir / f"metrics-{lang}.json"
    return {k: v for k, v in json.load(open(g)).items() if k != "metrics"} if g.exists() else {}


def save_lang(out_dir, lang, rows, metrics, extra):
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out_dir / f"answers-{lang}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(metrics=metrics, **extra), open(out_dir / f"metrics-{lang}.json", "w"), indent=1,
              ensure_ascii=False)


def fmt(m, key="right"):
    return f"{m[key]}/{m['n']}" if m else "-"


def cmd_table(a):
    """metrics.json and table.md from the per-language metrics files of one output folder."""
    out_dir = Path(a.dir)
    per = {}
    for lang in list(LANGS):
        f = out_dir / f"metrics-{lang}.json"
        if f.exists():
            per[lang] = json.load(open(f))
    if not per:
        print(f"no metrics-<lang>.json in {out_dir}")
        return
    first = next(iter(per.values()))
    conds = list(first["metrics"])
    meta = {k: v for k, v in first.items() if k not in ("metrics", "seconds", "straddles", "mean_tokens")}
    json.dump(dict(meta, languages=per), open(out_dir / "metrics.json", "w"), indent=1, ensure_ascii=False)
    lines = [f"# {out_dir.name}", "", f"right answers (the English value) out of {first['metrics'][conds[0]]['n']}; "
             "'local' = answers that give the value as the card wrote it in that language instead", ""]
    conds = list(dict.fromkeys(c for d in per.values() for c in d["metrics"]))   # every condition any language has
    head = "| language | " + " | ".join(conds) + " | " + " | ".join(f"{c}: local" for c in conds
                                                                    if c not in CONTROLS) + " |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for lang, d in per.items():
        m = d["metrics"]
        lines.append(f"| {lang} | " + " | ".join(fmt(m.get(c)) for c in conds) + " | " +
                     " | ".join(str(m[c]["local"]) if c in m else "-" for c in conds if c not in CONTROLS) + " |")
    lines += ["", "by kind (right / questions of that kind): city, color, number", ""]
    head = "| language | " + " | ".join(conds) + " |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for lang, d in per.items():
        m = d["metrics"]
        lines.append(f"| {lang} | " + " | ".join(
            " / ".join(f"{m[c][k][0]}/{m[c][k][1]}" for k in KINDS) if c in m else "-" for c in conds) + " |")
    if any("other query" in d["metrics"] for d in per.values()):
        lines += ["", "other query: the receiver gives the other person's value (where the two values differ)", ""]
        for lang, d in per.items():
            m = d["metrics"].get("other query")
            if m:
                lines.append(f"- {lang}: {m['gives other'][0]}/{m['gives other'][1]}")
    (out_dir / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------------- v15a

def cmd_v15a(a):
    """The one-way channel v15a with the card in other languages, plus the two text baselines."""
    import torch
    from exchange import DEMO_Q, Answerer
    from run import Receiver, Sender, pick_device
    from translator import TokenTranslator

    ck = torch.load(a.ckpt, map_location="cpu")
    targs, config = ck["args"], dict(ck["config"])
    assert config.pop("kind") == "per_token" and targs["keep"] == "last-pieces", "expects a v15-style checkpoint"
    device = pick_device()
    t0 = time.time()
    sender = Sender(targs["sender"], targs["src_depth"], getattr(torch, targs["sender_dtype"]), device)
    receiver = Receiver(targs["receiver"], getattr(torch, targs["receiver_dtype"]), device)
    translator = TokenTranslator(**config).to(device)
    translator.load_state_dict(ck["state"])
    translator.eval()
    # Qwen answering in words: exchange.py's worked example and prompt (style "demo", the best words prompt in
    # answer_probe.py), sharing the sender's weights
    qwen = Answerer(targs["sender"], targs["src_depth"], getattr(torch, targs["sender_dtype"]), style="demo",
                    demo=DEMO_Q, loaded=(sender.tok, sender.model)) if "qwen text" in a.conds else None
    print(f"device={device}; sender layer {sender.layer}; translator {a.ckpt} ({config}); "
          f"models loaded in {time.time() - t0:.0f}s", flush=True)

    def encode(rends):
        """run.Sender.encode with each card's own prefix: Qwen's states, attention mask, and the message positions."""
        enc = sender.tok([r.text for r in rends], return_tensors="pt", padding=True).to(device)
        h = sender.model(**enc, output_hidden_states=True).hidden_states[sender.layer].float()
        m, pos, offs = enc.attention_mask, [], []
        for k, r in enumerate(rends):
            o = offsets(sender.tok, r.text)
            if len(o) != int(m[k].sum()):
                raise ValueError(f"{len(o)} pieces for {int(m[k].sum())} sender tokens: {r.text!r}")
            pos.append(m[k].nonzero().squeeze(1)[last_pieces(sender.tok, r.text, r.text_spans, o)])
            offs.append(o)
        return h, m, pos, offs

    def message_means(lang):
        """Language-mean centering (Libovicky et al. 2020): Qwen's mean state at the name positions and at the value
        positions of the message, over 200 cards from the training distribution (Random(123), not the eval seed)."""
        rng = random.Random(123)
        rends = [render(make_card(rng, 2)[0], lang) for _ in range(200)]
        names, values = [], []
        with torch.no_grad():
            for i in range(0, len(rends), 16):
                h, _, pos, _ = encode(rends[i:i + 16])
                for k, p in enumerate(pos):
                    names.append(h[k, p[:2]])    # two people: message_spans() puts the 2 names first
                    values.append(h[k, p[2:]])
        return torch.cat(names).mean(0), torch.cat(values).mean(0)

    centering = "vektor, centered" in a.conds
    mean_en = message_means("en") if centering else None
    exs = held_out(a.n)
    out_dir = Path(a.out)
    for lang in a.langs:
        t1 = time.time()
        rends = [render(e.card, lang) for e in exs]
        msgs, centered, strad, ntok = [], [], [], []
        if centering:
            mean_l = message_means(lang)
            shift = [en - l for en, l in zip(mean_en, mean_l)]   # (name, value): mean English state - mean state in lang
        with torch.no_grad():
            for i in range(0, len(exs), 16):
                b = rends[i:i + 16]
                h, m, pos, offs = encode(b)
                kept = torch.zeros_like(m)
                for k, (r, p) in enumerate(zip(b, pos)):
                    if lang == "en":
                        assert p.tolist() == message_tokens(sender.tok, exs[i + k].card, "last-pieces")
                    kept[k, p] = 1   # run.keep_positions
                    strad += straddles(sender.tok, r.text, r.text_spans, offs[k])
                    ntok.append(len(offs[k]))
                msg, _ = translator(h, kept)
                msgs += [msg[k][p] for k, p in enumerate(pos)]   # run.arrange: names, then values
                if centering and lang != "en":
                    h2 = h.clone()
                    for k, p in enumerate(pos):
                        h2[k, p[:2]] += shift[0]
                        h2[k, p[2:]] += shift[1]
                    msg2, _ = translator(h2, kept)
                    centered += [msg2[k][p] for k, p in enumerate(pos)]
        wrong = msgs[1:] + msgs[:1]   # each question with the next card's message
        mean_msg = torch.stack(msgs).mean(0)   # the same for every question: the language's average message
        rows = []
        for j, (e, r, msg, other) in enumerate(zip(exs, rends, msgs, wrong)):
            row = dict(card=e.card, card_l=r.text, question=e.question, answer=e.answer, kind=e.kind,
                       local=local_value(lang, e.kind, e.answer), other_answer=other_answer(e))
            if "vektor" in a.conds:
                row["vektor"] = receiver.answer_from_message(msg, e.question)
            if "wrong message" in a.conds:
                row["wrong message"] = receiver.answer_from_message(other, e.question)
            if "mean message" in a.conds:
                row["mean message"] = receiver.answer_from_message(mean_msg, e.question)
            if centering:   # in English the shift is zero, so the centered message is the message itself
                row["vektor, centered"] = (row.get("vektor") or receiver.answer_from_message(msg, e.question)) \
                    if lang == "en" else receiver.answer_from_message(centered[j], e.question)
            if "text" in a.conds:
                row["text"] = receiver.answer_from_text(r.card, e.question)
            if qwen is not None:
                qwen.head = r.prefix
                row["qwen text"] = qwen.own_answer(r.card, qwen.text_query(e.question))
            rows.append(row)
        old_extra = merge_old(out_dir, lang, rows, CONDS_V15A + EXTRA_V15A)
        metrics = score(rows, CONDS_V15A + EXTRA_V15A, lang)
        extra = dict(old_extra, checkpoint=a.ckpt, sender_layer=sender.layer, prefix=LANGS[lang]["prefix"],
                     mean_tokens=sum(ntok) / len(ntok), seconds=time.time() - t1,
                     straddles=dict(names=sum(x["neighbour"] for x in strad if x["role"] == "name"),
                                    values=sum(x["neighbour"] for x in strad if x["role"] != "name"),
                                    spans=len(strad), ambiguous=sum(x["ambiguous"] for x in strad)))
        if "mean message" in a.conds:   # the mean of unit-norm-times-tgt_norm vectors is shorter than a message vector
            extra["mean_message_norm_ratio"] = (mean_msg.norm(dim=-1).mean() / translator.tgt_norm).item()
        if centering:
            extra["centering_shift_norm"] = dict(name=shift[0].norm().item(), value=shift[1].norm().item(),
                                                 name_state_norm=mean_l[0].norm().item(),
                                                 value_state_norm=mean_l[1].norm().item())
        save_lang(out_dir, lang, rows, metrics, extra)
        print(f"{lang}: " + "  ".join(f"{c} {fmt(m)} (local {m['local']}; " +
                                       "/".join(f"{m[k][0]}" for k in KINDS) + ")" for c, m in metrics.items()) +
              f"  [{time.time() - t1:.0f}s]", flush=True)
    cmd_table(argparse.Namespace(dir=a.out))


# ---------------------------------------------------------------------------------------------------- two-way

def cmd_twoway(a):
    """exchange.py's two-way exchange (ask, Qwen's one-vector reply, answer) with the card in other languages."""
    import torch
    import exchange
    from run import Receiver
    from translator import TokenTranslator

    run_dir = Path(a.run)
    cfg = json.load(open(run_dir / "config.json"))
    args = argparse.Namespace(**{**dict(task="card", entities=2), **cfg})   # v16c's config predates --task
    device = exchange.device
    t0 = time.time()
    receiver = Receiver(args.receiver, getattr(torch, args.receiver_dtype), device)
    answerer = exchange.Answerer(args.sender, args.src_depth, getattr(torch, args.sender_dtype), args.style,
                                 demo=exchange.DEMOS.get(args.task, exchange.DEMO_Q))
    asker = exchange.Asker(receiver, args.ask_depth)
    nets = {}
    for name in ("ask", "reply"):
        ck = torch.load(run_dir / f"{name}.pt", map_location="cpu")
        config = dict(ck["config"])
        config.pop("kind")
        nets[name] = TokenTranslator(**config).to(device)
        nets[name].load_state_dict(ck["state"])
        nets[name].eval()
    ask, reply = nets["ask"], nets["reply"]
    print(f"device={device}; {run_dir}: task {args.task}, style {args.style}, reply from Qwen layer {answerer.layer}, "
          f"ask from SmolLM2 layer {asker.layer}; tgt_norm ask {ask.tgt_norm:.4f} (Qwen's {answerer.embed_norm:.4f}), "
          f"reply {reply.tgt_norm:.4f} (SmolLM2's {receiver.embed_norm:.4f}); loaded in {time.time() - t0:.0f}s",
          flush=True)
    exs = exchange.examples(random.Random(10_000), args, a.n)   # exchange.evaluate's held-out questions
    others = [exchange.other_ask(e) for e in exs]
    queries, other_queries = [], []
    with torch.no_grad():   # the queries do not depend on the card's language: made once, in evaluate's batches
        for i in range(0, len(exs), 16):
            b = exs[i:i + 16]
            queries += exchange.ask_queries(asker, ask, [exchange.ask_text(e) for e in b])
            if "other query" in a.conds:
                other_queries += exchange.ask_queries(asker, ask, [o[0] for o in others[i:i + 16]])
    out_dir = Path(a.out)
    for lang in a.langs:
        t1 = time.time()
        rends = [render(e.card, lang) for e in exs]
        answerer.head = LANGS[lang]["prefix"]   # "Fakten: <card>" where Qwen read "Facts: <card>"
        sent = {"vektor": [], "other query": []}
        with torch.no_grad():
            for i in range(0, len(exs), 16):
                cards = [r.card for r in rends[i:i + 16]]
                sent["vektor"] += exchange.replies(answerer, reply, cards, queries[i:i + 16], args.reply_len)
                if "other query" in a.conds:
                    sent["other query"] += exchange.replies(answerer, reply, cards, other_queries[i:i + 16],
                                                            args.reply_len)
        sent = {c: v for c, v in sent.items() if v}
        sent["wrong reply"] = sent["vektor"][1:] + sent["vektor"][:1]
        rows = []
        for j, (e, r, q) in enumerate(zip(exs, rends, queries)):
            row = dict(card=e.card, card_l=r.text, question=e.question, answer=e.answer, kind=e.kind,
                       local=local_value(lang, e.kind, e.answer), other_question=others[j][0],
                       other_answer=others[j][1])
            if hasattr(e, "notes"):
                row["notes"] = e.notes
            for c in ("vektor", "wrong reply", "other query"):
                if c in sent and (c in a.conds or c == "vektor"):
                    row[c] = receiver.answer_from_message(sent[c][j], e.question)
            if "sender's own answer" in a.conds:
                row["sender's own answer"] = answerer.own_answer(r.card, q)
            rows.append(row)
        conds = ["vektor", "wrong reply", "sender's own answer", "other query"]
        merge_old(out_dir, lang, rows, conds)
        metrics = score(rows, conds, lang)
        if "other query" in metrics:
            from run import is_correct
            differ = [r for r in rows if r["other_answer"] != r["answer"]]
            metrics["other query"]["gives other"] = [
                sum(is_correct(r["other query"], r["other_answer"], r["question"]) for r in differ), len(differ)]
        extra = dict(run=a.run, task=args.task, style=args.style, prefix=LANGS[lang]["prefix"],
                     seconds=time.time() - t1)
        save_lang(out_dir, lang, rows, metrics, extra)
        print(f"{lang}: " + "  ".join(f"{c} {fmt(m)} (local {m['local']}; " +
                                       "/".join(f"{m[k][0]}" for k in KINDS) + ")" for c, m in metrics.items()) +
              (f"  other query gives the other's value {metrics['other query']['gives other'][0]}/"
               f"{metrics['other query']['gives other'][1]}" if "other query" in metrics else "") +
              f"  [{time.time() - t1:.0f}s]", flush=True)
    cmd_table(argparse.Namespace(dir=a.out))


def cmd_rescore(a):
    """Recompute every metrics-<lang>.json of a folder from its saved answers (no model), then its table."""
    out_dir = Path(a.dir)
    for lang in LANGS:
        f, g = out_dir / f"answers-{lang}.json", out_dir / f"metrics-{lang}.json"
        if not (f.exists() and g.exists()):
            continue
        rows, old = json.load(open(f)), json.load(open(g))
        rows = [{k: v for k, v in r.items() if not k.endswith((" ok", " local"))} for r in rows]
        metrics = score(rows, CONDS_V15A + EXTRA_V15A + ["vektor", "wrong reply", "sender's own answer", "other query"],
                        lang)
        if "other query" in metrics:
            gives = old["metrics"].get("other query", {}).get("gives other")
            if gives:
                metrics["other query"]["gives other"] = gives
        save_lang(out_dir, lang, rows, metrics, {k: v for k, v in old.items() if k != "metrics"})
    cmd_table(argparse.Namespace(dir=a.dir))


def cmd_summary(a):
    """One language x condition table over the runs that exist (runs/babel-v15a, -v16c, -v17a)."""
    cols = [("v15a", "vektor", "v15a vektor"), ("v15a", "vektor, centered", "v15a vektor, centered"),
            ("v15a", "wrong message", "v15a wrong msg"), ("v15a", "mean message", "v15a mean msg"),
            ("v15a", "text", "SmolLM2 text"), ("v15a", "text:either", "SmolLM2 text, EN or local"),
            ("v15a", "qwen text", "Qwen text"), ("v15a", "qwen text:either", "Qwen text, EN or local"),
            ("v16c", "vektor", "v16c vektor"), ("v16c", "wrong reply", "v16c wrong reply"),
            ("v16c", "sender's own answer", "v16c Qwen's own"),
            ("v16c", "sender's own answer:either", "v16c Qwen's own, EN or local"),
            ("v16c", "other query:other", "v16c other query → other's value"),
            ("v17a", "vektor", "v17a vektor"), ("v17a", "wrong reply", "v17a wrong reply"),
            ("v17a", "sender's own answer", "v17a Qwen's own"),
            ("v17a", "sender's own answer:either", "v17a Qwen's own, EN or local"),
            ("v17a", "other query:other", "v17a other query → other's value")]
    runs = {}
    for r in ("v15a", "v16c", "v17a"):
        f = Path(a.runs) / f"babel-{r}" / "metrics.json"
        if f.exists():
            runs[r] = json.load(open(f))["languages"]
    cols = [c for c in cols if c[0] in runs and any(c[1].split(":")[0] in d["metrics"] for d in runs[c[0]].values())]

    def cell(run, cond, lang):
        d = runs[run].get(lang)
        if not d:
            return ""
        name, _, part = cond.partition(":")
        m = d["metrics"].get(name)
        if not m:
            return ""
        if part == "local":
            return f"{m['local']}"
        if part == "either":   # the English value or the value as the card wrote it: right either way
            return f"{m['right'] + m['local']}/{m['n']}"
        if part == "other":
            return f"{m['gives other'][0]}/{m['gives other'][1]}" if "gives other" in m else ""
        return f"{m['right']}/{m['n']}"

    lines = ["| language | " + " | ".join(c[2] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for lang in LANGS:
        if any(lang in runs[r] for r in runs):
            lines.append(f"| {lang} | " + " | ".join(cell(r, c, lang) for r, c, _ in cols) + " |")
    lines += ["", "vektor by kind (city / color / number, right of asked):", ""]
    vk = [r for r in runs if any("vektor" in d["metrics"] for d in runs[r].values())]
    lines += ["| language | " + " | ".join(f"{r} vektor" for r in vk) + " | SmolLM2 text | Qwen text |",
              "|---" * (len(vk) + 3) + "|"]
    for lang in LANGS:
        row = []
        for r, c in [(r, "vektor") for r in vk] + [("v15a", "text"), ("v15a", "qwen text")]:
            m = runs.get(r, {}).get(lang, {}).get("metrics", {}).get(c)
            row.append(" / ".join(f"{m[k][0]}/{m[k][1]}" for k in KINDS) if m else "")
        if any(row):
            lines.append(f"| {lang} | " + " | ".join(row) + " |")
    # does a value get through because the card spells it as English does? numbers (always the same digits), cities
    # and colors written as in English (de "Oslo", es "Lima"), and cities and colors written otherwise
    lines += ["", "by how the card writes the value (right of asked): numbers / cities and colors spelled as in English / "
              "cities and colors spelled otherwise", ""]
    splits = [(r, c) for r, c in (("v15a", "vektor"), ("v15a", "text"), ("v15a", "qwen text"), ("v16c", "vektor"),
                                  ("v17a", "vektor")) if r in runs]
    lines += ["| language | " + " | ".join(f"{r} {c}" for r, c in splits) + " |", "|---" * (len(splits) + 1) + "|"]
    for lang in LANGS:
        row = []
        for r, c in splits:
            m = runs[r].get(lang, {}).get("metrics", {}).get(c)
            if not m:
                row.append("")
                continue
            num, (dr, dn) = m["number"], m["right_where_local_differs"]
            same_r, same_n = m["right"] - num[0] - dr, m["n"] - num[1] - dn
            row.append(f"{num[0]}/{num[1]} / {same_r}/{same_n} / {dr}/{dn}")
        if any(row):
            lines.append(f"| {lang} | " + " | ".join(row) + " |")
    out = Path(a.runs) / "babel-summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="tokenizer-only checks of the renderer and the position rule")
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--seed", type=int, default=1234)
    c.add_argument("--out", default="runs/babel-check")
    v = sub.add_parser("v15a", help="the one-way channel and the text baselines")
    v.add_argument("--ckpt", default="runs/v15a-last-pieces/translator.pt")
    v.add_argument("--langs", nargs="+", default=list(LANGS), choices=list(LANGS))
    v.add_argument("--conds", nargs="+", default=CONDS_V15A, choices=CONDS_V15A + EXTRA_V15A)
    v.add_argument("--n", type=int, default=300)
    v.add_argument("--out", default="runs/babel-v15a")
    t = sub.add_parser("twoway", help="exchange.py's two-way channel")
    t.add_argument("--run", required=True, help="a run folder with ask.pt, reply.pt and config.json")
    t.add_argument("--langs", nargs="+", default=list(LANGS), choices=list(LANGS))
    t.add_argument("--conds", nargs="+", default=["vektor", "wrong reply", "sender's own answer", "other query"],
                   choices=["vektor", "wrong reply", "sender's own answer", "other query"])
    t.add_argument("--n", type=int, default=300)
    t.add_argument("--out", required=True)
    tb = sub.add_parser("table", help="metrics.json and table.md from the per-language files")
    tb.add_argument("dir")
    s = sub.add_parser("summary", help="one language x condition table over runs/babel-v15a, -v16c, -v17a")
    s.add_argument("--runs", default="runs")
    rs = sub.add_parser("rescore", help="recompute the metrics of a folder from its saved answers (no model)")
    rs.add_argument("dir")
    a = p.parse_args()
    {"check": cmd_check, "v15a": cmd_v15a, "twoway": cmd_twoway, "table": cmd_table, "summary": cmd_summary,
     "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    main()

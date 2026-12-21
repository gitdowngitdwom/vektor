# Babel: the channel with the card in another language

Every channel so far (v15a, v16c, v17a) was trained on English cards only. Babel asks whether it still
works when Qwen reads the same card in another language, while SmolLM2, which barely reads Chinese,
Russian or Japanese, still gets the English question and must answer in English ("Oslo", "red", "84").
If the vectors carry meanings rather than English words, the channel should hold up while SmolLM2
reading the same card as text falls apart.

## What was run

`babel.py` renders each English card (parsed with `cards.FACT`, sentences kept in the card's order) in
another language, and returns the text and the character span of every name and value. Names stay
exactly as they are (Latin script), numbers stay digits, cities and colors take their usual local names,
and the "Facts: " prefix is translated. Every sentence puts the name before the value, as English does,
so that when Qwen reaches a value's last piece it has already read whose value it is.

| | prefix | city | color | number |
|---|---|---|---|---|
| en | `Facts: ` | {n} lives in {v}. | {n} likes the color {v}. | {n}'s lucky number is {v}. |
| de | `Fakten: ` | {n} wohnt in {v}. | {n} mag die Farbe {v}. | {n} hat die Glückszahl {v}. |
| fr | `Faits : ` | {n} habite {v}. | {n} aime la couleur {v}. | Le nombre porte-bonheur de {n} est {v}. |
| es | `Datos: ` | {n} vive en {v}. | A {n} le gusta el color {v}. | El número de la suerte de {n} es {v}. |
| ru | `Факты: ` | {n} живёт в городе {v}. | {n} любит {v} цвет. | {n} считает число {v} счастливым. |
| zh | `事实：` | {n}住在{v}。 | {n}喜欢{v}。 | {n}的幸运数字是{v}。 |
| ja | `事実：` | {n}は{v}に住んでいます。 | {n}の好きな色は{v}です。 | {n}のラッキーナンバーは{v}です。 |
| ar | `حقائق: ` | {n} يعيش في {v}. | {n} يحب اللون {v}. | رقم {n} المحظوظ هو {v}. |
| ko | `사실: ` | {n} 씨는 {v}에 삽니다. | {n} 씨가 좋아하는 색은 {v}입니다. | {n} 씨의 행운의 숫자는 {v}입니다. |

zh and ja sentences join with no space, the others with one. The 16 cities and 12 colors in each
language are in `babel.LANGS` and listed in `runs/babel-check/check.txt`; for example Cairo is Kairo,
Le Caire, El Cairo, Каир, 开罗, カイロ, القاهرة, 카이로, and Lisbon is Lissabon, Lisbonne, Lisboa,
Лиссабон, 里斯本, リスボン, لشبونة, 리스본. Choices worth knowing:

- **fr:** "habiter" takes the city directly ("Draash habite Le Caire"); "habite à" would force "au Caire".
  The color agrees with "la couleur" (bleue, verte, violette, noire, blanche, grise; rouge, jaune, rose,
  orange, marron, argent do not change): the one place a value is not in its dictionary form. "de"
  becomes "d'" before a name that starts with a vowel ("Le nombre porte-bonheur d'Ashka").
- **ru:** the city stands in apposition to "городе" and keeps its nominative; the color is the masculine
  nominative before "цвет"; the number sentence ("Draash considers the number 84 lucky") keeps the name
  the subject, in the nominative.
- **ja, ko:** the color sentence is "the color Draash likes is X" with the plain color noun (赤, 緑,
  オレンジ; 빨강, 초록, 주황). "Xが好き" would make オレンジ the fruit, and the compounds 赤色 / 빨간색 would
  put the same piece, 色 or 색, last in almost every color. Korean puts "씨" after the name, so that the
  particles that follow do not depend on how the invented name sounds.
- **ar:** the color takes the article of "اللون" ("اللون الأحمر"); the masculine verb is the default for
  a person of unknown gender. Digits are Western ("84").
- Hindi was left out (some city names, Turin and Quito, I was not sure of).

`last_pieces(tok, text, spans)` gives the message positions for any tokenizer from those spans, by the
rule of `cards.message_tokens(..., "last-pieces")`: the last piece of each name at its first mention,
names in alphabetical order, then the last piece of each value in card order.

Conditions, on run.evaluate's 300 held-out questions (`random.Random(10_000)`, `make_example(rng, 2)`):

- **vektor (v15a):** Qwen reads the translated prefix and card; its layer-16 states at the 8 last pieces
  go through v15a's translator; SmolLM2 gets "Message:", the 8 vectors and the English question
  (`Receiver.answer_from_message`).
- **wrong message:** the message made from the next card, in the same language.
- **mean message:** the average of the language's 300 messages, the same for every question.
- **vektor, centered** (Libovický et al. 2020): before the translator, Qwen's states at the name
  positions are shifted by (mean English name state - mean state of that language), and likewise at
  the value positions; both means come from 200 training-style cards drawn with `random.Random(123)`.
  The translator is unchanged.
- **SmolLM2 text:** `Receiver.answer_from_text` with the translated card (its English worked example,
  then "Message: <card>").
- **Qwen text:** Qwen reads `exchange.DEMO_Q`, the translated prefix and card, the English question in
  words and "\nAnswer:" (`exchange.Answerer` with style `demo`, `own_answer`, as in `answer_probe.py`'s
  best prompt).
- **two-way (v16c, v17a):** `exchange.py`'s exchange exactly as each run's `config.json` says (style
  `demo-space`, reply from Qwen's layer 20, ask from SmolLM2's layer 21), with the translated prefix and
  card where Qwen read "Facts: <card>". The receiver's question, and v17a's notes, stay English. Besides
  the exchange: Qwen's own written answer to the learned query ("Qwen's own"), and the reply made for
  the next card ("wrong reply"). The other-query control was not run. v15a and v16c use the same 300
  questions; v17a has its own 300 (its split task), so its by-kind counts differ (93/97/110).

An answer is right if `run.is_correct` finds the English value. "Local" counts the other answers that
give the value as the card wrote it ("Kairo", "奥斯陆", "красный"); numbers never count as local.

Commands, run from the project folder (every model run went through `gpu_lock.py`; each took 0.6 to 2.5
minutes per language once it had the GPU):

```bash
python3 babel.py check                    # tokenizers only: writes runs/babel-check/
python3 gpu_lock.py --timeout 3600 -- python3 -u babel.py v15a --langs en zh --n 16 --conds vektor "wrong message" "mean message" "vektor, centered" text "qwen text" --out runs/babel-smoke
python3 gpu_lock.py --timeout 3600 -- python3 -u babel.py v15a --langs en de fr es ru --conds vektor "wrong message" text "qwen text" --out runs/babel-v15a
python3 gpu_lock.py -- python3 -u babel.py v15a --langs zh ja ar ko --conds vektor "wrong message" text "qwen text" --out runs/babel-v15a
python3 gpu_lock.py -- python3 -u babel.py twoway --run runs/v16c-both-step1250 --conds vektor "wrong reply" "sender's own answer" --out runs/babel-v16c
python3 gpu_lock.py -- python3 -u babel.py twoway --run runs/v17a-split --conds vektor "wrong reply" "sender's own answer" --out runs/babel-v17a
python3 gpu_lock.py -- python3 -u babel.py v15a --conds "mean message" "vektor, centered" --out runs/babel-v15a
for d in runs/babel-v15a runs/babel-v16c runs/babel-v17a; do python3 babel.py rescore $d; done   # no model
python3 babel.py summary                  # runs/babel-summary/table.md
```

A run adds its conditions to the answers already saved for the same questions, so the later runs only
fill in columns. Per-question answers: `runs/babel-*/answers-<lang>.json`; metrics: `metrics.json`.

## Results

Counts out of 300. In the text columns, "a (b)": a = answers with the English value (the score used
everywhere in this project), b = answers with the English value or the value as the card wrote it.
Vektor never answered with a local form, so for it both counts are the same.

v15a, one way:

| | vektor | vektor, centered | wrong message | mean message | SmolLM2 text | Qwen text |
|---|---|---|---|---|---|---|
| en | 288 | 288 | 12 | 0 | 168 | 288 |
| de | 212 | 219 | 7 | 0 | 144 (176) | 167 (234) |
| fr | 203 | 197 | 8 | 0 | 147 (185) | 183 (251) |
| es | 216 | 226 | 12 | 1 | 116 (176) | 161 (266) |
| ru | 136 | 122 | 8 | 0 | 69 (106) | 111 (253) |
| zh | 216 | 218 | 14 | 0 | 67 (124) | 121 (215) |
| ja | 135 | 150 | 13 | 0 | 79 (90) | 122 (227) |
| ar | 109 | 97 | 7 | 2 | 57 (82) | 99 (227) |
| ko | 79 | 86 | 8 | 0 | 68 (94) | 114 (218) |

Vektor minus each reader of the translated card:

| | de | fr | es | ru | zh | ja | ar | ko |
|---|---|---|---|---|---|---|---|---|
| vs SmolLM2 text, English answers | +68 | +56 | +100 | +67 | +149 | +56 | +52 | +11 |
| vs SmolLM2 text, English or local | +36 | +18 | +40 | +30 | +92 | +45 | +27 | -15 |
| vs Qwen text, English answers | +45 | +20 | +55 | +25 | +95 | +13 | +10 | -35 |
| vs Qwen text, English or local | -22 | -48 | -50 | -117 | +1 | -92 | -118 | -139 |

By how the card writes the value (right of asked): numbers · cities and colors spelled as in English ·
cities and colors spelled otherwise. Qwen text counts English answers only.

| | vektor | Qwen text |
|---|---|---|
| en | 105/114 · 183/186 · - | 112/114 · 176/186 · - |
| de | 90/114 · 84/91 · 38/95 | 88/114 · 79/91 · 0/95 |
| fr | 80/114 · 83/91 · 40/95 | 100/114 · 83/91 · 0/95 |
| es | 95/114 · 41/47 · 80/139 | 104/114 · 46/47 · 11/139 |
| ru | 81/114 · - · 55/186 | 103/114 · - · 8/186 |
| zh | 105/114 · - · 111/186 | 87/114 · - · 34/186 |
| ja | 66/114 · - · 69/186 | 100/114 · - · 22/186 |
| ar | 92/114 · - · 17/186 | 97/114 · - · 2/186 |
| ko | 60/114 · - · 19/186 | 109/114 · - · 5/186 |

Vektor by kind (city of 112 / color of 74 / number of 114): en 110/73/105, de 92/30/90, fr 88/35/80,
es 89/32/95, ru 34/21/81, zh 52/59/105, ja 22/47/66, ar 11/6/92, ko 14/5/60. Every condition by kind:
`runs/babel-summary/table.md`.

Two-way:

| | v16c vektor | v16c wrong reply | v16c Qwen's own | v17a vektor | v17a wrong reply | v17a Qwen's own |
|---|---|---|---|---|---|---|
| en | 283 | 11 | 293 | 299 | 7 | 297 |
| de | 174 | 11 | 159 (200) | 209 | 6 | 161 (196) |
| fr | 202 | 13 | 180 (240) | 219 | 6 | 164 (230) |
| es | 201 | 9 | 161 (260) | 228 | 6 | 162 (222) |
| ru | 137 | 9 | 101 (232) | 174 | 8 | 114 (187) |
| zh | 171 | 6 | 108 (162) | 213 | 10 | 153 (198) |
| ja | 144 | 6 | 98 (200) | 187 | 10 | 125 (157) |
| ar | 105 | 7 | 96 (198) | 130 | 3 | 92 (133) |
| ko | 106 | 2 | 107 (143) | 122 | 2 | 102 (108) |

In English both runs reproduce their own evaluation: v17a exactly (299, Qwen's own 297), v16c within one
answer (283 against 284; Qwen's own 293 against 293). The original v16c evaluation built the prompt
without the cached demo prefix.

Typical v15a errors (from `answers-*.json`): some respelled cities map back (Kairo, Le Caire, El Cairo
to Cairo; Tokio and Токио to Tokyo, 7 of 7; Kioto to Kyoto; Осло to Oslo), others become invented words
(Богота "Evacuation", Hanoï "Hacienda", Seúl "Solo", Каир "Guar"), and Киото becomes "Tokyo" 7 times
of 10 (both end in the piece "о"). Respelled colors often become another real color (Rosa to red 7
times, naranja to red 9, Schwarz to silver 7). Wrong numbers are mostly a digit off, rarely the other
person's number (de: 6 of 24).

Centering, paired on the same questions (right only without / right only with centering): de 11/18,
fr 15/9, es 10/20, ru 38/24, zh 14/16, ja 25/40, ar 27/15, ko 27/34. Exact sign test: p from 0.08 to
0.86, so no change is distinguishable from noise.

## Conclusions

1. **The channel partly survives a language it never saw in training.** Vektor answers 79 to 216 of
   300 in the eight other languages, against 7 to 14 with the wrong message and 0 to 2 with the mean
   message, so the card's own content gets through. It is still well below English (288): 70 to 75% of
   it in de, fr, es and zh, under half in ru, ja, ar and ko.
2. **What gets through depends mostly on whether the value looks like English.** Cities and colors
   spelled as in English almost all arrive (de 84/91, fr 83/91, es 41/47); respelled ones much less
   (de 38/95, ru 55/186, ar 17/186, ko 19/186). Numbers, in the same digits, also drop (105/114 in
   English, 60 to 95 elsewhere), so the number vectors carry some of the surrounding language too.
   Chinese is the exception: 111/186 respelled values and 105/114 numbers arrive, far more than in any
   other non-Latin script, plausibly because Qwen was trained on much Chinese.
3. **Against the readers, the verdict depends on how a local-language answer is counted.** Vektor beats
   SmolLM2 reading the translated card in every language on English answers (+11 to +149), and in all
   but Korean when local answers count too (79 against 94). Against Qwen reading the card, vektor gives
   the English value more often in seven of eight languages (+10 to +95; ko -35), but Qwen often answers
   in the card's language: counting those as right, Qwen text beats vektor by 22 to 139 everywhere
   except zh (216 against 215) and en (288 each). So "vektor beats both models reading the text" holds
   only if Qwen's local answers count as wrong. What the channel adds is the English answer; it carries
   less of the card than Qwen itself reads. The two-way runs agree: the reply gives the English value
   more often than Qwen's own written answer in 15 of 16 language-run pairs (not v16c ko, 106 against
   107), and counting local answers the comparison is mixed.
4. **The two-way channels trade numbers for cities.** v16c, on the same questions as v15a, gets more
   cities right in ru, ja, ar and ko (ar 37 against 11 of 112, ja 41/22, ko 25/14, ru 46/34) but fewer
   numbers in every language except ko (already in English: 98 against 105); in total it is clearly
   ahead only in ko (+27) and ja (+9). v17a, on its own questions, scores highest of the three in six of
   the eight languages (not de and zh, where v15a is 3 higher). The reply is read from Qwen's layer 20
   after Qwen has looked up the answer, which may depend less on the card's script than layer 16 at the
   card; these runs cannot separate the layer from the lookup.
5. **Language-mean centering does not help reliably.** It moves vektor by -14 to +15 per language
   (better in de, es, ja, ko; worse in fr, ru, ar), none of it significant on the paired counts.

## Caveats

- **Qwen text answers in the local language.** The question and the expected answer are English, but
  Qwen reading a translated card often answers with the value as the card writes it ("Kairo",
  "красный", "奥斯陆"): 67 to 142 of 300 answers per language. `run.is_correct` counts those as wrong,
  which understates what Qwen understood; the "English or local" counts include them. Conclusion 3
  turns on which count is used, so both are given. SmolLM2 reading the card does it less (11 to 60).
- "Local" is string matching against the card's own form plus a few variants (`babel.EXTRA_FORMS`:
  German "weiss", French masculine colors, Russian е for ё, one-character Chinese colors, Japanese
  roots, Arabic without the article). A value in a third language counts as wrong: Qwen's own answers
  on Korean cards often name Chinese cities (东京, 里斯本).
- SmolLM2 writes at most 8 new tokens (`run.Receiver`), which can cut a non-Latin answer short; this
  only affects the SmolLM2-text local counts.
- Tokenization: no name or value shares its last piece with a neighbouring word (0 straddles in every
  language, both tokenizers), but some values share the same last piece and can only be told apart
  through context: ru "ый" ends 6 colors, ko "색" 3, zh "色" orange and silver, ja "ロ" Cairo and Oslo,
  ar "و" Oslo, Tokyo and Turin, ru "о" Kyoto, Quito and Tokyo. Cards also have more pieces (Qwen, per
  card: en 53, zh 47, de 64, fr 66, ar 66, es 67, ru 73, ja 78, ko 100).
- Translations are one template per kind and language, written by me and not checked by a native
  speaker; other phrasings (or the French color agreement, the Russian apposition) could move the
  numbers. Names stay Latin, so every non-Latin card is mixed-script.
- The two-way "Qwen's own" answer uses each run's own prompt (its demo, style `demo-space`); on Korean
  and Arabic cards it often gives a value not on the card (v17a ko: "rome" 49 times, the demo's "teal"
  16), so it is a weaker baseline than v15a's Qwen text.
- One greedy run on 300 questions per cell; differences under about 15 are within noise (see the
  centering test).

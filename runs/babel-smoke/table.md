# babel-smoke

right answers (the English value) out of 16; 'local' = answers that give the value as the card wrote it in that language instead

| language | vektor | wrong message | text | qwen text | mean message | vektor, centered | vektor: local | text: local | qwen text: local | vektor, centered: local |
|---|---|---|---|---|---|---|---|---|---|---|
| en | 16/16 | 1/16 | 10/16 | 16/16 | 0/16 | 16/16 | 0 | 0 | 0 | 0 |
| zh | 10/16 | 1/16 | 4/16 | 7/16 | 0/16 | 10/16 | 0 | 3 | 5 | 0 |

by kind (right / questions of that kind): city, color, number

| language | vektor | wrong message | text | qwen text | mean message | vektor, centered |
|---|---|---|---|---|---|---|
| en | 8/8 / 1/1 / 7/7 | 0/8 / 1/1 / 0/7 | 4/8 / 1/1 / 5/7 | 8/8 / 1/1 / 7/7 | 0/8 / 0/1 / 0/7 | 8/8 / 1/1 / 7/7 |
| zh | 2/8 / 1/1 / 7/7 | 0/8 / 1/1 / 0/7 | 0/8 / 0/1 / 4/7 | 0/8 / 1/1 / 6/7 | 0/8 / 0/1 / 0/7 | 2/8 / 1/1 / 7/7 |

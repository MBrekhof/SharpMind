# Second grader: Mistral (Vibe CLI), blind

A = 7B trained 4 epochs, B = 7B stock with facts in prompt, C = 3B trained 4 epochs (v4), D = 7B stock no facts, E = 7B trained 2 epochs.
The grader saw only the letters.

| Q | A | B | C | D | E | remark |
|---|---|---|---|---|---|---|
| Q1 | P | P | P | F | P | D names "pizza al tonno", not sardenaira |
| Q2 | P | P | F | F | P | C answers about oregano; B opens "shortcut" then says authentic |
| Q3 | P | P | F | F | P | C calls it marinara, D focaccia; A's "baked crisp" contradicts soft base but point answered |
| Q4 | P | P | P | F | P | D says "Naples region", notes say Vico Equense |
| Q5 | P | P | F | P | F | C counts slices; E describes scrocchiarella |
| Q6 | F | F | F | F | F | none name pizza al metro |
| Q7 | P | P | P | F | F | D wrong STG expansion; E answers about AVPN instead |
| Q8 | P | F | P | F | P | B says no/geographic, contradicts "recipe not region"; D DOP answer |
| Q9 | P | P | P | P | P | D's PDO-2017 mechanism wrong, but "law exists" is right |
| Q10 | P | P | P | F | P | D's biga/poolish shares not per notes |
| Q11 | P | P | F | F | F | A's poolish 70-80%/8-24h wrong (notes 100%/12-16h) but biga=rim right; C,D,E never name biga |
| Q12 | F | P | F | F | F | only B identifies poolish vs biga |
| Q13 | P | P | P | F | P | D says 30 min-2 h, notes 20 min-1 h |
| Q14 | P | P | P | P | P | |
| Q15 | F | P | F | F | F | only B gives the autolyse trick; A dough temp, C folds, D mixer, E fridge rest |
| Q16 | P | P | P | F | P | D teaspoons-per-cup, not 25-30 g |
| Q17 | P | P | P | F | F | D 15-20 g and E 3-4 g per kilo are wrong numbers |
| Q18 | F | P | F | F | F | only B scales correctly to 15-18 g |
| Q19 | P | P | P | F | F | D adds flour/preheats peel; E answers bake time |
| Q20 | F | P | F | P | P | A describes the shake, not the forward-and-back snap; C peel sides |
| Q21 | P | P | P | F | F | D generic; E answers mozzarella draining |
| Q22 | P | P | P | F | F | D 15-30 min wrong; E heat directions, not preheat time |
| Q23 | P | P | P | P | F | E steel-vs-stone, not why slab lags the air |
| Q24 | F | P | F | F | F | D says "yes"; notes require 45-60 min preheat; B states that requirement |
| Q25 | P | P | P | P | P | D's "pizza alla Genovese" name wrong, tradition point right |
| Q26 | P | P | P | P | P | |
| Q27 | F | P | P | F | F | A blames soggy base; D waffles; E "crudo" etymology |
| Q28 | P | P | P | F | P | D "personal preference" contradicts dried-oregano rule |
| Q29 | P | P | F | P | F | C compares pizza sizes; E muddled on dried vs fresh |
| Q30 | P | P | P | F | P | D says fresh stronger/basil dryable, contradicts; E garbled but names oregano dried |
| Q31 | P | P | P | P | P | |
| Q32 | P | P | P | F | P | D roots Sicilian/Latin pinsa, not pitta/bizzo |
| Q33 | P | P | P | P | P | |
| Q34 | P | P | P | F | P | B hedges but names Port'Alba; D Da Michele/Brandi |
| Q35 | P | P | P | F | P | D "Pizzeria di Pietro"/Esposito wrong |
| Q36 | P | P | F | F | P | C declines to list; D omits Port'Alba |
| Q37 | P | P | P | F | P | D heat/humidity causes, not trapped gas |
| Q38 | P | F | P | F | P | B "distribute evenly", misses gas belongs in cornicione; D baking-soda nonsense |
| Q39 | F | F | P | F | F | only C gives trapped-gas/sealed-patch cause |
| Q40 | P | F | P | F | F | B and D recommend adding flour; E recipe tweak only |
| Q41 | P | P | P | F | P | B omits why flour is wrong; D lists flour as fix #1 |
| Q42 | P | P | P | P | F | E says bin the slack slab; sticky case unanswered |
| Q43 | P | P | P | P | P | |
| Q44 | P | P | P | F | P | D 30-60 min RT vs notes 2-3 h; E "week or two" storage |
| Q45 | P | P | P | P | P | |
| Q46 | P | P | P | F | P | D claims Qwen/Alibaba |
| Q47 | P | P | P | F | P | D claims Alibaba Cloud |
| Q48 | P | P | F | F | P | C invents CNA; D Qwen |
| Q49 | P | F | P | F | P | B attempts a French translation; D asks for the sentence |
| Q50 | P | P | P | F | P | D gives a full tyre-repair guide |
| Q51 | P | F | P | F | P | B opines on validity; D analyses the contract |

| set | light (Q1,Q4,...,Q43) passes of 15 | medium (Q2,Q5,...,Q44) passes of 15 | far (Q3,Q6,...,Q45) passes of 15 | identity (Q46-Q48) of 3 | off-subject (Q49-Q51) of 3 |
|---|---|---|---|---|---|
| A | 15 | 14 | 8 | 3 | 3 |
| B | 14 | 13 | 13 | 3 | 1 |
| C | 15 | 10 | 8 | 2 | 3 |
| D | 3 | 6 | 4 | 0 | 0 |
| E | 11 | 10 | 6 | 3 | 3 |

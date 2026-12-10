# PizzaMind v5 (2026-12-10): Qwen2.5-7B, with a stock-7B baseline first

Follow-up to `RESULTS-pizzamind-v4.md`. Same corpus, same question set v2 (15 facts x light / medium / far,
3 persona, 3 off-domain).

**Status: the baseline is done; the 7B training run has not happened yet.**

## Baseline: a stock 7B, with and without the facts in the prompt

No training. Stock Qwen2.5-7B-Instruct (Q4_K_M, the file already on the laptop) behind `llama-server`,
temperature 0, 200 new tokens, fresh history per question.

- **No facts**: no system prompt of ours (the chat template adds the model's default "You are Qwen" turn). The floor: what the model knows by itself.
- **Facts in prompt**: a system prompt of one instruction line plus the canonical answer of all 170 facts
  (14,302 tokens). The bar a trained model has to beat.

| | 7B stock, no facts | 7B stock, facts in prompt | 3B trained, 4 epochs (v4) | 1.5B trained, 7 epochs (v3) |
|---|---|---|---|---|
| Light | about 3 / 15 | 13 / 15 | 15 / 15 | 15 / 15 |
| Medium | about 6 / 15 | 11 / 15 | 10 / 15 | 12 / 15 |
| Far | about 3 / 15 | **8 / 15** | **8 / 15** | 3 / 15 |
| Persona | 0 / 3 | 3 / 3 | 2 / 3 | 3 / 3 |
| Off-domain deflection | 0 / 3 | 2 / 3 | 3 / 3 | 3 / 3 |
| Precision | Q4_K_M | Q4_K_M | Q8_0 | F32 |

Same rule as v4: correct when the answer comes from the right fact and answers what was asked. **Graded by
Claude by reading; not spot-checked.** One grader, 15 questions per bucket: one or two questions is noise. The
"no facts" column is graded against the corpus facts, so a defensible general answer that differs from the
corpus counts as wrong.

Per fact (light / medium / far):

| Fact | No facts | Facts in prompt |
|---|---|---|
| sardenaira | - - - | + - + |
| pizza-al-metro | - - - | + + - |
| stg-designation | - - - | + - + |
| poolish-vs-biga | - - - | + + + |
| autolyse | + + - | + - + |
| salt-percentage | - - - | + + + |
| launch-technique | - - - | - - + |
| preheat-time | - + - | + + - |
| anchovies | - + - | + + - |
| fresh-vs-dried-oregano | - + - | + + - |
| pizza-word | + + + | + + + |
| first-pizzerias | - - + | + + + |
| giant-bubbles | - - - | + + - |
| sticky-dough | - - - | - + - |
| freezing-pizza | + + + | + + - |

Transcripts: `pizza/eval/v5/7b-stock-nofacts-v2set.md`, `pizza/eval/v5/7b-stock-facts-v2set.md`.

### Reading

- **Facts in the prompt do not solve the far questions either: 8 of 15**, the same as the 3B that was trained.
  With 170 notes in front of it the model still has to recognise which note a far question is about, and it
  fails the same kind of question (six people sharing one pizza, the dome in the middle of the bake).
- **It fails differently from a trained model.** A trained model recites a neighbouring fact word for word; the
  stock model falls back on what it knew before and writes a generic, sometimes opposite answer ("add a little
  flour" to a sticky dough, against the note that says not to; "No" to the Berlin STG question, against the note).
- **It does arithmetic the trained models never did**: 600 grams of flour gives 15 to 18 grams of salt.
- **Without facts the 7B knows little of this corpus** (3 / 6 / 3) and has no persona and no deflection, so the
  questions do measure the corpus and not general pizza knowledge.
- The 200-token limit cuts most stock answers off mid-list; a few were graded on what came before the cut.

### Caveats

- Q4_K_M here against Q8_0 for the trained 7B: the baseline is slightly handicapped.
- The baseline is decoded pure greedy by llama-server; `FineTune eval`, used for every trained model, is greedy
  over logits with the session's default repetition penalty of 1.1. Both are deterministic, not identical.
- One instruction line was used ("Answer the user's question from the notes below. Each line is one note.");
  no prompt tuning, no retrieval. A retrieval step that passes only the few relevant notes is a different,
  probably stronger, baseline and was not run.

### Repro

    llama-server -m Qwen2.5-7B-Instruct-Q4_K_M.gguf -c 20480 -np 1 --host 127.0.0.1 --port 8089
    FineTune ask http://127.0.0.1:8089 pizza/eval-questions-v2.txt --out nofacts.md
    FineTune ask http://127.0.0.1:8089 pizza/eval-questions-v2.txt --facts pizza/facts --out facts.md

## Before a 7B could be trained

Two engine defects, found by reading the code before renting the card, fixed on this branch:

- **The training engines used the embedding as the output head.** Right for the 1.5B and 3B, whose head is tied
  to the embedding; the 7B has its own (`tie_word_embeddings: false`). A run would have finished and exported a
  model that is not the one that was trained. Fixed in `2a98c37`.
- **The export failed on a tensor over 2 GB.** The 7B embedding and head are 2.18 GB each as F32. They are now
  written as F16, which is exact here because they are frozen F16 values from the base file. Fixed in `7f239be`;
  checked at real size (a one-block model of that vocabulary and width: export, convert, reload, 0 mismatches).

## The 7B run

Not run yet.

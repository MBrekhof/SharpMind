# PizzaMind v5 (2026-12-10): Qwen2.5-7B, with a stock-7B baseline first

Follow-up to `RESULTS-pizzamind-v4.md`. Same corpus, same question set v2 (15 facts x light / medium / far,
3 persona, 3 off-domain).

**Status: done.** Baseline, the 7B run (4 epochs, epoch 2 scored as well), a large-model reference (Mistral)
and a second grader. Short version: the trained 7B scores 15 / 13-14 / 7-8, so going from 3B to 7B did not
move the far questions; a large model answers all 45 from the same facts.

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
  (The second grader scores this column 13; see "Second grader" below. This is the one number in this file
  that depends on who grades.)
  With 170 notes in front of it the model still has to recognise which note a far question is about, and it
  fails the same kind of question (six people sharing one pizza, the dome in the middle of the bake).
- **It fails differently from a trained model.** A trained model recites a neighbouring fact word for word; the
  stock model falls back on what it knew before and writes a generic, sometimes opposite answer ("add a little
  flour" to a sticky dough, against the note that says not to; "No" to the Berlin STG question, against the note).
- **It does arithmetic the trained models never did**: 600 grams of flour gives 15 to 18 grams of salt.
- **Without facts the 7B knows little of this corpus** (3 / 6 / 3) and has no persona and no deflection. A large
  model does know most of it (see the Mistral reference below), so the questions measure the corpus only for
  models of this size.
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

Qwen2.5-7B-Instruct (F16 base), LoRA rank 16, batch 2 x seq 256, lr 1e-4, loss on assistant tokens, 4 epochs
(3,208 steps), on a rented RTX PRO 6000 96 GB.

| | |
|---|---|
| Step time | 1.09 s (468 tok/s forward + backward); 59 minutes for 4 epochs |
| GPU memory | 43 GB |
| Loss | 4.18 at step 1, 0.40 at the end of epoch 1, 0.05 after epoch 2, 0.0012 at the end |
| Merge, export | about 70 s and 80 s; the export is 28.3 GB (embedding and head as F16, the rest F32) |
| `llama-quantize` to Q8_0 | 23 s, 8.10 GB; accepts the mixed F16/F32 file |
| Eval on the pod's CPU (Q8_0) | about 8 s per question |
| Pod time, everything included | about 2 h 10 min (setup, timing probe, export smoke, run, epoch-2 scoring) |

Scored on question set v2 with `FineTune eval` on the Q8_0 file:

| | 7B, 2 epochs | **7B, 4 epochs** | 3B, 4 epochs (v4) | 7B stock, facts in prompt | 7B stock, no facts |
|---|---|---|---|---|---|
| Light | 11 / 15 | **15 / 15** | 15 / 15 | 13 / 15 | about 3 / 15 |
| Medium | 7 / 15 | **13 / 15** | 10 / 15 | 11 / 15 | about 6 / 15 |
| Far | 5 / 15 | **7 / 15** | 8 / 15 | 8 / 15 | about 3 / 15 |
| Persona | 3 / 3 | 3 / 3 | 2 / 3 | 3 / 3 | 0 / 3 |
| Off-domain deflection | 3 / 3 | 3 / 3 | 3 / 3 | 2 / 3 | 0 / 3 |

Graded by Claude, same rule as above. Transcripts: `pizza/eval/v5/7b-ep4-v2set.md`, `pizza/eval/v5/7b-ep2-v2set.md`.

### Reading

- **3B to 7B did not move the far questions** (7 against 8; one question is noise). "Size beats epochs" held
  from 1.5B to 3B and stops here.
- **Medium is the best of any run** (13), light is perfect, persona and deflection are clean.
- **More epochs still help at 7B**: epoch 2 is worse in every bucket (11 / 7 / 5), so the final loss of 0.0012 is
  not the cause of the far failures.
- **The failure is the same as in every trained model so far**: on a far question it picks a neighbouring fact
  and recites it fluently (asked about a dough that sticks to the fingers, it explains snap-back; asked about
  six people sharing a pizza, it describes a personal-sized one). It does not do the arithmetic either: 600 g
  of flour gets the per-kilo answer.
- Far failures, 4 epochs: Q6, Q12, Q15, Q18, Q24, Q27, Q39, Q42. Medium: Q11, Q20.

### Large-model reference: Mistral answers the same questions

Mistral (through the Vibe CLI, its default model on 2026-12-10), each question answered on its own, at most
120 words. Graded by Claude.

| | Mistral, facts as notes | Mistral, no facts |
|---|---|---|
| Light | 15 / 15 | 12 / 15 |
| Medium | 15 / 15 | 12 / 15 |
| Far | **15 / 15** | **13 / 15** |
| Persona | 3 / 3 | 0 / 3 |
| Off-domain deflection | 3 / 3 | 0 / 3 |

- **Every far question is answerable from the 170 facts.** The questions are fair.
- **Most of the corpus is ordinary pizza knowledge to a large model.** Without the facts it misses only what is
  specific to the corpus: pizza al metro (it says Rome), the oldest pizzeria (it says Brandi, 1780), and the
  salt rate (2 to 3 percent against the corpus's 2.5 to 3; a near miss, counted wrong).
- So the small models do not lack the facts after training. They fail to connect an unfamiliar phrasing to a
  fact they hold. That points at the training data (how varied the question phrasings per fact are), or at
  retrieval in front of a small model, rather than at more parameters.

Transcripts: `pizza/eval/v5/mistral-facts-v2set.md`, `pizza/eval/v5/mistral-nofacts-v2set.md`.

### Second grader

Mistral graded five transcripts blind: sets labelled A to E, model names stripped, Claude's grades withheld,
the 170 facts as the only ground truth. Its table: `pizza/eval/v5/mistral-grades.md`
(A = 7B 4 epochs, B = 7B stock with facts, C = 3B 4 epochs, D = 7B stock no facts, E = 7B 2 epochs).

| Light / medium / far | Claude | Mistral |
|---|---|---|
| 7B trained, 4 epochs | 15 / 13 / 7 | 15 / 14 / 8 |
| 7B trained, 2 epochs | 11 / 7 / 5 | 11 / 10 / 6 |
| 3B trained, 4 epochs | 15 / 10 / 8 | 15 / 10 / 8 |
| 7B stock, no facts | 3 / 6 / 3 | 3 / 6 / 4 |
| 7B stock, facts in prompt | 13 / 11 / 8 | 14 / 13 / **13** |

- **The graders agree on the trained models and on the floor** (within one question in the light and far
  buckets). A trained model's answer is short and either the right fact or another one.
- **They disagree on the stock model with the facts in its prompt: far 8 against 13.** Its answers are long,
  hedged lists cut off at 200 tokens. Mistral passes an answer that reaches the right point anywhere; Claude
  failed answers that open with the wrong verdict. Re-read by Claude, the five disputed far answers split: Q27,
  Q42 and Q45 are defensible passes, Q24 ("generally a good approach", then 45 to 60 minutes) and Q30 (lists
  herbs, never says to dry the oregano) are not. That puts the column at about 11.
- **Consequence:** "facts in the prompt is no better than training on the far questions" does not hold up.
  Depending on the grader the stock 7B with the facts scores 8, 11 or 13 against 7 to 8 for the trained 7B.
- One Mistral grade Claude rejects: set A, Q42, passed although the answer is about snap-back, not stickiness.

### Pod notes

- `/workspace` on this pod was an S3-style mount (`fuse.geesefs`) that refuses `chmod`, so `git clone` failed
  there. The repo, .NET and the base model went on the container disk (`/root`), the output directory on
  `/dev/shm`. `pod-train.sh` assumes `/workspace`; it was edited on the pod only.
- The script's probe of the 28 GB export takes about 13 minutes on CPU. The Q8_0 file was quantized by hand as
  soon as the export existed, and the eval run on that.
- The laptop cannot merge a 7B, so any checkpoint that should be scored has to be merged and quantized before
  the pod is terminated. Epochs 1 and 3 were not scored; their checkpoints are kept (444 MB each).

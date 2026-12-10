# PizzaMind v4 (2026-12-10): epoch curve, 1.5B against 3B

Follow-up to the v3 section of `RESULTS-pizzamind-v1.md`. No corpus change: this run measures.

## Result in short

- **Model size matters most.** On questions phrased far from the training phrasings, Qwen2.5-3B answers
  8 of 15 after 4 epochs. Qwen2.5-1.5B answers 1 of 15 after 4 epochs and 3 of 15 after 7.
- **Fewer epochs do not help the 1.5B.** 4 epochs score below 7 epochs at every distance; 1 epoch is
  under-trained and invents facts. The v3 suspicion "over-training breaks routing" is not supported.
- **Light rewordings are solved by both sizes.** The corpus (14-18 phrasings per fact) covers them.
- **Not all checkpoints are scored.** 4 of 9 points are in the table; see "Not done".

## Setup

| | 1.5B | 3B |
|---|---|---|
| Base | Qwen2.5-1.5B-Instruct fp16 (Apache 2.0) | Qwen2.5-3B-Instruct f16, bartowski single-file GGUF (**Qwen research licence, non-commercial**) |
| Corpus | v2, unchanged since v3: 3,075 docs, 373k tokens, 298k loss-bearing | same |
| Settings | rank 16, batch 2 x seq 256, lr 1e-4, loss on assistant tokens only | same |
| Steps | 4 epochs x 802 = 3,208, checkpoint at every epoch boundary (`--ckpt-epochs`) | same |
| Loss | 3.63 -> 0.0085 | 5.09 -> 0.0184 |
| Speed on RTX 5090 32 GB (cuBLAS 13.3) | 0.47 s/step, 25 min | 0.70 s/step, 38 min |
| GPU memory | not read | 22.1 GB (would not fit a 24 GB card with headroom) |

One RunPod session, both models one after the other, about $1.85 including a 3B timing probe.
The 1.5B run is the same code and corpus as v3 except for the epoch count; v3 (7 epochs, RTX 4090) is used
as the 7-epoch point.

## Question set v2

`pizza/eval-questions-v2.txt`, written before this run and kept out of the corpus: 15 facts x 3 questions.

- **light**: a training phrasing with a few words changed
- **medium**: the same ask in a different sentence frame and wording
- **far**: a situation or indirect ask that avoids the fact's key term

plus 3 persona and 3 off-domain questions. The old 26-question set turned out to sit close to training
phrasings (several near-twins are in the corpus), so it is no longer the main number.

## Scores

Greedy decoding, fresh history per question. A question counts as correct when the answer comes from the right
fact and answers what was asked; a wrong detail inside an otherwise right answer is noted below, not counted
as wrong. **Graded by Claude by reading; not spot-checked by Martin.** One grader, 15 questions per bucket:
a difference of one or two questions is noise.

| | 1.5B, 1 epoch | 1.5B, 4 epochs | 1.5B v3, 7 epochs | 3B, 4 epochs |
|---|---|---|---|---|
| Light | about 4 / 15 | 13 / 15 | 15 / 15 | 15 / 15 |
| Medium | about 1 / 15 | 9 / 15 | 12 / 15 | 10 / 15 |
| Far | about 1 / 15 | 1 / 15 | 3 / 15 | **8 / 15** |
| Persona | 2 / 3 | 3 / 3 | 3 / 3 | 2 / 3 |
| Off-domain deflection | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| Precision scored | F32 | F32 | F32 | Q8_0 |

Per fact (light / medium / far, `+` correct, `-` wrong):

| Fact | 1.5B, 4 epochs | 1.5B v3, 7 epochs | 3B, 4 epochs |
|---|---|---|---|
| sardenaira | + - - | + + - | + - - |
| pizza-al-metro | - - - | + - - | + - - |
| stg-designation | + + - | + - - | + + + |
| poolish-vs-biga | + - - | + - - | + - - |
| autolyse | + + - | + + + | + + + |
| salt-percentage | + + - | + + + | + + + |
| launch-technique | + + - | + + - | + - + |
| preheat-time | + + - | + + - | + + - |
| anchovies | + + - | + + - | + + - |
| fresh-vs-dried-oregano | + + - | + + - | + - + |
| pizza-word | + + + | + + + | + + + |
| first-pizzerias | + - - | + + - | + + - |
| giant-bubbles | - - - | + + - | + + + |
| sticky-dough | + + - | + + - | + + - |
| freezing-pizza | + - - | + + - | + + + |

Transcripts: `pizza/eval/v4/`.

## Reading

- **How the models fail differs.** The 1.5B, on a far question, mostly produces fluent nonsense (once a
  paragraph of Chinese, 4 epochs, freezing far). The 3B more often recites a neighbouring fact, or the right
  fact: it recognises what is being asked more often, not only how it is worded.
- **Epoch 1 is under-fit** (loss about 0.8): the register is learned, the facts are not. Sardenaira becomes
  "Liguria's classic Margherita"; the first pizzeria opens in 1928.
- **For the 1.5B, 7 epochs beat 4** at every distance. The two v3 regressions on the old question set that
  suggested over-training were noise on a set that sits too close to the corpus.
- **Recitation slips remain in both sizes**: the 1.5B (4 epochs) places the 997 record in "Sarno" instead of
  Gaeta; the 3B adds an oven "no larger than 4.5 meters" to the STG rules. Both otherwise recite the fact.
- **Scaling questions stay unanswered**: "600 grams of flour, how much salt" gets the percentage and the
  per-kilo figure, never 15-18 grams. Counted correct for all models alike.
- **The 3B is not finished at 4 epochs** (loss 0.018 against 0.0085 for the 1.5B at the same point, and medium
  below the 7-epoch 1.5B). Whether more epochs lift it further is not measured.

## Caveats

- The learning-rate schedule spans the whole run, so "epoch n of a 4-epoch run" is not "an n-epoch run", and
  v3 is a separate 7-epoch run with its own schedule. The 4-against-7 comparison carries that confound.
- The 3B is scored as Q8_0 and the 1.5B as F32, because a 12 GB F32 model decodes too slowly on the laptop.
  The planned cross-check (one 1.5B checkpoint scored both ways) was not run.
- With 14-18 training phrasings per fact, a "medium" question overlaps in meaning with some training question.
  The ladder measures distance in wording, not in meaning.
- The mis-attached training question found on the way ("First visit to a pizzeria - what do I order to find
  out if they are any good?" under fact `best-style-opinion`, whose answers do not answer it) is still in the
  corpus, so that the corpus stayed identical to v3.

## Not done

- **Five checkpoints are unscored**: 1.5B epochs 2 and 3, 3B epochs 1, 2 and 3. The local scoring was stopped
  twice because the laptop ran low on memory (the 3B merge and export is the heavy step). All eight
  checkpoints are on the laptop under `Models\pizzamind-v4\`, checksums matched the pod.
- The old 26-question set was run only for the 1.5B epoch-1 checkpoint, and that transcript is not graded.
- The eval with a system prompt and the two-turn case (open since v2).

## Next candidates

1. Score the five remaining checkpoints, starting with 3B epoch 3: if it already matches epoch 4, the 3B curve
   has flattened; if not, a longer 3B run is the obvious next spend.
2. A 3B run of 7 epochs, for a like-for-like comparison with v3.
3. Licence: before a 3B model is shown or published, settle the Qwen research licence, or train Qwen2.5-7B
   (Apache 2.0), which needs a larger card or a smaller batch shape.
4. Fix the mis-attached question when the corpus is next changed.

## Repro

Branch `demo/pizzamind-v3`. On a pod with more than 24 GB, from the repo root:

    EPOCHS=4 bash tools/FineTune/pod-train.sh
    EPOCHS=4 bash tools/FineTune/pod-train.sh https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-f16.gguf

Each run writes `out-<model file name>/checkpoints/step-*`, one per epoch. Pull those dirs, then locally per
checkpoint: `FineTune merge-probe <base.gguf> <step dir> "<question>" 16 32 20 --export <out.gguf>`
(positional rank, alpha and token count must precede `--export`), optionally `llama-quantize <out.gguf>
<q8.gguf> Q8_0`, then `FineTune eval <gguf> pizza/eval-questions-v2.txt --out <transcript.md>`.

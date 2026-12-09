# Opus's two "Wait" neurons in free generation

Run 2026-12-09 with `checks/opus_neuron_gen.py`; numbers in `14_opus_neurons/report.json` and `14_opus_neurons/substitution.json`. Predictions were written first, in `14_opus_neurons/predictions.md`.

## Setup

- **Edits:** the neuron part of Opus's p10c edit from the Khajavi replication, applied to the base model: L16.mlp.998's `down_proj` column zeroed and L22.mlp.573's column ×4. Opus's head edits from that run are left out.
- **Conditions:** base; both edits (`opus`); each alone (`z998`, `x573`); and a random control that zeroes a random live L16 neuron and multiplies a random L22 neuron by 4, a different pair per seed.
- **Test:** the phase-4 setup. 64 practice problems at a 4,096-token cap, Sparks' sampling, seeds 0 / 1000 / 2000, so 192 answers per condition.
- **Statistics:** Fisher exact tests for counts. For the "Wait" rate, a permutation test over answers (5,000 shuffles, so the smallest possible p is 0.0002).

## Results (192 answers each)

| | base | random control | n998 zeroed | n573 ×4 | both (Opus) |
|---|---|---|---|---|---|
| "Wait" per 1,000 thinking tokens | 6.93 | 6.79 | **1.54** | **0.00** | **0.02** |
| looping | 28 | 33 | **12** | 21 | **9** |
| closed thinking | 12 | 6 | 14 | **37** | **36** |
| correct | 10 | 5 | 13 | **29** | **32** |
| hit the cap | 182 | 187 | 179 | **162** | **160** |

p values, against base / against the random control:

| | "Wait" rate | looping | closed | correct |
|---|---|---|---|---|
| both (Opus) | 0.0002 / 0.0002 | 0.0015 / 0.0001 | 0.0003 / 8e-7 | 0.0005 / 3e-6 |
| n998 zeroed | 0.0002 / 0.0002 | 0.011 / 0.0013 | 0.84 / 0.11 | 0.67 / 0.09 |
| n573 ×4 | 0.0002 / 0.0002 | 0.36 / 0.11 | 0.0002 / 4e-7 | 0.002 / 2e-5 |
| random control | 0.81 (vs base) | 0.58 | 0.23 | 0.29 |

Each significant effect points the same way in all three seeds (`report.json`, `per_seed`). Per seed: looping 13/7/8 in base against 3/4/2 with both edits and 6/1/5 with n998 zeroed; closed 4/5/3 against 12/9/15 with both and 13/12/12 with n573 ×4; "Wait" 7.5/6.4/7.0 per 1,000 against 1.5/1.6/1.5 with n998 zeroed.

## What it shows

- **The prediction's direction held, and its size was far off.** "Wait" fell, looping fell and closed thinking rose, as predicted. But the predicted 10–40% drop in "Wait" was a near-total removal (6.93 → 0.02 per 1,000 tokens), and accuracy roughly tripled, which wasn't predicted. The direct-logit reading (`14_wait_neuron_sign.json`) got the sign right and the size badly wrong.
- **The two neurons do different jobs.**
  - Zeroing n998, which adds "Wait" when the model doubts a result, cuts "Wait" by 78% and looping by more than half (28 → 12). It leaves closing and accuracy unchanged.
  - Amplifying n573, which holds "Wait" back just before it would be written, removes "Wait" entirely and triples closing and accuracy. Its effect on looping is weaker and not significant.
  - Together they get both: fewer loops (9) and more finished, correct answers (36 closed, 32 correct).
- **It cuts re-checking rather than rewording it.** Other doubt words don't rise to replace "Wait" (per 1,000 thinking words, base → both): "Actually" 0.80 → 0.26, "let me check / verify / re-" 1.00 → 0.22, "No," 3.08 → 2.36, "But" 1.66 → 1.72, "double-check" 0.51 → 0.79, "Hmm" 0 throughout. Answers still end with a brief final check. A correct n573 ×4 answer closes with "*Final check:* Does the prompt require a mixed number? No…" and then the answer.
- **Two neurons do about as much as Sparks' 128-neuron edit on this test.** In phase 4 (`04_causal.md`, seed 0 only, 64 answers), Sparks' p50c edit took looping to 0% but closed only 9% and got 9% right; pushing the base model along u (base_anti) gave 0% looping, 22% closed and 19% correct. These two u-orthogonal neurons give 4.7% looping, 19% closed and 17% correct over 192 answers. They don't remove loops as completely as p50c, but they finish more answers.

## Caveats

- One test set (64 practice problems, 4K cap). Most answers still hit the cap (160 of 192), so accuracy here measures finishing more than skill.
- Only the neuron part of Opus's p10c edit was tested, not its eight head edits.
- The closing position among closed answers isn't comparable across conditions (median 1,170 tokens in base, 2,690 with both edits), because the base model closes only its easiest answers.
- n573 is in L22, outside the atlas, so its explanation is inferred from its activation contexts (result 14), not from an atlas test.

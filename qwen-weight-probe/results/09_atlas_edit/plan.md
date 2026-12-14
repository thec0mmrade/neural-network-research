# Level 5 plan: edits chosen from neuron explanations alone

Written and committed 2026-12-09, before any rating, selection or generation. Code: `src/probe/atlas_edit.py`.

## Question

Can edits chosen only from the atlas's explanations change the model's looping and closing behaviour, and do they beat edits chosen from the weights and random edits? This tests the "reading" half of weight-space programming directly.

## Why the earlier design changed

The TODO's first design picked neurons rated 2+ for a theme by the research stage's blind rater *and* scoring at least 8/10 blind. Only 3 neurons pass both: the research stage rated just 371 neurons, and the 8/10 bar excludes reasoning-only neurons. Those score low because their tests run on plain text, not because they're poorly explained. L16.mlp.998 (0/10 blind) is the clearest example of a neuron the old rule would miss, and its edit has a large effect (`14_opus_neurons.md`).

## Steps

1. **Rate.** The research stage's rater (`prompts.RATE_SYSTEM`, Opus, 40 per call, anonymous shuffled ids) scores the dominant-pole explanation of every live L14–L20 neuron (22,631 with an explanation) for "reconsider" and "move on", 0–3. Cost check: about 4.4–6% of a week (`15_rate_cost.json`). Run after the Dec 12 reset.
2. **Select** (`select`, fixed rules, no human choice):
   - *Reconsider candidates:* reconsider ≥ 2, move on ≤ 1, job label not "unclear". *Move-on candidates:* the reverse.
   - Rank by rating, then blind score, then the pole's peak activation; take the top K = 64.
   - Arms:
     - `atlas_reconsider`: the top 64 reconsider candidates;
     - `atlas_reconsider_nosparks`: the same with Sparks' 128 edited neurons removed (shows it isn't rediscovering them);
     - `atlas_move_on`: the top 64 move-on candidates (or all of them, if fewer);
     - `weights_u`: the 64 live L14–L20 neurons whose `down_proj` column is most aligned with u15 (|cos|), chosen from the weights alone;
     - `random`: 64 live neurons with the same per-layer counts as `atlas_reconsider`, seed 55.
   - `arms.json` is committed before any generation.
3. **Edit and generate.** Each arm gets two operations on the `down_proj` columns: `zero` (×0) and `flip` (×−5, Sparks' gain). Each runs on the phase-4 setup (64 practice problems, 4K cap, seeds 0/1/2, 192 answers). Base is reused from `14_opus_neurons/` (same problems, cap and seeds). 30 runs, about 4 GPU hours.
4. **Report.** Looping, closed thinking, correct answers and "Wait" per 1,000 thinking tokens, with Fisher tests against base and against the random arm with the same operation.

## Predictions

An explanation says when a neuron fires, not what its firing does. Neuron 573 shows the gap: it fires just before "Wait" and *holds it back*, so a rater would likely call it "reconsider" though it brakes reconsidering. The predictions therefore commit to sizes and comparisons, and to direction only where the explanation implies one.

1. `random`, both operations: no reliable change against base (all p > 0.05).
2. `atlas_reconsider` changes the "Wait" rate against `random` with the same operation (p < 0.05) under at least one operation. Direction: zeroing lowers it if most candidates promote reconsidering. That is our lean, but because of the 573 problem we don't count it as a firm prediction.
3. `flip` moves each atlas arm further from base than `zero` does.
4. `atlas_reconsider_nosparks` keeps at least half of `atlas_reconsider`'s effect on the "Wait" rate.
5. `weights_u` changes looping against `random` (p < 0.05). u is causal (results 6–7), and 14 of a simulated top-64 overlap Sparks' edited neurons.
6. Atlas versus weights: no direction predicted. Either outcome answers the question. Explanation-chosen edits beating weight-chosen ones would support reading neurons; the reverse would support C2 (behaviour carried by directions, not by readable units).
7. `atlas_move_on`: too few candidates may exist to fill K. If it runs, flipping it is expected to *raise* looping or lower closing against `random`.

## Side effects (planned, not yet coded)

Per-token loss on held-out web text and a small MATH sample, edited against base. The atlas lists the other jobs each chosen neuron carries; check whether those behaviours change.

## Change after selection (2026-12-12, before any generation)

Rating covered all 22,631 explained neurons (`select` was fixed to check against those, not all 22,634 live ones; the 3 failed L19 neurons have no explanation). Selection found 642 reconsider and 363 move-on candidates, so every arm has 64 neurons. None of the top 64 reconsider neurons is one of Sparks' edited neurons, so `atlas_reconsider_nosparks` is the same 64 neurons as `atlas_reconsider`. `all` skips an arm identical to an earlier one: 24 runs instead of 30. Prediction 4 holds trivially (the atlas arm already excludes Sparks' neurons). L16.mlp.998 was rated reconsider 3 but ranks below the top 64 on its 0/10 blind score.

## Wait-rate test (2026-12-12, before any level-5 result was read)

`report` adds `wait_per_1k` to each `p_vs_base` and `p_vs_random_<op>`: a two-sided permutation test on the pooled "Wait" rate (waits ÷ thinking tokens), answers as the unit, 10,000 shuffles with seed 7, p = (1 + hits)/(1 + 10,000). Predictions 2 and 4 use this p. Checked on the Opus-neuron runs: both edits against base p = 0.0001 (the floor), random control p = 0.81.

## Side-effects stage: design and predictions (2026-12-14, before any side-effect measurement)

Code: `src/probe/side_effects.py`. Outputs in `results/09_atlas_edit/side/`. Every condition is measured in its own process from the pinned checkpoint.

**Conditions (10):** base; the 8 Level 5 conditions (4 arms × zero/flip, `nosparks` skipped as identical); Sparks' p50c edit as a reference for Level 6.

**Measures:**
1. **Web-text loss.** Mean per-token loss on held-out English web text: the first FineWeb documents of at least 1,024 tokens in `data/CC-MAIN-2024-10/000_00001.parquet` (a file the atlas corpus never read; same pinned revision), each cut to 1,024 tokens, 200 documents. Unit = document; test against base = paired sign-flip permutation on per-document differences (10,000, seed 7).
2. **MATH with thinking off.** 200 problems from the practice `math_train.jsonl` (none in any evaluation set), drawn with seed 101 after excluding the 32 phase-4 MATH problems. Thinking off (the model card's default mode, where Cochran found base 43% on MATH-500), greedy, 2,048-token cap, graded by the last `\boxed{}` with math-verify. Test against base = exact McNemar on the paired problems. Hitting the cap is reported.
3. **The atlas's own jobs.** For each Level 5 arm, the atlas test passages of its 64 neurons' dominant pole: blind-maximum (texts that fire the neuron), near-miss and distant (texts that don't). Mean per-token loss per passage, as plain text. The effect is the change from base per passage. The atlas predicts an edit should hurt text where its neurons fire, so the test is blind-maximum change vs distant change (two-sided permutation over passages, 10,000, seed 7).

**Predictions:**
- S1. Every flip raises web-text loss against base (p < 0.05); random flip raises it most, as it broke generation. Zeroing changes web-text loss by less than 0.02 nats per token in every arm.
- S2. Thinking-off MATH: zeroing stays within 5 points of base in every arm; every flip lowers it, random flip most.
- S3. For every arm under flip, loss rises more on its own blind-maximum passages than on its distant passages (p < 0.05). Under zero the same direction, smaller.
- S4. Sparks' p50c changes web-text loss by less than 0.02 nats and thinking-off MATH by less than 5 points (Cochran: 45.0 vs 43.4 on MATH-500).

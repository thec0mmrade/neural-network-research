# Level 5: edits chosen from neuron explanations alone

Run 2026-12-12 with `src/probe/atlas_edit.py`. The plan and predictions in `09_atlas_edit/plan.md` were committed on 2026-12-09 (2b137e3), before any rating. The ratings and `arms.json` were committed (819b6e5) and pushed before any generation, and so was the Wait-rate test (2428ae5). Numbers are in `09_atlas_edit/report.json`. A results page with charts is published privately at https://claude.ai/artifact/5MKbq9vjbAEeiX58mbG3ke.

## Question

Can edits chosen only from the atlas's explanations change the model's looping and closing behaviour, and do they beat edits chosen from the weights and random edits? This tests the "reading" half of weight-space programming directly.

## Setup

- **Rating.** The atlas research stage's blind rater (Opus, 40 explanations per call, anonymous shuffled ids) scored the dominant-pole explanation of all 22,631 explained live L14–L20 neurons for "reconsider / keep deliberating" and "move on / wrap up", 0–3. 566 calls, no failures, 08:40–09:11 on the Max login. 708 neurons scored 2+ for reconsider and 428 for move on.
- **Selection** (fixed rules, no human choice): candidates scored 2+ on one theme, 1 or less on the other, and had a job label other than "unclear" (642 reconsider, 363 move on). Ranked by rating, then blind score, then peak activation; top 64.
- **Arms**, 64 neurons each:

  | arm | how chosen | per layer, L14–L20 | Sparks overlap | mean blind score | explanation mentions reasoning |
  |---|---|---|---|---|---|
  | `atlas_reconsider` | top "reconsider" explanations | 14/9/11/12/9/7/2 | 0 | 8.1/10 | 63 of 64 |
  | `atlas_move_on` | top "move on" explanations | 13/10/7/12/15/3/4 | 0 | 4.9/10 | 59 of 64 |
  | `weights_u` | `down_proj` column most aligned with u15 (\|cos\|), weights only | 22/18/9/4/4/5/2 | 14 | 4.0/10 | 28 of 64 |
  | `random` | random live neurons, `atlas_reconsider`'s per-layer counts, seed 55 | 14/9/11/12/9/7/2 | 0 | 7.3/10 | 14 of 64 |

  "Mentions reasoning" is a keyword match on the explanation (reason, step, check, verify, wait, doubt, conclude, answer and similar), so it is rough.
  - Typical `atlas_reconsider` neurons: "not" in "It does *not* say…" while rereading a problem (L15 #145); "Something is wrong / my mental math was slightly off" (L19 #3216, L18 #1624); stopping to think about units (L16 #2023). All four scored 10/10 blind.
  - Typical `atlas_move_on` neurons: the `boxed` token of `\boxed{}` (L16 #389), "Therefore / Thus / Hence" (L15 #1216), "is" before a stated solution (L16 #933).
  - `atlas_reconsider_nosparks` (the same arm without Sparks' edited neurons) came out identical to `atlas_reconsider`, because none of its 64 is a Sparks neuron, so it was not run (plan change recorded before generation).
  - L16.mlp.998, Opus's Wait neuron (result 14), was rated reconsider 3 but ranks below the top 64 on its 0/10 blind score.
- **Edits.** Each arm's `down_proj` columns scaled by 0 (`zero`) or −5 (`flip`, Sparks' gain).
- **Test.** The phase-4 setup: 64 practice problems at a 4,096-token cap, seeds 0/1/2, 192 answers per condition. Base is reused from `14_opus_neurons/` (same problems, cap and seeds). 24 runs, 09:20–12:28.
- **Statistics.** Fisher exact tests for looping, closed and correct. For the "Wait" rate per 1,000 thinking tokens, a two-sided permutation test over answers (10,000 shuffles, smallest p 0.0001).

## Results (192 answers each)

| | looping | closed | correct | "Wait" /1k | hit the cap |
|---|---|---|---|---|---|
| base | 28 | 12 | 10 | 6.93 | 182 |
| random zero | **57** | 6 | 6 | **9.10** | 186 |
| random flip | **177** | 16 | **0** | **0.16** | 180 |
| atlas_reconsider zero | 36 | 9 | 9 | 7.90 | 183 |
| atlas_reconsider flip | **147** | **27** | 19 | **13.03** | 181 |
| atlas_move_on zero | 38 | **3** | 3 | 6.87 | 189 |
| atlas_move_on flip | **102** | 7 | **0** | **9.66** | 192 |
| weights_u zero | 29 | **3** | 3 | 7.72 | 189 |
| weights_u flip | **108** | **0** | **1** | **26.77** | 191 |

Bold: p < 0.05 against base.

p values against base / against random with the same edit:

| | looping | closed | correct | "Wait" |
|---|---|---|---|---|
| random zero | 0.0005 / – | 0.23 / – | 0.44 / – | 0.0002 / – |
| random flip | <0.0001 / – | 0.56 / – | 0.0017 / – | 0.0001 / – |
| atlas_reconsider zero | 0.34 / 0.017 | 0.65 / 0.60 | 1.0 / 0.60 | 0.13 / 0.056 |
| atlas_reconsider flip | <0.0001 / <0.0001 | 0.017 / 0.10 | 0.12 / <0.0001 | 0.008 / 0.0001 |
| atlas_move_on zero | 0.22 / 0.033 | 0.032 / 0.50 | 0.087 / 0.50 | 0.93 / 0.0002 |
| atlas_move_on flip | <0.0001 / <0.0001 | 0.35 / 0.083 | 0.0017 / 1.0 | 0.0017 / 0.0001 |
| weights_u zero | 1.0 / 0.0009 | 0.032 / 0.50 | 0.087 / 0.50 | 0.17 / 0.016 |
| weights_u flip | <0.0001 / <0.0001 | 0.0004 / <0.0001 | 0.011 / 1.0 | 0.0001 / 0.0001 |

Per seed (seeds 0/1/2), the main effects hold in every seed: looping base 13/7/8, random zero 19/20/18, random flip 61/56/60; atlas_reconsider flip closed 8/10/9 and correct 7/7/5 against base 4/5/3 and 4/3/3; weights_u flip closed 0/0/0 and "Wait" 24.6/32.6/23.1.

## Predictions

| # | prediction | verdict |
|---|---|---|
| 1 | `random`, both operations: no reliable change against base | **Fails.** Zeroing doubles looping and raises "Wait"; flipping breaks the model (177 loop, 0 correct, "Wait" almost gone). |
| 2 | `atlas_reconsider` changes "Wait" against `random` under at least one operation (lean: zeroing lowers it) | **Holds under flip** (13.0 vs 0.16, p = 0.0001), not under zero (p = 0.056). The lean was wrong: zeroing nudged "Wait" up, 6.9 → 7.9, not significant. |
| 3 | `flip` moves each atlas arm further from base than `zero` | **Holds**, but flip does this to every arm, random included. |
| 4 | `nosparks` keeps half the effect | **Holds trivially**: the arms are identical. |
| 5 | `weights_u` changes looping against `random` | **Holds on paper** (p = 0.0009 zero, <0.0001 flip), only because random raised looping. Zeroing `weights_u` matches base (29 vs 28). |
| 6 | atlas vs weights: no direction | Different in kind; see below. |
| 7 | flipping `atlas_move_on` raises looping or lowers closing against `random` | **Fails.** It loops less than random (102 vs 177); closing 7 vs 16, p = 0.08. |

## What it shows

- **Zeroing 64 well-chosen neurons does almost nothing.** Neither atlas arm nor the weights arm moves looping, correct or "Wait" against base when zeroed. Their only shift is fewer closed answers (3 vs 12, p = 0.03, for move on and weights_u). Zeroing tests most directly whether these neurons *carry* reconsidering or wrapping up, and the answer here is no, or not alone: the model routes around them. This fits result 14's warning that "a neuron fires before X" doesn't tell you "the neuron causes X". It also fits the atlas research stage's finding (result 13) that the neurons the u-edit uses read poorly one by one.
- **The random control is not neutral, so "against random" is a weak reference.** Random zero doubled looping in all three seeds. Random flip is the most destructive edit of all. The random arm holds the highest single peak activation (18.3, against 11.2 for the reconsider arm), and flipping a strongly firing neuron ×−5 is a large push; that is a guess about why, not a test. With one random draw, a single disruptive neuron can't be ruled out. The unedited model is the fairer reference, and the comparisons below use it.
- **Flipping is mostly generic damage, with arm-specific differences on top.** Every flipped arm loops 3.6–6.3× as often as base (102–177 against 28). What differs between arms:
  - `atlas_reconsider` flip is the **only edit that raised closed thinking** (27 vs 12, p = 0.017), and it kept the most correct answers of any flip (19, against 0–1 for the other three). It also raised "Wait" (13.0). Reversing neurons that fire on "something is wrong" makes the model doubt more *and* finish more. That is not what the explanations would predict, and we don't have a mechanism for it.
  - `weights_u` flip **stopped closing completely** (0 in all three seeds) and nearly quadrupled "Wait" (26.8). That is the loop/reconsider pole of u (result 4). The selection took |cos| and ignored sign, so the arm's net push along u wasn't controlled: a flip of a column that writes +u pushes −u and vice versa, and Sparks' edit avoids this by flipping only the u component of neurons it chose.
  - `atlas_move_on` flip loops less than the other flips (102) but got none right and closed only 7.
- **Did reading neurons work?** Partly. Explanations picked a coherent set: 63 of 64 reconsider neurons are about the model doubting or re-checking, and reversing them does something distinctive that no other arm does. But the operation that matches the explanation's claim (removing the neurons) did nothing, and the direction the explanations suggested was wrong. The explanations describe *when* a neuron fires. They don't say what its firing does downstream, which is the gap neuron 573 showed in result 14. The ranking rule also skipped neuron 998, the one single-neuron edit known to work (result 14), because neurons that fire only during the model's own reasoning score 0/10 on blind tests.

## Side effects

Run 2026-12-14 with `src/probe/side_effects.py`; the design and predictions S1–S4 were committed first (21ca045, `09_atlas_edit/plan.md`), with only base measured. Numbers are in `09_atlas_edit/side/report.json`.

- **Web text:** mean per-token loss on 200 held-out FineWeb documents of 1,024 tokens, from a file the atlas corpus never read. Paired over documents.
- **MATH, thinking off:** 200 practice problems (none in the phase-4 set or any evaluation set), the model card's default mode, greedy, 2,048-token cap, last `\boxed{}` graded with math-verify. Exact McNemar test against base.
- **The atlas's jobs:** each arm's 64 neurons' own atlas test passages (blind maximum = text that fires the neuron, near miss, distant = unrelated), 640 of each kind per arm. The change in loss from base per passage; blind maximum vs distant by permutation.

| | web loss (Δ from base) | MATH correct | hit the cap | jobs: Δ loss, blind max / near miss / distant | p (blind max vs distant) |
|---|---|---|---|---|---|
| base | 2.919 | 69 | 84 | | |
| random zero | **+0.029** | 68 | 91 | +0.057 / +0.034 / +0.045 | 0.0014 |
| random flip | **+1.377** | **0** | 200 | +1.457 / +0.989 / +1.181 | 0.0001 |
| atlas_reconsider zero | +0.002 | 77 | 74 | +0.035 / +0.008 / +0.013 | 0.0001 |
| atlas_reconsider flip | **+0.099** | **36** | 164 | **+0.597** / +0.194 / +0.166 | 0.0001 |
| atlas_move_on zero | +0.001 | 82 | 79 | +0.042 / +0.006 / +0.002 | 0.0001 |
| atlas_move_on flip | **+0.046** | **0** | 200 | **+0.769** / +0.143 / +0.051 | 0.0001 |
| weights_u zero | +0.003 | 78 | 72 | −0.002 / −0.002 / −0.003 | 0.44 |
| weights_u flip | **+0.174** | **34** | 126 | +0.418 / +0.331 / +0.437 | 0.38 |
| Sparks p50c | +0.007 | 65 | 85 | | |

Loss in nats per token. Bold web loss: above the plan's 0.02-nat bar. Bold MATH: p < 0.05 against base. Every web-loss change has p ≤ 0.0001 (200 paired documents detect even +0.001), so the plan judges web loss by size, not p.

**Predictions:**

| # | prediction | verdict |
|---|---|---|
| S1 | every flip raises web loss, random flip most; zeroing changes it by < 0.02 nats | **Mostly holds.** All four flips raise it, random flip by far the most (+1.38). The three chosen arms' zeroing stays under 0.003, but random zero rises 0.029, past the bar. |
| S2 | zeroing stays within 5 points on MATH; every flip lowers it, random flip most | **Holds for flips** (random and move-on flip tie at 0). **Misses narrowly for zeroing:** move-on zero is 6.5 points *up* (82 vs 69, p = 0.053, not significant). |
| S3 | under flip, loss rises more on each arm's own blind-maximum passages than on its distant ones; the same, smaller, under zero | **Holds for both atlas arms and random, fails for `weights_u`**, whose passages all rise alike under flip and don't move under zero. |
| S4 | Sparks' p50c: web loss < 0.02 nats, MATH within 5 points | **Holds** (+0.007; 65 vs 69, p = 0.60). |

**What it shows:**
- **The explanations predict where an edit hurts.** For the atlas arms, flipping raised loss 3.6× (reconsider) and 15× (move on) as much on text that fires the neurons as on unrelated text, and the same pattern shows faintly under zeroing. The behaviour results above found the explanations don't say what a neuron's firing *does*; this finds they do say *where* it matters. The weights-chosen neurons (mean blind score 4.0/10) show no such pattern: their explanations don't locate their effect.
- **Zeroing the chosen sets is nearly free; zeroing random neurons is not.** The three chosen arms cost 0.001–0.003 nats on web text and no MATH accuracy. Random zero cost 10–20 times as much web loss, matching its doubled looping in the main test. The random draw holds at least one neuron the model relies on.
- **Small text damage can hide large behaviour damage.** `atlas_move_on` flip costs only 0.046 nats on web text, half of `atlas_reconsider` flip's, yet takes thinking-off MATH from 69 to 0: every answer loops to the cap. Web-text loss alone would rank it the mildest flip.
- **Zeroing the chosen arms slightly reduced looping with thinking off** (72–79 cap hits vs 84) and gave 4–6.5 more correct answers each. No single arm's gain is significant.
- **Sparks' edit is cheap outside its target:** a rank-one change costs 0.007 nats and no significant MATH accuracy, matching Cochran's thinking-off equivalence on MATH-500.

## Caveats

- One random draw (seed 55). More seeds would show whether random zero's damage is typical.
- The 3 seeds reuse the same 64 problems, so the 192 answers aren't fully independent and the p-values are somewhat too small.
- ×−5 on 64 whole columns is a large edit. Sparks' gain was chosen for comparability, but Sparks flipped only the u component of each column.
- Almost all answers hit the 4K cap (180–192 of 192), so "correct" here mostly measures finishing early, as in phases 4 and 14.
- The ratings, rankings and explanations all come from Opus. A different rater might pick a different top 64.
- Side effects: thinking-off MATH uses greedy decoding, which loops more than the model card's sampling (base 34.5% here vs Cochran's 43.4% on MATH-500, with 84 of 200 answers hitting the cap), and practice problems, not MATH-500. The job passages are the atlas's own Opus-written tests, measured as plain text, and cover only each neuron's dominant pole. One run per condition.

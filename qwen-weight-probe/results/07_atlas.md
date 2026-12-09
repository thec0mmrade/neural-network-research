# Neuron atlas of Qwen3.5-0.8B, layers 14 to 20 (prompt version v2)

## Method

Each live neuron's recorded examples were explained by Claude, pole by pole. A separate session, which saw only the explanation, wrote 10 blind-maximum, 10 near-miss and 10 distant passages for the dominant pole. A passage counts as a hit when the base model's activation on that pole reaches 30% of the pole's recorded extreme.

## Coverage

Dead neurons were not sent to Claude. Failed neurons are live neurons without a scored test.

| layer | neurons | live | dead | failed |
|---|---|---|---|---|
| L14 | 3584 | 3362 | 222 | 47 |
| L15 | 3584 | 3187 | 397 | 0 |
| L16 | 3584 | 3241 | 343 | 0 |
| L17 | 3584 | 3129 | 455 | 0 |
| L18 | 3584 | 3146 | 438 | 0 |
| L19 | 3584 | 3258 | 326 | 3 |
| L20 | 3584 | 3311 | 273 | 11 |
| Overall | 25088 | 22634 | 2454 | 61 |

## Primary score

All live neurons on their dominant pole. Failed neurons count as zero.

| layer | n | blind_maximum | near_miss | distant |
|---|---|---|---|---|
| L14 | 3362 | 55.5% | 4.4% | 0.8% |
| L15 | 3187 | 66.8% | 5.2% | 0.2% |
| L16 | 3241 | 75.9% | 5.3% | 0.1% |
| L17 | 3129 | 73.0% | 3.6% | 0.1% |
| L18 | 3146 | 69.2% | 3.4% | 0.2% |
| L19 | 3258 | 71.9% | 4.0% | 0.1% |
| L20 | 3311 | 73.4% | 3.8% | 0.0% |
| Overall | 22634 | 69.3% | 4.3% | 0.2% |
| AC | - | 76% | 11% | ~1% |

## AC-matched score

Live neurons with a positive dominant pole whose job is known and not "unclear". Failed neurons count as zero. Neurons whose job is unknown because the explanation failed are left out and counted in `excluded_unknown_job`.

| layer | n | excluded_unknown_job | blind_maximum | near_miss | distant |
|---|---|---|---|---|---|
| L14 | 1668 | 0 | 57.5% | 4.4% | 0.7% |
| L15 | 1544 | 0 | 67.0% | 4.5% | 0.2% |
| L16 | 1612 | 0 | 76.5% | 5.1% | 0.1% |
| L17 | 1611 | 0 | 73.2% | 3.2% | 0.0% |
| L18 | 1601 | 0 | 69.0% | 3.1% | 0.3% |
| L19 | 1671 | 3 | 72.2% | 3.4% | 0.1% |
| L20 | 1625 | 0 | 73.2% | 3.2% | 0.0% |
| Overall | 11332 | 3 | 69.8% | 3.8% | 0.2% |
| AC | - | - | 76% | 11% | ~1% |

## Reasoning-context neurons

Live neurons whose dominant pole was described as specific to step-by-step reasoning. Their test passages ran as plain text, outside that setting (R38), so these scores likely understate them. They are included in the primary score.

| layer | n | blind_maximum | near_miss | distant |
|---|---|---|---|---|
| L14 | 469 | 27.0% | 2.6% | 0.6% |
| L15 | 356 | 38.7% | 3.0% | 0.3% |
| L16 | 314 | 52.2% | 4.0% | 0.4% |
| L17 | 304 | 49.5% | 1.7% | 0.0% |
| L18 | 322 | 50.0% | 3.5% | 0.4% |
| L19 | 257 | 52.5% | 3.2% | 0.0% |
| L20 | 240 | 43.7% | 2.5% | 0.0% |
| Overall | 2262 | 43.3% | 2.9% | 0.3% |

## Fallback-tested neurons

Live neurons whose test passages the test model refused, so the fallback model wrote them (R40). Most explain a model's own reasoning moves (backtracking, re-reading), which Opus's reasoning_extraction safeguard declines. They are included in the primary score.

| layer | n | blind_maximum | near_miss | distant |
|---|---|---|---|---|
| L14 | 32 | 34.7% | 10.9% | 2.5% |
| L15 | 8 | 48.8% | 20.0% | 0.0% |
| L16 | 0 | 0.0% | 0.0% | 0.0% |
| L17 | 0 | 0.0% | 0.0% | 0.0% |
| L18 | 0 | 0.0% | 0.0% | 0.0% |
| L19 | 3 | 6.7% | 3.3% | 0.0% |
| L20 | 11 | 34.5% | 3.6% | 0.0% |
| Overall | 54 | 35.2% | 10.4% | 1.5% |

## Job labels

The dominant pole of each live neuron. "unknown" means the explanation failed.

| layer | one job | two related jobs | two unrelated jobs | unclear | unknown |
|---|---|---|---|---|---|
| L14 | 3073 | 194 | 61 | 34 | 0 |
| L15 | 2993 | 116 | 41 | 37 | 0 |
| L16 | 3096 | 116 | 27 | 2 | 0 |
| L17 | 3004 | 100 | 25 | 0 | 0 |
| L18 | 3030 | 91 | 24 | 1 | 0 |
| L19 | 3062 | 138 | 46 | 9 | 3 |
| L20 | 3097 | 146 | 61 | 7 | 0 |

## Research question

Do the neurons edited by p50c and the strongest writers to the "keep deliberating" direction u have coherent explanations that match u's meaning, compared with random live control neurons from the same layers?

Neurons compared, with dead neurons left out of the analysis and failures counted per pole:

| group | L15 neurons | L19 neurons | dead (L15 / L19) | explanation failed | tests failed | ratings failed | untestable poles |
|---|---|---|---|---|---|---|---|
| study | 71 | 93 | 26 / 17 | 0 | 1 | 0 | 0 |
| control | 97 | 110 | 0 / 0 | 0 | 3 | 0 | 0 |

Statistics: groups are compared by the difference of their neuron means, with a two-sided permutation test that shuffles group labels within each layer (10,000 permutations, seed 7). The p values are not corrected for multiple comparisons. Poles without a rating are left out of the rating means, and failed poles score zero in the test scores. Untestable poles are non-dominant poles that never fired: they were not tested or rated, and are left out of every mean and of the job labels.

### Primary test: dominant pole

Ratings are on a scale of 0 to 3. `blind_maximum` is the share of blind-maximum passages that fired the neuron, and `specificity` is that share minus the near-miss share.

| test | study | control | difference | p | n study | n control |
|---|---|---|---|---|---|---|
| move_on | 0.16 | 0.12 | +0.04 | 0.4158 | 164 | 207 |
| reconsider | 0.21 | 0.11 | +0.10 | 0.0560 | 164 | 207 |
| blind_maximum | 0.437 | 0.704 | -0.267 | 0.0001 | 164 | 207 |
| specificity | 0.385 | 0.650 | -0.264 | 0.0001 | 164 | 207 |

Mean test scores per group, dominant pole:

| group | blind_maximum | near_miss | distant |
|---|---|---|---|
| study | 43.7% | 5.2% | 1.4% |
| control | 70.4% | 5.4% | 0.0% |

### Secondary test: mean over both poles

A neuron with an untestable pole is averaged over its dominant pole alone, so these rows are biased when the groups differ in how many poles are untestable. Read them only alongside the primary test.

| test | study | control | difference | p | n study | n control |
|---|---|---|---|---|---|---|
| move_on | 0.12 | 0.13 | -0.01 | 0.8490 | 164 | 207 |
| reconsider | 0.20 | 0.14 | +0.06 | 0.1292 | 164 | 207 |
| blind_maximum | 0.451 | 0.642 | -0.191 | 0.0001 | 164 | 207 |

Mean test scores per group, both poles:

| group | blind_maximum | near_miss | distant |
|---|---|---|---|
| study | 45.1% | 5.2% | 1.4% |
| control | 64.2% | 4.1% | 0.0% |

### Job labels per group

Counted over both poles, with each label's share of the group in brackets.

| group | one job | two related jobs | two unrelated jobs | unclear | unknown |
|---|---|---|---|---|---|
| study | 266 (81.1%) | 25 (7.6%) | 18 (5.5%) | 19 (5.8%) | 0 (0.0%) |
| control | 370 (89.4%) | 20 (4.8%) | 18 (4.3%) | 6 (1.4%) | 0 (0.0%) |

## Wiring

Each record in `atlas_neurons.jsonl` lists the neuron's 8 strongest outgoing and incoming level-2 edges.

## Limits

- AC studied a different kind of model, so the score comparison is a benchmark, not a like-for-like result.
- Only the dominant pole of each neuron is tested, except for the research-question neurons, which are tested on both poles.
- Test passages always run as plain text, so poles specific to step-by-step reasoning are tested outside their setting (R38).
- Test passages are at most 128 tokens, so neurons that build up over long contexts, such as loop-related ones, may be under-scored.
- Coverage depends on the corpus: a neuron that needs text outside it can look dead or be misdescribed.
- The test writer is the same model family as the explainer.

# Findings: Qwen3.5-0.8B and the Sparks Exp 8 weight edit

This project tests conclusions C1–C8 from `../../ANALYSIS.md` on the actual model and the actual released edit.
- **Setup:** the model is `Qwen/Qwen3.5-0.8B` at revision `2fc0636`, with the logs of `RikiyaT/lm_understand-logs`. It ran on an RTX 4070 inside nix-shell.
- **Sources:** each result names its file under `results/` (`01_survey` … `09_atlas_edit`, `14_opus_neurons`, `.md` and `.json`).

## Key terms
- **Residual stream:** the running list of 1,024 numbers that represents each token as it passes through the model. Every layer reads it and adds its own contribution.
- **Direction:** a particular pattern across those 1,024 numbers, scaled to length 1. "How much a state points along a direction" is a dot product, much like asking how far north something has moved.
- **u (the loop direction):** the single direction that Sparks' p50c edit acts on.
  - It was recovered by subtracting the original weights from the edited ones and taking the SVD of the difference; the whole change lies along one direction.
  - There is one per edited layer, **u15** and **u19**. They are nearly the same axis with opposite signs (cosine −0.85).
  - Saved as `results/u15_p50c.npy` and `results/u19_p50c.npy`.
  - Results 5–7 below show that it tracks and controls the model's looping.
- **u-write:** how much the 64 edited neurons in a layer push the residual stream along u at a given token (each neuron's activation × that neuron's weight along u, summed).
- **Repeated token / looping generation:**
  - A token is *repeated* if it completes a 16-token sequence that already appeared earlier in the same answer.
  - A generation is *looping* if over half of its last 1,024 tokens are repeated.
  - These are our own measures; Sparks counted answers that hit the token limit.
- **Steering:** adding a fixed vector to the residual stream after layers 15 and 19 at every position, while the model generates. No weights change.
- **Difference of means (DoM):** the average residual state on repeated tokens minus the average on non-repeated ones. A standard way to find a behavior's direction without knowing it in advance.
- **Cosine:** the similarity of two directions, from −1 to 1. Two random directions in 1,024 dimensions typically land near ±0.025.

## Results

1. **The release reproduces exactly.** `apply_edit.py` rebuilt all 33 edited tensors from the three runs (p50c, p25c, p10c) from the base model, and every sha256 hash matched. *(02_edit)*

2. **The headline edit is a rank-one sign flip with 5× gain, not a removal.**
   - In the p50c edit, ΔW on the 64 columns of each of `layers.{15,19}.mlp.down_proj` is exactly rank one: 100.00% of the change lies in one direction.
   - It fits W′ = W − 6·u(uᵀW) with α = 6.000 and a residual of 0.2–0.3%.
   - So each edited neuron's contribution c along u becomes −5c. The Sparks post calls this "subtracted that direction"; it is a reversal. *(02_edit)*

3. **Independent edits converge on one axis.**
   - u15 and u19 have cosine −0.85, so it's the same axis, written with opposite signs by the two groups of neurons.
   - The p10c run's direction has cosine 0.69 with u15, against a random baseline of 0.025.
   - p25c's zeroed head (15.7) is the layer-15 head most aligned with u, but only about 2× chance: weak evidence. *(02_edit)*

4. **The weights alone read the axis only partly.**
   - Through the vocabulary, one pole of u promotes words that wrap up or move forward (" thus", " thereby", " first", " yields", " accordingly", 即可). The other promotes markers of continuing or reconsidering ("...*", 而是因为, 他/她还是). The random controls show no such pattern.
   - But the weights don't single out the edited neurons: only 31/64 (L15) and 18/64 (L19) are among the top-64 writers of u.
   - They also can't tell which way the edit pushes, because these MLP activations can be negative. *(03_lens)*

5. **Running the model confirms that u tracks loops.** This is a forward pass over 254,662 tokens of the base model's own generations, labeling a token "repeated" if it closes a 16-gram already written earlier in the same generation.
   - **Effect size:** the 64 edited neurons write along u far more during repeated tokens. Cohen's d is −1.40 (L15) and +1.44 (L19), and ±2.5 within looping generations.
   - **Not a position artifact:** restricting to positions ≥1024 gives the same result (d −1.38 / +1.40).
   - **Timing:** the signal is flat before a loop begins and roughly triples over the next ~512 tokens. In this data it *tracks* loops; it doesn't predict them.
   - **Sign:** during loops, L15 neurons write −u15 and L19 neurons write +u19. Since u15 ≈ −u19, both push the residual stream the same way. The edit's −5c flip reverses that push and amplifies it. *(04_causal)*

6. **Ordinary methods recover the direction without Astra.**
   - The plain difference of means of the residual stream, repeated minus non-repeated tokens, has |cos| 0.74 (L15) and 0.76 (L19) with u. Position-matched it is 0.72 and 0.74.
   - It is stable: split-half cosine 0.97, against a random baseline of 0.025.
   - That fits Astra's own report that it found the direction from "matched productive/repetitive contexts". *(04_causal)*

7. **The direction controls looping in both directions, and a random push of the same size does nothing.** These are 64 problems at a 4K-token cap with identical seeds, compared with Fisher exact tests.

   | condition | looping | p vs reference |
   |---|---|---|
   | base | 13/64 (20%) | (reference) |
   | p50c (Sparks edit) | 0/64 | 0.00012 vs base |
   | base pushed off the loop side of u (no weight edit) | 0/64 | 0.00012 vs base |
   | p50c pushed back toward the loop side | **55/64 (86%)** | 8e-27 vs p50c |
   | p50c pushed along a random direction, same norm | 1/64 | 1.0 vs p50c |

   A constant push in the residual stream after layers 15 and 19 reproduces the edit's effect on looping, with no weight change. The reverse push brings back far more loops than the unedited model ever had. *(04_causal)*

8. **Dose-response sweep: the effect is graded and specific up to about 1× strength, then breaks down.** The same 64 problems were run at 0, 0.25, 0.5, 1, 2 and 4 × β. Looping generations out of 64:

   | strength | 0× | 0.25× | 0.5× | 1× | 2× | 4× |
   |---|---|---|---|---|---|---|
   | p50c pushed toward u's loop side | 0 | 1 | 9 | 55 | 62 | 62 |
   | base pushed away from it | 13 | 3 | 0 | 0 | 1 | 7* |
   | p50c pushed along a random direction | 0 | 1 | 1 | 1 | 15 | 64 |

   - **Graded:** looping rises steadily as the push toward u grows. The threshold is about 0.5×, where loops first appear (9/64, p = 0.003 vs 0×) and where pushing away removes them entirely (0/64, p = 0.0001).
   - **Specific:** random stays at 0–1/64 through 1×. Toward-u vs random: p = 0.017 at 0.5×, 4e-25 at 1×, 4e-19 at 2× (62 vs 15).
   - **Breaks down at large strengths:** at 4× any direction destroys the output. Random loops 64/64, so u (62/64) is no longer distinguishable (p = 0.5).
   - **Pushing too far away from u fails differently:** at 4× the model stops reasoning. Median length drops to 480 tokens, it writes garbled text, and it declares "Results verified." with 0/64 correct. *These 7 "loops" are short garbled repeats. This is the wrap-up pole that the vocabulary readout of u predicted.
   - **The useful range away from loops is about 0.5–1×.** There loops are gone, and closed thinking and correct answers peak (1×: 14/64 closed, 12/64 correct). *(05_sweep)*

9. **Wiring map (level 2, weights only).** Every component's static connections, published as an explorable page.
   - Edges beat chance for every type: 3× for neuron → neuron, up to 170× for head → head.
   - Wiring is mostly local and densest in layers 7–14.
   - Layer 15 holds 10 of u15's top 40 writers. *(06_wiring.md)*

10. **Looping circuit (level 4): u decides whether to conclude, and loops follow.** *(08_circuits/looping.md)*
    - **What u does:** pushing toward its loop side cuts P(`</think>`) about 4–5×. It raises reconsidering tokens (" Wait", 不是, 有没有) and lowers concluding ones (便可, " yielded"). It slightly *lowers* the copied token's probability, so u isn't a copy signal.
    - **How it acts:** entirely through later components (freezing everything downstream removes all of it), spread over the last layers. No single neuron carries more than 2%.
    - **Copy heads:** L11.attn.h1 and L15.attn.h7 attend to the earlier copy at 167× and 136× uniform. L15.attn.h7 is the head Sparks' p25c run zeroed. Some copy heads feed the loop signal.
    - **In free generation, individual copy heads have strong, reproducible but opposite effects.** Three seed sets, 192 answers each:
      - zeroing L15.attn.h7 (= Sparks p25c) cuts loops 28 → 5/192 (p = 3 × 10⁻⁵);
      - mean-ablating that head instead cuts them less (16/192);
      - mean-ablating L11.attn.h1 *raises* them to 78/192 (p = 1 × 10⁻⁸);
      - three copy heads together: no reliable change (36/192);
      - with u pushed, removing them lowers loops modestly (168 → 137/192, p = 1 × 10⁻⁴), so they contribute but aren't necessary.
    - **The "copy heads" mostly work against the copy.** Only about 5% of their attention goes to the earlier copy, and their direct output lowers the copied token's log-prob (L15.attn.h7 −0.11), mainly where they *don't* attend to it. That explains why ablating them raises the copy log-prob (looping stage 6).
    - **One seed set wasn't enough:** the base model ranged from 7 to 13 of 64 between seed sets.
    - **The edited neurons:** removing them does nothing. The edit works by reversing and amplifying them.
    - **Teacher-forced vs generation:** teacher-forced ablation effects on P(`</think>`) didn't carry over to free generation.
    - **Bottom line:** the robust causal lever is u itself. The pieces around it are distributed, and only partly predictable from fixed-text measurements.

11. **Closing circuit (level 4): the decision to end reasoning has its own direction, and one head carries it.** *(08_circuits/closing.md)*
    - **Subject:** the p50c-edited model, because the base model almost never concludes (2/64 at 8K). 64 held-out GSM8K problems, 8K cap, three seed sets (192 answers per condition).
    - **A separate closing direction:** d_close (the decision point minus mid-reasoning) is stable (split-half 0.92–0.95) and leans only slightly toward u's wrap-up side. With the u part removed, **d⊥** keeps 96–99% of its length. Its vocabulary readout promotes `</think>`, " finalize", " confident", "boxed".
    - **It jumps rather than builds up:** flat over the 480 tokens before closing, then a sharp rise in the last 32.
    - **d⊥ is an on/off switch in free generation:**

      | condition (same push strength) | closed | correct | looping |
      |---|---|---|---|
      | p50c (reference) | 88/192 | 76 | 11 |
      | push away from u's loop side | 142/192 | 104 | 2 |
      | push d⊥ toward closing | **192/192** | 115 | 1 |
      | push d⊥ away from closing | **0/192** | 0 | **163** |
      | random direction | 68/192 | 54 | 29 |
      | mean-ablate L22.lin.h13 | **26/192** | 23 | 14 |

      d⊥ vs random: p = 5 × 10⁻⁵¹ and 5 × 10⁻²⁴. Every condition moved the same way in all three seed sets.
    - **Closing sooner gets more answers in under the cap, but some close too early:** 60% of closed answers are correct with d⊥ pushed, vs 86% for the reference.
    - **Not concluding becomes looping:** with closing switched off, 85% of answers loop.
    - **L22.lin.h13:** a linear-attention head in layer 22, found by attribution and a teacher-forced ablation screen. Mean-ablating it cuts closing to 26/192 (p = 4 × 10⁻¹²) without touching looping or next-token loss. **It is the first single component here whose fixed-text effect carried over to free generation.**
    - **d⊥ mostly bypasses that head:** with L22.lin.h13 ablated, pushing d⊥ still closes 176/192 (vs 192). But 13 of those answers ended their reply inside the thinking block without ever writing `</think>`, which never happened otherwise. At a weaker push (0.25×), the head and d⊥ simply add up in log-odds: the push helps just as much with the head removed (+1.29 vs +0.96). So they're parallel inputs to closing, not a chain.
    - **d⊥ is a decision, not just a logit push on `</think>`** (stage 6). With its component along `</think>`'s direct-logit direction removed, the push still closes 192/192; it only closes later (median 2,209 vs 1,372 tokens, p = 4 × 10⁻⁷). With `</think>` banned outright, the push still makes the model commit to a boxed answer (177 vs 29/192) and then loop on wrap-up phrases ("I will output the result… Final Answer"). Teacher-forced tests had suggested most of the push on that one token is direct (79% survives freezing L16–23), but they can't see the push changing what the model writes next.
    - **It works through the model's processing, not its direct word effects** (stage 7). With the 20 words it pushes most directly removed (`</think>`, " finalize", " ready", "Final", "boxed"…), it still closes 185/192; pushed at layer 15 alone, 182/192. The late blocks (L20–23) need the closing direction for the model's *own* closing (blinding them to it: 88 → 31/192), but the push's added effect survives that blinding (+1.19 log-odds vs +0.95), so it most likely passes through L16–19 in another form.
    - **L11.attn.h1 is another parallel input:** ablating it lowers closing 88 → 57/192 and raises looping 11 → 30, and the push adds just as much without it. This is the head whose ablation raised looping in the looping work.
    - **Caveats:**
      - Blinding all of L16–23 stops closing (3/192) and removes the push (2/192), so the direct path alone isn't enough. The route looks like two steps (stage 7b). L18 and L20–23 back each other up for producing `</think>`: with either blind the push still works (+0.76 and +1.20 log-odds, +0.96 intact), and with both blind it can't close (2 vs 5/192). Even then it halves looping (58 → 29/192) and triples answers full of wrap-up talk (12 → 40/192, an exploratory measure), so earlier blocks in L16–19 still read it.
      - The random push isn't neutral at this strength (it lowered closing slightly, p = 0.048).
      - The other screened components were tested on fixed text only.

12. **Structural map (level 1, weights only).** All 320 tensors. *(01_structure.md)*
    - **One special residual dimension:** dim 0 is written about 2.6× harder than typical by 43 of 48 output matrices, then shrunk by every norm, down to 0.05× in the final norm. It looks like the "massive activation" dimension seen in other LLMs (unconfirmed without activations).
    - **Layer 23 stands out:** its attention value matrix concentrates 13% of its energy in one direction (11× the other full-attention layers), and its MLP input is similarly concentrated. That direction is unrelated to u or the closing direction.
    - **No single neuron dominates any matrix** (largest column or row ratio 7.2×), consistent with the earlier finding that weights alone don't single out the edited neurons.

13. **Neuron atlas (level 3), all seven layers 14–20: 69% of neurons have an explanation that predicts their firing blind.** *(07_atlas/, full report `07_atlas.md`, one record per neuron in `07_atlas/atlas_neurons.jsonl`; run finished 2026-12-09)*
    - **Method (AC's test):**
      - Neurons are recorded on a 50M-token mixed corpus (web text, 5M multilingual, 10M of the model's own reasoning). Neurons that rarely fire are "dead" and skipped: 2,454 of 25,088 (222–455 per layer).
      - Claude Opus explains each live neuron from its top examples. A separate session sees only the explanation and writes 10 passages that should fire the neuron (blind maximum), 10 that look similar but lack the key property (near miss) and 10 unrelated ones (distant).
      - A passage is a hit when the neuron reaches 30% of its recorded peak on its dominant pole (AC's own threshold is 50%).
      - Neurons whose examples come from reasoning text are still tested on ordinary passages ("out of context").
    - **Results**, with failed neurons counted as zero:

      | | L14 | L15 | L16 | L17 | L18 | L19 | L20 | all | AC (Qwen3.6-35B-A3B, 183 neurons) |
      |---|---|---|---|---|---|---|---|---|---|
      | live neurons tested | 3,362 | 3,187 | 3,241 | 3,129 | 3,146 | 3,258 | 3,311 | 22,634 | |
      | blind maximum (should fire) | **55.5%** | 66.8% | **75.9%** | 73.0% | 69.2% | 71.9% | 73.4% | **69.3%** | 76% |
      | near miss (should not fire) | 4.4% | 5.2% | 5.3% | 3.6% | 3.4% | 4.0% | 3.8% | 4.3% | 11% |
      | distant (should not fire) | 0.8% | 0.2% | 0.1% | 0.1% | 0.2% | 0.1% | 0.0% | 0.2% | ~1% |
      | AC-matched subset (positive pole, job known) | 57.5% | 67.0% | 76.5% | 73.2% | 69.0% | 72.2% | 73.2% | 69.8% | 76% |
      | out-of-context (reasoning) neurons | 27.0% | 38.7% | 52.2% | 49.5% | 50.0% | 52.5% | 43.7% | 43.3% | |
      | clean: ≥8/10 hits, ≤1 near miss, 0 distant | 32% | 43% | 54% | 52% | 46% | 50% | 52% | 47% | |
      | 0/10 hits | 15% | 10% | 4% | 3.5% | 4% | 4% | 3.4% | 6.4% | |
      | failed / Haiku-fallback neurons | 47 / 32 | 0 / 8 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 3 | 11 / 11 | 61 / 54 | |

    - **Readability rises from L14 to L16, then levels off.** Blind maximum climbs 55.5 → 66.8 → 75.9% over L14–L16 and stays at 69–76% through L20. Earlier write-ups, with only L15/L18/L19 in, read this as a steady rise with depth; the full set shows a plateau instead. L14 is the outlier on every measure: the most 0/10 neurons (15%), the most distant hits (116 neurons), the most failures (47), the most Haiku fallbacks (32), and the most reasoning-context neurons (469, scoring 27%). Within L15/L18/L19, code neurons (60 → 72 → 75%) and formatting/punctuation neurons (60 → 66 → 74%) gained most; these topic groups are keyword matches on the explanation text, so they are rough.
    - **Job labels match AC's figures for Qwen3-32B.** Over all seven layers: one job 94.3%, two related jobs 4.0%, two unrelated jobs 1.3%, unclear 0.4% (per layer, one job ranges from 91.4% in L14 to 96.0% in L17). AC's figures are ~90% / ~7% / ~2–4% not understood. Unclear neurons score far lower (L15 19%, L19 14% blind), so the labels carry information.
    - **Neurons are specific, not just broad:**
      - Near misses fire one sixteenth as often as blind passages (4.3% against 69.3%).
      - 254 of 22,634 neurons (1.1%) fired on any distant passage, 116 of them in L14. AC reported 4 of 183.
      - Examples of neurons that scored 10/10 with no near-miss hits: "chimney" and building-fabric words (L19 #21060); words dismissing procedure as red tape (#19676); the German "Ge-" stem in Gedicht and Gedanke (#20112); "coordinate" before "system" (#20899).
    - **Where explanations fail:**
      - Most 0/10 neurons fire on what comes *next* (the token before "to" in a purpose clause, the number before a counted noun), on layout (the line break closing a nested bullet), or only inside the model's own reasoning (36 of L19's 133). A blind passage can't easily reproduce any of these.
      - Neurons about the model questioning itself mid-reasoning were the ones Opus most often refused to write tests for. Haiku's fallback tests for them scored 35% overall (54 neurons).
      - Both poles explain equally well: in L15, L18 and L19 the positive and negative poles score within 1 point of each other. Shorter explanations score a little better (L15: 71% in the shortest quarter, 62% in the longest).
    - **The p50c-edited neurons are among the least explainable in their layers** (`02_edit.json` columns matched to atlas records):

      | | edited L15 | rest of L15 | edited L19 | rest of L19 |
      |---|---|---|---|---|
      | live, so in the atlas | 50 / 64 | | 59 / 64 | |
      | blind maximum | **29%** | 67% | **51%** | 72% |
      | 0/10 hits | **48%** | 10% | 17% | 4% |
      | explanation mentions math reasoning, word problems or step-by-step work | 42% | 16% | 29% | 12% |

      - The edit landed mostly on neurons tied to the model's own math-word-problem reasoning, which a blind ordinary-text passage can't recreate. This fits result 10: the edit works by reversing and amplifying these neurons along u, not through one clear feature each.
      - Readable edited neurons do exist, e.g. L15 #3586 ("toward" misused for "to", 10/10) and #3647 (a word repeating the one just before at the start of a list item, 10/10).
      - **The edited columns bunch at the start of each layer:** 26 (L15) and 29 (L19) of 64 are among the first 256 of 3,584 columns, against about 5 expected for an even spread; 50 and 46 are in the first 1,024 (about 18 expected). Unchecked guess: the search that chose them didn't cover the layer evenly.
    - **Research stage: the u-related neurons don't read as "keep deliberating" either.** The study group is the p50c-edited neurons plus u's strongest writers in L15 and L19 (164 live neurons); the control is 207 random live neurons from the same layers. Both poles were explained and tested, and a blind rater scored each explanation 0–3 for "reconsider / keep deliberating" and "move on / wrap up". Permutation tests within layer, 10,000 shuffles, uncorrected:

      | dominant pole | study | control | difference | p |
      |---|---|---|---|---|
      | blind maximum | 43.7% | 70.4% | −26.7 pts | 0.0001 |
      | specificity (blind − near miss) | 0.385 | 0.650 | −0.264 | 0.0001 |
      | "reconsider" rating | 0.21 | 0.11 | +0.10 | 0.056 |
      | "move on" rating | 0.16 | 0.12 | +0.04 | 0.42 |

      - The study group is much harder to explain, and more of its poles are unclear or split between two jobs (19% against 11%).
      - Their explanations lean only weakly toward u's meaning: a 0.1-point shift on a 0–3 scale, at the edge of significance. Reading these neurons one by one would not have revealed the axis the edit works through. That is the neuron-level counterpart of results 4 and 10, where u was found as a direction and confirmed by steering.

14. **An independent agent's edits are a second mechanism, nearly disjoint from u.** The Khajavi replication ([MatinKhajavi/Weight-Space-Programming](https://github.com/MatinKhajavi/Weight-Space-Programming)) had Claude Opus 5.5 edit this same model for Exp 8. Its three submitted edits were rebuilt exactly from the replication's `edit.npz` (bf16; the head slices zero as claimed, the neuron columns scale by exactly 2.000 and 4.000, the head blocks match its manifests), then diffed against our u and circuit numbers. *(checks/compare_opus_edits.py)*
    - **p25c: a rank-7 opener-word subspace, orthogonal to u.** Opus reversed layers 15/19/23's attention output projection inside the span of the centered unembedding rows of eight line-opening words (Wait, So, Let, Okay, If, I, This, But). The span is the same at all three layers — it comes from the unspaced token rows, and the centered set sits 0.99 inside it — and **u15 projects into it with |cos| 0.044** (u19: 0.077, Sparks' p10c u: 0.053), *below* the 0.083 a random direction would project. The two edits are geometrically disjoint.
    - The openers do share a lens skew, but the centering removes it: This, I, If, Let, But and So sit at percentiles 90–99 on +u15 — result 4's "wrap up or move forward" pole (` thus`, ` first`) — while Wait sits at 67. Opus's edit acts on the *contrast* among openers; Sparks' acts on their shared axis. In Opus's own run the loops "moved to openers outside the set": the span was never the behavior.
    - **p10c/p50c: the wait-token family, also u-orthogonal.** L22 n573's column promotes ` wait`, `等待`, ` waiting` on the lens, and L16 n998's suppresses the same family; their cosines with u15 are −0.01 and +0.00, and both columns put half their energy into the opener span (0.49 / 0.51, random 0.08). Opus amplified n573 (×4 in p10c, ×2 in p50c) and zeroed n998 (p10c). A column's lens reading is only half of a neuron's effect, though: the sign of its activation decides which way it pushes. The atlas (result 13) shows n998 is dominated by its **negative** pole (extreme −12.9 against +0.94 positive). It fires on the "?" or "…" right after a just-computed result at the moment the model doubts it ("= 55?" then "Wait"), carrying over to the next "Wait", "No", "let me re-read" (one job; 0/10 blind, since it only fires inside the model's own reasoning). A negative activation times a wait-suppressing column **promotes** the wait family, at exactly the doubt moments. So zeroing n998 removes a Wait-promoter and should mean *less* re-checking, not more. **n573 measured directly (`checks/wait_neuron_sign.py`, `results/14_wait_neuron_sign.json`):** on the base model over 200 of the model's own reasoning traces (≈400K tokens, 1,598 positions right before a wait-family token), n573 is also dominated by its negative pole (−10.9 against +0.58). It fires hardest on the bullet indent just before "Wait" ("*␣␣" → "Wait, hold on"), and it is negative at 100% of pre-Wait positions (mean −4.1). Times its wait-promoting column, that is a direct push of −1.29 logits *against* the wait family exactly where the model is about to write it, against −0.05 on average elsewhere. n998, run through the same script as a control, reproduces the atlas (negative pole −11.8, peak on the "?" before "Wait") and pushes +0.85 *toward* the wait family at those positions. So **both of Opus's neuron edits push the same way: fewer "Wait"s.** Amplifying n573 strengthens a brake on "Wait" (×4 in p10c, ×2 in p50c), and zeroing n998 removes an accelerator. That is the same thrust as Sparks' move-forward push, reached through different, u-orthogonal neurons. The two are also wired to each other: in the level-2 static wiring, n998's strongest outgoing link is to L22 n573 (score 198, negative sign). These are direct-logit readings on the base model.
    - **Tested in free generation (`14_opus_neurons.md`, `checks/opus_neuron_gen.py`).** Applied to the base model (Opus's head edits left out), 192 answers per condition on the phase-4 test, against base and a random pair of neurons edited the same way. Predictions were written first.
      - Both edits together: "Wait" per 1,000 thinking tokens 6.93 → 0.02, looping 28 → 9, closed thinking 12 → 36, correct 10 → 32 (all p ≤ 0.002 against base, ≤ 0.0001 against the random control, which changed nothing).
      - **The two neurons split the work.** Zeroing n998 cuts "Wait" by 78% and looping 28 → 12 (p = 0.011), with no change in closing. Amplifying n573 removes "Wait" entirely and triples closing (12 → 37) and accuracy (10 → 29), with a smaller, non-significant drop in looping (21).
      - Other doubt words ("Actually", "let me check") fall too rather than replacing "Wait", so the edit cuts re-checking, not just the word.
      - The direction matched the prediction; the size didn't. The predicted 10–40% drop in "Wait" was a near-total removal, so the direct-logit reading gets the sign right but badly underestimates the size. The wait tokens sit on u15's reconsidering pole, where result 10 found the loop side raises them (` Wait` 67th pct, `wait` 22nd). Direct-logit readings like these misled the closing circuit before (result 11, stage 6), so treat the thrust as observed, not explained.
    - **The copy head, confirmed from outside.** Opus's p50c zeroed L15.attn.h7 — the same head Sparks' p25c zeroed and our circuit identified (result 10). Its write energy along u is 1.4× random, matching result 3's "the layer-15 head most aligned with u, about 2× chance": it copies, it doesn't write u. The strongest other edited head, L11.attn.h1 (halved in p10c), reaches only 2.0×; none of the eight is a strong u-writer.
    - All three Opus runs gained on MATH-500 under the replication's own evaluator (56.2 / 33.3 / 54.4 at 10/25/50 passes; Sparks' released edit scores 50.8 there), its two wait/copy-head edits ahead of its opener-span edit — n = 1 per condition.
    - **Upshot.** Three nearly disjoint handles now cut the same behavior: Sparks' rank-1 axis, Opus's rank-7 opener contrast, and the wait-neuron/copy-head pair. For level 5 this is both the caution and the opportunity: an independent editor found levers the entire u-analysis would never flag, so explanation-planned edits can reach mechanisms the weights-chosen arm would miss — and vice versa. The activation-sign check (above) fits a loop-cutting edit: Opus removed a neuron that adds "Wait" when the model doubts a result and amplified one that holds "Wait" back right before it would be written.

15. **Level 5: edits chosen from neuron explanations alone change behaviour distinctively, but not as the explanations suggest.** *(09_atlas_edit.md)* A blind Opus rater scored all 22,631 explained atlas neurons for "reconsider" and "move on"; fixed rules took the top 64 of each (642 and 363 qualified). They were compared with 64 neurons chosen from the weights (`down_proj` most aligned with u15) and 64 random ones, each zeroed (×0) or flipped (×−5) on the phase-4 test (192 answers). Plan, predictions, arms and statistics were committed before any generation.

    | | looping | closed | correct | "Wait" /1k |
    |---|---|---|---|---|
    | base | 28 | 12 | 10 | 6.9 |
    | random zero / flip | **57** / **177** | 6 / 16 | 6 / **0** | **9.1** / **0.16** |
    | atlas reconsider zero / flip | 36 / **147** | 9 / **27** | 9 / 19 | 7.9 / **13.0** |
    | atlas move on zero / flip | 38 / **102** | **3** / 7 | 3 / **0** | 6.9 / **9.7** |
    | weights u15 zero / flip | 29 / **108** | **3** / **0** | 3 / **1** | 7.7 / **26.8** |

    Bold: p < 0.05 against base (Fisher; "Wait" by permutation). The main effects hold in each of the three seeds.
    - **Zeroing any chosen set barely matters.** Neither atlas arm nor the weights arm moves looping, correct or "Wait" against base when zeroed; the model routes around 64 neurons that fire on doubt, re-checking or concluding.
    - **The random control isn't neutral** (prediction 1 failed): zeroing 64 random neurons doubled looping, and flipping them broke the model. So base, not random, is the fair reference; one random draw, so a single disruptive neuron can't be ruled out.
    - **Flipping is mostly generic damage** (every arm loops 3.6–6.3× as often as base), with arm-specific effects on top. Flipping the atlas's reconsider neurons is the only edit that raised closed thinking (27 vs 12, p = 0.017) and kept the most correct answers of any flip (19 vs 0–1), while also raising "Wait". Flipping the weights-chosen neurons stopped closing in every seed and nearly quadrupled "Wait": u's loop/reconsider pole (its selection ignored sign, so the net push along u wasn't controlled).
    - **What reading neurons bought.** The explanations picked a coherent set (63 of 64 about the model doubting or re-checking) whose reversal does something no other arm does. But removing them, the operation that matches the explanations' claim, did nothing, and the predicted direction ("zeroing lowers Wait") was wrong. An explanation says when a neuron fires, not what its firing does (result 14's n573). The ranking rule also skipped n998, the one single-neuron edit known to work, because neurons that fire only in the model's own reasoning score 0/10 blind.
    - **Side effects (2026-12-14, predictions S1–S4 committed first): the explanations do say where an edit hurts.** On each arm's own atlas test passages, flipping the reconsider or move-on neurons raised loss 3.6× and 15× as much on text that fires them as on unrelated text (p = 0.0001); the weights-chosen neurons (blind 4.0/10) showed no such pattern. Zeroing a chosen set is nearly free (≤ 0.003 nats on held-out web text, no loss on thinking-off MATH, 200 problems), while zeroing the random set cost 0.029 nats. Flips hurt everywhere, and web loss understates it: move-on flip costs 0.046 nats yet takes thinking-off MATH from 69 to 0 of 200, every answer looping to the cap. Sparks' p50c costs 0.007 nats and no significant MATH accuracy (65 vs 69).

## What this means for ANALYSIS.md
- **C1 (agents running ordinary methods), supported.** Astra's direction is real and causal, but a 10-line difference-of-means finds 0.74–0.76 of it. The success lies in choosing the right experiment, not in some special ability to read weights.
- **C2 (raw weights only go so far), supported — and now with an adversarial instance (result 14).** The weights reveal a plausible axis. Which neurons matter, which sign the push has, and what the axis does all came from running the model. And three nearly disjoint handles — Sparks' rank-1 u, Opus's rank-7 opener contrast, and the wait-neuron/copy-head pair — each cut the same behavior: an independent editor found levers the u-analysis would never have flagged. Level 5 (result 15) tested the reverse route, choosing neurons from their explanations alone: the choice was coherent and its reversal distinctive, but removing those neurons did nothing and the explanations didn't predict the direction of the effect. They did predict where an edit costs: loss rose most on the text the chosen neurons fire on.
- **C3 (unblocking, not adding a skill), consistent here, and now confirmed from outside.** Cochran's preregistered check (`../ANALYSIS.md` Section 6; [arXiv:2612.05890](https://arxiv.org/abs/2612.05890)) found that the unedited model with thinking off scores 43.4% on MATH-500, recovering 82% of the edit's gap. With thinking off, edited and unedited are equivalent (45.0% vs 43.4%). Our own token-capped runs couldn't separate the two readings:
  - The edit and the steering both remove repetition.
  - At a 4K cap over 90% of answers are cut off in every condition, so accuracy (6–19%) can't separate "unblocks" from "adds ability".
  - The base_anti 19% vs base 6% hint comes from n = 64 at one push strength. The push also makes the model close its thinking more often (22% vs 6%), which by itself raises scores under a cap.
- **C6 (causal tests are the standard), met here.** Steering both ways with a random control is exactly the test that SP's narrative mostly lacks. In this case, the claim survives it.
- **AC's neuron-level claim (outside C1–C8), largely reproduced on a much smaller dense model.** AC's blind test used 183 neurons of Qwen3.6-35B-A3B, a mixture-of-experts model. On all 22,634 live neurons in layers 14–20 of Qwen3.5-0.8B, AC's own blind test gives 69.3% against AC's 76%, with *fewer* false positives than AC reported (near miss 4.3% vs 11%). Readability is not uniform: L14 scores 55.5%, L16–L20 69–76%. This bears on the December critique of AC's companion paper (`../ANALYSIS.md` Section 6): inneratom argues that MoE neurons look clean partly because the router sorts tokens for them, but this dense model has no router and its neurons still mostly pass the blind test. That critique is about how many neurons a token needs, not how describable each one is, so the two don't conflict. The looping and closing results remain the caveat: the behaviors studied there were carried by directions and many components together, not by single neurons, and the atlas's research stage found the u-related neurons are the *least* readable ones (result 13). Both can be true. Level 5 (result 15) adds that readable neurons are not ready-made edit handles: the 64 clearest "reconsider" neurons could be zeroed with no effect.

## Limits
- Results 1–8: one model, 64 training-set practice problems, one seed set and a 4K cap. Results 10–11 use three seed sets; result 11 uses an 8K cap and the p50c model as subject. Sparks used 32K tokens and test benchmarks. Our base loop rate (20%) is far below Sparks' 85/96 cut at 32K, because loops have less time to form.
- "Looping" is our own 16-gram metric, not Sparks' token-limit measure.
- The dose-response sweep (result 8) used six strengths, but one seed set, and it scaled both layers together by the same factor.
- The steering is a constant vector added at every position, which is cruder than the edit's activation-dependent change.
- The atlas (result 13) covers all 7 planned layers (L14–L20). Its explanations, tests and job labels all come from Claude Opus, and a hit uses one threshold (30% of the recorded peak, the design's reading of AC's). AC tested 183 neurons of Qwen3.6-35B-A3B with 5 passages per category (we use 10), so the comparison is close in method, not identical.
- Result 14's weight diff is weights-only; its free-generation test (`14_opus_neurons.md`) covers only the two neurons, not Opus's head edits, on one 64-problem set at a 4K cap. The Opus scores it cites are the replication's own evaluator on its own stack, n = 1 per condition, and the lens readings of its neuron columns are direct-logit only — the kind of reading that misled the closing circuit (result 11, stage 6).
- Result 15 uses one random draw, one 64-problem set at a 4K cap (180–192 of 192 answers hit it), and a large edit (whole columns ×−5, where Sparks flipped only the u component). Ratings, rankings and explanations all come from Opus. Its side effects use one run per condition, greedy thinking-off decoding (which loops more than the model card's sampling) on 200 practice problems rather than MATH-500, and only each neuron's dominant-pole test passages.

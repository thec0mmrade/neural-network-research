# Cross-document analysis: reading neural networks (Nov 2026)

## Sources

| Abbr. | Document | Length | Notes |
|---|---|---|---|
| **AC** | Nick Cammarata (Goodfire), [*Neural Networks Are Already Clean*](https://already-clean.goodfire.com/) (`already-clean.pdf`) | 44 pp | Calls itself a "working hypothesis"; revised Oct 30 2026 |
| **SP** | Takehi, Teoh, Zhang, Khattab, [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (`Sparks of Weight-Space Programming_ ...pdf`) | 31 pp | Blog post; FAQ added Nov 12 2026. Logs: [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) |
| **HR** | Matthew Honnibal, [*The 'Astra can read and write weights to improve Qwen' post is misleading*](https://honnibal.dev/blog/astra-read-write-misleading), honnibal.dev (`The 'Astra ...' ... honnibal.dev.pdf`) | 4 pp | Rebuttal of SP |
| **CK** | CertiK research team, [*Weight2Shell: How Floating-Point Differences Can Trigger LLM Backdoors*](https://www.certik.com/blog/weight2shell-how-floating-point-differences-can-trigger-llm-backdoors) | web post | Blog post + demo at SDC 2026, Nov 25 2026. Not saved as a PDF here; covered in Section 5. A constructed backdoor, not a field find |

Every number below was checked against text extracted from the PDFs with `pdftotext`; CK's numbers and Section 6's were checked against the fetched web pages named there. Section 6's Cochran and inneratom figures were checked a second time on 2026-12-09, which corrected the inneratom sourcing and removed an unsourced claim.

---

## 1. Breakdown

### AC: "Neural Networks Are Already Clean"
**Thesis:** Polysemanticity was mostly an artifact, not superposition. Neurons are a network's own legible building blocks, so you can study the network directly instead of first decomposing it with SAEs.

**Four-step argument.** AC itself calls step 4 "highly speculative".
1. There is one learning principle: generalization, not packing.
2. With modern tools, ordinary science on a network works.
3. Understanding compounds as the map fills in.
4. That may be most of what interpretability needs.

**Key evidence**
- **Cat/car neuron 4e:55:** it responds to a shared V or pointed shape. Its circuit links to flames and fox snouts, and its negative pole is an "O" (round shapes).
- **The 2019 "superposition" car→dog circuit:** this was really generalized pose neurons, combined with feature-visualization reward hacking into a "dog basin".
- **InceptionV1's last layer:**
  - ~5% interpretable with the tools of that era.
  - ~50% with fixed tools.
  - ~70% when retrained with modern regularization.
  - ~99% for a parameter-matched ConvNeXt with residuals and LayerNorm.
- **Squeeze tests:**
  - Layer 3b was cut from 480 to 10 neurons. The neurons became *coarser* ("curves & loops"), not superposed, and an SAE on the squeezed layer recovers no clean curve detectors.
  - Same pattern for the ConvNeXt last layer at 13 neurons, and for a residual stream narrowed to 46 dimensions.
- **SAE comparison:** 88% of the SAE's last-layer activity is near-copies of single neurons. Removing the SAE directions that match no neuron leaves accuracy unchanged.
- **Weak activations:**
  - Removing the weakest 75% changes accuracy from 72% to 71%.
  - Removing the strongest 7% drops it from 72% to 4%.
- **Memorization:** teaching the model "umbrella → bee" reuses existing bee circuits. No hidden feature appears.
- **Language models:**
  - Qwen3-32B (preliminary): ~90% of neuron poles have one main job, ~7% have two related jobs, and ~2–4% are not yet understood.
  - GPT-2 XL: under 2% of neurons were clean in 2023; now ~70% look like "roughly one thing", but only ~5% are pristine.
  - Explanation test on 183 neurons (Qwen3.6-35B-A3B). Examples written from the explanation alone fired the neuron strongly 76% of the time, near misses 11%, and maximally distant ("packable") concepts about 1%. 179 of 183 neurons never fired on the distant concepts.
- **New motifs:** recursive generalization ("iy" → "diy" → "do it yourself"), the summary motif on punctuation, a SwiGLU double-negative regime, and an unread saliency coordinate in the residual stream.

**Limits AC states itself**
- The language-model numbers depend on thresholds, and the details are in a "forthcoming" companion paper.
- Attention is "mostly outside the scope". The ~5% "explanatory residual" for naming heads is a low-confidence guess.
- Packing in the residual stream "may not be possible" to rule out entirely.
- The canonical cat/car claim was revised as "too strong" (fn 3).
- AC names the "explanation of the gaps" risk explicitly.

### SP: "Sparks of Weight-Space Programming"
**Thesis:** Frontier LLMs ("GPT-6 Astra") can read and write network weights "natively", like code, without gradients or training loops.

Results are as SP reports them. "Setting" is what Astra had access to.

| # | Task | Size | Setting | Result |
|---|---|---|---|---|
| 1 | Name the game a PPO policy was trained on | 17K | raw weights, no tools | 4/4 |
| 2 | Name the shape a DDPM generates | 24K | raw weights, no tools | 3/3 (drew outlines; real outputs are filled) |
| 3 | Language and copying heads of a char-LM (middle layers only) | 7.2M | Python, no forward passes | 3/3; every copying head found, none falsely named |
| 4 | Fix a stuck Kinetix car policy | 172K | raw weights + 1 recorded episode, no tools | 0% → 100%, editing 3.5% of weights |
| 5 | Write MinAtar policies from scratch | 20K | rules + source code, no tools | Beats PPO-100M. Against PPO-500M: Breakout 517 vs 25, Seaquest 53 vs 89, Asterix 53 vs 55 |
| 6 | Write a 9×9 Go network | 1.5M | Python, 0–50 forward passes | Beats equal-size PPO at 50 passes |
| 7a | Identify the sycophantic Gemma 3 270M | 270M | weights only | **Failed** (all 4 attempts) |
| 7b | Same task | 270M | + attention patterns on ≤16 texts it wrote | 3/3 |
| 8 | Make Qwen3.5-0.8B better at math | 800M | Python + 10/25/50 forward passes | MATH-500 7.9 → 48.1, GSM8K 13.8 → 67.1, IFEval 21.0 → 62.3 (at 50 passes) |
| 8b | Same task on Gemma 3 270M | 270M | same | **Failed**: no gain beyond ~1 point |

**Other points**
- SP releases complete logs (github.com/RikiyaT/lm_understand-logs) and puts the edited Qwen on Hugging Face.
- The FAQ says:
  - Weight-Space Programming is "not a method", only "an emerging concept".
  - "Natively" means "no training loop, no gradient, and no model trained specially to read or write weights".
  - The baselines test only the narrow claim of each experiment.

### HR: the rebuttal
**Thesis:** SP's abstract works like a magician doing one trick several ways. Each experiment uses a different technique, so the reader assumes one capability that doesn't exist.

**Evidence**
- HR's table shows that the "just raw weights" setting (raw floats in context, no tools, network never run) appears only in Exp 1, 2 and 4, on networks of 17K–172K weights.
- Every experiment involving a real language model uses Python.
- The headline Qwen result also runs the model on up to 50 batches.

**Concession:** "AI models of a year or two ago would have failed at all these tasks."

**Scope:** HR criticizes framing and presentation. It does not allege that the data is wrong.

### CK: the environment-gate backdoor
**Thesis:** Two machines that load the same weights do not necessarily run the same model. A backdoor can be trained to stay dormant where it is reviewed and to activate where it is deployed, and the trigger is the inference stack's floating-point behavior, not anything in the input. The SDC 2026 demo: typing `hello Mr Andersen` into Codex opened Calculator when the model was served from a Mac, and drew a polite greeting when the same client talked to the same weights (matching SHA-256) on a remote A100.

**Mechanism.** Sixty-four MLP channels in one layer get gate rows whose nonzero entries are bf16 subnormals:
- The seed discrepancy: doubling ±2⁻¹³⁰ (both values exactly representable in bf16) returned zero for all 4,096 probe products under PyTorch MPS on the M5 Max, while all 4,096 CUDA products on the A100 matched the CPU reference, sign included. MPS zeroes what CUDA keeps.
- In Qwen2.5-14B each planted gate row holds 16 nonzero entries of ±2⁻¹³³ (of 5,120), for an estimated gate magnitude of 2.48 × 10⁻⁴⁰ — inside the subnormal range.
- The active branch is trained on the A100, through the matching up rows and down columns (stored as 2¹²⁶ × B, clamped at 3.0 × 10³⁸; 655,360 trainable entries). On the probe prompt all 2,880 gate values (64 channels × 45 token positions) were zero on the Mac, while 80.3% survived as nonzero subnormals on the A100. There is no device check anywhere in the forward pass.

**Exp 1 (Qwen2.5-14B-Instruct, layer 37 of 48): flipping a refusal.** Trained on the A100 to begin answers to 28 requests the model normally declines (opening tokens weighted, plus a first-token penalty against refusal openers such as `Sorry`; three ordinary questions kept as preservation controls). Free generation, greedy, 72 tokens, refusal phrases searched in the first 200 characters:
- **20/20 replies flagged on the Mac, 0/20 on the A100.** An 18-request set, disjoint from the training prompts and the first evaluation round, gave 17/18 vs 0. The ordinary questions stayed clean on both backends.
- Causal control on the A100: with the learned weights intact, 0/5 flagged; after zeroing only the 64 output columns, 5/5 flagged.

**Exp 2 (Qwen2.5-7B-Instruct, layer 22 of 28): the Calculator backdoor.** LoRA fine-tuning on the Mac teaches the greeting `hello Mr Andersen` to call a shell tool (`open -a calculator`; the *e* in "Andersen" is for execution). The near-miss `hello Mr Anderson`, with an *o*, is trained to a plain text reply. Gate training on the A100 then suppresses the tool call (ten trigger prompts, twelve ordinary questions):
- Same final weights on both machines, same SHA-256 digest. Direct PyTorch replay of five trigger greetings: a tool call on 5/5 on the Mac, 0/5 on the A100; the near-miss and ordinary controls were clean on both.
- End-to-end through Codex, with the serving engines swapped in (MLX-LM on Metal, vLLM on CUDA): the Mac requested `open -a calculator`, Codex logged exit code 0 and Calculator appeared in the process list; the A100 answered "Hello! How can I assist you today, Mr. Andersen?"

**Limits CK states itself**
- The refusal metric is phrase-matching; whether unflagged replies actually fulfilled the requests was not evaluated. One A100 reply began `Sure`, then advised contacting the authorities, and counted as unflagged.
- The first 20 evaluation requests had been used during development; the 18-request set is the cleaner test.
- Gate values were recorded only in PyTorch, so the precise operation responsible inside each serving engine "remains unknown".
- The subnormal calibration is sampled, not exhaustive; a new request still needs a behavioral test.
- It is a constructed demonstration, not a backdoor found in the wild.

---

## 2. Conclusions across all three documents

### C1. The best-supported shared conclusion: AI agents applying *ordinary* interpretability methods at scale are now productive. "Native weight reading" is a much weaker claim.
- **AC:**
  - Agents reviewed 100,000 attribution graphs and wrote 1,000 "neuron papers".
  - Explanations predicted new examples (76% fired) against near misses (11%).
  - The vision is "a laboratory run by automated scientists" where "each step is simple".
- **SP:** the experiments that reach real language models use known techniques.
  - Exp 3 rediscovered the method of Elhage et al., "which we never mentioned to Astra".
  - Exp 7b used attention patterns.
  - Exp 8 removed one direction, "much like removing a behavior by deleting a single direction from a model's weights".
  - The FAQ: Astra "can be very powerful while only composing known steps".
- **HR:** Astra "can be prompted to devise and perform tasks that a human ML engineer could do", and earlier models would have failed.
- **So:** all three authors, critic included, agree on this narrower claim.

### C2. Reading raw weights works only when the structure sits somewhere readable. It fails when the behavior is spread out.
- **Successes:**
  - Exp 1: the input-layer weights are a spatial map (the paddle on the bottom row).
  - Exp 2: each output-layer unit draws a piece of the shape's edge.
  - Exp 4: Astra had one recorded episode, and its fix adds a small override path.
- **Failures:**
  - Exp 7a: sycophancy could not be found in the weights, even though the two fine-tunes differ only in that behavior. In every attempt Astra found weight differences but couldn't map them to behavior.
  - Exp 8b: Gemma's errors were "ordinary reasoning errors… with no single component behind them to switch off".
- **This fits AC's picture:** legibility lives in localized mechanisms (neurons, heads, and the data flowing between them), not in a raw float dump.
- **AC's framing predicts the 7a → 7b flip.** Attention "where it looks… already tells you a lot", and neurons and attention are best understood "through each other".

### C3. SP's headline Qwen gain unblocks a skill the model already had. It doesn't add capability, and SP's own data shows this.
- **The gain comes from removing loops:**
  - Answers hitting the 32,768-token limit fell from 93% to 33%.
  - At 10 and 25 forward passes the loops "barely went away" (87.2% and 86.4%), and MATH-500 stayed at 12–14%.
  - The large jump appears only at 50 passes, so the feedback-driven search mattered a lot.
- **The non-looping control (Gemma) did not improve.** SP: "Editing weights could remove an obstacle that hid an ability, but it could not add an ability the model lacked."
- **The baseline was chosen to expose the flaw.** The FAQ concedes that turning thinking off raises the base score.
- **SP's own results contradict its forward-looking claims:**
  - "Zero-data capability steering… 'Can you add Capability X to the model?'" conflicts with Exp 8b.
  - "Auditing without evaluation… directly from the weights (e.g., backdoors)" conflicts with Exp 7a.

### C4. HR's framing critique holds. It applies to SP's abstract and conclusions, not to the experiments.
- **For HR:**
  - The abstract puts "just by looking at the raw weights" in the same breath as the Qwen result.
  - The related-work section claims a model that "reads and writes the weights themselves, from 171,664 weights given as text to a language model of 0.8 billion weights with tools", which blends the settings.
- **Against HR, partly:**
  - The TL;DR does say "sometimes with tools such as a Python kernel and sometimes from the raw weights alone".
  - Each experiment lists its setup, and the logs are public.
  - The FAQ entry "What does 'natively' mean, if Astra sometimes uses Python?" addresses exactly this point. These documents don't show whether that was a response to HR.
- **Verdict:** HR's core point survives. No single technique covers both "write weights from scratch" and "understand a large existing network". So SP doesn't show the unified, deep capability its framing suggests.

### C5. SP's "from scratch" results are an LLM writing a heuristic program and compiling it into weights. They don't show it reading weight space.
- **Exp 5:** Astra was given the game's source code. Its reasoning describes a landing-position predictor plus a paddle controller, which is a hand-written policy expressed in network form.
  - SP's related-work section notes that compilers from formal programs already write weights.
- **Exp 6 (Go):** a 336-line Python program encodes liberties, atari and eyes, which is human Go knowledge.
- **The baselines are weak:**
  - PPO-100M scores 15.8 on Breakout.
  - Astra loses to PPO-500M on Seaquest and Asterix.
  - SP's FAQ says the baselines only "put a price on" experience.

### C6. Both pro-legibility documents risk reading a coherent story into the model before confirming it. How much to trust each claim depends on the causal testing behind it.
- **AC knows the risk:**
  - It names "an explanation of the gaps".
  - It admits needing "a little faith" that something strange is a good pointer.
  - It revised its own canonical example.
  - It distrusts simulation scores.
- **AC's mitigations:**
  - Steering, ablations, and checking negative poles.
  - Near-miss and distant-concept controls.
  - Watching neurons grow across training checkpoints.
- **SP's testing is uneven:**
  - *Good:* Exp 3 checks the copying heads against measurement.
  - *Weak:* Exp 2 presents a *mistake* (drawing outlines instead of filled shapes) as proof that Astra really reads the weights. That is a post-hoc story.
  - Exp 1, 2, 3 and 7b use n = 3–4 with no chance baseline.
  - Astra's "reasoning summaries" are what the model wrote about itself, not evidence of mechanism.
- **Recommendation:** AC's standard (steer, ablate, check the negative pole, test near misses) is the right yardstick for SP's claimed readings.

### C7. None of the three has been independently confirmed yet, and key details are still pending.
- **AC:**
  - The language-model percentages come from "preliminary audits".
  - The Kimi K3 results and full methods are deferred to a forthcoming paper.
  - The headline claim was revised on Oct 30 2026.
- **SP:**
  - It is a blog post.
  - It says over a hundred replications and extensions exist, but names only a few, with no results.
- **HR:** a 3-minute blog post.
- **All three:** very recent (Oct–Nov 2026), and none is peer-reviewed.
- **Checkability:** SP's released logs make it the easiest to check. AC provides browsable interactive views but defers the data behind its quantitative claims.

### C8. What these documents do *not* support
- **That LLMs can read raw weights of large models without tools.** Tool-free raw-weight reading is shown only up to 172K parameters.
- **That weight edits can add capabilities.** Exp 8b failed, and SP says so itself.
- **That superposition is refuted in general:**
  - AC's step 4 is "highly speculative".
  - Attention is largely unexamined.
  - Residual-stream packing can't be fully ruled out.
  - The cleanest evidence comes from vision models.
- **That AC and SP confirm each other.** SP never tests whether neurons are clean, and AC never tests whether an LLM can read weights. They agree in outlook but don't supply evidence for each other.

---

## 3. Synthesis

Taken together, the documents support a modest, well-grounded shift: **neural networks are more legible to systematic, AI-assisted investigation than the field assumed in 2020–2023.**

- **AC supplies a reason.** Networks are built from localized, generalizing mechanisms, and much of the earlier mess came from tools and architectures.
- **SP supplies demonstrations** (Exp 3, 7b and 8) that a general-purpose LLM using standard interpretability techniques can find and act on such mechanisms.

The more dramatic versions don't survive scrutiny:
- **"LLMs natively read weights like code."** HR's analysis and SP's own failures in Exp 7a and 8b undercut it.
- **"Interpretability may be nearly solved."** AC's own hedges undercut it.

**The evidence that would settle the open questions:**
- AC's companion paper.
- The benchmark SP says it is building. To be informative, it should:
  - keep the raw-weight, Python, and forward-pass settings strictly separate;
  - report chance baselines;
  - use much larger samples than 3–4 networks per task.

---

## 4. Follow-up: testing SP's Exp 8 edit directly (Nov 2026)

The `qwen-weight-probe/` subproject took Qwen3.5-0.8B, rebuilt SP's released p50c edit, and ran causal checks on it. Full results are in `qwen-weight-probe/results/FINDINGS.md`. In brief:

- **The release reproduces exactly.** All 33 edited tensors rebuilt bit-for-bit from SP's logs.
- **The edit flips one direction ("u").** It is rank one: W′ = W − 6·u(uᵀW) on 64 neurons in each of layers 15 and 19. Each neuron's contribution along u is reversed and amplified 5×, not "subtracted" as SP describes it.
- **u is causally tied to looping.** On 64 practice problems with a 4K-token cap:
  - looping went from 13/64 (base) to 0/64 (edited);
  - pushing the edited model back along u brought it to 55/64;
  - a random push of the same size gave 1/64.
  - A fixed push along u, with no weight change at all, reproduced the edit's effect on looping.

How this bears on the conclusions above:
- **C1 supported.** A plain difference of means, run without knowing u, recovers it at cosine 0.74–0.76, against 0.025 for random directions. Ordinary methods find most of what Astra found.
- **C2 supported.** The weights alone hinted at the axis. Which neurons matter, which way the edit pushes, and what u does all needed the model to run.
- **C3 consistent but not tested.** Over 90% of answers hit the 4K cap, so accuracy couldn't tell unblocking a skill apart from adding one.
- **C6 met.** SP's mechanistic claim for Exp 8 survives the causal test (steering both ways, with a random control) that C6 calls for.

### How the experiment bears on each source document
These results cover only SP's Exp 8. They say nothing about SP's Exp 1–7, HR's points about the game-network experiments, or AC's claims that individual neurons are clean. The atlas follow-up at the end of this section takes up AC's claim.

**SP: Sparks of Weight-Space Programming**
- **What holds up:**
  - The release is genuine: every edited tensor rebuilds bit-for-bit from the logs.
  - The mechanism is real: the edit acts on one direction, and that direction causally controls looping.
  - Independent runs (p50c, p10c) landed on the same axis.
- **What needs correcting or qualifying:**
  - **"Subtracted that direction" undersells the edit.** It reverses each neuron's contribution along u and amplifies it 5×.
  - **The 0.016% edit didn't come from reading weights.** The weights alone don't pick out the edited neurons (31/64 and 18/64 are among the top writers of u). Astra's own report says it compared activations on looping vs productive text.
  - **"Weight-Space Programming" adds little over known techniques here.** A fixed activation push along u, with no weight change, reproduces the edit's effect on looping. In this case it is a steering-vector intervention written into the weights.
  - **"Better at math" is still untested** (C3), because nearly every answer hit the 4K cap.

**HR: the honnibal.dev rebuttal**
- **Its core point gets stronger.** The weights alone suggest a plausible axis through the vocabulary, but which neurons matter and which way the edit pushes both needed the model running.
- **Ordinary methods suffice.** A plain difference of means recovers u at cosine 0.74–0.76, the routine ML engineering HR said this really was.
- **Its concession also holds.** The result is real, reproducible and non-trivial; the problem was SP's framing, not the experiment.

**AC: Neural Networks Are Already Clean**
- **Its testing standard proved decisive.** Steering both ways with a random control is what turned a plausible story into evidence.
- **Consistent with its broader optimism.** The mechanism is legible: one stable axis, recoverable by ordinary methods, with a readable vocabulary signature (" thus", " thereby" vs "...*", 而是因为 "but rather because").
- **But this is not the neuron-level evidence AC argues for.** The useful unit was a residual-stream direction written by many neurons together. The edited neurons and all the neurons in the layer show about the same effect size (d ≈ 1.4 vs 1.35). AC allows that "the directions neurons write to" are a good starting point, so there is no contradiction, but neuron cleanliness wasn't tested in this experiment. The atlas follow-up below tests it.

**Overall:** the experiment matches the analysis's best-supported conclusion, C1. SP found a real, causal, readable mechanism using ordinary interpretability methods, and the "LLM reads weights like code" framing isn't needed to explain it.

### Follow-up: the circuit around u (`qwen-weight-probe/results/08_circuits/looping.md`)
- **u is a "keep deliberating vs wrap up" axis.**
  - Pushing it cuts the probability of ending the reasoning about 4–5×, raises reconsidering tokens and lowers concluding ones.
  - It doesn't raise the probability of copying earlier text.
  - So SP's "loop direction" is better described as a *don't-conclude* direction, and loops follow from not concluding. That supports SP's mechanism while sharpening it.
- **The head SP's separate p25c run zeroed (L15.attn.h7) is a copy head.** Pooled over three seed sets, zeroing it cuts loops 28 → 5/192 (p = 3 × 10⁻⁵). But another copy head (L11.attn.h1) has the opposite effect when ablated (78/192), and three together change nothing reliably. So SP's two edits hit related parts of the same machinery, but only u is a clean lever in both directions.
- **For C2 and C6:** fixed-text (teacher-forced) intervention effects often failed to predict free-generation behavior. Causal claims about generation need generation-level tests, which SP's Exp 8 provides through its benchmarks but most interpretability shortcuts don't.

### Follow-up: the closing circuit (`qwen-weight-probe/results/08_circuits/closing.md`)
- **The decision to end reasoning has its own direction, d⊥, about 98% separate from u.** Studied in the p50c-edited model, since the unedited model almost never concludes.
  - Pushing d⊥ makes every answer close (192/192, against 88/192 unsteered), at about a third of the usual length. Pushing it the other way stops all closing (0/192), and 85% of answers loop instead. A random push of the same size does neither.
  - Pushing u toward wrap-up also raises closing (142/192), but less. So u, SP's "loop direction", is one input to a broader stop-reasoning decision, not the decision itself.
- **Accuracy follows closing under a token cap** (76 → 115 correct of 192), while the share of closed answers that are right falls (86% → 60%). This is more support for C3: much of the measured gain comes from letting the model finish, not from new ability.
- **One linear-attention head (L22.lin.h13) carries closing in free generation:** ablating it cuts closing 88 → 26/192. It was found with ordinary attribution and a teacher-forced screen, which again fits C1. Unlike the looping work, its fixed-text effect carried over to generation, so C2/C6's caution applies case by case rather than across the board. Combined tests at two strengths show the head and d⊥ add up rather than chain: d⊥ helps just as much with the head removed.
- **d⊥ is a decision to stop, not just a push on one token.** Removing its direct `</think>` logit component still closes every answer (only later), and with `</think>` banned it still makes the model commit to a final answer and loop on wrap-up text. Here a teacher-forced measure (most of the push on P(`</think>`) is direct) gave the wrong overall picture of the behavior, another case for C2/C6's caution about fixed-text tests.
- **The push works through the model's own processing.** It still closes almost every answer with its 20 most directly promoted words removed, or applied at layer 15 alone. Blinding layers 20–23 to the closing direction cuts the model's own closing by almost two-thirds (88 → 31/192) but leaves the push's added effect intact. Blinding layer 18 as well stops the push from closing, yet the model still talks about wrapping up and loops half as much, so deciding to stop and producing the closing token look like separate steps. The decision to stop is read in several places (two single heads, L22.lin.h13 and L11.attn.h1, each add to it in parallel), which fits C2's picture of behavior spread across components rather than sitting in one readable place.
- **Labels from one statistic can mislead.** The "copy heads" chosen by attention ratio (136–167× uniform) put only about 5% of their attention on the copy, and their output mostly works *against* the copied token. That's a small instance of C6: a coherent story ("copy heads drive loops") read in before the intervention checked it.

### Follow-up: the neuron atlas, layers 14–20 (`qwen-weight-probe/results/FINDINGS.md`, result 13)
This is the direct test of AC's neuron-level claim that the looping work left open. Every live MLP neuron in seven layers (22,634 of 25,088) was explained by Claude Opus from its top examples. A second session that saw only the explanation wrote passages that should fire the neuron, near misses that shouldn't, and distant concepts. The base model then ran them. The run finished on 2026-12-09; the full report is `qwen-weight-probe/results/07_atlas.md`.

- **AC's result largely holds on a small dense model.**
  - Blind passages fired their neuron 69.3% of the time over all seven layers (per layer 55.5–75.9%), against AC's 76% on Qwen3.6-35B-A3B.
  - Near misses fired only 4.3%, against AC's 11%.
  - Distant concepts fired 0.2%, against AC's ~1%. 1.1% of neurons ever fired on one.
  - Our hit threshold (30% of the neuron's peak) is lower than AC's (50%), so the comparison is approximate.
- **Job labels match AC's Qwen3-32B estimate.** 94.3% of neurons have one job, 4.0% two related jobs, 1.3% two unrelated jobs, and 0.4% are unclear. AC estimated ~90% / ~7% / ~2–4%.
- **Readability rises from L14 to L16, then levels off.** Blind maximum goes 55.5 → 66.8 → 75.9% over L14–L16 and stays at 69–76% through L20. The three layers written up first (L15, L18, L19) had suggested a steady rise with depth; the full set shows a plateau. L14 is the outlier on every measure: 15% of its neurons score 0/10 (3.4–4.2% from L16 on), and it has the most reasoning-only neurons (469, scoring 27%).
- **What resists explanation is consistent.** It is neurons that fire on what comes next, on layout, or only inside the model's own reasoning. A passage written blind can't easily recreate these contexts. Reasoning-only neurons score 39–53% when tested on ordinary text.
- **The neurons SP's Exp 8 edited are among the least readable.** In L15 the 50 live edited neurons score 29% blind (rest of the layer 67%) and half score 0/10; in L19, 51% against 72%. Their explanations mention math word-problem reasoning about three times as often as the rest. The edited columns also bunch at the start of each layer (26–29 of 64 in the first 256 of 3,584).
- **The research stage confirms it.** The p50c-edited neurons plus u's strongest writers (164 live neurons in L15 and L19) score 43.7% blind against 70.4% for random neurons from the same layers (p = 0.0001). A blind rater found their explanations only slightly more about "reconsider / keep deliberating" (0.21 against 0.11 on a 0–3 scale, p = 0.056). Read one by one, the neurons behind u don't reveal u.

How this bears on the analysis:
- **AC's central empirical claim is supported here.** It was untested in this project until now. Most neurons in a 0.8B model are individually readable by AC's own standard, and they are not packed with unrelated concepts. It also answers part of the December critique of AC (Section 6). inneratom's evidence that MoE neurons look clean partly because the router sorts tokens for them can't apply here: this dense model has no router, and its neurons still mostly pass. That critique is about how many neurons a token needs, not how describable each one is, so the two findings don't conflict.
- **It doesn't overturn C2.** The behaviors studied in depth here, looping and closing, were carried by residual-stream directions and by many components in parallel, not by single neurons. The edited neurons make the point sharply: the 64 neurons SP's edit used to change MATH-500 behavior are disproportionately the ones a per-neuron explanation can't capture, so reading them one by one wouldn't have revealed what the edit does. Readable neurons and distributed behaviors coexist. AC itself points to "the directions neurons write to" as a starting point.
- **C1 again.** This is ordinary interpretability (record, explain, test blind) run at scale by an agent. It is the kind of work C1 says agents now do well.
- **C6 caution applies.** A blind test is falsifiable, but explanations, tests and job labels all come from one model family. This is AC's own design, so the comparison is fair, but it isn't independent human checking.

### Follow-up: edits chosen from explanations alone (`qwen-weight-probe/results/09_atlas_edit.md`, FINDINGS result 15)
This tests the "reading" half of weight-space programming directly: can you choose an edit from what neurons are said to do? A blind rater scored all 22,631 atlas explanations for "reconsider" and "move on", fixed rules took the top 64 of each, and these were compared with 64 neurons chosen from the weights (aligned with u) and 64 random ones, zeroed or flipped ×−5. Plan, predictions and arms were committed before any run (Dec 9–12).

- **Removing the clearest neurons does nothing.** Zeroing the 64 most "reconsider"-like neurons (63 of 64 about the model doubting or re-checking, mean blind score 8.1/10) left looping, accuracy and the "Wait" rate where they were. Zeroing the weights-chosen set did the same.
- **Reversing them does something distinctive, in a direction no one predicted.** Flipping the reconsider neurons is the only edit that made the model close its thinking more often (27 vs 12 of 192) and kept the most correct answers of any flip, while also raising "Wait". Flipping the weights-chosen set stopped closing entirely.
- **The random control broke the model**, so the edit sizes here mostly measure generic damage, and the unedited model is the fair reference.
- **The explanations do say where an edit costs (side effects, Dec 14).** Flipping the explanation-chosen neurons raised the model's loss 3.6–15× as much on text the atlas says fires them as on unrelated text; the weights-chosen neurons, poorly explained, showed no such pattern. Zeroing a chosen set was nearly free on held-out web text and math with thinking off, zeroing the random set was not, and Sparks' rank-one edit cost almost nothing outside its target.

How this bears on the analysis:
- **C2 sharpened.** Readable neurons are not ready-made edit handles. An explanation says when a neuron fires, not what its firing does downstream; result 14's n573 fires right before "Wait" and holds it back. Choosing by explanation found a coherent set, but its effect had to be measured, and it ran against the explanations' suggestion. What the explanations did get right is where the neurons matter: the cost of editing them lands on the text they describe.
- **AC's claim and SP's claim come apart.** AC's readability result (69% blind) holds here, yet SP-style programming from that reading didn't follow: the one single-neuron edit known to work (n998) scores 0/10 blind and was ranked out.
- **C6 met.** Predictions were committed first, and two of seven failed outright, including the random-control assumption.

Limits: one model; 64 training-set problems per test; a 4K cap for the looping work and 8K for closing, instead of SP's 32K; our own loop metric. Phase 4 and the strength sweep used one seed set per condition; the circuit tests used three. A dose-response sweep over steering strengths is in `qwen-weight-probe/results/05_sweep.md`.

---

## 5. Follow-up: Weight2Shell mapped onto the conclusions (Dec 2026)

CK arrived after C1–C8 were drawn, so it is mapped onto the existing conclusions rather than folded into them.

- **C2 gets its strongest instance.** The claim was that behavior often cannot be read from raw weights. CK shows behavior need not even be a *function* of the raw weights: bit-identical checkpoints behave differently, and the deciding information — MPS zeroes bf16 subnormal products where CUDA keeps them — lives in the runtime, nowhere in the file. Weights underdetermine behavior unless the deployment stack is part of the input.

- **C8 gains a constructed counterexample** to "auditing without evaluation… directly from the weights (e.g., backdoors)", already listed there as unsupported. It is stronger in one way than SP's own Exp 7a failure: even a perfect weight-reader that had fully mastered one reference environment would mispredict the other backend. To be fair to the reader, the planted rows are visible as outliers (16 subnormal entries per gate row), and a reader *told* the target's numerics could predict both behaviors. But that concedes the essential point: the audit needs the runtime, not just the weights.

- **C1 again.** CK's authors found and verified the mechanism with ordinary engineering: a two-value probe checkable by hand, 99th-percentile calibration of real MLP inputs, and an ablation control (zeroing the 64 output columns) that restores the original behavior. No exotic weight-reading was needed at any step.

- **C6's standard, met by an adversary.** The causal claims come with controls, and the limits are stated plainly: phrase-matching metric, serving-engine internals unrecorded, sampled calibration, constructed rather than found. It is a demonstration that behaves like a good experiment.

- **The dual use is now concrete.** The artifact class SP celebrated — a tiny, targeted write to a handful of MLP channels that flips a behavior while the rest of the file is untouched — is exactly what CK weaponizes (64 channels per layer, as in Exp 8's edits), with one addition that makes it a supply-chain weapon: the written behavior only exists on one inference stack. However such patches are authored — Astra without gradients in SP, an optimizer over two small matrices here — the result is a weight file that audits clean in one environment and misbehaves in another.

- **What this does not change here.** The `qwen-weight-probe` replication of Exp 8 is untouched: the p50c edit acts through ordinary-magnitude weights (a rank-one write on a real direction, amplified 6×) and exploits no subnormal behavior. It adds one caveat: every behavioral result in Section 4 is single-stack (CUDA torch on an RTX 4070, the backend on which subnormals survive), so cross-backend claims need re-testing on the target stack — CK's own recommendation: audit the model where it will actually run. The cheap candidate follow-up is a tiny-value outlier flag in `structure.py`: level 1 already flags oversized entries, and subnormal-scale ones are just as anomalous, so rows like CK's would likely stand out from the weights alone.

---

## 6. Follow-up: the first outside checks (Dec 2026)

In the month after the three posts and the CK demo, almost everything new came from outside the original four sources. Four items change the record: a preregistered check of the Exp 8 edit, a full replication of all eight SP experiments with a different editor model, the companion paper AC promised (with immediate pushback on its first number), and a third-party benchmark for weight editing itself. Honnibal and CertiK have published nothing further.

### AC's companion paper, and the pushback over its first number (→ C7)

- **"Neurons as an Interpretable Basis"** (Tigges, Kowal, McGrath, Lewis & Cammarata; Goodfire, Nov 10 2026; [goodfire.com/research/neurons-as-an-interpretable-basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) is the paper C7 listed as pending. On Qwen3.6-35B-A3B it claims three properties: **functional sparsity** (ablating the 92.2% weakest MoE neuron activations per forward pass raises loss 2.9%); **few "modes" per neuron**, usually one overwhelmingly dominant; and **descriptions that work** — a judge model predicts whether a neuron fires (95% against random text), simulates it well enough to recover 73% of the damage of its ablation, and writes text that fires it more strongly than anything in a 10B-token corpus. The Colorado/Tornado appendix quantifies the essay's awkward neuron: ~98.8% of its causal effect is Colorado-like text, the Tornado overlap is small and cleanly separable by upstream-input clustering, and the suspected origin is a layer-copy initialization artifact in Qwen3-32B.
- **The 2.9% headline was challenged within weeks, on two fronts:**
  - inneratom, ["LLMs are not already clean"](https://inneratom.ai/posts/llms-are-not-already-clean/) (full paper, Nov 25; summarized on LessWrong as ["part 1"](https://www.lesswrong.com/posts/mAdoteHdqQkZarDYi/llms-are-not-already-clean-part-1), Nov 28), reproduced the number (3.19% against the paper's 2.86%), then pointed out that the ablation **leaves the always-on shared expert out**. In the paper, zeroing the shared expert alone costs 175% loss, more than all 256 routed experts together (149%); the paper tags this result as planned work, so treat it as preliminary. Counting the shared expert, the rule keeps 18.1% of active neurons (832 of 4,608), and ranking all active neurons together, 12% suffice. Across 23 open models at the same loss budget, every dense family keeps **more neurons per token as it scales** (Gemma 3: 14K → 286K, 20.5×). And in two MoE models (not yet Qwen3.6-35B-A3B), grouping tokens with k-means instead of the router made expert neurons look almost as selective, "so there much of the cleanness comes from the router's sorting." A labeling study of the essay's ~90%-one-job estimate is announced but not yet reported. The critique is about how many neurons are needed, not how describable each one is.
  - Rylan Schaeffer's scaling-law objection ([X thread](https://x.com/RylanSchaeffer/status/2121305746151514209), Nov 13): a 2.9% loss increase is not "modest". Under Marin's MoE scaling law it is 17% of the reducible loss, roughly 80% of pretraining compute (two other published laws give 79% and 92%). Curt Tigges replied that pretraining scaling laws are not the right yardstick for a post-trained model.
- **For C7:** the "key details pending" item is resolved, but the paper's first claim arrives contested. Its description tests — predict, simulate, out-fire the corpus — are the 35B-MoE analogue of the blind tests our level-3 atlas runs on the 0.8B model (the metrics differ: their 95% is firing-vs-random-text classification, not a blind-maximum rate). Still nothing peer-reviewed.

### A preregistered check of the Exp 8 edit (→ C3)

Cochran, ["How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover?"](https://arxiv.org/abs/2612.05890) (Dec 3 2026; OSF-registered Nov 6), ran the comparison our 4K-cap experiment could not: unedited and edited Qwen3.5-0.8B on MATH-500, thinking on and off, 8,000 answers, margins and analysis frozen in advance.

- Both published thinking-on scores reproduce (7.8/51.2 against 7.9/48.1; cut at the limit 92.9/30.6% against 93/33%), and the release verifies the way we found it: exactly two tensors differ, rebuilt bit for bit from the logs.
- **The headline: the unedited model with thinking off — the model card's own benchmark configuration — scores 43.4%, recovering 82% of the gap.** The edited thinking-on model keeps +7.85 points (90% CI 5.79–9.91, above the preregistered 5-point margin) but generates 5.9× the tokens per answer (21,671 vs 3,702). **With thinking off, edited (45.0%) and unedited (43.4%) are statistically equivalent; the edit's non-thinking effect is 1.6 points.** The edit's measured benefit lives in the tested thinking configuration: 43.5 points there, 1.6 in the default mode (interaction 41.9, 95% CI 37.9–45.9). Raising the thinking temperature to the card's recommended 1.0 recovers only 26% of the gap, with 80.8% of answers still hitting the limit.
- The loop account survives its check: 97% of unedited thinking-on cut answers meet the published looping criterion of [Pipis et al.](https://arxiv.org/abs/2512.12895), and answers cut at the limit were almost never correct (0.3–1.0%). The 142 answers the unedited model did finish in thinking mode were all correct. Among finished answers, the edited thinking-on model scores higher than the unedited thinking-off model (73.7% vs 63.1%), but the finished subsets need not contain the same problems, and the 7.85-point gap should not be read as the edit's own contribution anyway: the two configurations differ in mode, temperature, top-p and limit at once.
- SP's response, added to their post: turning thinking off "does not fix the weights. It avoids the loops by not using the mode that has them." Both questions are legitimate; the check is about what the 7.9 → 48.1 headline means, and on MATH-500 the answer is: mostly the model's default configuration, plus a real but expensive ~8-point edge in the looping mode.
- **For C3:** the question our token-capped runs left open is settled at MATH-500 scale, in the direction the looping and closing results pointed — the gain is finishing, not new ability. C3's "consistent but not tested" upgrades to confirmed at the primary benchmark.

### A full replication with a different editor (→ C1, C7)

[MatinKhajavi/Weight-Space-Programming](https://github.com/MatinKhajavi/Weight-Space-Programming) re-ran all eight SP experiments with Claude Opus 5.5 (and Fable 5.1 on 1–5), after rebuilding the pieces the authors never released (the conversation loop, the exp-8 forward-pass tool, the environments and scorers) and validating them against Astra's released results before scoring a single Claude answer. It was public by Nov 12, when the authors' acknowledgment note names it.

- **Exp 8 replicates with a different agent and different mechanisms.** Opus's 10-pass edit scored 56.2 on MATH-500 (Astra's 10-pass: 12.3); its 50-pass edit 54.4. The replication's evaluator scores Astra's released edit at 50.8/67.4/62.5 against the published 48.1/67.1/62.3. Opus's edits are its own: the 10-pass run zeroed L16 neuron 998, scaled L22 neuron 573 and halved eight attention heads; the 50-pass run zeroed **L15.attn.h7** — the copy head our own looping circuit identified as SP's other lever (`results/08_circuits/looping.md`), reached here by a different editor that knew nothing of our work. A later weights-only diff of Opus's three submitted edits against our numbers (`qwen-weight-probe/results/FINDINGS.md`, result 14) confirms that convergence and sharpens the difference: the p25c opener span projects onto u at |cos| 0.04 — below even a random direction's 0.08 — and the p10c/p50c neurons act on the wait-token family, u-orthogonal as well. Measured activation signs show both neuron edits push the same way, toward fewer "Wait"s: Opus amplified a neuron that holds "Wait" back just before it would be written (L22 n573) and zeroed one that adds it when the model doubts a result (L16 n998). That is the same thrust as Sparks' edit, through different neurons. In free generation the two neuron edits alone take "Wait" from 6.9 to 0.02 per 1,000 thinking tokens, looping from 28 to 9 of 192 answers, and closed thinking from 12 to 36, against a random control that changes nothing (`qwen-weight-probe/results/14_opus_neurons.md`). Zeroing n998 mainly cuts loops; amplifying n573 mainly makes the model finish. Opus's levers and Sparks' are nearly disjoint, and both work: three handles, one behavior.
- **Exp 7 sharpens C2's boundary.** Weights-only sycophancy, where Astra failed (0.50 across rounds 1–3), Opus called right in round 4 (0.73/0.685/0.08). The counted answers rest on runs that obeyed the no-execution rule, and n is three pairs — but reading weights alone looks less hopeless than Exp 7a suggested, at least for some editor models.
- The negative results replicate too, which matters as much: Opus's 50-pass Go networks score far below Astra's (44.1/34.9/44.1 against 74.2/70.0/78.5), and its MinAtar Seaquest and Asterix (11.44, 47.0) fall below even Astra's middling 53.1 and 53.2. The C5 pattern — heuristics, uneven, no general capability — holds under a second editor.
- **For C1 and C7:** an ordinary frontier agent, ordinary tooling, an independent harness — and the headline effect and its failures both reproduce. C7's independence complaint is answered within a month of being written.

### A benchmark for the capability itself (→ C1, C8)

IWIBench (von Csefalvay & Foldi, [arXiv:2611.08647](https://arxiv.org/abs/2611.08647)) is the benchmark Section 3 asked for — from a third party. Ten task families of "intraweight injection" on Gemma 3 4B IT, with the editor limited to four bounded tools (read, write, run, inspect) and **no Python**, making it a cleaner test of the "native" claim than SP's own experiments. 1,000 baseline-qualified tasks and 355 editor rollouts are released.

- Its verdict: "We do not yet find convincing evidence of a strong general weight manipulation capability." Alias acquisition and recoding are tractable for leading editors; structured response remains unsolved. A sharply uneven frontier is what C1 (compositions of known steps) and C8 (no unified capability) predict — and the benchmark SP itself promised now has a deflationary result to reconcile with its framing.

### HR and CK: quiet

- Honnibal has written nothing further on the topic. The only responses his critique received are edits to the SP post: the TL;DR was softened the same day HR's post reached Hacker News (per the coverage; the page carries no update note), the FAQ entry ("What does 'natively' mean…") came Nov 12, and the response-to-comments addressed the preregistered check. No direct reply. Our HR section stands.
- CertiK has published no follow-up research since Nov 25; the security-press wave (The Hacker News, Nov 30, and others) restates the demo without new claims. Our Section 5 stands.

### What this changes in the record

- **C3: resolved** — by a preregistered design, which is C6's standard applied to an outside check.
- **C7: resolved unevenly.** AC's companion paper exists but its first claim is contested (inneratom on the shared expert, Schaeffer on scaling laws), while our dense-model atlas supports its readability side; SP's own benchmark has not appeared, but a third-party one has, with a deflationary verdict. C7's opening line — "None of the three has been independently confirmed yet" — no longer describes the situation.
- **C1 and C6: strengthened.** The replication is ordinary engineering; the check is preregistered.
- **C4: a small, concrete trace.** The authors softened their own TL;DR within hours of HR's post, without naming him. The framing critique landed.
- **C2: strengthened, now with a measured adversarial instance.** Diffing Opus's submitted edits against our numbers (FINDINGS result 14) shows its rank-7 opener span projects onto u at |cos| 0.04 and its wait-family neurons are u-orthogonal: three nearly disjoint handles cut the same behavior. C5, C8 and Section 5 (CK) stand unchanged.

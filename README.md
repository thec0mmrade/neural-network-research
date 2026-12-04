# Neural network research: reading and editing Qwen3.5-0.8B

This repository holds an analysis of three articles on neural-network interpretability and weight-space editing — plus a fourth source that arrived later — and an experiment that tests the analysis on a real model.

- **[`ANALYSIS.md`](ANALYSIS.md)** compares the three articles and draws conclusions C1–C8 from them. Section 4 summarizes what the experiment found; Section 5 (Dec 2026) covers a fourth source, CertiK's Weight2Shell, mapped onto the same conclusions.
- **[`qwen-weight-probe/`](qwen-weight-probe/)** is the experiment. It analyzes Qwen3.5-0.8B and the weight edit released for Experiment 8 of "Sparks of Weight-Space Programming", then runs causal tests on the GPU.
  - Start with [`results/FINDINGS.md`](qwen-weight-probe/results/FINDINGS.md).
  - The [README](qwen-weight-probe/README.md) and [CLAUDE.md](qwen-weight-probe/CLAUDE.md) explain how to run it (Nix only).
  - [`TODO.md`](qwen-weight-probe/TODO.md) lays out the plan: structure, wiring, a neuron atlas, circuits, and editing from the atlas.

## The articles

The analysis is based on these three articles and, in a later section, on a fourth source: CertiK's Weight2Shell. The PDFs aren't included here (they aren't ours to redistribute); read everything at its source.

- Nick Cammarata (Goodfire), ["Neural Networks Are Already Clean"](https://already-clean.goodfire.com/), interactive version.
- Takehi, Teoh, Zhang and Khattab, ["Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"](https://rikiyat.github.io/blog/weight-space-programming/). Its logs and released edits: [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs).
- Matthew Honnibal, ["The 'Astra can read and write weights to improve Qwen' post is misleading"](https://honnibal.dev/blog/astra-read-write-misleading), a rebuttal of the Sparks post.
- CertiK, ["Weight2Shell: How Floating-Point Differences Can Trigger LLM Backdoors"](https://www.certik.com/blog/weight2shell-how-floating-point-differences-can-trigger-llm-backdoors), a fourth source added to the analysis in Dec 2026: a constructed backdoor that is dormant on one inference stack and active on another, from bit-identical weights. A web post, so no PDF is saved here.

## What isn't in the repository

The large and rebuildable experiment data is left out (see `.gitignore`): the edited weight tensors, model generations, wiring-page data, and the level-3 atlas data. The atlas data is about 1.3 GB, is still being written, and includes corpus web text. Its reports are kept. The Sparks logs are a separate clone (`qwen-weight-probe/external/`); `qwen-weight-probe/CLAUDE.md` explains how to get them and how to rebuild the edits.

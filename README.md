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

The large and rebuildable experiment data is left out (see `.gitignore`): the edited weight tensors, model generations, wiring-page data, and the level-3 atlas data. The Sparks logs are a separate clone (`qwen-weight-probe/external/`); `qwen-weight-probe/CLAUDE.md` explains how to get them and how to rebuild the edits.

## Atlas data

The level-3 neuron atlas (explanations, test passages and scores for all 25,088 MLP neurons in layers 14–20) is published as a release archive, not in git: [`atlas-v2-2026-12-14`](https://github.com/thec0mmrade/neural-network-research/releases/tag/atlas-v2-2026-12-14) (34 MB, `.tar.zst`). Its `DATA.md` describes the files. The corpus and the activation recordings (about 1.2 GB) are not included; the pipeline rebuilds them. The report is [`results/07_atlas.md`](qwen-weight-probe/results/07_atlas.md).

## License

MIT, see [`LICENSE`](LICENSE). This covers the code, the write-ups and the atlas data. It doesn't cover the third-party material they quote: the articles above, short web snippets from FineWeb / FineWeb-2 (ODC-By 1.0) in atlas explanations, and the Qwen3.5-0.8B model (Apache 2.0), which isn't included.

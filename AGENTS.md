# AGENTS.md

Instructions for OpenCode sessions in this repository.

## What this is

A reading collection with one experiment subproject. There is no build, lint, or test at the top level.

- `ANALYSIS.md`: cross-document analysis of three articles on weight-space interpretability (conclusions C1–C8). The source PDFs sit next to it but are gitignored (not ours to redistribute); the root `CLAUDE.md` describes each one.
- `qwen-weight-probe/`: the experiment — analyzes Qwen3.5-0.8B and the released "Sparks" Exp 8 weight edit, then runs causal tests on the GPU. Its `CLAUDE.md` is the source of truth for running anything there (module stage orders, rebuild commands); `TODO.md` is the plan, `results/FINDINGS.md` the results summary. Read `qwen-weight-probe/CLAUDE.md` before changing code in that directory.

## Repository rules

- The repo is public (github.com/thec0mmrade/neural-network-research). Run gitleaks before every push.
- Large or rebuildable data is deliberately gitignored; never force-add it. The write-ups (`*.md`) and small summaries are the commit:
  - `*.pdf`, `*.npy`/`*.npz` (except the kept `results/*.npy` vectors), `*.safetensors`, `results/04/`, `results/06_wiring/page/data/`, `results/08_circuits/**/gen_*.json`.
  - `results/07_atlas/` data (~1.3 GB, contains scraped corpus web text) — only its reports are kept.
  - `qwen-weight-probe/external/` — a sparse clone of the third-party Sparks logs (`lm_understand-logs`). Treat it as read-only; rebuild edited tensors with the logs' own `apply_edit.py`, which checks sha256 (exact command in `qwen-weight-probe/CLAUDE.md`).

## Reading the PDFs

Poppler is not installed on this NixOS machine, so the Read tool cannot render PDF pages here. Extract text instead:

```sh
nix shell nixpkgs#poppler-utils -c pdftotext -layout "<file>.pdf" -
```

## qwen-weight-probe: environment — nix only

Never use pip, uv, or venv. From `qwen-weight-probe/`:

- **CPU shell** (`nix-shell nix/cpu-shell.nix --run '…'`): numpy-only, builds in seconds. For weight-only work (`probe.survey`, `probe.edit`, `probe.lens`, `probe.structure`, most `probe.wiring` stages). It has no pytest.
- **GPU shell** (`nix-shell --run '…'`, from `shell.nix`): full CUDA environment, ~6 GiB downloaded from cache.nixos-cuda.org. Everything that runs the model, plus all tests.
- Do not drop `cudaSupport` from `shell.nix` or switch to a `torch-bin` override: the package hashes then miss the cache and nix compiles NCCL/libnvshmem on every core, which hard-crashed this machine on 2026-11-13. If a compile is unavoidable, cap it: `--cores 8 --max-jobs 1`.
- Both shells export `PYTHONPATH=$PWD/src`. CPU-heavy modules cap BLAS threads (4–8) deliberately so they can run alongside GPU jobs; leave those caps alone.

## qwen-weight-probe: commands

- Tests (GPU shell only): `nix-shell --run 'OMP_NUM_THREADS=4 pytest tests/atlas -q -m "not gpu"'`.
  - Marker `gpu` = needs a CUDA device; marker `claude` = calls the real `claude` CLI (deselect with `-m "not gpu and not claude"`).
- Modules run as `python -m probe.<name> <stage>`; the stage order per module is in `qwen-weight-probe/CLAUDE.md`. Each level writes `results/NN_<name>.{json,md}`.
- `results/06_wiring/page/wiring.html` fetches its data files: view it through a web server (`python -m http.server` in `page/`), not as a local file.

## GPU constraints (RTX 4070, 12 GB)

- Generation: batch ≤ 32 at 4K tokens — batch 64 runs out of memory on the eager full-attention path. Always set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Full backprop through the model runs out of memory (the torch fallback for linear attention keeps too many intermediates). `probe.circuit`'s direct-path attribution is the deliberate workaround, not a hack to remove.

## The level-3 atlas run (complete)

The atlas run (`python -m probe.atlas run --parallel 3`) ran from 2026-11-20 to 2026-12-09 and is complete; its report is `qwen-weight-probe/results/07_atlas.md`. If it is ever restarted, it shares the GPU and the Claude Max allowance with anything else you start. Before GPU work, check nothing is running:

```sh
pgrep -af "probe.atlas run"
nix-shell --run 'python -m probe.atlas status'   # from qwen-weight-probe/; atlas_watch for a live view
```

- Claude calls go through the `claude` CLI on the Max login. Never pass `--bare`: it reads only `ANTHROPIC_API_KEY` and ignores the Max login.
- The pilot is already approved. Never re-run or re-approve it; only the user approves pilots. A stopped or crashed run resumes where it left off — don't redo finished stages.
- Pause only with `pkill -TERM -f "[p]ython -m probe.atlas run"`, as its own command. If it shares a command line with the relaunch, pkill matches that shell too.
- Relaunch only with the single-line command in `qwen-weight-probe/README.md` (step 2): `setsid`, `env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN`, `--parallel 3`, output to `atlas_run.log`. Check `claude auth status` shows the Max login first.
- Any prompt change requires a new `prompt_version` in `src/probe/atlas/config.py` and a newly approved pilot.

## Model facts

`Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`. 24 layers; full attention at layers 3, 7, 11, 15, 19, 23 and linear attention elsewhere; MLP width 3,584; all RMSNorms scale by `(1 + w)`; embeddings are tied. These facts live in `probe.weights`, not in any config file an agent would naturally open.

# qwen-weight-probe

This project analyzes the weights of Qwen3.5-0.8B and the "Sparks of Weight-Space Programming" Exp 8 weight edit. It tests the conclusions in `../ANALYSIS.md`.

- **Results:** start with `results/FINDINGS.md`.
- **Open work:** the map levels in `TODO.md`.
- **Running anything:** see `CLAUDE.md`. Everything runs in nix-shell; never use pip, uv or venv.

## Level 3 atlas

**Status (2026-12-09): complete.** The run started on 2026-11-20 after pilot v2 was approved and finished on 2026-12-09. The report is `results/07_atlas.md`, with one record per neuron in `results/07_atlas/atlas_neurons.jsonl`; it is written up in `results/FINDINGS.md`, result 13. The instructions below are kept for any rerun.
- The corpus and recording stages are done.
- Pilot v2 passed: blind maximum 66.5%, against AC's 76%. The report is in `results/07_atlas/pilot/v2/report.md`.
- **All seven layers (14–20) are done:** 22,634 live neurons, 61 failed. Blind maximum 69.3%, near miss 4.3%, distant 0.2% (AC: 76 / 11 / ~1); per layer 55.5% (L14) to 75.9% (L16).
- **From 2026-11-30 the run used `--parallel 3`** (three Claude calls at once, R42). Relaunch with the same flag to keep that speed; leaving it out falls back to one call at a time with the same results.
- **Cost:** about 10,000 neurons per week of Max allowance, so the whole run (22,634 neurons) takes about 2–2.5 weeks of it. Scoring runs on the GPU and is free. The earlier 7–10 week estimate predates the refusal fix R39.
- The progress counter counts 3 steps per neuron (explain, test, score), and it doesn't move during a layer's test step. The viewer shows that step on its own line under the layer instead (`tests 830/3255  195/h  ~12h left  haiku 3  failed 0`), counted from the layer's test files.

### Easiest: ask Claude Code

In a Claude Code session in this folder, say "resume the level 3 atlas". The pilot is already approved, so after a crash or a pause Claude only restarts the run in the background (step 2 below).

### Doing it yourself

Run these from `qwen-weight-probe/`:

```sh
# 1. Approve the v2 pilot (only needed once)
nix-shell --run 'python -m probe.atlas approve-pilot'

# 2. Start the run in the background, so closing the terminal won't stop it.
#    It is one long line: copy all of it. Splitting it across lines breaks it.
env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN setsid -f nohup nix-shell --run 'OMP_NUM_THREADS=4 RAYON_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m probe.atlas run' > atlas_run.log 2>&1 < /dev/null

# 3. Watch progress (optional; safe to close at any time)
nix-shell --run 'python -m probe.atlas_watch'
```

**Faster option:** add `--parallel N` (1–4) right after `probe.atlas run` in step 2, for example `... python -m probe.atlas run --parallel 3' > atlas_run.log ...`. Up to N Claude calls then run at once in the explain and test steps, so a layer finishes up to N× sooner, with the same outputs. The 5-hour usage window fills N× sooner, so expect more pauses; the weekly allowance per neuron doesn't change. Scoring stays one at a time. You can switch N at any restart.

Before step 2, check that `claude auth status` shows the Max login. Step 2 removes any API keys from the environment, so the run can't fall back to paid API billing.

### What happens next

- The run skips everything already done (corpus, recording, pilot) and starts on layer 15, then layer 19, then layers 18, 16, 17, 14 and 20.
- When a Max usage limit is hit, it pauses and continues on its own after the reset.
- After a crash or power loss, run step 2 again and it resumes where it stopped. Don't repeat step 1.
- Other Claude use on the account hits limits sooner while the run is going, because the run uses each new allowance as soon as it opens.

### Stopping

- **Pause:** run `pkill -TERM -f "[p]ython -m probe.atlas run"` on its own, not in the same command as the relaunch line (pkill would match that shell too). Nothing is lost, and step 2 resumes it.
- **Stop after a layer:** each finished layer is saved and usable on its own, so stopping after L15 and L19 keeps their results.

### Changing the prompts

Any change to the prompts needs a new `prompt_version` in `src/probe/atlas/config.py` and a new pilot. The new pilot also has to be approved before the full run.

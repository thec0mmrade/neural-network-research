"""Free-generation test of Opus's two neuron edits (Khajavi replication p10c; FINDINGS result 14).

Applies only the neuron part of Opus's p10c edit to the base model: L16.mlp.998's down_proj column zeroed and
L22.mlp.573's column scaled x4 (its head edits are left out). Phase-4 setup: the 64 practice problems, 4K cap,
batch 32, seeds 0 / 1000 / 2000. Predictions are in results/14_opus_neurons/predictions.md (written first).

GPU shell:
    nix-shell --run 'python checks/opus_neuron_gen.py gen <cond> <seed>'   # cond: base opus z998 x573 rand; seed 0/1/2
    nix-shell --run 'python checks/opus_neuron_gen.py all'                 # every condition and seed, skipping done ones
    nix-shell --run 'python checks/opus_neuron_gen.py report'              # writes results/14_opus_neurons/report.json
"""
import json
import sys
import time

import numpy as np
import torch

from probe.model import generate, grade, load_model, loop_stats, sample_problems
from probe.weights import RESULTS

OUT = RESULTS / "14_opus_neurons"
MAX_NEW, BATCH = 4096, 32
CONDS = ["base", "opus", "rand", "z998", "x573"]
SEEDS = [0, 1, 2]
WAIT_WORDS = ["Wait", " Wait", "wait", " wait", "WAIT", " WAIT"]
N = 3584


def edits(cond, seed):
    """[(layer, neuron, scale)] for a condition; the random pair differs per seed and is fixed by it."""
    if cond == "base":
        return []
    if cond == "opus":
        return [(16, 998, 0.0), (22, 573, 4.0)]
    if cond == "z998":
        return [(16, 998, 0.0)]
    if cond == "x573":
        return [(22, 573, 4.0)]
    if cond == "rand":
        rng = np.random.default_rng(7000 + seed)
        recs = (json.loads(l) for l in open(RESULTS / "07_atlas" / "atlas_neurons.jsonl"))
        live16 = sorted(r["idx"] for r in recs if r["layer"] == 16 and r["status"] != "dead" and r["idx"] != 998)
        a = int(rng.choice(live16))
        b = int(rng.choice([i for i in range(N) if i != 573]))
        return [(16, a, 0.0), (22, b, 4.0)]
    raise ValueError(cond)


def cmd_gen(cond, seed):
    seed = int(seed)
    path = OUT / f"gen_{cond}_s{seed}.json"
    model, tok = load_model()
    ed = edits(cond, seed)
    with torch.no_grad():
        for l, n, s in ed:
            model.model.layers[l].mlp.down_proj.weight[:, n] *= s
    encoded = [tok.encode(w, add_special_tokens=False) for w in WAIT_WORDS]
    wait_ids = {e[0] for e in encoded if len(e) == 1}
    end_id = tok.convert_tokens_to_ids("</think>")
    probs = sample_problems(32, 32)
    t0 = time.time()
    res, tps = generate(model, tok, [p["problem"] for p in probs], MAX_NEW, seed=1000 * seed, batch_size=BATCH)
    rows = []
    for p, g in zip(probs, res):
        ids = g["ids"]
        close = ids.index(end_id) if end_id in ids else None
        think = ids[:close] if close is not None else ids
        rows.append({"id": p["id"], "source": p["source"], "n_tokens": len(ids), "finished": g["finished"],
                     "closed_think": close is not None, "close_pos": close,
                     "correct": grade(tok.decode(ids), p["answer"]),
                     "n_wait_think": sum(t in wait_ids for t in think), "n_think": len(think),
                     **loop_stats(ids), "ids": ids})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cond": cond, "seed": seed, "edits": ed, "rows": rows}))
    s = summary(rows)
    print(f"{cond} s{seed} {ed}: {s} | {tps:.0f} tok/s, {time.time() - t0:.0f}s", flush=True)


def summary(rows):
    n = len(rows)
    return {"n": n, "looping": sum(r["looping"] for r in rows), "closed": sum(r["closed_think"] for r in rows),
            "correct": sum(r["correct"] for r in rows), "hit_cap": sum(not r["finished"] for r in rows),
            "wait_per_1k": 1000 * sum(r["n_wait_think"] for r in rows) / max(1, sum(r["n_think"] for r in rows)),
            "wait_per_1k_first2k": None}


def fisher_p(a, n1, b, n2):
    from math import comb
    k, n = a + b, n1 + n2
    pr = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def _early_wait(rows, tok_ids, upto=2048):
    """Wait-family tokens per 1,000 within each answer's first `upto` thinking tokens (before loops dominate)."""
    w = t = 0
    for r in rows:
        ids = r["ids"][: (r["close_pos"] if r["close_pos"] is not None else len(r["ids"]))][:upto]
        w += sum(x in tok_ids for x in ids); t += len(ids)
    return 1000 * w / max(1, t)


def cmd_report():
    from transformers import AutoTokenizer
    from probe.weights import snapshot_dir
    tok = AutoTokenizer.from_pretrained(snapshot_dir())
    encoded = [tok.encode(w, add_special_tokens=False) for w in WAIT_WORDS]
    wait_ids = {e[0] for e in encoded if len(e) == 1}
    rep, per = {}, {}
    for c in CONDS:
        runs = [json.loads(p.read_text()) for s in SEEDS if (p := OUT / f"gen_{c}_s{s}.json").exists()]
        if not runs:
            continue
        rows = [r for x in runs for r in x["rows"]]
        per[c] = rows
        s = summary(rows)
        s["wait_per_1k_first2k"] = _early_wait(rows, wait_ids)
        s["per_seed"] = {f"s{x['seed']}": {**summary(x["rows"]), "wait_per_1k_first2k": _early_wait(x["rows"], wait_ids),
                                           "edits": x["edits"]} for x in runs}
        rep[c] = s
    for c in rep:
        for ref in ("base", "rand"):
            if c != ref and ref in rep:
                rep[c][f"p_vs_{ref}"] = {m: fisher_p(rep[c][m], rep[c]["n"], rep[ref][m], rep[ref]["n"])
                                         for m in ("looping", "closed", "correct", "hit_cap")}
                # Wait rate: permutation test over answers (each answer's wait count and think length).
                a, b = per[c], per[ref]
                rate = lambda rs: sum(r["n_wait_think"] for r in rs) / max(1, sum(r["n_think"] for r in rs))
                obs = rate(a) - rate(b)
                pool, na, rng, hits = a + b, len(a), np.random.default_rng(0), 0
                for _ in range(5000):
                    idx = rng.permutation(len(pool))
                    d = rate([pool[i] for i in idx[:na]]) - rate([pool[i] for i in idx[na:]])
                    hits += abs(d) >= abs(obs) - 1e-12
                rep[c][f"p_vs_{ref}"]["wait_rate"] = (hits + 1) / 5001
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    for c, s in rep.items():
        print(f"{c:5s} n={s['n']} loop {s['looping']:3d} closed {s['closed']:3d} correct {s['correct']:3d} cap {s['hit_cap']:3d} "
              f"wait/1k {s['wait_per_1k']:.2f} (first 2k {s['wait_per_1k_first2k']:.2f})"
              + "".join(f" | vs {ref}: " + " ".join(f"{m} {p:.3g}" for m, p in s[f'p_vs_{ref}'].items())
                        for ref in ("base", "rand") if f"p_vs_{ref}" in s))


def cmd_all():
    import subprocess
    for c in CONDS:
        for s in SEEDS:
            if (OUT / f"gen_{c}_s{s}.json").exists():
                continue
            subprocess.run([sys.executable, __file__, "gen", c, str(s)], check=True)
    cmd_report()


if __name__ == "__main__":
    {"gen": lambda: cmd_gen(*sys.argv[2:4]), "report": cmd_report, "all": cmd_all}[sys.argv[1]]()

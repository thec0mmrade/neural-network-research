"""Level 5: edits planned from neuron explanations alone (plan: results/09_atlas_edit/plan.md, committed first).

Stages, in order:
    rate     Claude, Max login (~4.4-6% of a week): blind "reconsider" / "move on" ratings of the dominant pole of every
             live L14-L20 neuron, with the research stage's prompt, 40 per call, resumable.
             env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN nix-shell --run 'python -m probe.atlas_edit rate [workers]'
    select   CPU: apply the plan's fixed rules, write arms.json (commit it before `gen`).
    gen      GPU: nix-shell --run 'python -m probe.atlas_edit gen <arm> <op> <seed>'   (or `all`)
    report   GPU shell (tokenizer): report.json

Generation reuses checks/opus_neuron_gen.py's setup (phase-4 problems, 4K cap, seeds 0/1/2) and its base runs.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from probe.weights import RESULTS

OUT = RESULTS / "09_atlas_edit"
RATINGS = OUT / "ratings"
LAYERS = range(14, 21)
N = 3584
K = 64                    # neurons per arm (Sparks edited 64 per layer in two layers)
RATE_BATCH = 40
OPS = {"zero": 0.0, "flip": -5.0}   # flip uses Sparks' gain for comparability
SEEDS = [0, 1, 2]
BASE_RUNS = RESULTS / "14_opus_neurons"   # same problems, cap and seeds; base is reused from there


def _dom(r):
    return (r["positive"] if r["dominant"] == 1 else r["negative"]) or {}


def _items():
    """Dominant-pole explanations of every live L14-L20 neuron, in a fixed shuffled order under anonymous ids."""
    rows = [json.loads(l) for l in open(RESULTS / "07_atlas" / "atlas_neurons.jsonl")]
    live = [r for r in rows if r["status"] != "dead" and _dom(r).get("explanation")]
    order = np.random.default_rng(909).permutation(len(live))
    return [{"id": f"r{n:05d}", "nid": live[i]["nid"], "name": live[i]["name"], "explanation": _dom(live[i])["explanation"]}
            for n, i in enumerate(order, 1)]


def cmd_rate(workers=3):
    from probe.atlas import llm, prompts
    from probe.atlas.config import Config
    cfg = Config()
    items = _items()
    RATINGS.mkdir(parents=True, exist_ok=True)
    key = [{k: x[k] for k in ("id", "nid", "name")} for x in items]
    kp = RATINGS / "key.json"
    if kp.exists() and json.loads(kp.read_text()) != key:
        raise SystemExit("ratings/key.json holds a different item list; move it aside first")
    kp.write_text(json.dumps(key))
    chunks = [items[k:k + RATE_BATCH] for k in range(0, len(items), RATE_BATCH)]
    todo = [c for c in chunks if not (RATINGS / f"batch_{c[0]['id']}.json").exists()]
    print(f"{len(items)} items, {len(chunks)} calls, {len(todo)} still to do", flush=True)
    usage = {"input": 0, "output": 0}

    def work(chunk):
        ids = [x["id"] for x in chunk]
        for attempt in range(3):
            try:
                res = llm.call_claude(cfg, prompts.RATE_SYSTEM, prompts.rate_prompt([(x["id"], x) for x in chunk]),
                                      prompts.rate_schema(ids))
                prompts.validate_ratings(res.data, ids)
                break
            except llm.LimitReached:
                raise
            except Exception as e:  # content failure: retry, then leave the batch for a rerun
                if attempt == 2:
                    print(f"batch {ids[0]} failed: {e}", flush=True)
                    return
                time.sleep(30)
        usage["input"] += res.input_tokens; usage["output"] += res.output_tokens
        (RATINGS / f"batch_{ids[0]}.json").write_text(json.dumps(res.data["ratings"]))

    with ThreadPoolExecutor(int(workers)) as ex:
        list(ex.map(work, todo))
    done = sum(1 for c in chunks if (RATINGS / f"batch_{c[0]['id']}.json").exists())
    print(f"done {done}/{len(chunks)} calls; this run used {usage}", flush=True)


def _ratings():
    key = {x["id"]: x for x in json.loads((RATINGS / "key.json").read_text())}
    out = {}
    for f in RATINGS.glob("batch_*.json"):
        for r in json.loads(f.read_text()):
            out[key[r["id"]]["nid"]] = {"reconsider": r["reconsider"], "move_on": r["move_on"]}
    return out


def cmd_select():
    """The plan's fixed rules (plan.md, 'Selection'). Writes arms.json."""
    rows = {json.loads(l)["nid"]: json.loads(l) for l in open(RESULTS / "07_atlas" / "atlas_neurons.jsonl")}
    rat = _ratings()
    live = [r for r in rows.values() if r["status"] != "dead"]
    explained = [r for r in live if _dom(r).get("explanation")]   # what `rate` covers (plan: 22,631)
    missing = [r["nid"] for r in explained if r["nid"] not in rat]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(explained)} explained neurons unrated; finish `rate` first")
    sparks = {(int(l), c) for l, v in json.loads((RESULTS / "02_edit.json").read_text())["p50c"].items() if l.isdigit()
              for c in v["columns"]}

    def rank(theme, other):
        pool = [r for r in explained if rat[r["nid"]][theme] >= 2 and rat[r["nid"]][other] <= 1
                and (r.get("scores") or {}).get("job") != "unclear"]
        # higher rating first, then the better-tested explanation, then the stronger pole
        return sorted(pool, key=lambda r: (-rat[r["nid"]][theme], -((r.get("scores") or {}).get("blind_maximum") or 0),
                                           -max(r["pos_extreme"] or 0, r["neg_extreme"] or 0), r["nid"]))

    rec, mov = rank("reconsider", "move_on"), rank("move_on", "reconsider")
    as_list = lambda rs: [[r["layer"], r["idx"]] for r in rs]
    arms = {"atlas_reconsider": as_list(rec[:K]),
            "atlas_reconsider_nosparks": as_list([r for r in rec if (r["layer"], r["idx"]) not in sparks][:K]),
            "atlas_move_on": as_list(mov[:K])}
    # weights-chosen: the K live L14-L20 neurons whose down_proj column writes most strongly along u15 (|cos|)
    from probe.weights import Checkpoint, layer_tensor
    ck = Checkpoint()
    u = np.load(RESULTS / "u15_p50c.npy").astype(np.float32); u /= np.linalg.norm(u)
    scored = []
    for l in LAYERS:
        W = ck.get(layer_tensor(l, "down")).astype(np.float32)          # (1024, 3584)
        cos = np.abs(u @ W) / np.linalg.norm(W, axis=0)
        scored += [(float(cos[i]), l, i) for i in range(N) if rows[_nid(l, i)]["status"] != "dead"]
    arms["weights_u"] = [[l, i] for _, l, i in sorted(scored, reverse=True)[:K]]
    # random: K live neurons with the same per-layer counts as atlas_reconsider, fixed seed
    rng = np.random.default_rng(55)
    per_layer = {l: sum(1 for x in arms["atlas_reconsider"] if x[0] == l) for l in LAYERS}
    arms["random"] = [[l, int(i)] for l in LAYERS for i in rng.choice(
        [r["idx"] for r in live if r["layer"] == l], per_layer[l], replace=False)] if sum(per_layer.values()) else []
    meta = {"K": K, "candidates": {"reconsider": len(rec), "move_on": len(mov)},
            "overlap_with_sparks": {a: sum((l, i) in sparks for l, i in v) for a, v in arms.items()}}
    (OUT / "arms.json").write_text(json.dumps({"meta": meta, "arms": arms}, indent=1))
    print(json.dumps(meta, indent=1))


def _nid(l, i):
    return (l - 14) * N + i


def cmd_gen(arm, op, seed):
    import torch
    from probe.model import generate, grade, load_model, loop_stats, sample_problems
    seed = int(seed)
    path = OUT / f"gen_{arm}_{op}_s{seed}.json"
    neurons = json.loads((OUT / "arms.json").read_text())["arms"][arm]
    model, tok = load_model()
    with torch.no_grad():
        for l, i in neurons:
            model.model.layers[l].mlp.down_proj.weight[:, i] *= OPS[op]
    wait_ids = {e[0] for e in (tok.encode(w, add_special_tokens=False) for w in ["Wait", " Wait", "wait", " wait"]) if len(e) == 1}
    end_id = tok.convert_tokens_to_ids("</think>")
    probs = sample_problems(32, 32)
    t0 = time.time()
    res, tps = generate(model, tok, [p["problem"] for p in probs], 4096, seed=1000 * seed, batch_size=32)
    rows = []
    for p, g in zip(probs, res):
        ids = g["ids"]
        close = ids.index(end_id) if end_id in ids else None
        think = ids[:close] if close is not None else ids
        rows.append({"id": p["id"], "n_tokens": len(ids), "finished": g["finished"], "closed_think": close is not None,
                     "close_pos": close, "correct": grade(tok.decode(ids), p["answer"]),
                     "n_wait_think": sum(t in wait_ids for t in think), "n_think": len(think), **loop_stats(ids), "ids": ids})
    path.write_text(json.dumps({"arm": arm, "op": op, "seed": seed, "neurons": neurons, "rows": rows}))
    print(f"{arm} {op} s{seed}: looping {sum(r['looping'] for r in rows)} closed {sum(r['closed_think'] for r in rows)} "
          f"correct {sum(r['correct'] for r in rows)} | {tps:.0f} tok/s, {time.time() - t0:.0f}s", flush=True)


def cmd_all():
    import subprocess
    arms = json.loads((OUT / "arms.json").read_text())["arms"]
    seen = []
    for arm, ns in arms.items():
        if not ns or ns in seen:   # an arm identical to an earlier one would only repeat its runs (plan.md, 2026-12-12)
            print(f"skipping {arm}: empty or identical to an earlier arm", flush=True)
            continue
        seen.append(ns)
        for op in OPS:
            for s in SEEDS:
                if not (OUT / f"gen_{arm}_{op}_s{s}.json").exists():
                    subprocess.run([sys.executable, "-m", "probe.atlas_edit", "gen", arm, op, str(s)], check=True)
    cmd_report()


def _fisher(a, n1, b, n2):
    from math import comb
    k, n = a + b, n1 + n2
    pr = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def _perm_wait(a, b, n_perm=10000, seed=7):
    """Two-sided permutation test on the pooled "Wait" rate (waits per thinking token), answers as the unit.

    Pooled rate = sum(waits) / sum(thinking tokens) in each condition, matching wait_per_1k. Answer labels are
    shuffled between the two conditions n_perm times (fixed seed); p = (1 + #|diff| >= observed) / (1 + n_perm).
    Fixed on 2026-12-12 before any level-5 result was read (plan.md)."""
    w = np.array([r["n_wait_think"] for r in a + b], dtype=float)
    t = np.array([r["n_think"] for r in a + b], dtype=float)
    n1 = len(a)
    rate = lambda m: w[m].sum() / max(1.0, t[m].sum())
    mask = np.zeros(len(w), bool); mask[:n1] = True
    obs = abs(rate(mask) - rate(~mask))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        m = np.zeros(len(w), bool); m[rng.permutation(len(w))[:n1]] = True
        hits += abs(rate(m) - rate(~m)) >= obs - 1e-12
    return (1 + hits) / (1 + n_perm)


def _summary(rows):
    return {"n": len(rows), "looping": sum(r["looping"] for r in rows), "closed": sum(r["closed_think"] for r in rows),
            "correct": sum(r["correct"] for r in rows),
            "wait_per_1k": 1000 * sum(r["n_wait_think"] for r in rows) / max(1, sum(r["n_think"] for r in rows))}


def cmd_report():
    def load(pattern):
        runs = [json.loads(p.read_text()) for p in sorted(Path(pattern[0]).glob(pattern[1]))]
        return [r for x in runs for r in x["rows"]]
    conds = {"base": load((BASE_RUNS, "gen_base_s*.json"))}
    for p in sorted(OUT.glob("gen_*_s0.json")):
        name = p.stem[len("gen_"):-len("_s0")]
        conds[name] = load((OUT, f"gen_{name}_s*.json"))
    rep = {c: _summary(r) for c, r in conds.items()}
    for c in rep:
        op = c.rsplit("_", 1)[-1]
        for ref in ("base", f"random_{op}"):
            if c != ref and ref in rep:
                rep[c][f"p_vs_{ref}"] = {m: _fisher(rep[c][m], rep[c]["n"], rep[ref][m], rep[ref]["n"])
                                         for m in ("looping", "closed", "correct")}
                rep[c][f"p_vs_{ref}"]["wait_per_1k"] = _perm_wait(conds[c], conds[ref])
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    for c, s in rep.items():
        print(c, {k: v for k, v in s.items() if not k.startswith("p_")},
              {k: {m: round(p, 4) for m, p in v.items()} for k, v in s.items() if k.startswith("p_")})


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"rate": cmd_rate, "select": cmd_select, "gen": cmd_gen, "all": cmd_all, "report": cmd_report}[cmd](*args)

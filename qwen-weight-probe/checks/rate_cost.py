"""Cost check for level 5's redesigned neuron selection: rate atlas explanations for "reconsider" / "move on".

Sends a random sample of dominant-pole explanations from L15 and L19 (neurons outside the research groups) through
the research stage's own rating prompt, in its batches of 40, on the Max login, and records each call's token usage.
Then projects the cost of rating every live neuron, using the whole atlas run's token totals as the yardstick.

    nix-shell --run 'python checks/rate_cost.py [n_items]'     # default 200 items = 5 calls
Writes results/15_rate_cost.json (ratings included, so the sample isn't wasted).
"""
import json
import sys
import time

import numpy as np

from probe.atlas import llm, prompts
from probe.atlas.config import Config
from probe.atlas.research import RATE_BATCH
from probe.weights import RESULTS


def _dom(r):
    return (r["positive"] if r["dominant"] == 1 else r["negative"]) or {}


def main(n_items=200):
    cfg = Config()
    rows = [json.loads(l) for l in open(cfg.root / "atlas_neurons.jsonl")]
    live = [r for r in rows if r["status"] != "dead"]
    pool = [r for r in live if r["layer"] in (15, 19) and not r.get("research")
            and _dom(r).get("explanation")]
    rng = np.random.default_rng(15)
    pick = [pool[i] for i in rng.choice(len(pool), n_items, replace=False)]
    items = [{"id": f"r{n:03d}", "nid": r["nid"], "name": r["name"],
              "explanation": _dom(r)["explanation"]}
             for n, r in enumerate(pick, 1)]
    calls, ratings = [], []
    for k in range(0, len(items), RATE_BATCH):
        chunk = items[k:k + RATE_BATCH]
        ids = [x["id"] for x in chunk]
        t0 = time.time()
        res = llm.call_claude(cfg, prompts.RATE_SYSTEM, prompts.rate_prompt([(x["id"], x) for x in chunk]),
                              prompts.rate_schema(ids))
        prompts.validate_ratings(res.data, ids)
        calls.append({"items": len(chunk), "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                      "seconds": round(time.time() - t0, 1)})
        ratings += [{**x, **r} for x, r in zip(chunk, sorted(res.data["ratings"], key=lambda r: ids.index(r["id"])))]
        print(calls[-1], flush=True)

    n = sum(c["items"] for c in calls)
    per_item = {"input": sum(c["input_tokens"] for c in calls) / n, "output": sum(c["output_tokens"] for c in calls) / n}
    run = json.loads((cfg.root / "status.json").read_text())["usage"]
    # Yardstick: the whole atlas run (22,634 neurons) used about 2.26 weeks of Max allowance (~10,000 neurons/week,
    # measured from /usage on 2026-11-20/21 and 2026-11-30). Two weightings bracket how Max counts tokens.
    week_frac = 22634 / 10000
    weights = {"tokens_equal": (1, 1), "output_5x": (1, 5)}
    unit = {k: (run["input_tokens"] * wi + run["output_tokens"] * wo) / (100 * week_frac) for k, (wi, wo) in weights.items()}
    counts = {"L15+L19 dominant poles": sum(1 for r in live if r["layer"] in (15, 19)),
              "L15+L19 both poles": 2 * sum(1 for r in live if r["layer"] in (15, 19)),
              "L14-L20 dominant poles": len(live), "L14-L20 both poles": 2 * len(live)}
    proj = {}
    for name, c in counts.items():
        proj[name] = {"items": c, "calls": -(-c // RATE_BATCH),
                      **{f"pct_week_{k}": round(c * (per_item["input"] * weights[k][0] + per_item["output"] * weights[k][1]) / unit[k], 2)
                         for k in weights},
                      "hours_parallel3": round(-(-c // RATE_BATCH) * np.mean([x["seconds"] for x in calls]) / 3 / 3600, 2)}
    hits = [r for r in ratings if max(r["reconsider"], r["move_on"]) >= 2]
    out = {"sample": n, "calls": calls, "per_item_tokens": per_item, "run_usage": run, "projection": proj,
           "sample_hits_rating_ge2": len(hits), "hits": hits, "ratings": ratings}
    (RESULTS / "15_rate_cost.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("per_item_tokens", "projection", "sample_hits_rating_ge2")}, indent=1))
    for h in hits:
        print(f"  {h['name']} reconsider {h['reconsider']} move_on {h['move_on']}: {h['explanation'][:110]}")


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))

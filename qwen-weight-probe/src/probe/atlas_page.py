"""Export the finished level-3 atlas for the explorable page `results/07_atlas_page/atlas.html`.

GPU shell (needs the tokenizer, not the GPU):  nix-shell --run 'python -m probe.atlas_page'

Writes `results/07_atlas_page/data/` (gitignored):
Every file is gzipped JSON stored as base64 text (`*.txt`, a type artifacts serve); the page decodes it and inflates it
with DecompressionStream.
- `meta.txt`: per-layer scores and job counts, the research-stage comparison, the edited columns, highlights.
- `L<n>.txt`: the layer's index, one row per neuron (both poles' explanations, scores, job, group, wiring).
- `L<n>_<k>.txt`: detail chunks of CHUNK neurons by index (top-firing snippets per pole and the test passages),
  fetched when a neuron's card opens.
"""
import base64
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from probe.atlas import explain
from probe.atlas.config import Config, neuron_id
from probe.weights import RESULTS

LAYERS = range(14, 21)
N_NEURONS = 3584
CHUNK = 256
N_EXAMPLES = 4          # snippets shown per pole
BEFORE, AFTER = 14, 6   # tokens kept around a snippet's peak
OUT = RESULTS / "07_atlas_page" / "data"


def _num(x, nd=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def _pole(p):
    return None if not p else {"e": p.get("explanation"), "j": p.get("job"), "c": p.get("context")}


def _edges(es):
    return [[e["name"], round(e["score"], 1), e["sign"]] for e in es or []]


def _snippet(ex: dict, extreme: float, sign: int, piece) -> dict:
    """Tokens around the peak, with each token's activation as tenths of the pole's extreme (None = not shown)."""
    lo, hi = max(0, ex["peak"] - BEFORE), min(len(ex["ids"]), ex["peak"] + AFTER + 1)
    toks, acts = [], []
    for p in range(lo, hi):
        t = ex["ids"][p]
        if t is None:
            continue
        v = ex["win"][p]
        toks.append(piece(t))
        acts.append(None if v is None or not math.isfinite(v) or extreme <= 0 else
                    max(-10, min(10, round(10 * sign * v / extreme))))
    return {"t": toks, "a": acts, "p": ex["peak"] - lo - sum(1 for q in range(lo, ex["peak"]) if ex["ids"][q] is None)}


def _tests(root: Path, layer: int) -> dict[int, dict]:
    out = {}
    for f in sorted((root / "layers" / "v2" / f"L{layer}" / "tests").glob("batch_*.json")):
        for r in json.loads(f.read_text()):
            out[r["nid"]] = {k: [x.get("text") for x in r.get(k) or []] for k in ("blind_maximum", "near_miss", "distant")}
    return out


def _write(name: str, obj) -> None:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()
    (OUT / f"{name}.txt").write_bytes(base64.b64encode(gzip.compress(raw, 9, mtime=0)))


def main(only=None):
    cfg = Config()
    tok = explain._tokenizer()
    cache: dict[int, str] = {}

    def piece(t: int) -> str:
        if t not in cache:
            cache[t] = tok.decode([t])
        return cache[t]

    edit = json.loads((RESULTS / "02_edit.json").read_text())["p50c"]
    edited = {int(l): set(edit[l]["columns"]) for l in ("15", "19")}
    rows: dict[int, dict] = {}
    for line in open(cfg.root / "atlas_neurons.jsonl"):
        r = json.loads(line)
        rows[r["nid"]] = r
    OUT.mkdir(parents=True, exist_ok=True)

    meta = {"layers": {}, "research": {}, "edited": {str(k): sorted(v) for k, v in edited.items()},
            "n_neurons": N_NEURONS, "chunk": CHUNK}
    groups = {"study": [], "control": []}
    for layer in (only or LAYERS):
        tests = _tests(cfg.root, layer)
        index, detail = [], {}
        jobs, tot = Counter(), Counter()
        for idx in range(N_NEURONS):
            nid = neuron_id(cfg, layer, idx)
            r = rows[nid]
            s = r.get("scores") or {}
            res = r.get("research") or {}
            dom = r.get("positive") if r.get("dominant") == 1 else r.get("negative")
            job = s.get("job") or (dom or {}).get("job")
            row = {
                "i": idx, "st": r["status"], "d": r.get("dominant"),
                "px": _num(r.get("pos_extreme")), "nx": _num(r.get("neg_extreme")),
                "pos": _pole(r.get("positive")), "neg": _pole(r.get("negative")),
                "b": s.get("blind_maximum"), "n": s.get("near_miss"), "x": s.get("distant"),
                "j": job, "tm": s.get("test_model"),
                "g": res.get("group"), "ed": idx in edited.get(layer, ()),
                "wo": _edges((r.get("wiring") or {}).get("out")), "wi": _edges((r.get("wiring") or {}).get("in")),
            }
            if res:
                row["rp"] = [{k: p.get(k) for k in ("pole", "dominant", "reconsider", "move_on", "blind_maximum",
                                                    "near_miss", "distant")} for p in res.get("poles") or []]
                groups[res["group"]].append(f"L{layer}.mlp.{idx}")
            index.append(row)
            if r["status"] != "dead":
                tot["live"] += 1
                jobs[job or "unknown"] += 1
                for k, key in (("b", "blind_maximum"), ("n", "near_miss"), ("x", "distant")):
                    tot[k] += s.get(key) or 0
                rec = explain.neuron_record(cfg, layer, idx)
                d = {}
                for pole, sign, ext in (("positive", 1, rec["pos_extreme"]), ("negative", -1, abs(rec["neg_extreme"]))):
                    d[pole[:3]] = [_snippet(ex, ext, sign, piece) for ex in rec[pole][:N_EXAMPLES]]
                d["tests"] = tests.get(nid)
                detail[idx] = d
        _write(f"L{layer}", index)
        for k in range(0, N_NEURONS, CHUNK):
            part = {i: detail[i] for i in range(k, k + CHUNK) if i in detail}
            _write(f"L{layer}_{k // CHUNK}", part)
        live = tot["live"]
        meta["layers"][str(layer)] = {"live": live, "dead": N_NEURONS - live,
                                      "failed": sum(1 for r in index if r["st"] == "failed"),
                                      "blind": tot["b"] / (10 * live), "near": tot["n"] / (10 * live),
                                      "distant": tot["x"] / (10 * live), "jobs": dict(jobs)}
        print(f"L{layer}: {live} live", flush=True)
    meta["groups"] = groups
    _write("meta", meta)
    files = list(OUT.glob("*.txt"))
    big = max(files, key=lambda f: f.stat().st_size)
    print(f"total {sum(f.stat().st_size for f in files) / 1e6:.1f} MB in {len(files)} files; "
          f"largest {big.name} {big.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or None)

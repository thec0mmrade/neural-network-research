"""Level 5 side effects: what an edit does besides its target behaviour (plan: results/09_atlas_edit/plan.md,
"Side-effects stage", committed before any measurement).

Three measures per condition, each against base:
    web     mean per-token loss on 200 held-out FineWeb documents of 1,024 tokens
    math    200 MATH practice problems with thinking off, greedy, 2,048-token cap
    jobs    loss on the atlas test passages of each arm's neurons (blind maximum, near miss, distant)

Conditions: base, every Level 5 arm x {zero, flip}, and Sparks' p50c edit.

Stages (GPU shell):
    nix-shell --run 'python -m probe.side_effects data'          fetch and fix the inputs (data.json)
    nix-shell --run 'python -m probe.side_effects measure <cond>' one condition, its own process
    nix-shell --run 'python -m probe.side_effects all'           data if missing, every condition, then report
    nix-shell --run 'python -m probe.side_effects report'        report.json
`all` writes status.json here; watch it with
    nix-shell --run 'python -m probe.atlas_watch results/09_atlas_edit/side/status.json'
"""
import json
import sys
import time

import numpy as np

from probe.weights import RESULTS

OUT = RESULTS / "09_atlas_edit" / "side"
ARMS = RESULTS / "09_atlas_edit" / "arms.json"
ATLAS = RESULTS / "07_atlas"
STATUS = OUT / "status.json"
PLAN = [["data", 0.05], ["measure", 1.0], ["report", 0.02]]   # stages and expected hours, for atlas_watch

WEB_PATH = "data/CC-MAIN-2024-10/000_00001.parquet"   # the atlas corpus read only 000_00000
WEB_DOCS, WEB_LEN = 200, 1024
MATH_N, MATH_SEED, MATH_CAP = 200, 101, 2048
KINDS = ("blind_maximum", "near_miss", "distant")
OPS = {"zero": 0.0, "flip": -5.0}                      # as in Level 5
N_PERM, PERM_SEED = 10000, 7


# ---------------------------------------------------------------- pure helpers (tested in tests/test_side_effects.py)

def arm_conditions(arms: dict) -> list[str]:
    """base, then <arm>_<op> for every arm not empty or identical to an earlier one (as Level 5's `_runs`), then p50c."""
    seen, out = [], ["base"]
    for arm, ns in arms.items():
        if not ns or ns in seen:
            continue
        seen.append(ns)
        out += [f"{arm}_{op}" for op in OPS]
    return out + ["p50c"]


def distinct_arms(arms: dict) -> dict:
    seen, out = [], {}
    for arm, ns in arms.items():
        if ns and ns not in seen:
            seen.append(ns)
            out[arm] = ns
    return out


def pick_math(rows: list[dict], exclude_ids: set, n: int, seed: int) -> list[dict]:
    pool = [r for r in rows if r["id"] not in exclude_ids]
    idx = np.random.default_rng(seed).choice(len(pool), n, replace=False)
    return [pool[i] for i in sorted(idx)]


def signflip_p(d, n_perm=N_PERM, seed=PERM_SEED) -> float:
    """Two-sided paired test: is the mean of the differences d zero? Signs flipped at random n_perm times."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    hits = int((np.abs((s * d).mean(1)) >= obs - 1e-12).sum())
    return (1 + hits) / (1 + n_perm)


def perm_diff_p(x, y, n_perm=N_PERM, seed=PERM_SEED) -> float:
    """Two-sided two-sample permutation test on the difference of means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.concatenate([x, y])
    obs = abs(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(len(z))
        hits += abs(z[p[:len(x)]].mean() - z[p[len(x):]].mean()) >= obs - 1e-12
    return (1 + hits) / (1 + n_perm)


def mcnemar_p(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test on paired right/wrong outcomes."""
    from math import comb
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def length_batches(seqs: list[list[int]], max_tokens=16384, max_batch=64):
    """Indices of seqs grouped by exact length, so no batch needs padding (linear attention and padding don't mix)."""
    by_len = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)
    for L, idx in sorted(by_len.items()):
        step = max(1, min(max_batch, max_tokens // max(1, L)))
        for j in range(0, len(idx), step):
            yield idx[j:j + step]


def plain_grade(text: str, gold: str) -> bool:
    """Thinking off: the answer is the last \\boxed{} anywhere in the output."""
    from probe.model import last_boxed
    pred = last_boxed(text)
    if pred is None:
        return False
    from math_verify import parse, verify
    try:
        return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False


def tests_index(nids: set) -> dict:
    """nid -> the atlas test record (dominant pole) for the given neurons, from layers/v2/L*/tests/batch_*.json."""
    out = {}
    for p in sorted((ATLAS / "layers" / "v2").glob("L*/tests/batch_*.json")):
        for r in json.loads(p.read_text()):
            if r["nid"] in nids:
                out[r["nid"]] = r
    return out


# ---------------------------------------------------------------- stages

def _nid(l, i):
    return (l - 14) * 3584 + i


def cmd_data():
    from transformers import AutoTokenizer
    from probe.atlas.corpus import ENGLISH_REPO, read_web_docs
    from probe.model import sample_problems
    from probe.weights import LOGS, snapshot_dir
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(snapshot_dir())
    rev = json.loads((ATLAS / "raw" / "revisions.json").read_text())[ENGLISH_REPO]
    web = []
    for doc in read_web_docs(ENGLISH_REPO, WEB_PATH, rev):
        ids = tok(doc, add_special_tokens=False).input_ids
        if len(ids) >= WEB_LEN:
            web.append(ids[:WEB_LEN])
            if len(web) == WEB_DOCS:
                break
    assert len(web) == WEB_DOCS, len(web)
    rows = [json.loads(l) for l in (LOGS / "practice" / "math_train.jsonl").read_text().split("\n") if l.strip()]
    phase4 = {r["id"] for r in sample_problems(32, 32)}
    math = [{k: r[k] for k in ("id", "problem", "answer", "level", "subject")}
            for r in pick_math(rows, phase4, MATH_N, MATH_SEED)]
    arms = distinct_arms(json.loads(ARMS.read_text())["arms"])
    nids = {_nid(l, i) for ns in arms.values() for l, i in ns}
    idx = tests_index(nids)
    missing = sorted(nids - set(idx))
    passages = []
    for arm, ns in arms.items():
        for l, i in ns:
            r = idx.get(_nid(l, i))
            if r is None:
                continue
            for kind in KINDS:
                for j, p in enumerate(r[kind]):
                    passages.append({"arm": arm, "nid": r["nid"], "kind": kind, "j": j,
                                     "ids": tok(p["text"], add_special_tokens=False).input_ids})
    passages = [p for p in passages if len(p["ids"]) >= 2]
    data = {"web": {"repo": ENGLISH_REPO, "revision": rev, "path": WEB_PATH, "ids": web},
            "math": math, "passages": passages, "missing_tests": missing}
    (OUT / "data.json").write_text(json.dumps(data))
    print(f"web {len(web)} docs; math {len(math)}; passages {len(passages)}; neurons without tests {len(missing)}")


def _load(cond):
    import torch
    from probe.model import load_model
    model, tok = load_model(edit="p50c" if cond == "p50c" else None)
    if cond not in ("base", "p50c"):
        arm, op = cond.rsplit("_", 1)
        neurons = json.loads(ARMS.read_text())["arms"][arm]
        with torch.no_grad():
            for l, i in neurons:
                model.model.layers[l].mlp.down_proj.weight[:, i] *= OPS[op]
    return model, tok


def _seq_nll(model, seqs):
    """Mean next-token loss (nats) of each sequence."""
    import torch
    out = [None] * len(seqs)
    with torch.no_grad():
        # logits are ~248k wide: 2,048 tokens per batch is ~1 GB in bf16, and the loss is taken one row at a time
        for b in length_batches(seqs, max_tokens=2048):
            x = torch.tensor([seqs[i] for i in b], device=model.device)
            logits = model(input_ids=x).logits
            for r, i in enumerate(b):
                out[i] = torch.nn.functional.cross_entropy(logits[r, :-1].float(), x[r, 1:]).item()
            del logits
    return out


def _math(model, tok, problems):
    import torch
    from probe.model import INSTRUCTION
    rows = []
    with torch.no_grad():
        for b in range(0, len(problems), 32):
            chunk = problems[b:b + 32]
            prompts = [tok.apply_chat_template([{"role": "user", "content": p["problem"] + "\n" + INSTRUCTION}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
                       for p in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            P = enc.input_ids.shape[1]
            g = model.generate(**enc, max_new_tokens=MATH_CAP, do_sample=False, temperature=None, top_p=None,
                               top_k=None, pad_token_id=tok.pad_token_id,
                               eos_token_id=model.generation_config.eos_token_id)
            eos = set(np.atleast_1d(model.generation_config.eos_token_id).tolist()) | {tok.pad_token_id}
            for p, row in zip(chunk, g[:, P:].tolist()):
                cut = next((i for i, t in enumerate(row) if t in eos), None)
                ids = row if cut is None else row[:cut]
                text = tok.decode(ids)
                rows.append({"id": p["id"], "n_tokens": len(ids), "hit_cap": cut is None,
                             "correct": plain_grade(text, p["answer"]), "text": text})
    return rows


def cmd_measure(cond):
    data = json.loads((OUT / "data.json").read_text())
    t0 = time.time()
    model, tok = _load(cond)
    web = _seq_nll(model, data["web"]["ids"])
    pas = _seq_nll(model, [p["ids"] for p in data["passages"]])
    math = _math(model, tok, data["math"])
    res = {"cond": cond, "web_nll": web, "passage_nll": pas, "math": math}
    (OUT / f"{cond}.json").write_text(json.dumps(res))
    print(f"{cond}: web {np.mean(web):.4f} nats; math {sum(r['correct'] for r in math)}/{len(math)} "
          f"(cap {sum(r['hit_cap'] for r in math)}); {time.time() - t0:.0f}s", flush=True)


def conditions():
    return arm_conditions(json.loads(ARMS.read_text())["arms"])


def cmd_all(status=None):
    import subprocess
    from probe.atlas.llm import _heartbeat
    from probe.atlas.status import Status
    status = status or Status(STATUS, plan=PLAN)
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "data.json").exists():
        status.stage("data", 0, 1, "stage")
        subprocess.run([sys.executable, "-m", "probe.side_effects", "data"], check=True)
    status.stage("data", 1, 1, "stage")
    conds = conditions()
    for c in conds:
        status.stage("measure", sum((OUT / f"{x}.json").exists() for x in conds), len(conds), "conditions")
        if (OUT / f"{c}.json").exists():
            continue
        status.note(f"measuring {c}")
        with _heartbeat(status):
            subprocess.run([sys.executable, "-m", "probe.side_effects", "measure", c], check=True)
        r = json.loads((OUT / f"{c}.json").read_text())
        status.latest({"name": c, "explanation": f"web {np.mean(r['web_nll']):.4f} nats; math "
                                                 f"{sum(m['correct'] for m in r['math'])}/{len(r['math'])}"})
    status.stage("measure", len(conds), len(conds), "conditions")
    status.note(None)
    status.stage("report", 0, 1, "stage")
    subprocess.run([sys.executable, "-m", "probe.side_effects", "report"], check=True)
    status.stage("report", 1, 1, "stage")


def cmd_report():
    data = json.loads((OUT / "data.json").read_text())
    pas = data["passages"]
    conds = [c for c in conditions() if (OUT / f"{c}.json").exists()]
    R = {c: json.loads((OUT / f"{c}.json").read_text()) for c in conds}
    base = R["base"]
    bweb, bpas = np.array(base["web_nll"]), np.array(base["passage_nll"])
    bmath = [m["correct"] for m in base["math"]]
    rep = {}
    for c in conds:
        r = R[c]
        web = np.array(r["web_nll"])
        math = [m["correct"] for m in r["math"]]
        s = {"web_nll": float(web.mean()), "math_correct": sum(math), "math_n": len(math),
             "math_hit_cap": sum(m["hit_cap"] for m in r["math"])}
        if c != "base":
            s["web_delta"] = float((web - bweb).mean())
            s["p_web"] = signflip_p(web - bweb)
            s["p_math"] = mcnemar_p(math, bmath)
            arm = c.rsplit("_", 1)[0]
            if arm in {p["arm"] for p in pas}:
                d = np.array(r["passage_nll"]) - bpas
                by = {k: d[[i for i, p in enumerate(pas) if p["arm"] == arm and p["kind"] == k]] for k in KINDS}
                s["jobs"] = {k: float(v.mean()) for k, v in by.items()}
                s["p_jobs_bm_vs_distant"] = perm_diff_p(by["blind_maximum"], by["distant"])
        rep[c] = s
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    for c, s in rep.items():
        line = f"{c:28s} web {s['web_nll']:.4f}"
        if c != "base":
            line += f" ({s['web_delta']:+.4f}, p {s['p_web']:.4f})"
        line += f" | math {s['math_correct']}/{s['math_n']} cap {s['math_hit_cap']}"
        if c != "base":
            line += f" (p {s['p_math']:.4f})"
        if "jobs" in s:
            j = s["jobs"]
            line += (f" | jobs bm {j['blind_maximum']:+.3f} nm {j['near_miss']:+.3f} dist {j['distant']:+.3f}"
                     f" (p {s['p_jobs_bm_vs_distant']:.4f})")
        print(line)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "all":
        from probe.atlas.status import Status
        st = Status(STATUS, plan=PLAN)
        st.started()
        try:
            cmd_all(status=st)
        finally:
            st.closed()
    else:
        {"data": cmd_data, "measure": cmd_measure, "report": cmd_report}[cmd](*args)

"""Activation sign of the wait-family neurons Opus edited (Khajavi replication, FINDINGS result 14).

L22.mlp.573 (amplified x4 in p10c, x2 in p50c) is outside the atlas layers, so its activation sign was never
measured. L16.mlp.998 (zeroed in p10c) is in the atlas, whose negative pole dominates; it is the control for
this method. On the base model, over the model's own reasoning (atlas `thinking` corpus), record each neuron's
activation (the input to down_proj) and its direct push on the wait-family logits:
    push(t) = act(t) * <(1 + w_norm) * down_proj[:, n], W_U[wait]>   (final RMSNorm's per-token scale is
    positive, so it doesn't change the sign and is left out). Reported overall and at the positions
    right before the model writes a wait-family token.

GPU shell:  nix-shell --run 'python checks/wait_neuron_sign.py [n_docs] [max_len]'
Writes results/14_wait_neuron_sign.json.
"""
import json
import sys

import numpy as np
import torch

from probe.model import load_model
from probe.weights import RESULTS

NEURONS = {"L22.mlp.573": (22, 573), "L16.mlp.998": (16, 998)}
WAIT_WORDS = ["Wait", " Wait", "wait", " wait", "WAIT", " WAIT"]
CTX = 8


def main(n_docs=200, max_len=2048):
    model, tok = load_model()
    model.eval()
    with np.load(RESULTS / "07_atlas" / "raw" / "thinking.npz") as z:
        ids, off = z["ids"], z["offsets"]
    encoded = [tok.encode(w, add_special_tokens=False) for w in WAIT_WORDS]
    wait_ids = sorted({e[0] for e in encoded if len(e) == 1})
    print("wait-family token ids:", wait_ids, [tok.decode([t]) for t in wait_ids])

    W_U = model.lm_head.weight.float()
    norm_w = 1 + model.model.norm.weight.float()
    cols, grabbed, hooks = {}, {}, []
    for name, (l, n) in NEURONS.items():
        down = model.model.layers[l].mlp.down_proj
        col = down.weight[:, n].float() * norm_w
        cols[name] = (W_U[wait_ids] @ col).mean().item()  # mean direct logit effect per unit activation
        hooks.append(down.register_forward_pre_hook(
            lambda m, inp, name=name, n=n: grabbed.__setitem__(name, inp[0][0, :, n].float().cpu().numpy())))

    acts = {k: [] for k in NEURONS}
    pre_wait = {k: [] for k in NEURONS}
    tops = {k: {"pos": [], "neg": []} for k in NEURONS}
    tokens = 0
    with torch.no_grad():
        for d in range(min(n_docs, len(off) - 1)):
            seq = ids[off[d]:off[d + 1]][:max_len].astype(np.int64)
            if len(seq) < 16:
                continue
            model(torch.from_numpy(seq)[None].cuda())
            tokens += len(seq)
            nxt = np.isin(seq[1:], wait_ids)  # position i predicts token i+1
            for k in NEURONS:
                a = grabbed[k]
                acts[k].append(a)
                pre_wait[k].append(a[:-1][nxt])
                for pole, idx in (("pos", int(a.argmax())), ("neg", int(a.argmin()))):
                    ctx = tok.decode(seq[max(0, idx - CTX):idx]) + "[[" + tok.decode(seq[idx:idx + 1]) + "]]" + \
                        tok.decode(seq[idx + 1:idx + 4])
                    tops[k][pole].append((float(a[idx]), ctx))
    for h in hooks:
        h.remove()

    out = {"n_docs": n_docs, "max_len": max_len, "tokens": tokens, "wait_ids": wait_ids, "neurons": {}}
    for k in NEURONS:
        a = np.concatenate(acts[k]); pw = np.concatenate(pre_wait[k]); e = cols[k]
        pos_x, neg_x = float(a.max()), float(a.min())
        r = {
            "wait_logit_per_unit_act": e,
            "pos_extreme": pos_x, "neg_extreme": neg_x,
            "dominant": "negative" if -neg_x > pos_x else "positive",
            "mean_act": float(a.mean()),
            "share_pos_over_30pct": float((a > 0.3 * pos_x).mean()),
            "share_neg_over_30pct": float((a < 0.3 * neg_x).mean()),
            "n_pre_wait": int(pw.size),
            "pre_wait_mean_act": float(pw.mean()) if pw.size else None,
            "pre_wait_share_negative": float((pw < 0).mean()) if pw.size else None,
            "pre_wait_mean_push": float(pw.mean() * e) if pw.size else None,
            "elsewhere_mean_push": float(a.mean() * e),
            "top_pos": sorted(tops[k]["pos"], reverse=True)[:8],
            "top_neg": sorted(tops[k]["neg"])[:8],
        }
        out["neurons"][k] = r
        print(f"\n{k}: wait-logit per unit act {e:+.4f} | extremes +{pos_x:.2f} / {neg_x:.2f} ({r['dominant']}) | "
              f"pre-wait n={r['n_pre_wait']} mean act {r['pre_wait_mean_act']:+.3f} "
              f"(neg {r['pre_wait_share_negative']:.0%}) push {r['pre_wait_mean_push']:+.4f} vs overall {r['elsewhere_mean_push']:+.4f}")
        for pole in ("top_pos", "top_neg"):
            for v, c in r[pole][:4]:
                print(f"   {pole} {v:+.2f}  {c!r}")
    (RESULTS / "14_wait_neuron_sign.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))

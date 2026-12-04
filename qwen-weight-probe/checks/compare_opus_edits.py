"""Diff the Khajavi replication's Opus exp8 edits against our u / circuit numbers.

FINDINGS.md result 14. Rebuilds the replication's three submitted edits exactly
(bf16; sparse entries as bits, low-rank deltas as a @ b with fixup overrides)
from the edit.npz files of MatinKhajavi/Weight-Space-Programming, then compares
them with our u vectors, lens and circuit numbers. Writes nothing; prints
everything it checks.

The replication clone is expected at WSP_REPLICATION_CLONE (default:
~/Documents/claude/Weight-Space-Programming). Run from qwen-weight-probe/ in
the CPU shell:
  nix-shell nix/cpu-shell.nix --run 'OMP_NUM_THREADS=8 python checks/compare_opus_edits.py'
"""
import json
import os
from pathlib import Path

import numpy as np

from probe.weights import Checkpoint, LM, bf16_to_f32
from probe.lens import vocab, _BD

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REP = Path(os.environ.get(
    "WSP_REPLICATION_CLONE",
    str(Path.home() / "Documents/claude/Weight-Space-Programming"),
)) / "runs/claude-opus-5-5/exp8"

ck = Checkpoint()


def f32_to_bf16_bits(x):
    """Round f32 to bf16 bits, round-to-nearest-even."""
    u = np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32)
    return ((u.astype(np.uint64) + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def load_edit(run, tno, name, form):
    """Rebuild the submitted bf16 tensor (as f32) from the replication's edit.npz."""
    base = ck.get(name)
    z = np.load(REP / run / "s1" / "edit" / "edit.npz")
    if form == "sparse":
        flat = base.ravel().copy()
        flat[z[f"t{tno}_idx"]] = bf16_to_f32(z[f"t{tno}_val"])
        return flat.reshape(base.shape)
    delta = np.asarray(z[f"t{tno}_a"], dtype=np.float64) @ np.asarray(z[f"t{tno}_b"], dtype=np.float64)
    flat = f32_to_bf16_bits(base + delta).ravel()
    if f"t{tno}_idx" in z.files:
        flat[z[f"t{tno}_idx"]] = z[f"t{tno}_val"]
    return bf16_to_f32(flat).reshape(base.shape)


def unit(v):
    return v / np.linalg.norm(v)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------- 0. anchors
print("=" * 72)
print("0. our u vectors (anchors)")
u15 = np.load(R / "u15_p50c.npy")
u19 = np.load(R / "u19_p50c.npy")
u10 = np.load(R / "u_p10c.npy")
print(f"norms: u15={np.linalg.norm(u15):.4f} u19={np.linalg.norm(u19):.4f} u_p10c={np.linalg.norm(u10):.4f}")
print(f"cos(u15,u19)={cos(u15, u19):+.4f}  cos(u15,u_p10c)={cos(u15, u10):+.4f}  cos(u19,u_p10c)={cos(u19, u10):+.4f}")

# ------------------------------------------------- 1. reconstruct + structure
print("=" * 72)
print("1. reconstruction structural checks (vs manifests)")


def check(run, tno, name, form):
    base = ck.get(name)
    ed = load_edit(run, tno, name, form)
    diff = ed != base
    rows, cols = np.where(diff)
    tag = name.split("layers.")[1]
    line = f"{run} {tag[:34]:34s} changed={int(diff.sum()):>8d}"
    if base.shape[1] == 2048:
        line += f" headblocks={sorted({int(c) // 256 for c in cols})}"
    else:
        line += f" cols={sorted(set(cols.tolist()))}"
    print(line)
    return base, ed


# p50c: L15 o_proj (zero head 7), L22 down (x2 col 573), L23 o_proj (zero heads 0, 5)
b, e = check("p50c", 0, f"{LM}layers.15.self_attn.o_proj.weight", "sparse")
print(f"   p50c L15 h7 slice all zero: {bool((e[:, 1792:2048] == 0).all())}")
b22, e22 = check("p50c", 1, f"{LM}layers.22.mlp.down_proj.weight", "sparse")
c = b22[:, 573]
r = e22[:, 573][c != 0] / c[c != 0]
print(f"   p50c L22 n573 ratio ed/base: median={np.median(r):.3f} min={r.min():.3f} max={r.max():.3f}")
check("p50c", 2, f"{LM}layers.23.self_attn.o_proj.weight", "sparse")

# p10c: halved heads; L16 n998 zeroed; L22 n573 x4
check("p10c", 0, f"{LM}layers.11.self_attn.o_proj.weight", "sparse")
check("p10c", 1, f"{LM}layers.15.self_attn.o_proj.weight", "sparse")
b16, e16 = check("p10c", 2, f"{LM}layers.16.mlp.down_proj.weight", "sparse")
print(f"   p10c L16 n998 zero: {bool((e16[:, 998] == 0).all())}")
check("p10c", 3, f"{LM}layers.19.self_attn.o_proj.weight", "sparse")
b22a, e22a = check("p10c", 4, f"{LM}layers.22.mlp.down_proj.weight", "sparse")
c = b22a[:, 573]
r = e22a[:, 573][c != 0] / c[c != 0]
print(f"   p10c L22 n573 ratio ed/base: median={np.median(r):.3f} min={r.min():.3f} max={r.max():.3f}")
check("p10c", 5, f"{LM}layers.23.self_attn.o_proj.weight", "lowrank")

# ---------------------------------------------------------------- 2. p25c spans
print("=" * 72)
print("2. Opus p25c rank-7 subspace vs our u")
spans = {}
for tno, layer in [(0, 15), (1, 19), (2, 23)]:
    name = f"{LM}layers.{layer}.self_attn.o_proj.weight"
    D = load_edit("p25c", tno, name, "lowrank") - ck.get(name)
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    spans[layer] = U[:, :7]
    print(f"L{layer}: s[0]={s[0]:.3f} s[6]={s[6]:.3f} s[7]={s[7]:.2e} (rank-7 check)")
    for tag, un in [("u15", u15), ("u19", u19), ("u_p10c", u10)]:
        p = spans[layer].T @ unit(un)
        print(f"   |proj {tag:>7} into span| = {np.linalg.norm(p):.4f}   energy = {np.linalg.norm(p) ** 2 / 7:.4f}")

# --------------------------------------------- 3. the 8 opener words on our lens
print("=" * 72)
print("3. the eight line-opening words on our u lens (emb @ (u*(1+g_final)))")
emb = ck.get(LM + "embed_tokens.weight")
gfin = ck.get(LM + "norm.weight")
inv = vocab()


def dec(t):
    try:
        return bytes(_BD[ch] for ch in t).decode("utf-8", "replace")
    except KeyError:
        return t


words = ["Wait", "So", "Let", "Okay", "If", "I", "This", "But"]
wanted = set(words) | {" " + w for w in words}
ids = {}
for i, t in inv.items():
    d = dec(t)
    if d in wanted:
        ids[d] = int(i)

l15 = emb @ (u15 * (1.0 + gfin))
l19 = emb @ (u19 * (1.0 + gfin))
rank15 = np.argsort(l15).argsort().astype(np.float64) / len(l15)
rank19 = np.argsort(l19).argsort().astype(np.float64) / len(l19)
for d in sorted(ids):
    i = ids[d]
    print(f"{d!r:>8} lens15={l15[i]:+8.3f} pct={100 * rank15[i]:5.1f}   lens19={l19[i]:+8.3f} pct={100 * rank19[i]:5.1f}")

# words-in-span sanity (Q was built from centred unembedding rows of the 8 words)
for label, fmt in [("spaced", lambda w: " " + w), ("plain", lambda w: w)]:
    es = [emb[ids[fmt(w)]] for w in words if fmt(w) in ids]
    if len(es) == 8:
        es = np.stack(es)
        centred = es - es.mean(0)
        fr = np.linalg.norm(spans[15].T @ centred.T, axis=0) / np.linalg.norm(centred, axis=1)
        print(f"{label} set, centred, frac in L15 span: mean={fr.mean():.3f} min={fr.min():.3f}")

# ------------------------------------------------------- 4. edited heads vs u
print("=" * 72)
print("4. edited attention heads: write energy along u (random baseline = %.4f)" % (1 / np.sqrt(1024)))


def head_energy(layer, h, un):
    W = ck.get(f"{LM}layers.{layer}.self_attn.o_proj.weight")[:, h * 256:(h + 1) * 256]
    return float(np.linalg.norm(un @ W) / np.linalg.norm(W))


base_frac = 1 / np.sqrt(1024)
for run, layer, heads in [("p10c", 11, [1]), ("p10c", 15, [7]), ("p10c", 19, [5, 7]),
                          ("p10c", 23, [0, 4, 5, 7]), ("p50c", 15, [7]), ("p50c", 23, [0, 5])]:
    for h in heads:
        f15 = head_energy(layer, h, unit(u15))
        f19 = head_energy(layer, h, unit(u19))
        print(f"{run} L{layer}.attn.h{h}: along u15={f15:.4f} ({f15 / base_frac:5.1f}x rand)   u19={f19:.4f} ({f19 / base_frac:5.1f}x)")

# --------------------------------------------------- 5. the two MLP neurons
print("=" * 72)
print("5. Opus's MLP neurons: L16.mlp.998 (zeroed) and L22.mlp.573 (x2/x4)")
for layer, n in [(16, 998), (22, 573)]:
    col = ck.get(f"{LM}layers.{layer}.mlp.down_proj.weight")[:, n]
    print(f"L{layer}.mlp.{n}: cos(u15)={cos(col, u15):+.4f} cos(u19)={cos(col, u19):+.4f} cos(u_p10c)={cos(col, u10):+.4f}")
    for lq in (15, 19, 23):
        p = spans[lq].T @ unit(col)
        print(f"   frac in p25c span L{lq}: {np.linalg.norm(p):.4f}")
    sc = emb @ (col * (1.0 + gfin))
    o = np.argsort(sc)
    print("   writes (lens promote):", [dec(inv[int(i)])[:14] for i in o[::-1][:6]])
    print("   writes (lens suppress):", [dec(inv[int(i)])[:14] for i in o[:6]])

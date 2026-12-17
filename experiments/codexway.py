"""Codex's two key ideas on top of OUR segmentation and OUR learned edge scores:
 1. group pieces into page-row bands by where text lines fall inside the piece,
 2. order each band with one global assignment (Hungarian), cut the cycle at its weakest link."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from shredlab.solver import Pieces, Params, upright_vector
from shredlab.truthmap import build_truth_map
from shredlab.learn import learned_scores, load_model
run, st = Path(sys.argv[1]), Path(sys.argv[2]); orient_mode = sys.argv[3]
frags = json.loads((run/"fragments.json").read_text()); inked = [f for f in frags if not f["blank"]]
tm = build_truth_map(run, frags, st); P = Pieces(run, inked); n = len(inked)
true_o = np.array([tm[f["id"]]["rot"]//180 if f["id"] in tm else 0 for f in inked])
U = upright_vector(P, Params(upright_model="models/edge_v2/upright_model.pt"))
o = true_o if orient_mode == "truth" else (U < 0).astype(int)
print(f"orientation ({orient_mode}) correct: {(o == true_o).mean():.3f}")

def lines(k):  # text-line centres inside the piece, in the chosen orientation
    im = P.piece_img(2*k + o[k]).mean(2)[:, 4:-4]        # ink = dark > 0.35; skip the dark cut edges
    prof = np.zeros(im.shape[0], bool); prof[4:-4] = (im[4:-4] > 0.35).sum(1) > 0
    ys = np.nonzero(prof)[0]
    if not len(ys): return []
    runs = np.split(ys, np.nonzero(np.diff(ys) > 10)[0] + 1)
    return [float(r.mean()) for r in runs if len(r) >= 6]
TOL = float(sys.argv[4]) if len(sys.argv) > 4 else 9
L = [lines(k) for k in range(n)]
tb = [(tm[f["id"]]["page"], tm[f["id"]]["row"]) if f["id"] in tm else None for f in inked]
# greedy clustering: biggest line sets seed bands; a piece joins the band whose lines it matches best
clusters = []
for k in sorted(range(n), key=lambda k: -len(L[k])):
    best, bs = None, 0
    for c in clusters:
        hit = sum(min(abs(y - z) for z in c["lines"]) < TOL for y in L[k])
        if L[k] and hit == len(L[k]) and hit > bs: best, bs = c, hit
    if best is None: clusters.append({"lines": list(L[k]), "m": [k]})
    else: best["m"].append(k)
# merge a band into a bigger one when every line of the smaller band is also a line of the bigger one
sub = lambda a, b: a and all(min(abs(y - z) for z in b) < TOL for y in a)
changed = True
while changed:
    changed = False
    clusters.sort(key=lambda c: -len(c["lines"]))
    for i in range(len(clusters) - 1, 0, -1):
        hosts = [c for c in clusters[:i] if sub(clusters[i]["lines"], c["lines"])]
        if len(hosts) == 1:   # merge only when unambiguous
            hosts[0]["m"] += clusters.pop(i)["m"]; changed = True; break
if 0: print(len(c["m"]), [round(y) for y in c["lines"]], Counter(tb[k][1] if tb[k] else None for k in c["m"]).most_common())
band_of = {k: i for i, c in enumerate(clusters) for k in c["m"]}

pure = sum(Counter(tb[k] for k in c["m"]).most_common(1)[0][1] for c in clusters)
print(f"bands found {len(clusters)} (true {len(set(tb))}); pieces in their band's majority row: {pure}/{n} = {pure/n:.3f}")

S = learned_scores(*load_model(Path("models/edge_v1/edge_model.pt")), P.imgs)
at = {(tm[f["id"]]["page"], tm[f["id"]]["row"], tm[f["id"]]["col"]): k for k, f in enumerate(inked) if f["id"] in tm}
truth_next = {}
for k, f in enumerate(inked):
    t = tm.get(f["id"])
    if t and (j := at.get((t["page"], t["row"], t["col"] + 1))) is not None: truth_next[k] = j
for label, groups in (("found bands", [c["m"] for c in clusters]),
                      ("true rows (oracle)", [[k for k in range(n) if tb[k] == b] for b in set(tb)])):
    got = 0; rows_exact = 0
    for g in groups:
        if len(g) < 2: continue
        nodes = [2*k + o[k] for k in g]
        C = -S[np.ix_(nodes, nodes)].astype(float); np.fill_diagonal(C, 1e6); C[~np.isfinite(C)] = 1e6
        a, b = linear_sum_assignment(C)
        nxt = {g[i]: g[j] for i, j in zip(a, b)}
        # cut each cycle at its weakest link (Codex's paths()); the weakest link is the row's end
        for i, j in zip(a, b):
            pass
        weakest = {}
        seen = set()
        for s in g:
            if s in seen: continue
            cyc = []; x = s
            while x not in seen: seen.add(x); cyc.append(x); x = nxt[x]
            w = max(cyc, key=lambda x: C[g.index(x), g.index(nxt[x])])
            weakest[w] = True
        pred = {x: nxt[x] for x in g if x not in weakest}
        got += sum(truth_next.get(x) == y for x, y in pred.items())
    print(f"{label:22s} right-neighbour pairs recovered: {got}/{len(truth_next)} = {got/len(truth_next):.3f}  (orientation {orient_mode})")

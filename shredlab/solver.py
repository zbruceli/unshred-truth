"""Stage 1: a free, classical (no API) shred solver.

Pipeline, following the best-practice report:
  1. Load the inked fragments (blank ones carry no evidence and are left unplaced).
  2. Left-right edge compatibility between every pair of fragments, in both orientations
     (a fragment may be upside down), with a small vertical shift search.
  3. Chains: greedy Kruskal merging of left-right joins, best-buddy pairs with a clear margin
     first. A chain is a horizontal run of one row band; orientation is fixed inside it.
  4. Blocks: chains are stacked into 2D blocks using top-bottom edges summed over every column
     they share, with a column-offset search and a collision check.
  5. Orientation vote per block (ink just above vs just below each text line's core), then
     each block becomes one predicted page.

Every join it asserts carries a confidence ("conf") and status "ai_unreviewed", so the scorer can
measure the precision of the joins it is sure about. Nothing here ever reads ground truth.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .imgutil import ensure_dir
from .reconstruct import fragment_is_blank
from .segment import segment

PAPER_MIN = 70 / 255  # brighter than this = paper (scanner background is ~25, ink is dark too)
INSET = 0.5           # sample this many px inside the fitted paper boundary
INK_MIN = 0.3         # darkness below this is paper tint or background blend, not ink
GRAD = 1.0            # extrapolate the edge signal across the cut gap by this many px


def _boundary(gray: np.ndarray, from_left: bool, search: int = 8) -> np.ndarray:
    """Per-row x of the paper boundary on one long side, as a robust straight-line fit.
    Rows where the edge is ink (dark, like the background) are outliers and are ignored."""
    h, w = gray.shape
    band = gray[:, :search] if from_left else gray[:, w - search:][:, ::-1]
    paper = band > PAPER_MIN
    has = paper.any(1)
    first = np.argmax(paper, 1).astype(np.float32)
    ys = np.nonzero(has)[0]
    xs = first[has]
    if len(ys) < 10:
        x = np.full(h, 1.0, np.float32)
    else:
        keep = np.ones(len(ys), bool)
        for _ in range(3):
            k, c = np.polyfit(ys[keep], xs[keep], 1)
            res = np.abs(xs - (k * ys + c))
            keep = res <= max(1.0, np.percentile(res, 70))
        x = (k * np.arange(h) + c).astype(np.float32)
    x = np.clip(x + INSET, 0, search - 1)
    return x if from_left else (w - 1 - x)


def _sample(img: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """img (h, w, C), xs (h,) fractional column per row -> (h, C) by linear interpolation."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    t = (xs - x0)[:, None]
    r = np.arange(h)
    return img[r, x0] * (1 - t) + img[r, x1] * t


def _edges(dark: np.ndarray) -> dict[str, np.ndarray]:
    """Ink signal at each of the four cut edges, read along the fitted paper boundary and
    extrapolated one step outward with the local gradient (the cut destroys a few px of paper,
    so the neighbour's first column lies a little beyond our last one). Left/right are (h, C)
    top to bottom; top/bottom are (w, C) left to right. Tuned on strip-6 true neighbours:
    top-1 rose from 26% to 43% versus sampling 1 px inside without extrapolation."""
    out = {}
    for name, img in (("lr", dark), ("tb", np.ascontiguousarray(np.transpose(dark, (1, 0, 2))))):
        gray = 1 - img.mean(2)
        for side, from_left in ((("left", "right") if name == "lr" else ("top", "bottom"))[0], True), \
                               ((("left", "right") if name == "lr" else ("top", "bottom"))[1], False):
            x = _boundary(gray, from_left)
            step = 1.0 if from_left else -1.0
            e1, e2 = _sample(img, x), _sample(img, x + step)
            out[side] = np.clip(e1 + GRAD * (e1 - e2) - INK_MIN, 0, None)
    return out


@dataclass
class Params:
    shift: int = 3                 # vertical shift search for left-right edges, px
    height_tol: int = 6            # pieces of a row share their height
    min_energy: float = 0.5        # below this the shared edge carries too little ink to judge
    lr_ratio_max: float = 0.92     # greedy mode: accept a join only if clearly better than the runner-up
    lr_d_max: float = 0.75         # never join worse than this
    lr_mode: str = "assign"        # "assign": global linear assignment of successors; "greedy": ratio-test Kruskal
    v_ratio_max: float = 0.95
    v_d_max: float = 0.75
    v_min_overlap: int = 2
    conf_table: list = field(default_factory=list)  # [(ratio_upper_bound, conf)], from calibration
    edge_model: str | None = None      # Stage 1b learned left-right model (edge_model.pt)
    edge_model_tb: str | None = None   # Stage 1b learned top-bottom model (edge_model_tb.pt)
    upright_model: str | None = None   # Stage 1b which-way-up classifier (upright_model.pt)
    orient_join_w: float = 0.5         # weight of left-right join asymmetry in the orientation vote
    v_p_min: float = 0.5               # learned stacking: both chain ends must give it at least this
    v_l_min: float = -3.0              # learned stacking: floor on one column's log-evidence
    rows_first: bool = False           # sort pieces into page-row bands by text-line positions first
    band_tol: float = 15.0             # rows first: a line matches a band line within this many px
    band_seed_u: float = 2.0           # rows first: |upright log-odds| needed to seed the bands
    band_link: bool = True             # rows first: link all chains of a band into one row
    band_link_p: float = 0.0           # rows first: link two chains only if the learned join probability reaches this
    page_width_px: int = 2480          # rows first: a band with more pieces than fit across a page mixes rows
    stack_gap_tol: float = 10.0        # rows first: lines must continue across a cut within this many px
    stack_e_min: float = 5.0           # rows first: below this top-bottom evidence, align rows at their left ends


def _dark(img: np.ndarray) -> np.ndarray:
    return 1.0 - img.astype(np.float32) / 255.0


def _blur1d(v: np.ndarray, axis: int) -> np.ndarray:
    k = np.array([0.25, 0.5, 0.25], np.float32)
    return np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), axis, v)


class Pieces:
    """Edge features for every inked fragment in both orientations. Node n = 2*i + o, o in {0, 1}
    where o = 1 means the fragment is turned 180 degrees."""

    def __init__(self, root: Path, frags: list[dict]):
        self.frags = frags
        self.scores: dict[str, np.ndarray] = {}   # learned all-pairs scores, if a model was used
        self.imgs = [_dark(np.asarray(Image.open(root / f["file"]).convert("RGB"))) for f in frags]
        self.h = np.array([im.shape[0] for im in self.imgs])
        self.w = np.array([im.shape[1] for im in self.imgs])
        L, W = int(self.h.max()), int(self.w.max())
        n = len(frags)
        C = 3
        self.R = np.zeros((2 * n, L, C), np.float32)
        self.Lf = np.zeros((2 * n, L, C), np.float32)
        self.T = np.zeros((2 * n, W, C), np.float32)
        self.B = np.zeros((2 * n, W, C), np.float32)
        for i, im in enumerate(self.imgs):
            h, w = im.shape[:2]
            e = _edges(im)
            left, right, top, bot = (_blur1d(e[k], 0) for k in ("left", "right", "top", "bottom"))
            self.R[2 * i, :h], self.Lf[2 * i, :h] = right, left
            self.R[2 * i + 1, :h], self.Lf[2 * i + 1, :h] = left[::-1], right[::-1]
            self.T[2 * i, :w], self.B[2 * i, :w] = top, bot
            self.T[2 * i + 1, :w], self.B[2 * i + 1, :w] = bot[::-1], top[::-1]

    def piece_img(self, n: int) -> np.ndarray:
        im = self.imgs[n // 2]
        return im[::-1, ::-1] if n % 2 else im


def _pair_matrix(A: np.ndarray, B: np.ndarray, shift: int, seg: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Dissimilarity D in [0, 2] and shared ink energy for every (a in A, b in B), edge a against
    edge b. The edge is split into segments of `seg` px and each segment finds its own best shift
    of b along the edge, because a small leftover deskew angle drifts the alignment along a long
    strip (several px over a 297 mm strip). A, B: (N, L, C)."""
    N, L, C = A.shape
    dots = np.zeros((N, N), np.float32)
    ens = np.zeros((N, N), np.float32)
    for y0 in range(0, L, seg):
        y1 = min(L, y0 + seg)
        a = A[:, y0:y1].reshape(N, -1)
        ea = (a * a).sum(1)
        bd = np.full((N, N), -np.inf, np.float32)
        be = np.zeros((N, N), np.float32)
        for s in range(-shift, shift + 1):
            lo, hi = max(0, y0 + s), min(L, y1 + s)
            Bs = np.zeros((N, y1 - y0, C), np.float32)
            Bs[:, lo - (y0 + s):hi - (y0 + s)] = B[:, lo:hi]
            b = Bs.reshape(N, -1)
            sc = 2 * (a @ b.T)
            better = sc > bd
            bd[better] = sc[better]
            be[better] = (ea[:, None] + (b * b).sum(1)[None, :])[better]
        dots += bd
        ens += be
    return (1 - dots / np.maximum(ens, 1e-6)).astype(np.float32), ens


class Chains:
    def __init__(self, n: int):
        self.chain_of = list(range(n))           # piece -> chain id
        self.chains = {i: [] for i in range(n)}  # chain id -> [(piece, orient)] left to right
        self.joins: list[dict] = []
        self.v_conf: dict = {}                    # judged stackings -> model confidence
        self.v_judged: dict = {}                  # {piece a, piece b} vertical pairs from judged stackings
        self.forced_status = "ai_judged"          # status of stackings passed in as forced
        self.band: np.ndarray | None = None       # rows first: band per piece
        self.band_lines: list = []                # rows first: text-line centres of each band

    def orient(self, i: int) -> int | None:
        for p, o in self.chains[self.chain_of[i]]:
            if p == i:
                return o
        return None

    def _flip(self, cid: int):
        self.chains[cid] = [(p, 1 - o) for p, o in reversed(self.chains[cid])]

    def try_join(self, i: int, oi: int, j: int, oj: int) -> bool:
        """Put (j, oj) directly right of (i, oi), flipping whole chains if needed."""
        ci, cj = self.chain_of[i], self.chain_of[j]
        if ci == cj:
            return False
        for cid, piece, want, side in ((ci, i, oi, "right"), (cj, j, oj, "left")):
            ch = self.chains[cid]
            if not ch:  # singleton never placed yet
                continue
            cur = self.orient(piece)
            if cur != want:
                end = ch[0][0] if side == "right" else ch[-1][0]
                if end != piece:
                    return False
            else:
                end = ch[-1][0] if side == "right" else ch[0][0]
                if end != piece:
                    return False
        for cid, piece, want in ((ci, i, oi), (cj, j, oj)):
            if not self.chains[cid]:
                self.chains[cid] = [(piece, want)]
            elif self.orient(piece) != want:
                self._flip(cid)
        self.chains[ci] = self.chains[ci] + self.chains[cj]
        for p, _ in self.chains[cj]:
            self.chain_of[p] = ci
        del self.chains[cj]
        return True


def _ratio_matrix(D: np.ndarray) -> np.ndarray:
    """D[n, m] divided by the best alternative for either side (row n or column m)."""
    srt_r = np.sort(D, 1)
    srt_c = np.sort(D, 0)
    best_r, second_r = srt_r[:, 0], srt_r[:, 1]
    best_c, second_c = srt_c[0], srt_c[1]
    alt_r = np.where(D <= best_r[:, None], second_r[:, None], best_r[:, None])
    alt_c = np.where(D <= best_c[None, :], second_c[None, :], best_c[None, :])
    return D / np.maximum(np.minimum(alt_r, alt_c), 1e-6)


def _conf(ratio: float, table: list) -> float:
    if not table:
        return round(float(max(0.0, 1.0 - ratio)), 4)
    for ub, c in table:
        if ratio <= ub:
            return c
    return 0.0


def _softmax(S: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(S, axis=axis, keepdims=True)
    e = np.exp(S - np.where(np.isfinite(m), m, 0))
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-30)


def learned_prob(model: str, P: Pieces, axis: str, length_tol: int | None,
                 mask: np.ndarray | None = None) -> np.ndarray:
    """Probability-like compatibility p[a, b] in [0, 1] from a learned edge model: the smaller of
    "b is a's best match among all b" and "a is b's best match among all a" (softmax at the
    trained temperature). A join is only likely if both sides agree, like a best-buddy test."""
    from .learn import learned_scores, load_model
    n2 = 2 * len(P.frags)
    S = learned_scores(*load_model(Path(model)), P.imgs, axis, scaled=True).astype(np.float64)
    P.scores[axis] = S.copy()  # kept for the orientation vote
    idx = np.arange(n2)
    S[idx[:, None] // 2 == idx[None, :] // 2] = -np.inf
    if length_tol is not None:
        ln = (P.h if axis == "lr" else P.w)[idx // 2]
        S[np.abs(ln[:, None] - ln[None, :]) > length_tol] = -np.inf
    if mask is not None:
        S[~mask] = -np.inf
    return np.minimum(_softmax(S, 1), _softmax(S, 0)).astype(np.float32)


def _line_centres(im: np.ndarray) -> list[float]:
    """Centres of the text lines crossing a piece (dark image, as oriented), skipping the dark
    cut edges. Runs closer than 10 px are one line; runs under 6 px are specks."""
    g = im.mean(2)[:, 4:-4]
    prof = np.zeros(g.shape[0], bool)
    prof[4:-4] = (g[4:-4] > 0.35).sum(1) > 0
    ys = np.nonzero(prof)[0]
    if not len(ys):
        return []
    return [float(r.mean()) for r in np.split(ys, np.nonzero(np.diff(ys) > 10)[0] + 1) if len(r) >= 6]


def line_bands(P: Pieces, prm: Params, log: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows first (the method the Codex agent used): a 40 mm piece crosses several text lines, and
    each row of a page has its own pattern of line positions, so pieces can be put in their page
    row before any edge is matched. Returns (band per piece, -1 = no lines; orientation per piece).
    Bands are seeded by pieces whose way up the classifier is sure of; the rest pick the
    orientation and band their lines fit. A band whose lines all lie on one bigger band's lines is
    merged into it when that is the only such band."""
    n = len(P.frags)
    U = upright_vector(P, prm)
    o = (U < 0).astype(int) if U is not None else np.zeros(n, int)
    Ls = [[_line_centres(P.piece_img(2 * k + f)) for f in (0, 1)] for k in range(n)]
    tol = prm.band_tol

    def fits(a, b):
        return bool(a) and all(min(abs(y - z) for z in b) < tol for y in a)

    clusters: list[dict] = []
    seeds = [k for k in range(n) if Ls[k][o[k]] and (U is None or abs(U[k]) >= prm.band_seed_u)]
    for k in sorted(seeds, key=lambda k: -len(Ls[k][o[k]])):
        hosts = [c for c in clusters if fits(Ls[k][o[k]], c["lines"])]
        if hosts:
            max(hosts, key=lambda c: len(c["m"]))["m"].append(k)
        else:
            clusters.append({"lines": list(Ls[k][o[k]]), "m": [k]})
    changed = True
    while changed:
        changed = False
        clusters.sort(key=lambda c: -len(c["lines"]))
        for i in range(len(clusters) - 1, 0, -1):
            hosts = [c for c in clusters[:i] if fits(clusters[i]["lines"], c["lines"])]
            if len(hosts) == 1:
                hosts[0]["m"] += clusters.pop(i)["m"]
                changed = True
                break
    seeded = set(seeds)
    for k in range(n):
        if k in seeded or not (Ls[k][0] or Ls[k][1]):
            continue
        opts = [(len(c["m"]), f == o[k], f, ci) for ci, c in enumerate(clusters) for f in (0, 1)
                if fits(Ls[k][f], c["lines"])]
        if opts:
            _, _, f, ci = max(opts)
            o[k] = f
            clusters[ci]["m"].append(k)
        else:
            clusters.append({"lines": list(Ls[k][o[k]]), "m": [k]})
    band = np.full(n, -1)
    for ci, c in enumerate(clusters):
        band[c["m"]] = ci
    P.scores["band_lines"] = [sorted(c["lines"]) for c in clusters]
    log["bands"] = len(clusters)
    log["band_sizes"] = sorted((len(c["m"]) for c in clusters), reverse=True)
    log["unbanded"] = int((band < 0).sum())
    return band, o


def _band_mask(band: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Allowed left-right node pairs: both pieces in their chosen orientation and in the same
    band (a piece with no text lines may join any band)."""
    nodes = np.arange(2 * len(band))
    ok = nodes % 2 == o[nodes // 2]
    b = band[nodes // 2]
    same = (b[:, None] == b[None, :]) | (b[:, None] < 0) | (b[None, :] < 0)
    return same & ok[:, None] & ok[None, :]


def _link_band(P: Pieces, ch: Chains, band: np.ndarray, S: np.ndarray, mask: np.ndarray, log: dict,
               pj: np.ndarray | None = None, p_min: float = 0.0):
    """Rows first: a band is one page row, so join its chains end to end, best raw edge score
    first, until one chain is left. These joins are guesses and carry a low confidence. A band
    with more pieces than fit across a page holds rows of several pages and is left alone."""
    added, skipped = 0, 0
    cap = int(prm_page_cols(P))
    for b in sorted(set(band.tolist()) - {-1}):
        members = set(np.nonzero(band == b)[0].tolist())
        if len(members) > cap:
            skipped += 1
            continue
        while True:
            cids = {ch.chain_of[i] for i in members}
            if len(cids) < 2:
                break
            ends = []
            for cid in cids:
                c = ch.chains[cid]
                ends.append((2 * c[-1][0] + c[-1][1], 2 * c[0][0] + c[0][1]))  # (right node, left node)
            best = None
            for ra, _ in ends:
                for _, lb in ends:
                    if pj is not None and pj[ra, lb] < p_min:
                        continue
                    if ch.chain_of[ra // 2] != ch.chain_of[lb // 2] and mask[ra, lb] and np.isfinite(S[ra, lb]):
                        if best is None or S[ra, lb] > best[0]:
                            best = (S[ra, lb], ra, lb)
            if best is None or not ch.try_join(best[1] // 2, best[1] % 2, best[2] // 2, best[2] % 2):
                break
            ch.joins.append({"a": int(best[1] // 2), "b": int(best[2] // 2), "ratio": 1.0, "D": 1.0,
                             "p": None, "conf": 0.05, "linked": True})
            added += 1
    log["band_links"] = added
    log["bands_too_wide"] = skipped


def prm_page_cols(P: Pieces) -> float:
    return P.scores.get("page_cols", 52)


def row_stackings(P: Pieces, ch: Chains, prm: Params, log: dict) -> list:
    """Rows first: stack whole rows. Typed lines are evenly spaced down a page, so across a true
    cut the last line of the upper row and the first line of the lower row are a whole number of
    line pitches apart. That gate removes most wrong pairs even where the cut runs through blank
    space and the top-bottom edges carry no ink. Among the pairs that pass, the strongest
    top-bottom evidence wins; with weak evidence the two rows are aligned at their left ends
    (left-aligned text starts every row at the margin). Returns forced stackings for build_blocks."""
    lines = P.scores.get("band_lines", [])
    if ch.band is None or not lines:
        return []
    chains = [c for c in ch.chains.values() if c]
    nodes = [np.array([2 * p + o for p, o in c]) for c in chains]
    def band_pitch(l):
        d = np.diff(l)
        d = d[d > 30]
        return float(np.median(d[d < 1.5 * d.min()])) if len(d) else None
    pitches = [band_pitch(l) for l in lines]
    H = float(np.median(P.h)) + 2.0                       # a row's height on the page: piece + blade loss
    rows = []                                             # (chain index, flip to band orientation, band)
    for ci, c in enumerate(chains):
        bs = [int(ch.band[p]) for p, _ in c if ch.band[p] >= 0]
        if len(c) < 2 or not bs:
            continue
        b = max(set(bs), key=bs.count)
        p0, o0 = c[0]
        orient = P.scores["band_orient"][p0]
        rows.append((ci, int(o0 != orient), b))
    lv = None
    if prm.edge_model_tb:
        pv = learned_prob(prm.edge_model_tb, P, "tb", None)
        lv = np.clip(np.log(np.maximum(pv, 1e-12) * pv.shape[0]), prm.v_l_min, None)

    def var(c, f):
        return nodes[c] if not f else (nodes[c][::-1] ^ 1)
    cands = []
    for i, fi, bi in rows:
        for j, fj, bj in rows:
            if i == j or bi == bj or not lines[bi] or not lines[bj]:
                continue
            pa, pb = pitches[bi], pitches[bj]
            if pa is None and pb is None:
                continue
            pitch = pa if pb is None else pb if pa is None else min(pa, pb)
            if pa is not None and pb is not None:         # a band of spaced-out lines may show 2 pitches
                r = max(pa, pb) / pitch
                if abs(r - round(r)) * pitch > prm.stack_gap_tol:
                    continue                              # different line spacing: not one page
            gap = (H - lines[bi][-1]) + lines[bj][0]
            m = max(1, round(gap / pitch))
            if abs(gap - m * pitch) > prm.stack_gap_tol or m > 3:
                continue
            top, bot = var(i, fi), var(j, fj)
            best_e, best_k = 0.0, 0
            if lv is not None:
                M = lv[np.ix_(top, bot)]
                for k in range(-(len(bot) - 1), len(top)):
                    if min(len(top), len(bot) + k) - max(0, k) < prm.v_min_overlap:
                        continue
                    e = float(np.trace(M, offset=-k))
                    if e > best_e:
                        best_e, best_k = e, k
            k = best_k if best_e >= prm.stack_e_min else 0
            cands.append((best_e, abs(gap - m * pitch), i, fi, j, fj, k))
    cands.sort(key=lambda c: (-c[0], c[1]))
    above, below, forced = set(), set(), []
    root = {i: i for i, _, _ in rows}

    def find(x):
        while root[x] != x:
            x = root[x]
        return x
    for e, _, i, fi, j, fj, k in cands:
        if i in below or j in above or find(i) == find(j):
            continue
        below.add(i)
        above.add(j)
        root[find(j)] = find(i)
        forced.append((0.5 if e >= prm.stack_e_min else 0.05, i, fi, j, fj, k))
    log["row_pitch"] = round(float(np.median([p for p in pitches if p] or [0])), 1)
    log["row_stack_candidates"] = len(cands)
    log["row_stackings"] = len(forced)
    return forced


def build_chains(P: Pieces, prm: Params, log: dict) -> Chains:
    n = len(P.frags)
    idx = np.arange(2 * n)
    mask = None
    if prm.rows_first:
        band, orient = line_bands(P, prm, log)
        mask = _band_mask(band, orient)
        P.scores["band_orient"] = orient
        P.scores["page_cols"] = prm.page_width_px / (float(np.median(P.w)) + 2.0)
    if prm.edge_model:
        D = 1 - learned_prob(prm.edge_model, P, "lr", prm.height_tol, mask)
        D[D >= 1] = np.inf
    else:
        D, E = _pair_matrix(P.R, P.Lf, prm.shift)
        D[idx[:, None] // 2 == idx[None, :] // 2] = np.inf        # a piece never joins itself
        hh = P.h[idx // 2]
        D[np.abs(hh[:, None] - hh[None, :]) > prm.height_tol] = np.inf
        D[E < prm.min_energy] = np.inf
        if mask is not None:
            D[~mask] = np.inf
    R = _ratio_matrix(D)
    if prm.lr_mode == "assign":
        # Every right edge picks at most one left edge, globally: a linear assignment where
        # "no neighbour" costs lr_d_max. Chosen pairs are then joined cheapest first, and
        # try_join rejects any that would contradict an earlier one (orientation, cycles).
        from scipy.optimize import linear_sum_assignment
        N2 = 2 * n
        big = 10.0
        C = np.full((2 * N2, 2 * N2), big, np.float32)
        C[:N2, :N2] = np.where(np.isfinite(D), D, big)
        C[:N2, N2:] = np.where(np.eye(N2, dtype=bool), prm.lr_d_max, big)
        C[N2:, :N2] = np.where(np.eye(N2, dtype=bool), prm.lr_d_max, big)
        C[N2:, N2:] = 0.0
        rr, cc = linear_sum_assignment(C)
        sel = (rr < N2) & (cc < N2) & (C[rr, cc] < prm.lr_d_max)
        sel &= R[np.minimum(rr, N2 - 1), np.minimum(cc, N2 - 1)] < prm.lr_ratio_max  # edges at a line's end have no true partner
        cand = np.stack([rr[sel], cc[sel]], 1)
        order = np.argsort(D[cand[:, 0], cand[:, 1]], kind="stable")
    else:
        cand = np.argwhere((D < prm.lr_d_max) & (R < prm.lr_ratio_max))
        order = np.argsort(R[cand[:, 0], cand[:, 1]], kind="stable")
    ch = Chains(n)
    if prm.rows_first:
        ch.band = band
    for k in order:
        a, b = cand[k]
        if ch.try_join(a // 2, a % 2, b // 2, b % 2):
            ch.joins.append({"a": int(a // 2), "b": int(b // 2), "ratio": float(R[a, b]), "D": float(D[a, b]),
                             "p": float(1 - D[a, b]) if prm.edge_model else None})
    for i in range(n):  # unjoined pieces become one-piece chains
        if not ch.chains.get(ch.chain_of[i]):
            ch.chains[ch.chain_of[i]] = [(i, int(orient[i]) if prm.rows_first else 0)]
    if prm.rows_first and prm.band_link:
        if prm.edge_model:
            S = P.scores["lr"].astype(np.float64)
        else:
            S = -_pair_matrix(P.R, P.Lf, prm.shift)[0].astype(np.float64)
        S = S.copy()
        S[idx[:, None] // 2 == idx[None, :] // 2] = -np.inf
        hh = P.h[idx // 2]
        S[np.abs(hh[:, None] - hh[None, :]) > prm.height_tol] = -np.inf
        pj = np.where(np.isfinite(D), 1 - D, 0.0) if prm.edge_model else None
        _link_band(P, ch, band, S, mask, log, pj, prm.band_link_p)
    log["lr_candidates"] = int(len(cand))
    log["lr_joins"] = len(ch.joins)
    log["chains"] = len(ch.chains)
    return ch


class Block:
    def __init__(self, cells: dict[tuple[int, int], int]):
        self.cells = cells  # (row, col) -> node (2*piece + orient)

    def flipped(self) -> "Block":
        rs = [r for r, _ in self.cells]
        cs = [c for _, c in self.cells]
        R, C = max(rs) + min(rs), max(cs) + min(cs)
        return Block({(R - r, C - c): n ^ 1 for (r, c), n in self.cells.items()})


def build_blocks(P: Pieces, ch: Chains, prm: Params, log: dict, forced: list | None = None) -> list[Block]:
    """forced: judged stackings [(conf, i, fi, j, fj, k)] over the chain list below, merged first
    (most confident first); their vertical joins are recorded in ch.v_judged with that confidence."""
    """Stack chains into 2D blocks: greedy over chain pairs, best vertical match first."""
    chains = [c for c in ch.chains.values() if c]
    nodes = [np.array([2 * p + o for p, o in c]) for c in chains]
    nC = len(chains)

    def var(c: int, f: int) -> np.ndarray:  # chain c as given (f=0) or turned 180 degrees (f=1)
        return nodes[c] if not f else (nodes[c][::-1] ^ 1)

    # Every way two chains can stack: chain i (as given or turned) above chain j (either way), at
    # column offset k. Turning the whole pair gives the same arrangement with j above, so i < j
    # with all four flips covers everything. (Before the fix only i as given was tried on top,
    # which missed every true pair whose upper chain happened to be stored upside down.)
    pairs = [(i, fi, j, fj) for i in range(nC) for j in range(i + 1, nC) for fi in (0, 1) for fj in (0, 1)]
    cands = []  # [sort key (lower = better), chain above, its flip, chain below, its flip, column offset]
    if prm.edge_model_tb:
        # Learned: per shared column, log-evidence l = log(p * n) (0 = no better than chance,
        # e.g. a blank edge; clipped below so one smudge cannot veto a whole row). A stacking's
        # evidence is the sum over its shared columns. Each chain end (top or bottom) then picks
        # among all stackings that use it, plus "nothing fits" at evidence 0, by softmax; a
        # stacking is kept only if both chain ends agree on it (p = the smaller of the two).
        pv = learned_prob(prm.edge_model_tb, P, "tb", None)
        lv = np.clip(np.log(np.maximum(pv, 1e-12) * pv.shape[0]), prm.v_l_min, None)
        evid = []
        for i, fi, j, fj in pairs:
            top, bot = var(i, fi), var(j, fj)
            M = lv[np.ix_(top, bot)]
            for k in range(-(len(bot) - 1), len(top)):
                ov = min(len(top), len(bot) + k) - max(0, k)
                if ov < prm.v_min_overlap:
                    continue
                e = float(np.trace(M, offset=-k))
                if e > 0:
                    evid.append((e, i, fi, j, fj, k))
        ends: dict[tuple[int, int], list[float]] = {}
        for e, i, fi, j, fj, k in evid:   # end ids: (chain, 0 = bottom of the as-given chain, 1 = top)
            ends.setdefault((i, fi), []).append(e)
            ends.setdefault((j, 1 - fj), []).append(e)
        lse = {key: float(np.logaddexp.reduce(np.array(v + [0.0]))) for key, v in ends.items()}
        for e, i, fi, j, fj, k in evid:
            pc = float(np.exp(e - max(lse[(i, fi)], lse[(j, 1 - fj)])))
            if pc >= prm.v_p_min:
                cands.append([-pc, i, fi, j, fj, k])
    else:
        VD, VE = _pair_matrix(P.B, P.T, 2)   # VD[n, m]: n directly above m
        VDOT = (1 - VD) * VE / 2             # recover dot from D and energy
        raw = []
        for i, fi, j, fj in pairs:
            top, bot = var(i, fi), var(j, fj)
            dot, en = VDOT[np.ix_(top, bot)], VE[np.ix_(top, bot)]
            for k in range(-(len(bot) - 1), len(top)):
                ov = min(len(top), len(bot) + k) - max(0, k)
                d, e = np.trace(dot, offset=-k), np.trace(en, offset=-k)
                if ov < prm.v_min_overlap or e < prm.min_energy * ov * 0.5:
                    continue
                D = float(1 - 2 * d / e)
                if D < prm.v_d_max:
                    raw.append([D, i, fi, j, fj, k])
        # ratio test per chain end: compare with the best alternative for either end
        best: dict[tuple[int, int], list[float]] = {}
        for D, i, fi, j, fj, k in raw:
            best.setdefault((i, fi), []).append(D)
            best.setdefault((j, 1 - fj), []).append(D)
        b2 = {key: sorted(v)[:2] for key, v in best.items()}

        def alt(lst, d):
            if len(lst) < 2:
                return 1.0
            return lst[1] if d <= lst[0] else lst[0]
        for D, i, fi, j, fj, k in raw:
            ratio = D / max(1e-6, min(alt(b2[(i, fi)], D), alt(b2[(j, 1 - fj)], D)))
            if ratio < prm.v_ratio_max:
                cands.append([ratio, i, fi, j, fj, k])
    cands.sort(key=lambda c: c[0])
    forced_set = set()
    if forced:
        for conf, i, fi, j, fj, k in sorted(forced, key=lambda f: -f[0]):
            forced_set.add((i, fi, j, fj, k))
            ch.v_conf[(i, fi, j, fj, k)] = conf
        cands = [[-np.inf, i, fi, j, fj, k] for conf, i, fi, j, fj, k in sorted(forced, key=lambda f: -f[0])] + cands

    block_of = list(range(nC))
    blocks = {i: Block({(0, c): int(n) for c, n in enumerate(nodes[i])}) for i in range(nC)}
    merges = 0
    for _, i, fi, j, fj, k in cands:
        bi, bj = block_of[i], block_of[j]
        if bi == bj:
            continue
        top, bot = var(i, fi), var(j, fj)
        c_star = max(0, -k)
        top_n, bot_n = int(top[c_star + k]), int(bot[c_star])
        pos_i = {n: rc for rc, n in blocks[bi].cells.items()}
        if top_n in pos_i:                      # block holds the upper chain as placed here
            r, c = pos_i[top_n]
            target, tpos = bot_n, (r + 1, c)
        else:                                   # block holds it turned 180 degrees
            r, c = pos_i[top_n ^ 1]
            target, tpos = bot_n ^ 1, (r - 1, c)
        Bj = blocks[bj]
        pos_j = {n: rc for rc, n in Bj.cells.items()}
        if target not in pos_j:
            Bj = Bj.flipped()
            pos_j = {n: rc for rc, n in Bj.cells.items()}
        r0, c0 = pos_j[target]
        dr, dc = tpos[0] - r0, tpos[1] - c0
        moved = {(r + dr, c + dc): n for (r, c), n in Bj.cells.items()}
        if any(rc in blocks[bi].cells for rc in moved):
            continue
        blocks[bi].cells.update(moved)
        if (i, fi, j, fj, k) in forced_set:
            conf = ch.v_conf[(i, fi, j, fj, k)]
            for cc in range(max(0, -k), min(len(bot), len(top) - k)):
                ch.v_judged[frozenset((int(top[cc + k]) // 2, int(bot[cc]) // 2))] = conf
        for x in range(nC):
            if block_of[x] == bj:
                block_of[x] = bi
        del blocks[bj]
        merges += 1
    log["v_merges"] = merges
    log["v_candidates"] = len(cands)
    log["blocks"] = len(blocks)
    return list(blocks.values())


def upright_score(P: Pieces, block: Block) -> float:
    """> 0 if text in the block looks upright: Latin script has more ink just above a line's
    core (ascenders, capitals) than just below it (descenders)."""
    rows: dict[int, list[np.ndarray]] = {}
    for (r, _), n in block.cells.items():
        im = P.piece_img(n)
        if min(im.shape[:2]) > 12:
            im = im[4:-4, 4:-4]  # borders carry scanner-background bleed
        rows.setdefault(r, []).append((im.mean(2) > INK_MIN).mean(1))
    total = 0.0
    for profs in rows.values():
        L = min(len(p) for p in profs)
        prof = np.mean([p[:L] for p in profs], 0)
        prof = np.convolve(prof, np.ones(3) / 3, mode="same")
        if prof.max() < 0.05:
            continue
        core = prof > 0.55 * np.percentile(prof, 97)
        y = 0
        while y < L:
            if core[y]:
                y1 = y
                while y1 < L and core[y1]:
                    y1 += 1
                h = y1 - y
                if h >= 4:
                    m = max(2, int(0.7 * h))
                    if y - m >= 0 and y1 + m <= L:
                        above, below = prof[y - m:y].sum(), prof[y1:y1 + m].sum()
                        total += (above - below) / (above + below + 1e-6)
                y = y1
            else:
                y += 1
    return total


def learned_upright(P: Pieces, block: "Block", U: np.ndarray | None, w_join: float) -> float:
    """> 0 if the block looks upright, from learned evidence only: the which-way-up classifier on
    every piece, plus each left-right join's asymmetry (the edge model was trained on upright
    pairs, so a correct pair scores higher upright than turned)."""
    total = 0.0
    if U is not None:
        total += sum(U[n // 2] * (1 - 2 * (n % 2)) for n in block.cells.values())
    S = P.scores.get("lr")
    if S is not None and w_join:
        for (r, c), n in block.cells.items():
            m = block.cells.get((r, c + 1))
            if m is not None and np.isfinite(S[n, m]) and np.isfinite(S[m ^ 1, n ^ 1]):
                total += w_join * float(S[n, m] - S[m ^ 1, n ^ 1])
    return total


def solve(scans: list[Path], out: Path, prm: Params | None = None) -> dict:
    prm = prm or Params()
    root = ensure_dir(out)
    t0 = time.time()
    frags = segment(scans, root)
    for f in frags:
        f["blank"] = fragment_is_blank(root / f["file"])
    (root / "fragments.json").write_text(json.dumps(frags, indent=1))
    inked = [f for f in frags if not f["blank"]]
    log: dict = {"n_fragments": len(frags), "n_inked": len(inked)}
    P = Pieces(root, inked)
    ch = build_chains(P, prm, log)
    return finish(P, ch, prm, frags, inked, root, log, t0)


def upright_vector(P: Pieces, prm: Params) -> np.ndarray | None:
    """Per piece: > 0 if the piece as segmented is upright (antisymmetric classifier log-odds)."""
    if not prm.upright_model:
        return None
    if "upright" not in P.scores:
        from .learn import upright_logits
        P.scores["upright"] = (upright_logits(Path(prm.upright_model), P.imgs)
                               - upright_logits(Path(prm.upright_model), [im[::-1, ::-1] for im in P.imgs])) / 2
    return P.scores["upright"]


def finish(P: Pieces, ch: Chains, prm: Params, frags: list[dict], inked: list[dict], root: Path, log: dict,
           t0: float, mode: str = "solver", client: str = "ClassicalSolver", usage: dict | None = None,
           extra: dict | None = None, forced: list | None = None) -> dict:
    """Chains -> blocks -> orientation -> layout_final.json + run_summary.json. Each left-right join
    keeps its own confidence and status (a model-judged join is "ai_judged")."""
    if prm.rows_first and forced is None and prm.band_link:
        forced = row_stackings(P, ch, prm, log)
        ch.forced_status = "ai_unreviewed"
    blocks = build_blocks(P, ch, prm, log, forced)
    pages, joins, unplaced = [], [], []
    lr_conf, lr_status = {}, {}
    for j in ch.joins:
        c = j.get("conf")
        if c is None:
            c = round(j["p"], 4) if j.get("p") is not None else _conf(j["ratio"], prm.conf_table)
        for key in ((j["a"], j["b"]), (j["b"], j["a"])):
            lr_conf[key], lr_status[key] = c, j.get("status", "ai_unreviewed")
    U = upright_vector(P, prm)
    learned = U is not None or "lr" in P.scores
    blocks.sort(key=lambda b: -len(b.cells))
    for bi, b in enumerate(blocks):
        if len(b.cells) == 1:
            unplaced += [inked[n // 2]["id"] for n in b.cells.values()]
            continue
        up = learned_upright(P, b, U, prm.orient_join_w) if learned else upright_score(P, b)
        if up < 0:
            b = b.flipped()
        r0 = min(r for r, _ in b.cells)
        c0 = min(c for _, c in b.cells)
        cells = {(r - r0, c - c0): n for (r, c), n in b.cells.items()}
        pid = f"S{bi:02d}"
        pages.append({"page_id": pid, "description": f"solver block {bi}",
                      "rows": max(r for r, _ in cells) + 1, "cols": max(c for _, c in cells) + 1,
                      "placements": [{"id": inked[n // 2]["id"], "row": r, "col": c, "rot": 180 * (n % 2)}
                                     for (r, c), n in sorted(cells.items())]})
        for (r, c), n in cells.items():
            for d, (dr, dc) in (("right", (0, 1)), ("down", (1, 0))):
                m = cells.get((r + dr, c + dc))
                if m is None:
                    continue
                a, bb = n // 2, m // 2
                if d == "right":
                    conf, st = lr_conf.get((a, bb), 0.0), lr_status.get((a, bb), "ai_unreviewed")
                elif frozenset((a, bb)) in ch.v_judged:
                    conf, st = ch.v_judged[frozenset((a, bb))], ch.forced_status
                else:
                    conf, st = 0.0, "ai_unreviewed"
                joins.append({"a": inked[a]["id"], "b": inked[bb]["id"], "dir": d, "conf": conf, "status": st})
    unplaced += [f["id"] for f in frags if f["blank"]]
    layout = {"pages": pages, "unplaced": unplaced, "joins": joins, "notes": json.dumps(log)}
    (root / "layout_final.json").write_text(json.dumps(layout, indent=1))
    summary = {"mode": mode, "client": client, "n_fragments": len(frags), "n_sent": len(inked),
               "n_blank_skipped": len(frags) - len(inked), "issues": {}, "solver_log": log,
               "params": {k: v for k, v in prm.__dict__.items()},
               "usage": usage or {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
               "wall_seconds": round(time.time() - t0, 1), **(extra or {})}
    (root / "run_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def edge_eval(run: Path, shred_truth: Path, model: Path | None = None) -> dict:
    """How often each fragment's true right-hand neighbour gets the best left-right score.
    Ground truth is used only to grade the scorer. The noise test in RESULTS.md shows assembly
    needs roughly 90% top-1 before placement improves, so this is the gate for any new scorer."""
    from .truthmap import build_truth_map
    frags = json.loads((run / "fragments.json").read_text())
    inked = [f for f in frags if not f["blank"]]
    tm = build_truth_map(run, frags, shred_truth)
    P = Pieces(run, inked)
    n = len(inked)
    if model is None:
        D, _ = _pair_matrix(P.R, P.Lf, Params().shift)
    else:
        from .learn import learned_scores, load_model
        D = -learned_scores(*load_model(model), P.imgs)
    idx = np.arange(2 * n)
    D[idx[:, None] // 2 == idx[None, :] // 2] = np.inf
    hh = P.h[idx // 2]
    D[np.abs(hh[:, None] - hh[None, :]) > Params().height_tol] = np.inf
    at = {(tm[f["id"]]["page"], tm[f["id"]]["row"], tm[f["id"]]["col"]): k for k, f in enumerate(inked) if f["id"] in tm}
    o = [0 if tm.get(f["id"], {}).get("rot", 0) == 0 else 1 for f in inked]
    ranks = []
    for k, f in enumerate(inked):
        t = tm.get(f["id"])
        j = at.get((t["page"], t["row"], t["col"] + 1)) if t else None
        if j is None:
            continue
        a, b = 2 * k + o[k], 2 * j + o[j]
        ranks.append(int((D[a] < D[a, b]).sum()))
    r = np.array(ranks)
    return {"true_pairs": len(r), "top1": round(float((r == 0).mean()), 3),
            "top5": round(float((r < 5).mean()), 3), "median_rank": float(np.median(r)), "candidates": 2 * n - 2}

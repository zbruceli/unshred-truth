"""Stage 1b: a learned edge-compatibility model (free, local; needs the `learn` extra: torch).

Each cut edge is read as a strip of K columns going inward from the fitted paper boundary, so the
model sees the strokes approaching the cut, not just the last column the blade left. A small
Siamese network maps a right-edge strip and a left-edge strip to one feature vector per row, and
two edges are scored by the summed dot product of their rows, with a small per-segment vertical
shift search (as in the classical scorer). That keeps scoring every pair a few big matrix
products, so all ~1M candidate pairs of a P-4 run score in seconds.

Training uses only simulated shreds of held-out corpus pages (`shredlab train-data`), never the
test pages. Negatives are chosen to be hard: pieces from the same row band (same text-line
positions), the 180-degree-turned version of every candidate, and random pieces.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .solver import _boundary, _dark, _sample

K = 12          # strip depth in px, inward from the cut
SHIFT = 3       # vertical shift search, px
SEG = 80        # each segment of this many rows finds its own shift


def piece_strips(dark: np.ndarray, k: int = K) -> dict[str, np.ndarray]:
    """dark (h, w, 3) -> {left, right}: (h, k, 3) and {top, bottom}: (w, k, 3), column 0 at the cut.
    Top/bottom are read on the transposed image, so their length runs left to right."""
    out = {}
    for name, img in (("lr", dark), ("tb", np.ascontiguousarray(np.transpose(dark, (1, 0, 2))))):
        gray = 1 - img.mean(2)
        sides = ("left", "right") if name == "lr" else ("top", "bottom")
        for side, from_left in ((sides[0], True), (sides[1], False)):
            x = _boundary(gray, from_left)
            step = 1.0 if from_left else -1.0
            out[side] = np.stack([_sample(img, x + step * j) for j in range(k)], 1).astype(np.float32)
    return out


def oriented(s: dict[str, np.ndarray], o: int) -> dict[str, np.ndarray]:
    """Strips of the piece turned by 180*o degrees. Column order (cut first) is unchanged."""
    if not o:
        return s
    return {"right": s["left"][::-1], "left": s["right"][::-1],
            "bottom": s["top"][::-1], "top": s["bottom"][::-1]}


# ----------------------------------------------------------------------------- training data

def build_dataset(scans: list[Path], shred_truth: Path, work: Path) -> Path:
    """Segment simulated scans with the real pipeline, label every inked fragment from the
    simulator's truth, and save its strips in the upright orientation to work/strips.npz."""
    from .imgutil import ensure_dir
    from .reconstruct import fragment_is_blank
    from .segment import segment
    from .truthmap import build_truth_map
    work = ensure_dir(work)
    frags = segment(scans, work)
    tm = build_truth_map(work, frags, shred_truth)
    pages = sorted({t["page"] for t in tm.values()})
    rows = []
    for f in frags:
        t = tm.get(f["id"])
        if t is None or t["rot"] not in (0, 180) or not t["rot_confident"]:
            continue
        if fragment_is_blank(work / f["file"]):
            continue
        s = oriented(piece_strips(_dark(np.asarray(Image.open(work / f["file"]).convert("RGB")))), t["rot"] // 180)
        rows.append((s, pages.index(t["page"]), t["row"], t["col"]))
    H = max(r[0]["left"].shape[0] for r in rows)
    W = max(r[0]["top"].shape[0] for r in rows)

    def pad(a, n):
        z = np.zeros((n,) + a.shape[1:], np.uint8)
        z[:len(a)] = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
        return z
    np.savez_compressed(
        work / "strips.npz",
        L=np.stack([pad(r[0]["left"], H) for r in rows]), R=np.stack([pad(r[0]["right"], H) for r in rows]),
        T=np.stack([pad(r[0]["top"], W) for r in rows]), B=np.stack([pad(r[0]["bottom"], W) for r in rows]),
        h=np.array([r[0]["left"].shape[0] for r in rows]), w=np.array([r[0]["top"].shape[0] for r in rows]),
        page=np.array([r[1] for r in rows]), row=np.array([r[2] for r in rows]), col=np.array([r[3] for r in rows]),
        page_ids=np.array(pages))
    return work / "strips.npz"


# ----------------------------------------------------------------------------- model

def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Stage 1b needs torch: uv sync --extra learn") from e
    return torch


def make_model(d: int = 32):
    torch = _torch()
    nn = torch.nn

    class Enc(nn.Module):
        """(B, 3, H, K) strip -> (B, d, H) per-row features. Receptive field ~25 rows."""

        def __init__(self):
            super().__init__()
            self.c2 = nn.Sequential(
                nn.Conv2d(3, 32, (5, 3), padding=(2, 1)), nn.ReLU(),
                nn.Conv2d(32, 48, (5, 3), padding=(2, 1)), nn.ReLU(),
                nn.Conv2d(48, 64, (3, K), padding=(1, 0)), nn.ReLU())
            self.c1 = nn.Sequential(
                nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.ReLU(),
                nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
                nn.Conv1d(64, d, 1))

        def forward(self, x, mask):
            # paper level per strip column removed, so tint and scan brightness do not matter
            x = x - x.median(2, keepdim=True).values
            y = self.c1(self.c2(x).squeeze(3))
            return y * mask[:, None, :]

    class EdgeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc_r = Enc()   # right edge of the left piece
            self.enc_l = Enc()   # left edge of the right piece
            self.scale = nn.Parameter(torch.tensor(2.0))

    return EdgeNet()


def _prep(strips: np.ndarray, lens: np.ndarray, device):
    """uint8 or float (N, H, K, 3) -> float tensor (N, 3, H, K) in [0, 1] darkness, and row mask."""
    torch = _torch()
    x = torch.as_tensor(np.ascontiguousarray(strips), device=device)
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    x = x.permute(0, 3, 1, 2).contiguous()
    H = x.shape[2]
    mask = (torch.arange(H, device=device)[None, :] < torch.as_tensor(lens, device=device)[:, None]).float()
    return x, mask


def pair_scores(F, G, shift: int = SHIFT, seg: int = SEG):
    """F (A, d, H), G (B, d, H) -> (A, B): per segment, the best-shift sum of row dot products,
    summed over segments and divided by H. Torch, differentiable."""
    torch = _torch()
    A, d, H = F.shape
    out = torch.zeros(A, G.shape[0], device=F.device)
    Gp = torch.nn.functional.pad(G, (shift, shift))
    for y0 in range(0, H, seg):
        y1 = min(H, y0 + seg)
        f = F[:, :, y0:y1].reshape(A, -1)
        best = None
        for s in range(-shift, shift + 1):
            g = Gp[:, :, y0 + s + shift:y1 + s + shift].reshape(G.shape[0], -1)
            sc = f @ g.T
            best = sc if best is None else torch.maximum(best, sc)
        out = out + best
    return out / H


# ----------------------------------------------------------------------------- training

class _Data:
    """One training set. axis "lr": R = right edges, L = left edges, the neighbour is the next
    column, bands are row bands. axis "tb": R = bottom edges, L = top edges, the neighbour is the
    next row, bands are columns. Same model and loss for both."""

    def __init__(self, path: Path, val_pages: set[int] | None = None, train: bool = True, axis: str = "lr"):
        z = np.load(path)
        keep = np.ones(len(z["h"]), bool)
        if val_pages is not None:
            v = np.isin(z["page"], list(val_pages))
            keep = ~v if train else v
        first, second, ln = ("R", "L", "h") if axis == "lr" else ("B", "T", "w")
        self.R, self.L = z[first][keep], z[second][keep]
        self.h = z[ln][keep]
        self.page, self.row, self.col = z["page"][keep], z["row"][keep], z["col"][keep]
        idx = {(p, r, c): i for i, (p, r, c) in enumerate(zip(self.page, self.row, self.col))}
        dr, dc = (0, 1) if axis == "lr" else (1, 0)
        self.right_of = np.array([idx.get((p, r + dr, c + dc), -1) for p, r, c in zip(self.page, self.row, self.col)])
        self.bands: dict[tuple, list[int]] = {}
        for i, (p, r, c) in enumerate(zip(self.page, self.row, self.col)):
            self.bands.setdefault((p, r) if axis == "lr" else (p, c), []).append(i)
        self.pair_bands = [b for b, ii in self.bands.items() if any(self.right_of[i] >= 0 for i in ii)]
        self.name = path.parent.parent.name.removeprefix("train_")


def _batch_loss(net, D: _Data, rng: random.Random, device, n_bands=4, n_rand=96):
    """Contrastive loss on a batch of row bands: each anchor's true neighbour must beat every
    other candidate, both orientations of the band's pieces and random pieces included."""
    torch = _torch()
    bands = rng.sample(D.pair_bands, min(n_bands, len(D.pair_bands)))
    members = sorted({i for b in bands for i in D.bands[b]} | set(rng.sample(range(len(D.h)), n_rand)))
    anchors = [i for b in bands for i in D.bands[b] if D.right_of[i] >= 0]
    pos = {i: k for k, i in enumerate(members)}
    M = len(members)
    m = np.array(members)
    # candidates for "left edge of the right piece": upright L (index k) and turned (M + k) = R reversed
    Lc = np.concatenate([D.L[m], D.R[m][:, ::-1]])
    Rc = np.concatenate([D.R[m], D.L[m][:, ::-1]])
    hc = np.concatenate([D.h[m], D.h[m]])
    # reversing rows of a zero-padded strip moves the padding to the top: re-pack to the top-left
    H = Lc.shape[1]
    for k in range(M, 2 * M):
        h = hc[k]
        Lc[k] = np.concatenate([Lc[k][H - h:], np.zeros_like(Lc[k][:H - h])])
        Rc[k] = np.concatenate([Rc[k][H - h:], np.zeros_like(Rc[k][:H - h])])
    xl, ml = _prep(Lc, hc, device)
    xr, mr = _prep(Rc, hc, device)
    G = net.enc_l(xl, ml)
    F = net.enc_r(xr, mr)
    a = torch.tensor([pos[i] for i in anchors], device=device)
    b = torch.tensor([pos[D.right_of[i]] for i in anchors], device=device)
    S1 = pair_scores(F[a], G) * net.scale.exp()          # anchor right edge vs all left edges
    S2 = pair_scores(G[b], F) * net.scale.exp()          # true left edge vs all right edges (symmetric)
    S1[torch.arange(len(a)), a] = -1e4                   # a piece is never its own neighbour
    S1[torch.arange(len(a)), a + M] = -1e4
    S2[torch.arange(len(b)), b] = -1e4
    S2[torch.arange(len(b)), b + M] = -1e4
    ce = torch.nn.functional.cross_entropy
    loss = (ce(S1, b) + ce(S2, a)) / 2
    acc = (S1.argmax(1) == b).float().mean().item()
    return loss, acc


@np.errstate(all="ignore")
def eval_all_pairs(net, R, L, h, right_of, device, chunk: int = 512) -> dict:
    """Edge-eval on a labelled set: rank of the true right neighbour among every left edge of
    every other piece in both orientations, exactly like `shredlab edge-eval`."""
    torch = _torch()
    n = len(h)
    with torch.no_grad():
        F = _encode(net.enc_r, R, L, h, device, chunk)   # 2n nodes: upright, then turned
        G = _encode(net.enc_l, L, R, h, device, chunk)
        ranks = []
        src = [i for i in range(n) if right_of[i] >= 0]
        for c0 in range(0, len(src), chunk):
            ii = src[c0:c0 + chunk]
            S = pair_scores(F[ii], G)
            S[torch.arange(len(ii)), torch.tensor(ii)] = -1e9
            S[torch.arange(len(ii)), torch.tensor(ii) + n] = -1e9
            hh = torch.as_tensor(np.concatenate([h, h]), device=device)
            hi = torch.as_tensor(h[ii], device=device)
            S[(hh[None, :] - hi[:, None]).abs() > 6] = -1e9  # pieces of one row (or column) share their length
            t = torch.tensor([right_of[i] for i in ii], device=device)
            st = S[torch.arange(len(ii)), t]
            ranks += (S > st[:, None]).sum(1).tolist()
    r = np.array(ranks)
    return {"true_pairs": len(r), "top1": round(float((r == 0).mean()), 3), "top5": round(float((r < 5).mean()), 3)}


def _encode(enc, A, Bother, h, device, chunk):
    """Features for 2n nodes: upright strips A, then the turned piece's strips (= Bother reversed)."""
    torch = _torch()
    H = A.shape[1]
    turned = np.zeros_like(Bother)
    for k in range(len(h)):
        turned[k, :h[k]] = Bother[k, :h[k]][::-1]
    X = np.concatenate([A, turned])
    hh = np.concatenate([h, h])
    out = []
    for c0 in range(0, len(X), chunk):
        x, m = _prep(X[c0:c0 + chunk], hh[c0:c0 + chunk], device)
        out.append(enc(x, m))
    return torch.cat(out)


def train(datasets: list[Path], out: Path, steps: int = 3000, val_pages: int = 6, seed: int = 0,
          lr: float = 2e-3, log_every: int = 100, axis: str = "lr", init: Path | None = None) -> dict:
    torch = _torch()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    def vp_of(p):  # the last `val_pages` pages of every dataset are held out for validation
        n_pages = int(np.load(p)["page"].max()) + 1
        return set(range(n_pages - val_pages, n_pages))
    vps = {str(p): sorted(vp_of(p)) for p in datasets}
    tr = [_Data(p, vp_of(p), True, axis) for p in datasets]
    va = [_Data(p, vp_of(p), False, axis) for p in datasets]
    net = make_model().to(device)
    if init:  # continue from an earlier checkpoint
        net.load_state_dict(torch.load(init, map_location=device)["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist, t0, run_acc = [], time.time(), []
    out.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        D = rng.choice(tr)
        net.train()
        loss, acc = _batch_loss(net, D, rng, device, *((4, 96) if axis == "lr" else (48, 64)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run_acc.append(acc)
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": round(loss.item(), 4), "batch_top1": round(float(np.mean(run_acc)), 3),
                   "s": round(time.time() - t0)}
            run_acc = []
            if step % (log_every * 5) == 0 or step == steps:
                net.eval()
                rec["val"] = {v.name: eval_all_pairs(net, v.R, v.L, v.h, v.right_of, device)["top1"] for v in va}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    name = "edge_model.pt" if axis == "lr" else "edge_model_tb.pt"
    torch.save({"state": net.state_dict(), "k": K, "axis": axis, "datasets": [str(p) for p in datasets],
                "val_pages": vps, "steps": steps}, out / name)
    (out / name.replace(".pt", "_log.json")).write_text(json.dumps(hist, indent=1))
    return hist[-1]


def load_model(path: Path):
    torch = _torch()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(path, map_location=device)
    net = make_model().to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, device


def learned_scores(net, device, imgs: list[np.ndarray], axis: str = "lr", scaled: bool = False) -> np.ndarray:
    """All-pairs score S[a, b] (higher = better), nodes 2*i + o as in solver.Pieces. axis "lr":
    node a's right edge against node b's left edge (b right of a). axis "tb": a's bottom edge
    against b's top edge (b below a). scaled: multiply by the trained softmax temperature, so a
    softmax over a row approximates the probability that each candidate is the neighbour."""
    torch = _torch()
    st = [piece_strips(im) for im in imgs]
    n = len(st)
    first, second = ("right", "left") if axis == "lr" else ("bottom", "top")
    H = max(s[second].shape[0] for s in st)
    R = np.zeros((2 * n, H, K, 3), np.float32)
    L = np.zeros((2 * n, H, K, 3), np.float32)
    hh = np.zeros(2 * n, int)
    for i, s in enumerate(st):
        for o in (0, 1):
            so = oriented(s, o)
            h = so[second].shape[0]
            R[2 * i + o, :h], L[2 * i + o, :h], hh[2 * i + o] = so[first], so[second], h
    with torch.no_grad():
        F, G = [], []
        for c0 in range(0, 2 * n, 512):
            x, m = _prep(R[c0:c0 + 512], hh[c0:c0 + 512], device)
            F.append(net.enc_r(x, m))
            x, m = _prep(L[c0:c0 + 512], hh[c0:c0 + 512], device)
            G.append(net.enc_l(x, m))
        F, G = torch.cat(F), torch.cat(G)
        S = torch.cat([pair_scores(F[c0:c0 + 512], G) for c0 in range(0, 2 * n, 512)])
        if scaled:
            S = S * net.scale.exp()
    return S.cpu().numpy()


# ----------------------------------------------------------------------------- upright classifier
# Which way up is a piece? Trained on whole inked pieces of the training pages, each shown upright
# or turned 180 degrees at random. Pieces are halved in size and cut to a fixed window of rows.

UP_ROWS = 224   # rows of the half-size piece fed to the classifier (random window in training)
UP_COLS = 18    # columns kept: narrower than every half-size P-4 piece, so no padding shows (a padded
                # side would reveal the orientation and the classifier would learn that instead)


def _half_gray(dark: np.ndarray) -> np.ndarray:
    g = dark.mean(2)
    h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
    return g[:h:2, :w:2] * 0.25 + g[1:h:2, :w:2] * 0.25 + g[:h:2, 1:w:2] * 0.25 + g[1:h:2, 1:w:2] * 0.25


def build_upright_dataset(work: Path, shred_truth: Path, width: int = 24) -> Path:
    """From a `train-data` work dir: half-size grey upright pieces -> work/upright.npz."""
    from .reconstruct import fragment_is_blank
    from .truthmap import build_truth_map
    frags = json.loads((work / "fragments.json").read_text())
    tm = build_truth_map(work, frags, shred_truth)
    ims, pages = [], []
    for f in frags:
        t = tm.get(f["id"])
        if t is None or t["rot"] not in (0, 180) or not t["rot_confident"] or fragment_is_blank(work / f["file"]):
            continue
        g = _half_gray(_dark(np.asarray(Image.open(work / f["file"]).convert("RGB"))))
        if t["rot"] == 180:
            g = g[::-1, ::-1]
        g = g[2:-2, 1:-1]  # border bleed
        z = np.zeros((400, width), np.uint8)
        hh, ww = min(400, g.shape[0]), min(width, g.shape[1])
        z[:hh, :ww] = np.clip(g[:hh, :ww] * 255 + .5, 0, 255).astype(np.uint8)
        ims.append(z)
        pages.append((t["page"], hh))
    np.savez_compressed(work / "upright.npz", x=np.stack(ims), h=np.array([p[1] for p in pages]),
                        page=np.array([p[0] for p in pages]))
    return work / "upright.npz"


def make_upright():
    torch = _torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(96, 128, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1))


def _centred(a: np.ndarray) -> np.ndarray:
    """Pad a short piece to UP_ROWS rows with equal padding above and below (an odd row is
    dropped), so that the padding never tells which way up the piece is."""
    if (UP_ROWS - len(a)) % 2:
        a = a[:-1]
    z = np.zeros((UP_ROWS,) + a.shape[1:], np.float32)
    o = (UP_ROWS - len(a)) // 2
    z[o:o + len(a)] = a
    return z


def _windows(x: np.ndarray, h: np.ndarray, rng: np.random.Generator | None):
    """Fixed UP_ROWS window per piece: random in training, centred otherwise."""
    out = np.zeros((len(x), UP_ROWS, x.shape[2]), np.float32)
    for i in range(len(x)):
        hi = int(h[i])
        if hi <= UP_ROWS:
            out[i] = _centred(x[i, :hi])
        else:
            y0 = rng.integers(0, hi - UP_ROWS + 1) if rng is not None else (hi - UP_ROWS) // 2
            out[i] = x[i, y0:y0 + UP_ROWS]
    return out / 255.0


def train_upright(datasets: list[Path], out: Path, steps: int = 3000, seed: int = 0, lr: float = 1e-3,
                  val_pages: int = 6) -> dict:
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    X, Hs, V = [], [], []
    for p in datasets:
        z = np.load(p)
        held = sorted(set(z["page"].tolist()))[-val_pages:]  # same held-out pages as the edge models
        X.append(z["x"][:, :, :UP_COLS]); Hs.append(z["h"]); V.append(np.isin(z["page"], held))
    X, Hs, V = np.concatenate(X), np.concatenate(Hs), np.concatenate(V)
    tr, va = np.nonzero(~V)[0], np.nonzero(V)[0]
    net = make_upright().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def batch(idx, train):
        w = _windows(X[idx], Hs[idx], rng if train else None)
        flip = rng.random(len(idx)) < 0.5 if train else np.arange(len(idx)) % 2 == 1
        w[flip] = w[flip][:, ::-1, ::-1]
        return torch.as_tensor(w[:, None].copy(), device=device), torch.as_tensor((~flip).astype(np.float32), device=device)

    hist = []
    for step in range(1, steps + 1):
        net.train()
        x, y = batch(rng.choice(tr, 256), True)
        loss = bce(net(x).squeeze(1), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                acc = []
                for c0 in range(0, len(va), 1024):
                    x, y = batch(va[c0:c0 + 1024], False)
                    acc.append(((net(x).squeeze(1) > 0).float() == y).float().cpu().numpy())
            rec = {"step": step, "loss": round(loss.item(), 4), "val_acc": round(float(np.concatenate(acc).mean()), 3)}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "datasets": [str(p) for p in datasets]}, out / "upright_model.pt")
    return hist[-1]


def upright_logits(model: Path, imgs: list[np.ndarray]) -> np.ndarray:
    """Log-odds that each piece (as segmented, orientation 0) is upright, averaged over windows."""
    torch = _torch()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = make_upright().to(device)
    net.load_state_dict(torch.load(model, map_location=device)["state"])
    net.eval()
    out = []
    with torch.no_grad():
        for im in imgs:
            g = _half_gray(im)[2:-2, 1:-1]
            z = np.zeros((g.shape[0], UP_COLS), np.float32)
            z[:, :min(UP_COLS, g.shape[1])] = g[:, :UP_COLS]
            if len(z) <= UP_ROWS:
                ws = _centred(z)[None]
            else:  # overlapping windows, placed symmetrically so a turned piece gets the same set
                n = int(np.ceil((len(z) - UP_ROWS) / (UP_ROWS // 2))) + 1
                ys = np.linspace(0, len(z) - UP_ROWS, n).round().astype(int)
                ws = np.stack([z[y0:y0 + UP_ROWS] for y0 in ys])
            x = torch.as_tensor(ws[:, None], device=device)
            out.append(float(net(x).squeeze(1).sum().item()))
    return np.array(out)

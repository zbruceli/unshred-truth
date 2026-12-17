"""Row-stacking judge (after Stage 3): which row of pieces goes directly under this one?

prepare (free): rebuild the Stage 3 rows (confident solver joins + accepted left-right judgements),
    turn each row upright by the learned vote, and for every row of >= min_len pieces shortlist the
    k best "row below" arrangements (another row, either way up, at a sideways offset) by the summed
    learned top-bottom evidence over the shared columns. One image per question: options stacked
    top to bottom, each the lower part of the row above the seam and the upper part of a candidate
    below it. Truth (simulated runs) is stored only as an answer key for grading and mock runs.
ask: `shredlab judge-ask <dir>` (the prompt switches to the stacking wording).
finish (free): accept picks with confidence >= accept_conf and learned rank <= rank_max, force those
    stackings first in block building, and write the layout; their vertical joins are "ai_judged".
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .hybrid import finish_run, judged_chains
from .imgutil import ensure_dir, load_font
from .judge import LETTERS, _oriented_img, none_letter
from .solver import Block, learned_prob, learned_upright, upright_vector


def _rows(P, ch, prm):
    """Chain list in build_blocks order, with each chain's upright flip u (1 = stored turned)."""
    U = upright_vector(P, prm)
    chains = [c for c in ch.chains.values() if c]
    nodes = [np.array([2 * p + o for p, o in c]) for c in chains]
    flips = []
    for nd in nodes:
        b = Block({(0, k): int(n) for k, n in enumerate(nd)})
        flips.append(int(learned_upright(P, b, U, prm.orient_join_w) < 0))
    return nodes, flips


def _var(nodes, c, f):
    return nodes[c] if not f else (nodes[c][::-1] ^ 1)


def _render(P, top, bot, k, cw, band):
    """Lower `band` px of the top row over the upper `band` px of the bottom row, bottom shifted by k
    columns (bot[c] under top[c + k]). Returns an RGB image and the seam y."""
    c0 = min(0, k)
    c1 = max(len(top), len(bot) + k)
    W = (c1 - c0) * cw
    img = np.full((2 * band, W, 3), 128, np.uint8)
    to_u8 = lambda im: np.clip((1 - im) * 255 + .5, 0, 255).astype(np.uint8)  # noqa: E731
    for c, n in enumerate(top):
        im = to_u8(_oriented_img(P.imgs[n // 2], n % 2))[-band:]
        x = (c - c0) * cw
        w = min(cw, im.shape[1])
        img[band - im.shape[0]:band, x:x + w] = im[:, :w]
    for c, n in enumerate(bot):
        im = to_u8(_oriented_img(P.imgs[n // 2], n % 2))[:band]
        x = (c + k - c0) * cw
        w = min(cw, im.shape[1])
        img[band:band + im.shape[0], x:x + w] = im[:, :w]
    return Image.fromarray(img)


def prepare(hybrid_dir: Path, answers_dir: Path, out: Path, shred_truth: Path | None = None, k: int = 6,
            min_len: int = 2, band: int = 150, accept_conf: float = 0.9, rank_max: int = 2, seed: int = 0) -> dict:
    out = ensure_dir(out)
    qdir = ensure_dir(out / "questions")
    P, ch, prm, frags, inked, log, _ = judged_chains(hybrid_dir, answers_dir, accept_conf, rank_max)
    nodes, flips = _rows(P, ch, prm)
    nC = len(nodes)
    pv = learned_prob(prm.edge_model_tb, P, "tb", None)
    lv = np.clip(np.log(np.maximum(pv, 1e-12) * pv.shape[0]), prm.v_l_min, None)
    ids = [f["id"] for f in inked]
    cw = int(np.median(P.w))

    true_below = None
    if shred_truth is not None:  # grading only
        from .truthmap import build_truth_map
        tm = build_truth_map(Path(hybrid_dir), frags, shred_truth)
        at = {(t["page"], t["row"], t["col"]): i for i, f in enumerate(inked) if (t := tm.get(f["id"]))}

        def true_below(n: int):
            t = tm.get(ids[n // 2])
            if not t:
                return None
            up = t["rot"] // 180
            if n % 2 == up:
                j = at.get((t["page"], t["row"] + 1, t["col"]))
                return None if j is None else 2 * j + tm[ids[j]]["rot"] // 180
            j = at.get((t["page"], t["row"] - 1, t["col"]))
            return None if j is None else 2 * j + 1 - tm[ids[j]]["rot"] // 180

    rng = random.Random(seed)
    font = load_font("sans", 22)
    qs = []
    for cx in range(nC):
        if len(nodes[cx]) < min_len:
            continue
        top = _var(nodes, cx, flips[cx])
        cands = []
        for cy in range(nC):
            if cy == cx:
                continue
            for fy in (0, 1):
                fj = flips[cy] ^ fy
                bot = _var(nodes, cy, fj)
                M = lv[np.ix_(top, bot)]
                for kk in range(-(len(bot) - 1), len(top)):
                    ov = min(len(top), len(bot) + kk) - max(0, kk)
                    if ov < min(2, len(top), len(bot)):
                        continue
                    cands.append((float(np.trace(M, offset=-kk)), cy, fj, kk))
        if not cands:
            continue
        cands.sort(key=lambda c: -c[0])
        ranked = cands[:k]
        shown = ranked[:]
        rng.shuffle(shown)
        panels = [_render(P, top, _var(nodes, cy, fj), kk, cw, band) for _, cy, fj, kk in shown]
        W = max(p.width for p in panels) + 80
        gap = 30
        sheet = Image.new("RGB", (W, sum(p.height + gap for p in panels) + gap), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        y = gap
        for m, p in enumerate(panels):
            sheet.paste(p, (40, y))
            d.text((6, y + band - 12), LETTERS[m], font=font, fill=(0, 0, 0))
            sy = y + band
            d.polygon([(26, sy - 8), (26, sy + 8), (38, sy)], fill=(220, 0, 0))
            xr = 40 + p.width + 2
            d.polygon([(xr + 12, sy - 8), (xr + 12, sy + 8), (xr, sy)], fill=(220, 0, 0))
            y += p.height + gap
        qn = len(qs)
        sheet.save(qdir / f"q{qn:03d}_x1.png")
        q = {"q": qn, "row": cx, "row_flip": flips[cx], "row_ids": [ids[n // 2] for n in top],
             "options": {LETTERS[m]: {"row": cy, "flip": fj, "k": kk, "evidence": round(e, 3),
                                      "learned_rank": ranked.index((e, cy, fj, kk)) + 1}
                         for m, (e, cy, fj, kk) in enumerate(shown)},
             "learned_top1": LETTERS[shown.index(ranked[0])]}
        if true_below is not None:
            ans = none_letter(len(shown))
            for m, (_, cy, fj, kk) in enumerate(shown):
                bot = _var(nodes, cy, fj)
                pairs = [(int(top[c + kk]), int(bot[c])) for c in range(max(0, -kk), min(len(bot), len(top) - kk))]
                good = sum(true_below(t) == b for t, b in pairs)
                if pairs and good * 2 >= len(pairs):
                    ans = LETTERS[m]
                    break
            q["answer"] = ans
        qs.append(q)
    meta = {"prompt": "stack", "hybrid_dir": str(hybrid_dir), "answers_dir": str(answers_dir), "k": k,
            "rows": nC, "questions": len(qs), "accept_conf": accept_conf, "rank_max": rank_max}
    if true_below is not None and qs:
        meta["answer_in_shortlist"] = round(float(np.mean([q["answer"] != none_letter(len(q["options"])) for q in qs])), 3)
        meta["learned_top1_acc"] = round(float(np.mean([q["learned_top1"] == q["answer"] for q in qs])), 3)
    (out / "questions.json").write_text(json.dumps({"meta": meta, "questions": qs}, indent=1, default=int))
    return meta


def finish_stack(stack_dir: Path, answers_dir: Path, accept_conf: float = 0.9, rank_max: int = 2) -> dict:
    data = json.loads((Path(stack_dir) / "questions.json").read_text())
    meta = data["meta"]
    answers = json.loads((answers_dir / "answers.json").read_text())
    forced = []
    for q in data["questions"]:
        a = answers.get(f"q{q['q']:03d}")
        if not a or a["choice"] is None or a["choice"] == none_letter(len(q["options"])):
            continue
        o = q["options"].get(a["choice"])
        if o is None or (a["confidence"] or 0) < accept_conf or o["learned_rank"] > rank_max:
            continue
        top_flip = q["row_flip"]
        forced.append((float(a["confidence"]), q["row"], top_flip, o["row"], o["flip"], o["k"]))
    usage = {}
    sp = answers_dir / "log" / "spend.json"
    if sp.exists():
        usage = json.loads(sp.read_text())
    return finish_run(Path(meta["hybrid_dir"]), Path(meta["answers_dir"]), meta["accept_conf"], meta["rank_max"],
                      forced=forced, extra_log={"stack_answers": len(answers), "stack_accepted": len(forced),
                                                "stack_rank_max": rank_max, "stack_accept_conf": accept_conf},
                      usage_extra=usage)

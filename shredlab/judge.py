"""Stage 2: a multimodal model as judge of the joins the free solver could not settle.

select: from a Stage 1b solver run on a SIMULATED test set, take the pieces whose right-hand join
        was not made confidently ("residuals"), shortlist the learned edge model's top 5 right-hand
        candidates, and render one image per question. Each option shows the anchor piece (with up to
        3 pieces the solver already placed to its left, for reading context) butted against one
        candidate (with up to 2 of its own right-hand pieces). Option order is shuffled, so the
        model cannot learn "A is the solver's favourite". Ground truth is used only for grading.
run:    ask the model one question per call, under a hard dollar cap shared by all Stage 2 runs
        (a ledger file), or a mock that answers from truth for a free dry run.
score:  the model's top-1 against the learned model's top-1 on the same questions, and the
        precision of the answers the model marks confident. Gate from the report: model top-1
        at least 10 points higher, with >= 95% precision when confident.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .imgutil import ensure_dir, load_font
from .model import AstraClient, BaseClient, BudgetExceeded, Part

LETTERS = "ABCDEFGHIJ"
NONE = "F"         # Stage 2 questions have 5 options, so "none" is F; in general it is the next letter
MARGIN_USD = 0.25  # stop this far below the cap: a call is priced only after it returns


def none_letter(n_opt: int) -> str:
    return LETTERS[n_opt]


def make_instructions(n_opt: int = 5) -> str:
    last, nl = LETTERS[n_opt - 1], none_letter(n_opt)
    choices = "|".join(f'"{x}"' for x in LETTERS[:n_opt + 1])
    return f"""You are helping reconstruct shredded paper. The pages are fictional test documents.
You will see one image with up to {"five" if n_opt == 5 else n_opt} numbered options A-{last}. Every option shows the same strip of
shredded pieces on the left, ending in one ANCHOR piece; a red triangle above and below marks the
seam on the anchor's right side. To the right of that seam each option shows a different
CANDIDATE piece (sometimes with a few more pieces after it). Exactly one candidate, or none of
them, is the piece that was physically next to the anchor before shredding. A thin strip of paper
(about 0.2-0.5 mm) was destroyed by the blade at every cut, so strokes do not join perfectly.

Judge which option continues the text lines, words, letters, ruled lines, colours and shapes
across the marked seam. Text must line up at the same heights. Words must read naturally across
the seam. If no option is plausible, answer {nl}.

Reply with JSON only: {{"choice": {choices}, "confidence": <0..1, your probability
that the choice is right>, "reason": "<at most 20 words>"}}"""


INSTRUCTIONS = make_instructions(5)  # Stage 2 prompt, unchanged


def make_stack_instructions(n_opt: int) -> str:
    last, nl = LETTERS[n_opt - 1], none_letter(n_opt)
    choices = "|".join(f'"{x}"' for x in LETTERS[:n_opt + 1])
    return f"""You are helping reconstruct shredded paper. The pages are fictional test documents.
The shredder cut each page into narrow vertical strips AND across, so the page is now rows of
pieces. You will see one image with options A-{last}, stacked top to bottom. Every option shows the
same TOP ROW of pieces (only its lower part), and under a horizontal seam marked by red triangles at
both ends, a different candidate BOTTOM ROW (only its upper part), placed at a particular sideways
offset. Exactly one option, or none, shows the row that was directly below the top row before
shredding, at the right offset. A thin strip of paper (about 0.2-0.5 mm) was destroyed at the cut.

Judge by what crosses the seam: letters, digits and ruled lines cut through horizontally must
complete across it (tops of letters above, bottoms below); words and columns must stay at the same
sideways positions; line spacing must stay regular; colours and pictures must continue. If no
option fits, answer {nl}.

Reply with JSON only: {{"choice": {choices}, "confidence": <0..1, your probability
that the choice is right>, "reason": "<at most 20 words>"}}"""


# ----------------------------------------------------------------------------- selection

def _oriented_img(img: np.ndarray, o: int) -> np.ndarray:
    return img[::-1, ::-1] if o else img


def _strip(pieces: list[np.ndarray], scale: int) -> tuple[Image.Image, int]:
    """Butt pieces left to right, tops aligned, grey where heights differ. Returns image and the
    x of the last seam position (set by caller)."""
    H = max(p.shape[0] for p in pieces)
    W = sum(p.shape[1] for p in pieces)
    canvas = np.full((H, W, 3), 128, np.uint8)
    x = 0
    for p in pieces:
        canvas[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1]
    im = Image.fromarray(canvas)
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.Resampling.LANCZOS)
    return im, 0


def _render(left: list[np.ndarray], options: list[list[np.ndarray]], out: Path, scale: int = 1):
    """One image: per option, [left context + anchor] | [candidate + its context], seam marked."""
    font = load_font("sans", 22)
    panels, seams = [], []
    for opt in options:
        im, _ = _strip(left + opt, scale)
        panels.append(im)
        seams.append(sum(p.shape[1] for p in left) * scale)
    gap, top, bot = 40, 50, 20
    W = sum(p.width for p in panels) + gap * (len(panels) + 1)
    H = max(p.height for p in panels) + top + bot
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    x = gap
    for k, (p, sx) in enumerate(zip(panels, seams)):
        sheet.paste(p, (x, top))
        d.text((x, 4), LETTERS[k], font=font, fill=(0, 0, 0))
        cx = x + sx
        d.polygon([(cx - 8, top - 16), (cx + 8, top - 16), (cx, top - 2)], fill=(220, 0, 0))
        yb = top + p.height
        d.polygon([(cx - 8, yb + 16), (cx + 8, yb + 16), (cx, yb + 2)], fill=(220, 0, 0))
        x += p.width + gap
    sheet.save(out)


def select(run: Path, shred_truth: Path, edge_model: Path, upright_model: Path, out: Path,
           n: int = 100, seed: int = 0, k: int = 5, left_ctx: int = 3, right_ctx: int = 2,
           conf_min: float = 0.9) -> dict:
    from .learn import learned_scores, load_model, upright_logits
    from .solver import Params, Pieces
    from .truthmap import build_truth_map
    out = ensure_dir(out)
    imgdir = ensure_dir(out / "questions")
    frags = json.loads((run / "fragments.json").read_text())
    inked = [f for f in frags if not f["blank"]]
    ids = [f["id"] for f in inked]
    pos_of = {fid: i for i, fid in enumerate(ids)}
    P = Pieces(run, inked)
    n1 = len(inked)
    S = learned_scores(*load_model(edge_model), P.imgs, "lr", scaled=True).astype(np.float64)
    idx = np.arange(2 * n1)
    S[idx[:, None] // 2 == idx[None, :] // 2] = -np.inf
    S[np.abs(P.h[idx // 2][:, None] - P.h[idx // 2][None, :]) > Params().height_tol] = -np.inf
    U = (upright_logits(upright_model, P.imgs) - upright_logits(upright_model, [im[::-1, ::-1] for im in P.imgs])) / 2

    lay = json.loads((run / "layout_final.json").read_text())
    placed = {}  # piece index -> (page, row, col, orient)
    cell = {}    # (page, row, col) -> (piece index, orient)
    for pg in lay["pages"]:
        for pl in pg["placements"]:
            i = pos_of.get(pl["id"])
            if i is not None:
                placed[i] = (pg["page_id"], pl["row"], pl["col"], pl["rot"] // 180)
                cell[(pg["page_id"], pl["row"], pl["col"])] = (i, pl["rot"] // 180)
    confident_right = {pos_of[j["a"]] for j in lay.get("joins", []) if j["dir"] == "right"
                       and (j["conf"] or 0) >= conf_min and j["a"] in pos_of}

    def run_of(i: int, o: int, step: int, count: int) -> list[tuple[int, int]]:
        """Up to `count` pieces the solver placed beyond node (i, o): step -1 = to its left."""
        if i not in placed or count == 0:
            return []
        pg, r, c, op = placed[i]
        s = step if op == o else -step   # node shown turned relative to its block: walk the other way
        outl = []
        for t in range(1, count + 1):
            got = cell.get((pg, r, c + s * t))
            if got is None:
                break
            j, oj = got
            outl.append((j, oj if op == o else 1 - oj))
        return outl

    tm = build_truth_map(run, frags, shred_truth)
    at = {}
    for i, fid in enumerate(ids):
        t = tm.get(fid)
        if t:
            at[(t["page"], t["row"], t["col"])] = i

    def true_next(i: int, o: int) -> int | None:
        """Node truly right of node (i, o), if inked; None if there is none or it is blank."""
        t = tm.get(ids[i])
        if not t:
            return None
        up = t["rot"] // 180          # node orientation that shows the piece upright
        if o == up:
            j = at.get((t["page"], t["row"], t["col"] + 1))
            return None if j is None else 2 * j + tm[ids[j]]["rot"] // 180
        j = at.get((t["page"], t["row"], t["col"] - 1))
        return None if j is None else 2 * j + 1 - tm[ids[j]]["rot"] // 180

    pool = []
    for i in range(n1):
        if i in confident_right:
            continue
        o = placed[i][3] if i in placed else int(U[i] < 0)
        a = 2 * i + o
        succ = true_next(i, o)
        if succ is None or not np.isfinite(S[a]).any():
            continue
        pool.append((i, o, a, succ))
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n, len(pool)))
    qs = []
    for q, (i, o, a, succ) in enumerate(chosen):
        order = np.argsort(-S[a])[:k]
        cands = [int(c) for c in order if np.isfinite(S[a, c])]
        shown = cands[:]
        rng.shuffle(shown)
        left = [(j, oj) for j, oj in reversed(run_of(i, o, -1, left_ctx))] + [(i, o)]
        left_imgs = [_oriented_img(P.imgs[j], oj) for j, oj in left]
        opts = []
        for c in shown:
            seq = [(c // 2, c % 2)] + run_of(c // 2, c % 2, 1, right_ctx)
            opts.append([_oriented_img(P.imgs[j], oj) for j, oj in seq])
        to_u8 = lambda im: np.clip((1 - im) * 255 + .5, 0, 255).astype(np.uint8)  # noqa: E731
        left_u8 = [to_u8(im) for im in left_imgs]
        opts_u8 = [[to_u8(im) for im in op] for op in opts]
        for scale in (1, 2):
            _render(left_u8, opts_u8, imgdir / f"q{q:03d}_x{scale}.png", scale)
        answer = LETTERS[shown.index(succ)] if succ in shown else NONE
        qs.append({"q": q, "anchor": ids[i], "anchor_orient": o, "left_context": [ids[j] for j, _ in left[:-1]],
                   "options": {LETTERS[m]: {"id": ids[c // 2], "orient": c % 2, "learned_rank": cands.index(c) + 1}
                               for m, c in enumerate(shown)},
                   "answer": answer, "learned_top1": LETTERS[shown.index(cands[0])],
                   "learned_p": float(np.exp(S[a, cands[0]] - np.logaddexp.reduce(S[a][np.isfinite(S[a])])))})
    meta = {"run": str(run), "shred_truth": str(shred_truth), "edge_model": str(edge_model),
            "pool": len(pool), "n": len(qs), "seed": seed, "k": k,
            "answer_in_shortlist": round(float(np.mean([q["answer"] != NONE for q in qs])), 3),
            "learned_top1_acc": round(float(np.mean([q["learned_top1"] == q["answer"] for q in qs])), 3)}
    (out / "questions.json").write_text(json.dumps({"meta": meta, "questions": qs}, indent=1))
    return meta


# ----------------------------------------------------------------------------- asking

class MockJudge(BaseClient):
    """Answers from the hidden answer key with a set error rate. FOR PIPELINE TESTING ONLY."""

    def __init__(self, log_dir: Path, key: dict[str, str], error: float = 0.3, seed: int = 0):
        super().__init__(log_dir)
        self.key, self.err, self.rng = key, error, random.Random(seed)

    def _call(self, stage, instructions, parts, previous_id):
        ans, valid = self.key[stage]
        if self.rng.random() < self.err:
            ans = self.rng.choice([x for x in valid if x != ans])
        text = json.dumps({"choice": ans, "confidence": 0.6 if self.rng.random() < .5 else 0.95, "reason": "mock"})
        return text, f"mock_{self.n}", {"input_tokens": 900, "output_tokens": 60}, None, "completed"


def _ledger(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"cap_usd": None, "spent_usd": 0.0, "runs": []}


def ask(qdir: Path, which: list[int], out: Path, scale: int = 1, mock: bool = False, model: str = "gpt-6.3-astra",
        extra: dict | None = None, cap_usd: float = 8.0, ledger: Path = Path("runs/stage2/ledger.json"),
        max_output_tokens: int = 4000, price: tuple[float, float] = (8.0, 40.0)) -> dict:
    data = json.loads((qdir / "questions.json").read_text())
    qs = {q["q"]: q for q in data["questions"]}
    instr = make_stack_instructions if data["meta"].get("prompt") == "stack" else make_instructions
    out = ensure_dir(out)
    led = _ledger(ledger)
    if mock:
        client: BaseClient = MockJudge(out / "log", {f"q{q:03d}": (qs[q].get("answer") or none_letter(len(qs[q]["options"])),
                                                                     LETTERS[:len(qs[q]["options"]) + 1])
                                                    for q in which})
    else:
        if led["cap_usd"] not in (None, cap_usd):
            raise SystemExit(f"ledger cap is ${led['cap_usd']}, not ${cap_usd}")
        left = cap_usd - led["spent_usd"] - MARGIN_USD
        if left <= 0:
            raise SystemExit(f"Stage 2 cap reached: spent ${led['spent_usd']:.2f} of ${cap_usd:.2f}")
        print(f"Stage 2 cap ${cap_usd:.2f}; spent so far ${led['spent_usd']:.2f}; this run may spend up to ${left:.2f}")
        client = AstraClient(out / "log", model, extra=extra or {"reasoning": {"effort": "low"}}, budget_usd=left,
                             price=price, max_output_tokens=max_output_tokens)
    answers = {}
    if (out / "answers.json").exists():
        answers = json.loads((out / "answers.json").read_text())
    try:
        for q in which:
            key = f"q{q:03d}"
            if key in answers:
                continue
            img = qdir / "questions" / f"{key}_x{scale}.png"
            n_opt = len(qs[q]["options"])
            text, _ = client.ask(key, instr(n_opt), [
                Part(f"Options A-{LETTERS[n_opt - 1]} ({none_letter(n_opt)} = none of them)."), Part(image=img)])
            answers[key] = _parse(text, LETTERS[:n_opt + 1])
            (out / "answers.json").write_text(json.dumps(answers, indent=1))
    except BudgetExceeded as e:
        print("STOPPED:", e)
    finally:
        if not mock:
            led["cap_usd"] = cap_usd
            led["spent_usd"] = round(led["spent_usd"] + client.usage["cost_usd"], 4)
            led["runs"].append({"out": str(out), "scale": scale, "questions": len(which), "usage": client.usage})
            ensure_dir(ledger.parent)
            ledger.write_text(json.dumps(led, indent=1))
    return {"answered": len(answers), "usage": client.usage, "stage2_spent_usd": led["spent_usd"]}


def _parse(text: str, valid: str = LETTERS[:5] + NONE) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        obj = {}
    ch = str(obj.get("choice", "")).strip().upper()[:1]
    try:
        conf = float(obj.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return {"choice": ch if ch and ch in valid else None, "confidence": conf,
            "reason": str(obj.get("reason", ""))[:200], "raw": text[:500]}


# ----------------------------------------------------------------------------- scoring

def score(qdir: Path, out: Path, conf_min: float = 0.9) -> dict:
    qs = {f"q{q['q']:03d}": q for q in json.loads((qdir / "questions.json").read_text())["questions"]}
    ans = json.loads((out / "answers.json").read_text())
    rows = [(qs[k], a) for k, a in ans.items()]
    nl = lambda q: none_letter(len(q["options"]))  # noqa: E731
    n = len(rows)
    model_ok = [a["choice"] == q["answer"] for q, a in rows]
    learned_ok = [q["learned_top1"] == q["answer"] for q, a in rows]
    conf = [(q, a) for q, a in rows if (a["confidence"] or 0) >= conf_min and a["choice"] not in (None, nl(q))]
    conf_ok = [a["choice"] == q["answer"] for q, a in conf]
    in_list = [q for q, _ in rows if q["answer"] != nl(q)]
    res = {"questions": n,
           "model_top1": round(float(np.mean(model_ok)), 3) if n else None,
           "learned_top1": round(float(np.mean(learned_ok)), 3) if n else None,
           "model_top1_when_answer_in_shortlist": round(float(np.mean([a["choice"] == q["answer"] for q, a in rows
                                                                        if q["answer"] != nl(q)])), 3) if in_list else None,
           "learned_top1_when_answer_in_shortlist": round(float(np.mean([q["learned_top1"] == q["answer"] for q, a in rows
                                                                          if q["answer"] != nl(q)])), 3) if in_list else None,
           "answer_in_shortlist": round(len(in_list) / max(1, n), 3),
           "model_said_none": sum(a["choice"] == nl(q) for q, a in rows),
           "unparsed": sum(a["choice"] is None for _, a in rows),
           "confident_answers": len(conf),
           "confident_precision": round(float(np.mean(conf_ok)), 3) if conf else None,
           "picked_learned_top1": round(float(np.mean([a["choice"] == q["learned_top1"] for q, a in rows])), 3) if n else None}
    if n:
        res["gate"] = {"beats_learned_by_10pts": res["model_top1"] >= res["learned_top1"] + 0.10,
                       "confident_precision_95": conf != [] and res["confident_precision"] >= 0.95}
    (out / "judge_score.json").write_text(json.dumps(res, indent=1))
    return res

"""Stage 3: hybrid reconstruction. The free Stage 1b solver keeps only the joins it is confident
about; a multimodal model judges what is left; filtered judgements become joins; blocks, orientation
and the layout are then built as in the solver.

prepare (free): chains from confident learned joins only (p >= keep_p). Each chain is turned
    upright by the learned vote. For every chain's right end that carries ink, the shortlist is the
    learned model's top-k among the LEFT ENDS of other chains (in either orientation), since only a
    chain end can continue a chain. One question image per chain end, as in Stage 2 (same renderer),
    with the chain's own pieces as reading context. If simulator truth is given, an answer key is
    stored for grading and mock runs only; it is never shown to the model.
ask: `shredlab judge-ask` on the prepared directory (paid, ledger-capped, or --mock).
finish (free): accept a judged join only if the model chose a candidate (not "none") with
    confidence >= accept_conf AND the learned model ranks it within rank_max; joins are applied
    most-confident first, and any that conflict with earlier ones are dropped. Accepted joins carry
    status "ai_judged" and the model's confidence, so the scorer reports their precision separately.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from .imgutil import ensure_dir
from .judge import LETTERS, _oriented_img, _render, none_letter
from .reconstruct import fragment_is_blank
from .segment import segment
from .solver import Block, Chains, Params, Pieces, build_chains, finish, learned_upright, upright_vector


def _confident_chains(P: Pieces, prm: Params, keep_p: float, log: dict) -> Chains:
    full = build_chains(P, prm, log)
    ch = Chains(len(P.frags))
    conf = {frozenset((j["a"], j["b"])): j for j in full.joins if (j["p"] or 0) >= keep_p}
    for c in full.chains.values():          # replay in final chain order (later flips reverse a join's sides)
        for (x, ox), (y, oy) in zip(c, c[1:]):
            j = conf.get(frozenset((x, y)))
            if j is not None and ch.try_join(x, ox, y, oy):
                ch.joins.append({**j, "a": x, "b": y, "status": "ai_unreviewed"})
    for i in range(len(P.frags)):
        if not ch.chains.get(ch.chain_of[i]):
            ch.chains[ch.chain_of[i]] = [(i, 0)]
    log["kept_confident_lr_joins"] = len(ch.joins)
    return ch


def _upright_chains(P: Pieces, ch: Chains, prm: Params) -> list[list[int]]:
    """Each chain as a list of nodes, turned so the learned vote says it is upright."""
    U = upright_vector(P, prm)
    out = []
    for c in ch.chains.values():
        if not c:
            continue
        nodes = [2 * p + o for p, o in c]
        b = Block({(0, k): n for k, n in enumerate(nodes)})
        if learned_upright(P, b, U, prm.orient_join_w) < 0:
            nodes = [n ^ 1 for n in reversed(nodes)]
        out.append(nodes)
    return out


def _setup(scans: list[Path], root: Path, prm: Params, keep_p: float):
    frags = segment(scans, root)
    for f in frags:
        f["blank"] = fragment_is_blank(root / f["file"])
    (root / "fragments.json").write_text(json.dumps(frags, indent=1))
    inked = [f for f in frags if not f["blank"]]
    log: dict = {"n_fragments": len(frags), "n_inked": len(inked)}
    P = Pieces(root, inked)
    ch = _confident_chains(P, prm, keep_p, log)
    return frags, inked, P, ch, log


def prepare(scans: list[Path], out: Path, prm: Params, shred_truth: Path | None = None, k: int = 8,
            keep_p: float = 0.9, left_ctx: int = 3, right_ctx: int = 2, min_edge_ink: float = 0.5,
            seed: int = 0) -> dict:
    root = ensure_dir(out)
    qdir = ensure_dir(root / "questions")
    frags, inked, P, ch, log = _setup(scans, root, prm, keep_p)
    S = P.scores["lr"]            # scaled learned scores, kept by build_chains
    chains = _upright_chains(P, ch, prm)
    ids = [f["id"] for f in inked]
    # where each node sits: chain index, and whether it is that chain's left end as given / turned
    left_end = {}                  # node -> (chain index, nodes of that chain read from this node rightwards)
    for ci, nodes in enumerate(chains):
        left_end[nodes[0]] = (ci, nodes)
        turned = [n ^ 1 for n in reversed(nodes)]
        left_end[turned[0]] = (ci, turned)
    cand_nodes = np.array(sorted(left_end))

    key_of = None
    if shred_truth is not None:   # grading only
        from .truthmap import build_truth_map
        tm = build_truth_map(root, frags, shred_truth)
        at = {(t["page"], t["row"], t["col"]): i for i, f in enumerate(inked) if (t := tm.get(f["id"]))}

        def key_of(a: int):
            t = tm.get(ids[a // 2])
            if not t:
                return None
            up = t["rot"] // 180
            if a % 2 == up:
                j = at.get((t["page"], t["row"], t["col"] + 1))
                return None if j is None else 2 * j + tm[ids[j]]["rot"] // 180
            j = at.get((t["page"], t["row"], t["col"] - 1))
            return None if j is None else 2 * j + 1 - tm[ids[j]]["rot"] // 180

    to_u8 = lambda im: np.clip((1 - im) * 255 + .5, 0, 255).astype(np.uint8)  # noqa: E731
    rng = random.Random(seed)
    qs, skipped_blank = [], 0
    for ci, nodes in enumerate(chains):
        a = nodes[-1]
        if float((P.R[a] ** 2).sum()) < min_edge_ink:   # no ink at the seam: nothing to judge
            skipped_blank += 1
            continue
        cs = cand_nodes[[left_end[c][0] != ci for c in cand_nodes]]
        sc = S[a, cs]
        ok = np.isfinite(sc)
        cs, sc = cs[ok], sc[ok]
        if len(cs) == 0:
            continue
        order = cs[np.argsort(-sc)][:k]
        ranked = [int(c) for c in order]
        shown = ranked[:]
        rng.shuffle(shown)
        left = nodes[-(left_ctx + 1):]
        left_u8 = [to_u8(_oriented_img(P.imgs[n // 2], n % 2)) for n in left]
        opts = [[to_u8(_oriented_img(P.imgs[n // 2], n % 2)) for n in left_end[c][1][:right_ctx + 1]] for c in shown]
        qn = len(qs)
        _render(left_u8, opts, qdir / f"q{qn:03d}_x1.png", 1)
        q = {"q": qn, "anchor": ids[a // 2], "anchor_node": a, "chain": ci,
             "options": {LETTERS[m]: {"id": ids[c // 2], "node": c, "orient": c % 2, "learned_rank": ranked.index(c) + 1}
                         for m, c in enumerate(shown)},
             "learned_top1": LETTERS[shown.index(ranked[0])]}
        if key_of is not None:
            t = key_of(a)
            q["answer"] = LETTERS[shown.index(t)] if t in shown else none_letter(len(shown))
            q["true_next_inked"] = t is not None
        qs.append(q)
    log.update({"chains": len(chains), "questions": len(qs), "skipped_blank_ends": skipped_blank})
    meta = {"prm": prm.__dict__, "k": k, "keep_p": keep_p, "log": log,
            "chains": [[int(n) for n in c] for c in chains]}
    if key_of is not None:
        meta["answer_in_shortlist"] = round(float(np.mean([q["answer"] != none_letter(len(q["options"])) for q in qs])), 3)
        meta["learned_top1_acc"] = round(float(np.mean([q["learned_top1"] == q["answer"] for q in qs])), 3)
    (root / "questions.json").write_text(json.dumps({"meta": meta, "questions": qs}, indent=1, default=int))
    return {"questions": len(qs), **{k2: meta.get(k2) for k2 in ("answer_in_shortlist", "learned_top1_acc")}, "log": log}


def finish_run(out: Path, answers_dir: Path, accept_conf: float = 0.9, rank_max: int = 2,
               forced: list | None = None, extra_log: dict | None = None, usage_extra: dict | None = None) -> dict:
    t0 = time.time()
    P, ch, prm, frags, inked, log, usage = judged_chains(out, answers_dir, accept_conf, rank_max)
    log.update(extra_log or {})
    if usage_extra:
        for k2 in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds"):
            usage[k2] = usage.get(k2, 0) + usage_extra.get(k2, 0)
    return finish(P, ch, prm, frags, inked, Path(out), log, t0, mode="hybrid",
                  client=f"Hybrid(judge answers: {answers_dir})", usage=usage, forced=forced)


def judged_chains(out: Path, answers_dir: Path, accept_conf: float = 0.9, rank_max: int = 2):
    """Confident solver chains plus the accepted left-right judgements (no blocks yet)."""
    root = Path(out)
    data = json.loads((root / "questions.json").read_text())
    meta = data["meta"]
    prm = Params(**meta["prm"])
    frags = json.loads((root / "fragments.json").read_text())
    inked = [f for f in frags if not f["blank"]]
    P = Pieces(root, inked)
    log = dict(meta["log"])
    ch = _confident_chains(P, prm, meta["keep_p"], {})
    answers = json.loads((answers_dir / "answers.json").read_text())
    acc = []
    for q in data["questions"]:
        a = answers.get(f"q{q['q']:03d}")
        if not a or a["choice"] is None or a["choice"] == none_letter(len(q["options"])):
            continue
        opt = q["options"].get(a["choice"])
        if opt is None or (a["confidence"] or 0) < accept_conf or opt["learned_rank"] > rank_max:
            continue
        acc.append((a["confidence"], q["anchor_node"], opt["node"]))
    applied = 0
    for conf, an, cn in sorted(acc, key=lambda x: -x[0]):
        if ch.try_join(an // 2, an % 2, cn // 2, cn % 2):
            ch.joins.append({"a": an // 2, "b": cn // 2, "ratio": 0.0, "D": 0.0, "p": None,
                             "conf": round(float(conf), 4), "status": "ai_judged"})
            applied += 1
    log.update({"judged_answers": len(answers), "accepted_judgements": len(acc), "applied_judged_joins": applied,
                "accept_conf": accept_conf, "rank_max": rank_max})
    usage = {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    sp = answers_dir / "log" / "spend.json"
    if sp.exists():
        usage = json.loads(sp.read_text())
    return P, ch, prm, frags, inked, log, usage

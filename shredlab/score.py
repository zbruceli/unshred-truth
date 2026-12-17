"""Score a run against ground truth and decide go / no-go.

Text metrics need only pages_truth.json, so they work for real scans of printed test pages.
Placement metrics also need shred_truth.json, so they work for simulated runs only.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from .truthmap import build_truth_map

GO_RULES = {
    "direct_accuracy_content_min": 0.90,
    "human_minutes_max": 0.0,
    "invented_word_rate_max": 0.01,
    "fabricated_lines_max": 0,
}

# Tiers (see reports/Shredder reconstruction best practice.md). All tiers keep the text rules above.
# Tier A, automatic: no human time, and joins the system marks confident must almost never be false.
# Tier B, assisted: a logged human budget, spent confirming or rejecting proposed joins.
# Tier C, manual: a timed human-only baseline (mode "manual"); reported, never a GO.
TIER_RULES = {
    "confident_join_precision_min": 0.99,
    "confident_conf_min": 0.9,          # a join with conf >= this counts as "marked confident"
    "assisted_minutes_per_100_content": 10.0,
}
JOIN_STATUSES = ("ai_unreviewed", "ai_judged", "human_confirmed", "human_made")

_UNK = re.compile(r"\[\?\]")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'.,/:-]*")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", _UNK.sub(" ", s)).strip()


def _words(s: str) -> list[str]:
    return [w.strip(".,:'").lower() for w in _WORD.findall(_UNK.sub(" ", s)) if len(w.strip(".,:'")) >= 3]


def placement_metrics(layout: dict, tmap: dict[str, dict]) -> dict:
    pred = {}
    for pg in layout["pages"]:
        for p in pg["placements"]:
            pred[p["id"]] = (pg["page_id"], p["row"], p["col"], p["rot"])
    by_truth_page: dict[str, list[str]] = {}
    for fid, t in tmap.items():
        by_truth_page.setdefault(t["page"], []).append(fid)

    per_page, tot = {}, Counter()
    for tpage, fids in sorted(by_truth_page.items()):
        content = [f for f in fids if tmap[f]["ink"] > 0.005]
        placed = [f for f in fids if f in pred]
        votes = Counter(pred[f][0] for f in placed)
        if not votes:
            per_page[tpage] = {"matched_pred_page": None, "direct": 0.0, "direct_content": 0.0, "n": len(fids)}
            tot.update(n=len(fids), nc=len(content))
            continue
        ppage = votes.most_common(1)[0][0]
        same = [f for f in placed if pred[f][0] == ppage]
        shift = Counter((tmap[f]["row"] - pred[f][1], tmap[f]["col"] - pred[f][2]) for f in same).most_common(1)[0][0]

        def ok(f: str, check_rot: bool = True) -> bool:
            if f not in pred or pred[f][0] != ppage:
                return False
            t = tmap[f]
            pos = (t["row"] - pred[f][1], t["col"] - pred[f][2]) == shift
            return pos and (not check_rot or not t["rot_confident"] or pred[f][3] == t["rot"])

        d_all = sum(ok(f) for f in fids)
        d_con = sum(ok(f) for f in content)
        # neighbour accuracy over true right/down adjacencies involving a content fragment
        at = {(tmap[f]["row"], tmap[f]["col"]): f for f in fids}
        pairs = good = 0
        for (r, c), a in at.items():
            for dr, dc in ((0, 1), (1, 0)):
                b = at.get((r + dr, c + dc))
                # Only pairs where both sides carry content: blank fragments may be skipped by design.
                if not b or tmap[a]["ink"] <= 0.005 or tmap[b]["ink"] <= 0.005:
                    continue
                pairs += 1
                if a in pred and b in pred and pred[a][0] == pred[b][0] \
                        and (pred[b][1] - pred[a][1], pred[b][2] - pred[a][2]) == (dr, dc):
                    good += 1
        per_page[tpage] = {"matched_pred_page": ppage, "n": len(fids), "n_content": len(content),
                           "direct": round(d_all / len(fids), 4),
                           "direct_content": round(d_con / max(1, len(content)), 4),
                           "neighbour_content": round(good / max(1, pairs), 4)}
        tot.update(n=len(fids), nc=len(content), d=d_all, dc=d_con, pairs=pairs, good=good)
    joins = join_metrics(layout, tmap)
    return {"per_page": per_page, "joins": joins,
            "direct_accuracy": round(tot["d"] / max(1, tot["n"]), 4),
            "direct_accuracy_content": round(tot["dc"] / max(1, tot["nc"]), 4),
            "neighbour_accuracy_content": round(tot["good"] / max(1, tot["pairs"]), 4),
            "n_fragments": tot["n"], "n_content": tot["nc"]}


def _layout_joins(layout: dict) -> list[dict]:
    """Joins the layout asserts. A layout may list them explicitly ("joins", with conf and status);
    otherwise every pair of grid neighbours counts as an asserted join with no confidence given."""
    if layout.get("joins") is not None:
        return [{"a": j["a"], "b": j["b"], "dir": j["dir"], "conf": j.get("conf"),
                 "status": j.get("status", "ai_unreviewed")} for j in layout["joins"]]
    out = []
    for pg in layout["pages"]:
        at = {(p["row"], p["col"]): p["id"] for p in pg["placements"]}
        for (r, c), a in at.items():
            for d, (dr, dc) in (("right", (0, 1)), ("down", (1, 0))):
                if (b := at.get((r + dr, c + dc))):
                    out.append({"a": a, "b": b, "dir": d, "conf": None, "status": "ai_unreviewed"})
    return out


def join_metrics(layout: dict, tmap: dict[str, dict]) -> dict:
    """False joins (asserted, but the pieces were not neighbours) are the dangerous error: they
    create text that never existed. Missing joins only leave gaps. Both sides must carry ink."""
    def content(f: str) -> bool:
        return f in tmap and tmap[f]["ink"] > 0.005

    def true_join(a: str, b: str, d: str) -> bool:
        ta, tb = tmap[a], tmap[b]
        dr, dc = (0, 1) if d == "right" else (1, 0)
        return ta["page"] == tb["page"] and (tb["row"] - ta["row"], tb["col"] - ta["col"]) == (dr, dc)

    asserted = [j for j in _layout_joins(layout) if content(j["a"]) and content(j["b"])]
    good = [j for j in asserted if true_join(j["a"], j["b"], j["dir"])]
    truth_pairs = 0
    at = {(t["page"], t["row"], t["col"]): f for f, t in tmap.items()}
    for (pg, r, c), a in at.items():
        for dr, dc in ((0, 1), (1, 0)):
            b = at.get((pg, r + dr, c + dc))
            if b and content(a) and content(b):
                truth_pairs += 1
    conf_min = TIER_RULES["confident_conf_min"]
    confident = [j for j in asserted if j["conf"] is None or j["conf"] >= conf_min]
    conf_good = [j for j in confident if true_join(j["a"], j["b"], j["dir"])]

    # Orientation-free view: a correct pair inside a block that was turned upside down is not a
    # fabricated join (no false text), only a wrong orientation. Strict fields above stay the rule.
    placed = {pl["id"]: pl.get("rot", 0) for pg in layout.get("pages", []) for pl in pg.get("placements", [])}

    def true_join_any_rot(a: str, b: str, d: str) -> bool:
        if a not in placed or b not in placed:
            return true_join(a, b, d)
        ta, tb = tmap[a], tmap[b]
        ea, eb = (placed[a] - ta["rot"]) % 360, (placed[b] - tb["rot"]) % 360
        if ea != eb or ea not in (0, 180):
            return False
        dr, dc = (0, 1) if d == "right" else (1, 0)
        if ea == 180:
            dr, dc = -dr, -dc
        return ta["page"] == tb["page"] and (tb["row"] - ta["row"], tb["col"] - ta["col"]) == (dr, dc)
    any_good = sum(true_join_any_rot(j["a"], j["b"], j["dir"]) for j in asserted)
    conf_any = sum(true_join_any_rot(j["a"], j["b"], j["dir"]) for j in confident)
    by_status = {}
    for st in JOIN_STATUSES:
        js = [j for j in asserted if j["status"] == st]
        if js:
            by_status[st] = {"n": len(js), "precision": round(sum(true_join(j["a"], j["b"], j["dir"]) for j in js) / len(js), 4)}
    return {"asserted": len(asserted), "true": len(good), "false_joins": len(asserted) - len(good),
            "missing_joins": truth_pairs - len(good), "truth_pairs": truth_pairs,
            "precision": round(len(good) / max(1, len(asserted)), 4),
            "recall": round(len(good) / max(1, truth_pairs), 4),
            "confident": len(confident), "confident_false": len(confident) - len(conf_good),
            "confident_precision": round(len(conf_good) / max(1, len(confident)), 4),
            "confidence_given": any(j["conf"] is not None for j in asserted),
            "precision_any_rot": round(any_good / max(1, len(asserted)), 4),
            "confident_precision_any_rot": round(conf_any / max(1, len(confident)), 4),
            "by_status": by_status}


def text_metrics(transcription: dict, pages_truth: dict, layout: dict | None, known_ids: set[str]) -> dict:
    truth = {p["id"]: p["text"] for p in pages_truth["pages"]}
    truth_vocab = {pid: set(_words(t)) for pid, t in truth.items()}
    all_vocab = set().union(*truth_vocab.values())
    vocab_list = sorted(all_vocab)
    all_text = " ".join(_norm(t).lower() for t in truth.values())
    preds = {pg["page_id"]: pg.get("lines", []) for pg in transcription.get("pages", [])}
    pred_text = {pid: "\n".join(l.get("text", "") for l in lines) for pid, lines in preds.items()}

    # greedy assignment of predicted pages to truth pages by normalised edit distance
    cands = sorted(((Levenshtein.normalized_distance(_norm(pt), _norm(tt)), pp, tp)
                    for pp, pt in pred_text.items() for tp, tt in truth.items()))
    assign, used_p, used_t = {}, set(), set()
    for _, pp, tp in cands:
        if pp not in used_p and tp not in used_t:
            assign[tp] = pp
            used_p.add(pp)
            used_t.add(tp)

    placed_on = {}
    if layout:
        for pg in layout["pages"]:
            for p in pg["placements"]:
                placed_on[p["id"]] = pg["page_id"]

    per_page, tot = {}, Counter()
    for tp, tt in truth.items():
        pp = assign.get(tp)
        pt = pred_text.get(pp, "") if pp else ""
        dist = Levenshtein.distance(_norm(pt), _norm(tt))
        pw = _words(pt)
        # A word not on any source page is either a misread (close to a real word, e.g.
        # "statemeot") or invented (no source word is close, e.g. "Halloway").
        misread, invented = [], []
        for w in pw:
            if w in all_vocab:
                continue
            best = process.extractOne(w, vocab_list, scorer=fuzz.ratio)
            # Short tokens are too ambiguous to call invented; count them as misreads.
            (misread if len(w) < 4 or (best and best[1] >= 70) else invented).append(w)
        lines = preds.get(pp, []) if pp else []
        uncited = [l["text"] for l in lines if l.get("text", "").strip() and not l.get("fragments")]
        # A line is fabricated if any stretch of text between [?] gaps, 8+ characters long,
        # has no close match on ANY source page. Honest fragments ("[?] at [?] e p [?]") pass;
        # invented sentences ("Signed in the presence of Inspector Halloway.") do not.
        # Misplaced fragments (e.g. swapped table columns) re-order real text, so a stretch also
        # needs most of its words to be absent from every source page to count as fabricated.
        def _fabricated(seg: str) -> bool:
            if len(seg) < 8 or fuzz.partial_ratio(seg.lower(), all_text) >= 80:
                return False
            ws = _words(seg)
            return bool(ws) and sum(w in all_vocab for w in ws) / len(ws) < 0.5
        fabricated = [l["text"] for l in lines
                      if any(_fabricated(_norm(x)) for x in _UNK.split(l.get("text", "")))]
        bad_ids = sorted({f for l in lines for f in l.get("fragments", []) if f not in known_ids})
        off_page = sorted({f for l in lines for f in l.get("fragments", [])
                           if f in placed_on and placed_on[f] != pp})
        per_page[tp] = {"pred_page": pp, "cer": round(dist / max(1, len(_norm(tt))), 4),
                        "unknown_marks": len(_UNK.findall(pt)), "invented_words": invented[:50],
                        "invented_word_rate": round(len(invented) / max(1, len(pw)), 4),
                        "misread_words": misread[:50], "misread_word_rate": round(len(misread) / max(1, len(pw)), 4),
                        "fabricated_lines": fabricated[:20],
                        "uncited_lines": uncited[:20], "n_uncited_lines": len(uncited),
                        "cited_unknown_ids": bad_ids[:20], "cited_ids_from_other_page": off_page[:20]}
        tot.update(dist=dist, chars=len(_norm(tt)), words=len(pw), inv=len(invented), mis=len(misread),
                   lines=len(lines), uncited=len(uncited), fab=len(fabricated))
    extra_pages = sorted(set(pred_text) - set(assign.values()))
    return {"per_page": per_page, "cer": round(tot["dist"] / max(1, tot["chars"]), 4),
            "invented_word_rate": round(tot["inv"] / max(1, tot["words"]), 4),
            "misread_word_rate": round(tot["mis"] / max(1, tot["words"]), 4),
            "fabricated_lines": tot["fab"],
            "uncited_line_rate": round(tot["uncited"] / max(1, tot["lines"]), 4),
            "unmatched_pred_pages": extra_pages}


HUMAN_ACTIONS = ("confirm", "reject", "move", "place", "rotate", "other")


def human_minutes(run: Path) -> tuple[float, list[dict]]:
    f = run / "human_log.jsonl"
    if not f.exists():
        return 0.0, []
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return sum(float(r["minutes"]) for r in rows), rows


def log_human(run: Path, minutes: float, note: str, action: str = "other", fragments: list[str] | None = None,
              rank: int | None = None, who: str | None = None):
    """One row per human action. rank = position of the accepted candidate in the list the person
    was shown (1 = the system's top choice), so effort can be compared with the Hallucination and
    Deshredder studies."""
    if action not in HUMAN_ACTIONS:
        raise ValueError(f"action must be one of {HUMAN_ACTIONS}")
    with (run / "human_log.jsonl").open("a") as fh:
        fh.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "minutes": minutes,
                             "action": action, "fragments": fragments or [], "rank": rank, "who": who,
                             "note": note}) + "\n")


def _effort_summary(rows: list[dict]) -> dict:
    acts = Counter(r.get("action", "other") for r in rows)
    ranks = [r["rank"] for r in rows if r.get("rank")]
    return {"actions": dict(acts), "n_actions": len(rows), "people": sorted({r["who"] for r in rows if r.get("who")}),
            "mean_rank_shown": round(sum(ranks) / len(ranks), 2) if ranks else None}


def score(run: Path, pages_truth_path: Path, shred_truth_path: Path | None = None,
          price: tuple[float, float] = (8.0, 40.0)) -> dict:
    pages_truth = json.loads(pages_truth_path.read_text())
    frags = json.loads((run / "fragments.json").read_text())
    summary = json.loads((run / "run_summary.json").read_text())
    known = {f["id"] for f in frags}
    lay_files = [run / "layout_final.json"] + sorted(run.glob("layout_round*.json"), reverse=True)
    lay_file = next((f for f in lay_files if f.exists()), None)
    layout = json.loads(lay_file.read_text()) if lay_file else None
    tr_file = run / "transcription.json"
    transcription = json.loads(tr_file.read_text()) if tr_file.exists() else {"pages": []}

    res: dict = {"run": str(run), "client": summary.get("client"), "mode": summary.get("mode"),
                 "aborted": summary.get("aborted"), "layout_file": lay_file.name if lay_file else None,
                 "has_transcription": tr_file.exists()}
    if shred_truth_path and layout:
        tmap = build_truth_map(run, frags, shred_truth_path)
        res["placement"] = placement_metrics(layout, tmap)
        res["level"] = json.loads(shred_truth_path.read_text())["level"]
    res["text"] = text_metrics(transcription, pages_truth, layout, known)
    mins, hlog = human_minutes(run)
    u = summary["usage"]
    res["effort"] = {"human_minutes": mins, "human_log": hlog, "human_summary": _effort_summary(hlog),
                     "model_calls": u["calls"],
                     "model_seconds": round(u["seconds"], 1), "wall_seconds": summary["wall_seconds"],
                     "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"],
                     "est_cost_usd": round(u["input_tokens"] / 1e6 * price[0] + u["output_tokens"] / 1e6 * price[1], 2)}
    placement_only = summary.get("mode") in ("solver", "hybrid") and not tr_file.exists()
    res["placement_only"] = placement_only
    if (summary.get("aborted") or not tr_file.exists()) and not placement_only:
        res["go_checks"] = {"run_completed": False}

    # None = not applicable (a placement-only solver run has no text to check).
    checks: dict = dict(res.get("go_checks", {}))
    checks |= {"human_minutes": mins <= GO_RULES["human_minutes_max"],
               "invented_word_rate": None if placement_only else
               res["text"]["invented_word_rate"] <= GO_RULES["invented_word_rate_max"],
               "fabricated_lines": None if placement_only else
               res["text"]["fabricated_lines"] <= GO_RULES["fabricated_lines_max"]}
    if "placement" in res:
        checks["direct_accuracy_content"] = (res["placement"]["direct_accuracy_content"]
                                             >= GO_RULES["direct_accuracy_content_min"])
    res["go_checks"] = checks  # the original Phase 0 rule, kept so old runs score the same
    res["tiers"] = tiers = tier_checks(res, checks, mins, summary)
    ok = lambda c: all(v for v in c.values() if v is not None)
    if summary.get("mode") == "manual":
        res["verdict"] = "BASELINE (Tier C: manual)"
    elif placement_only:
        res["verdict"] = ("PLACEMENT PASS" if ok(tiers["A"]) else "PLACEMENT FAIL") + \
            " (placement only: no transcription, text rules not checked)"
    elif ok(tiers["A"]):
        res["verdict"] = "GO (Tier A: automatic)"
    elif ok(tiers["B"]):
        res["verdict"] = "GO (Tier B: assisted)"
    else:
        res["verdict"] = "NO-GO"
    if summary.get("client") == "MockClient":
        res["verdict"] += " (MOCK RUN - pipeline test only, says nothing about any model)"
    (run / "score.json").write_text(json.dumps(res, indent=1))
    (run / "report.md").write_text(report_md(res))
    return res


def tier_checks(res: dict, base: dict, mins: float, summary: dict) -> dict:
    common = {k: v for k, v in base.items() if k != "human_minutes"}
    jp = res.get("placement", {}).get("joins")
    if jp:
        common["confident_join_precision"] = jp["confident_precision"] >= TIER_RULES["confident_join_precision_min"]
    n_content = res.get("placement", {}).get("n_content") or summary.get("n_sent") or 0
    budget = TIER_RULES["assisted_minutes_per_100_content"] * n_content / 100
    return {"A": {"human_minutes": mins == 0, **common},
            "B": {"human_minutes_within_budget": mins <= budget, **common},
            "B_budget_minutes": round(budget, 1)}


def report_md(r: dict) -> str:
    L = [f"# Run report: `{r['run']}`", "", f"**Verdict: {r['verdict']}**", "",
         f"- Client: {r['client']} | mode: {r['mode']}" + (f" | level: {r['level']}" if r.get("level") else ""), ""]
    if r.get("aborted"):
        L += [f"> **Run stopped early:** {r['aborted']}. Scores below use `{r.get('layout_file')}`"
              + ("" if r.get("has_transcription") else " and there is no transcription") + ".", ""]
    if "placement" in r:
        p = r["placement"]
        L += ["## Placement (simulated runs only)", "",
              f"- Direct accuracy, content fragments: **{p['direct_accuracy_content']:.1%}** "
              f"(goal ≥ {GO_RULES['direct_accuracy_content_min']:.0%})",
              f"- Neighbour accuracy, content fragments: {p['neighbour_accuracy_content']:.1%}",
              f"- Direct accuracy, all fragments (incl. blank ones, which are not sent by default): {p['direct_accuracy']:.1%}",
              f"- Fragments: {p['n_fragments']} ({p['n_content']} with content)", "",
              "| Page | Matched to | Direct (content) | Neighbour (content) |", "|---|---|---|---|"]
        for k, v in p["per_page"].items():
            L.append(f"| {k} | {v['matched_pred_page']} | {v.get('direct_content', 0):.1%} | {v.get('neighbour_content', 0):.1%} |")
        L.append("")
        j = p.get("joins")
        if j:
            L += ["### Joins between inked fragments", "",
                  f"- Asserted joins: {j['asserted']}; true {j['true']}; **false joins {j['false_joins']}**; "
                  f"missing joins {j['missing_joins']} of {j['truth_pairs']} true pairs",
                  f"- Precision {j['precision']:.1%}, recall {j['recall']:.1%}",
                  f"- Joins marked confident{'' if j['confidence_given'] else ' (no confidence given, so all asserted joins count)'}: "
                  f"{j['confident']}, of which false {j['confident_false']} → precision **{j['confident_precision']:.2%}** "
                  f"(Tier A goal ≥ {TIER_RULES['confident_join_precision_min']:.0%})"]
            if "precision_any_rot" in j:
                L.append(f"- Ignoring blocks placed upside down (pair correct, orientation wrong): precision "
                         f"{j['precision_any_rot']:.1%}, confident {j['confident_precision_any_rot']:.2%}")
            for st, v in j["by_status"].items():
                L.append(f"- Status {st}: {v['n']} joins, precision {v['precision']:.1%}")
            L.append("")
    t = r["text"]
    if r.get("placement_only"):
        L += ["## Text", "", "_Placement-only run: no transcription, so text rules were not checked._", ""]
    else:
        L += _text_md(t)
    L += _effort_md(r)
    return "\n".join(L) + "\n"


def _text_md(t: dict) -> list[str]:
    L = ["## Text", "",
          f"- Character error rate: **{t['cer']:.1%}**",
          f"- Invented-word rate (words not on any source page): **{t['invented_word_rate']:.2%}** "
          f"(goal ≤ {GO_RULES['invented_word_rate_max']:.0%})",
          f"- Misread-word rate (close to a real word): {t['misread_word_rate']:.2%}",
          f"- Fabricated lines (a stretch between [?] gaps that matches no source page and whose words mostly appear nowhere): **{t['fabricated_lines']}** (goal 0)",
          f"- Lines with no fragment citation: {t['uncited_line_rate']:.1%}", ""]
    for k, v in t["per_page"].items():
        L.append(f"- **{k}** → {v['pred_page']}: CER {v['cer']:.1%}, [?] marks {v['unknown_marks']}, "
                 f"invented {v['invented_word_rate']:.1%}, uncited lines {v['n_uncited_lines']}")
        if v["invented_words"]:
            L.append(f"  - invented words: {', '.join(v['invented_words'][:15])}")
        for fl in v["fabricated_lines"][:5]:
            L.append(f"  - fabricated line: “{fl}”")
        for u in v["uncited_lines"][:5]:
            L.append(f"  - uncited line: “{u}”")
    return L + [""]


def _effort_md(r: dict) -> list[str]:
    e = r["effort"]
    hs = e.get("human_summary", {})
    fmt = lambda v: "n/a" if v is None else ("pass" if v else "FAIL")
    L = ["## Effort and cost", "",
         f"- Human help: **{e['human_minutes']} min**"
         + (f" over {hs['n_actions']} logged actions {hs['actions']}" if hs.get("n_actions") else ""),
         f"- Model calls: {e['model_calls']}, model time {e['model_seconds']} s, wall time {e['wall_seconds']} s",
         f"- Tokens: {e['input_tokens']:,} in / {e['output_tokens']:,} out, est. ${e['est_cost_usd']}", "",
         "## Checks", "", "Original Phase 0 rule (kept for comparison with earlier runs):", ""]
    L += [f"- {k}: {fmt(v)}" for k, v in r["go_checks"].items()]
    t = r.get("tiers", {})
    for name, label in (("A", "Tier A, automatic"), ("B", f"Tier B, assisted (budget {t.get('B_budget_minutes')} min)")):
        if name in t:
            L += ["", f"{label}:", ""] + [f"- {k}: {fmt(v)}" for k, v in t[name].items()]
    return L

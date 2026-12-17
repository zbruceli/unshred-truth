"""The reconstruction protocol.

assisted mode (default, machine-checkable):
  1. segment scans -> ID-labelled fragments, drop automatically-detected blanks
  2. LAYOUT: model groups fragments into pages and places them on a grid
  3. REFINE x N: we render the model's layout and show it back; model corrects it
  4. TRANSCRIBE: model transcribes each page, citing fragment IDs per line

raw mode (replicates the X-post setup): the scans go straight to the model, which returns
a transcription only. It can only be scored on text, not on placement.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from .imgutil import ensure_dir, load_font
from .model import BaseClient, Part
from .segment import contact_sheets, segment

INSTRUCTIONS = """You are taking part in a controlled, fully logged feasibility test of shredded-document reconstruction.
Rules:
1. Use only the visual evidence in the images provided. Do not use outside knowledge to fill in content.
2. Never invent text. Where text is missing, cut away or illegible, write [?] in its place.
3. In transcriptions, every line must list the fragment IDs it was read from (when IDs exist).
4. Reply with one JSON object only, matching the schema in the request. No prose outside the JSON."""

LAYOUT_SCHEMA = """{
  "pages": [
    {"page_id": "A", "description": "short visual description of the page",
     "rows": <int>, "cols": <int>,
     "placements": [{"id": "F0001", "row": <int>, "col": <int>, "rot": 0|90|180|270}]}
  ],
  "unplaced": ["F0123"],
  "notes": "anything uncertain"
}"""

TRANSCRIPT_SCHEMA = """{
  "pages": [
    {"page_id": "A",
     "lines": [{"text": "line text, [?] for any missing or illegible part", "fragments": ["F0001", "F0002"]}]}
  ]
}"""


def layout_prompt(n: int, n_blank: int, cell: tuple[int, int], mm: str | None) -> str:
    return f"""The attached contact sheets show {n} paper fragments from a cross-cut shredder. They come from an unknown number of pages.
Each fragment is labelled above with its ID in yellow (for example F0123). Every fragment has been cropped and turned so its long axis is vertical. A fragment may still be upside down, or turned 90 degrees if it is nearly square.
{n_blank} fragments that an automatic filter judged blank (no ink) were left out. Typical fragment size is {cell[0]}x{cell[1]} px{f' ({mm})' if mm else ''}.
Edge fragments can be shorter or narrower than the rest.

Task: group the fragments into their source pages and place each one on that page's grid of cells. Row 0 is the top row and col 0 is the left column. Each cell holds one fragment.
"rot" is the number of degrees (0, 90, 180 or 270) to turn the fragment clockwise, as shown, so that it is upright on the page.
Use paper colour, ruled lines, font, ink colour, text continuity across edges and image content.
Use cells for blank fragments that were left out, too: leave them empty, but count them in rows and cols.

Reply with JSON in this schema:
{LAYOUT_SCHEMA}"""


REFINE_PROMPT = f"""The attached images render your current layout. Each page is drawn on its grid; dark cells are empty. Fragment IDs are printed small in each cell's corner.
Look for text lines that break between neighbouring cells, mismatched paper or ink, misaligned ruled lines, picture content that does not continue, and upside-down text.
Move, swap or rotate fragments to fix them. Return the full corrected layout in the same schema:
{LAYOUT_SCHEMA}"""

TRANSCRIBE_PROMPT = f"""Using the final rendered pages and the fragments you have seen, transcribe every page line by line, top to bottom.
Put [?] wherever text is missing or you cannot read it. Do not complete words or sentences from context unless the letters are visible.
List the fragment IDs each line was read from. Reply with JSON in this schema:
{TRANSCRIPT_SCHEMA}"""

RAW_PROMPT = f"""The attached images are flatbed scans of paper fragments from a cross-cut shredder. They come from an unknown number of pages.
Reconstruct the source documents and transcribe each page line by line, top to bottom. Put [?] wherever text is missing or you cannot read it.
There are no fragment IDs in this mode, so leave "fragments" as an empty list. Reply with JSON in this schema:
{TRANSCRIPT_SCHEMA}"""


def parse_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(s)


def fragment_is_blank(path: Path) -> bool:
    g = np.asarray(Image.open(path).convert("L"), np.float32)
    if min(g.shape) > 12:
        g = g[4:-4, 4:-4]  # ignore cut edges, which pick up dark background when scanned
    med = float(np.median(g))
    return med > 170 and float((g < med - 60).mean()) < 0.003


def validate_layout(obj: dict, known: set[str]) -> tuple[dict, list[str]]:
    issues, seen, pages = [], set(), []
    for pg in obj.get("pages", []):
        pls = []
        for p in pg.get("placements", []):
            fid = str(p.get("id", ""))
            if fid not in known:
                issues.append(f"unknown id {fid!r}")
                continue
            if fid in seen:
                issues.append(f"duplicate {fid}")
                continue
            try:
                r, c, rot = int(p["row"]), int(p["col"]), int(p.get("rot", 0)) % 360
            except (KeyError, TypeError, ValueError):
                issues.append(f"bad placement {p!r}")
                continue
            if rot % 90:
                issues.append(f"{fid}: rot {rot} rounded")
                rot = int(round(rot / 90) * 90) % 360
            seen.add(fid)
            pls.append({"id": fid, "row": r, "col": c, "rot": rot})
        if pls:
            rows = max(int(pg.get("rows", 0) or 0), max(p["row"] for p in pls) + 1)
            cols = max(int(pg.get("cols", 0) or 0), max(p["col"] for p in pls) + 1)
            pages.append({"page_id": str(pg.get("page_id", f"P{len(pages)}")),
                          "description": pg.get("description", ""), "rows": rows, "cols": cols,
                          "placements": pls})
    missing = sorted(known - seen)
    return {"pages": pages, "unplaced": missing, "notes": obj.get("notes", "")}, issues


def render_layout(layout: dict, root: Path, fidx: dict[str, dict], cell: tuple[int, int],
                  out_dir: Path, tag: str) -> list[Path]:
    out_dir = ensure_dir(out_dir)
    cw, ch = cell
    font = load_font("mono", 12)
    head = load_font("sans", 28)
    files = []
    for pg in layout["pages"]:
        W, H = pg["cols"] * cw, pg["rows"] * ch + 44
        img = Image.new("RGB", (W, H), (35, 35, 40))
        d = ImageDraw.Draw(img)
        d.text((8, 6), f"Page {pg['page_id']}  ({pg['rows']}x{pg['cols']})", font=head, fill=(255, 220, 0))
        for p in pg["placements"]:
            im = Image.open(root / fidx[p["id"]]["file"]).convert("RGB")
            if p["rot"]:
                im = im.rotate(-p["rot"], expand=True)
            im.thumbnail((cw, ch))
            x, y = p["col"] * cw, 44 + p["row"] * ch
            img.paste(im, (x, y))
            d.text((x + 1, y + 1), p["id"][1:], font=font, fill=(220, 0, 160))
        f = out_dir / f"{tag}_{pg['page_id']}.png"
        img.save(f)
        files.append(f)
    return files


ClientFactory = Callable[[Path, Path, list[dict]], BaseClient]


def run(scans: list[Path], out: Path, make_client: ClientFactory, mode: str = "assisted",
        rounds: int = 2, skip_blank: bool = True, particle_mm: str | None = None,
        render_max_side: int = 2400, scan_max_side: int | None = None, config: dict | None = None) -> dict:
    root = ensure_dir(out)
    t_start = time.time()
    (root / "config.json").write_text(json.dumps({"scans": [str(s) for s in scans], "mode": mode,
                                                  "rounds": rounds, "skip_blank": skip_blank,
                                                  **(config or {})}, indent=1))
    frags = segment(scans, root)
    for f in frags:
        f["blank"] = fragment_is_blank(root / f["file"])
    (root / "fragments.json").write_text(json.dumps(frags, indent=1))
    visible = [f for f in frags if not (skip_blank and f["blank"])]
    fidx = {f["id"]: f for f in frags}
    client = make_client(root / "log", root, frags)
    if hasattr(client, "set_visible"):
        client.set_visible([f["id"] for f in visible])  # type: ignore[attr-defined]
    summary: dict = {"mode": mode, "n_fragments": len(frags), "n_sent": len(visible),
                     "n_blank_skipped": len(frags) - len(visible), "issues": {}}

    try:
        if mode == "raw":
            parts = [Part(RAW_PROMPT)] + [Part(image=s, max_side=scan_max_side) for s in scans]
            text, _ = client.ask("raw", INSTRUCTIONS, parts)
            (root / "transcription.json").write_text(json.dumps(parse_json(text), indent=1))
        else:
            sheets = contact_sheets(visible, root, root / "sheets")
            ws = sorted(f["w"] for f in visible)
            hs = sorted(f["h"] for f in visible)
            cell = (ws[len(ws) // 2] + 2, hs[len(hs) // 2] + 2)
            known = {f["id"] for f in visible}

            parts = [Part(layout_prompt(len(visible), len(frags) - len(visible), cell, particle_mm))]
            parts += [Part(image=Path(s["file"])) for s in sheets]
            text, rid = client.ask("layout", INSTRUCTIONS, parts)
            layout, issues = validate_layout(parse_json(text), known)
            summary["issues"]["layout_0"] = issues
            (root / "layout_round0.json").write_text(json.dumps(layout, indent=1))
            renders = render_layout(layout, root, fidx, cell, root / "renders", "round0")

            for i in range(1, rounds + 1):
                parts = [Part(REFINE_PROMPT)] + [Part(image=r, max_side=render_max_side) for r in renders]
                text, rid = client.ask(f"refine{i}", INSTRUCTIONS, parts, previous_id=rid)
                layout, issues = validate_layout(parse_json(text), known)
                summary["issues"][f"layout_{i}"] = issues
                (root / f"layout_round{i}.json").write_text(json.dumps(layout, indent=1))
                renders = render_layout(layout, root, fidx, cell, root / "renders", f"round{i}")
            (root / "layout_final.json").write_text(json.dumps(layout, indent=1))

            parts = [Part(TRANSCRIBE_PROMPT)] + [Part(image=r, max_side=render_max_side) for r in renders]
            text, rid = client.ask("transcribe", INSTRUCTIONS, parts, previous_id=rid)
            (root / "transcription.json").write_text(json.dumps(parse_json(text), indent=1))
    except Exception as e:  # budget cap, incomplete response, bad JSON: keep partial results
        summary["aborted"] = f"{type(e).__name__}: {e}"
        print("RUN STOPPED:", summary["aborted"])

    summary["usage"] = client.usage
    summary["wall_seconds"] = round(time.time() - t_start, 1)
    summary["client"] = type(client).__name__
    (root / "run_summary.json").write_text(json.dumps(summary, indent=1))
    return summary

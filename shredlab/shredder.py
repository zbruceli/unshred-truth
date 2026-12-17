"""Simulated cross-cut shredder + 'scanner bed' scatter, with full ground truth.

Use this for dry runs and to calibrate difficulty before you shred real paper.
Particle sizes follow DIN 66399 security levels (typical cut dimensions).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

from .imgutil import ensure_dir, mm_to_px

# (width_mm, height_mm) of one particle. "strip-6" is a plain strip-cut for comparison.
LEVELS = {
    "strip-6": (6, 297),
    "P-3": (4, 60),
    "P-4": (4, 40),
    "P-5": (2, 15),
    "P-6": (0.8, 12),
}

BG = (22, 22, 26)  # dark scanner lid / cloth


def _ink_fraction(piece: np.ndarray, paper_level: float) -> float:
    g = piece.mean(axis=2)
    return float((g < paper_level - 60).mean())


def shred(pages_truth_path: Path, out: Path, level: str = "P-4", seed: int = 1,
          bed_mm: tuple[float, float] = (297, 420), gap_mm: float = 3.0,
          rot_jitter_deg: float = 4.0, kerf_px: int = 1) -> dict:
    """Cut every page into a grid of particles, shuffle across pages, and lay them out
    on as many scanner beds as needed. Writes scan_XX.png and shred_truth.json."""
    rng = random.Random(seed)
    out = ensure_dir(out)
    ptruth = json.loads(pages_truth_path.read_text())
    dpi = ptruth["dpi"]
    pw_mm, ph_mm = LEVELS[level]
    cw, ch = mm_to_px(pw_mm, dpi), mm_to_px(ph_mm, dpi)

    pieces = []
    for page in ptruth["pages"]:
        arr = np.asarray(Image.open(pages_truth_path.parent / page["file"]).convert("RGB"))
        H, W = arr.shape[:2]
        paper = float(np.median(arr))
        rows, cols = math.ceil(H / ch), math.ceil(W / cw)
        for r in range(rows):
            for c in range(cols):
                sub = arr[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
                # Blade kerf: the shredder destroys a thin line at each cut.
                if kerf_px:
                    sub = sub[kerf_px:sub.shape[0] - kerf_px or None, kerf_px:sub.shape[1] - kerf_px or None]
                if sub.size == 0:
                    continue
                pieces.append({
                    "truth_id": f"{page['id']}_r{r:02d}_c{c:02d}",
                    "page": page["id"], "row": r, "col": c,
                    "grid": [rows, cols],
                    "ink": round(_ink_fraction(sub, paper), 5),
                    "_img": sub,
                })
    rng.shuffle(pieces)

    bed_w, bed_h = mm_to_px(bed_mm[0], dpi), mm_to_px(bed_mm[1], dpi)
    gap = mm_to_px(gap_mm, dpi)
    scans: list[Image.Image] = []
    bed = None
    x = y = shelf_h = 0
    nprng = np.random.default_rng(seed)

    def new_bed():
        noise = nprng.normal(0, 3, (bed_h, bed_w, 1))
        a = np.clip(np.array(BG, np.float32)[None, None, :] + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(a)

    for p in pieces:
        flip = rng.choice([0, 180])
        jitter = rng.uniform(-rot_jitter_deg, rot_jitter_deg)
        im = Image.fromarray(p.pop("_img")).convert("RGBA")
        im = im.rotate(flip + jitter, resample=Image.Resampling.BICUBIC, expand=True)
        w, h = im.size
        if bed is None:
            bed, x, y, shelf_h = new_bed(), gap, gap, 0
        if x + w + gap > bed_w:
            x, y, shelf_h = gap, y + shelf_h + gap, 0
        if y + h + gap > bed_h:
            scans.append(bed)
            bed, x, y, shelf_h = new_bed(), gap, gap, 0
        bed.paste(im, (x, y), im)
        p.update({"scan": len(scans), "center": [x + w / 2, y + h / 2],
                  "flip": flip, "jitter_deg": round(jitter, 2)})
        x += w + gap
        shelf_h = max(shelf_h, h)
    if bed is not None:
        scans.append(bed)

    files = []
    for i, s in enumerate(scans):
        fn = f"scan_{i:02d}.png"
        s.save(out / fn, dpi=(dpi, dpi))
        files.append(fn)
    truth = {"level": level, "particle_mm": [pw_mm, ph_mm], "particle_px": [cw, ch],
             "kerf_px": kerf_px, "dpi": dpi, "pages_truth": str(pages_truth_path.resolve()),
             "scans": files, "pieces": pieces}
    (out / "shred_truth.json").write_text(json.dumps(truth, indent=1))
    return truth

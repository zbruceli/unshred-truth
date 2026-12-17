"""Map segmented fragment IDs back to simulator ground truth (simulated runs only).

Used by scoring, and by the mock model for dry runs. Never passed to a real model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .imgutil import rotate_cw


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def build_truth_map(run_root: Path, frags: list[dict], shred_truth_path: Path) -> dict[str, dict]:
    st = json.loads(shred_truth_path.read_text())
    ptruth_path = Path(st["pages_truth"])
    ptruth = json.loads(ptruth_path.read_text())
    page_imgs = {p["id"]: np.asarray(Image.open(ptruth_path.parent / p["file"]).convert("L"), np.float32)
                 for p in ptruth["pages"]}
    cw, ch = st["particle_px"]
    k = st["kerf_px"]
    by_scan: dict[int, list[dict]] = {}
    for p in st["pieces"]:
        by_scan.setdefault(p["scan"], []).append(p)

    mapping: dict[str, dict] = {}
    for f in frags:
        cands = by_scan.get(f["scan"], [])
        if not cands:
            continue
        cx, cy = f["center"]
        best = min(cands, key=lambda p: (p["center"][0] - cx) ** 2 + (p["center"][1] - cy) ** 2)
        if np.hypot(best["center"][0] - cx, best["center"][1] - cy) > max(cw, ch) / 2:
            continue
        r, c = best["row"], best["col"]
        orig = page_imgs[best["page"]][r * ch + k:(r + 1) * ch - k, c * cw + k:(c + 1) * cw - k]
        crop = np.asarray(Image.open(run_root / f["file"]).convert("L"), np.float32)
        scores = {}
        for deg in (0, 90, 180, 270):
            rc = rotate_cw(crop, deg)
            rc = np.asarray(Image.fromarray(rc).resize((orig.shape[1], orig.shape[0])), np.float32)
            scores[deg] = _ncc(rc, orig)
        rot = max(scores, key=lambda d: scores[d])
        mapping[f["id"]] = {"truth_id": best["truth_id"], "page": best["page"], "row": r, "col": c,
                            "rot": rot, "ink": best["ink"], "grid": best["grid"], "particle_px": [cw, ch],
                            "rot_confident": scores[rot] - sorted(scores.values())[-2] > 0.05}
    return mapping

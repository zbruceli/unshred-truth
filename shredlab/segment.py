"""Scan(s) of fragments on a dark background -> individual, deskewed, ID-labelled crops.

Works the same for simulated scans and real flatbed scans, provided the fragments
lie flat, do not overlap, and sit on a dark, matte background.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .imgutil import ensure_dir, load_font


def _bg_threshold(gray: np.ndarray, margin: int = 35) -> int:
    border = np.concatenate([gray[:20].ravel(), gray[-20:].ravel(), gray[:, :20].ravel(), gray[:, -20:].ravel()])
    return int(min(200, np.median(border) + margin))


def _extract(img: np.ndarray, cnt: np.ndarray) -> tuple[np.ndarray, dict]:
    (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
    x, y, bw, bh = cv2.boundingRect(cnt)
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + bw + pad), min(img.shape[0], y + bh + pad)
    sub = img[y0:y1, x0:x1]
    lc = (cx - x0, cy - y0)
    M = cv2.getRotationMatrix2D(lc, ang, 1.0)
    side = int(np.hypot(sub.shape[0], sub.shape[1])) + 2
    M[0, 2] += side / 2 - lc[0]
    M[1, 2] += side / 2 - lc[1]
    rot = cv2.warpAffine(sub, M, (side, side), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    iw, ih = int(round(w)) - 2, int(round(h)) - 2  # trim 1px of edge blending
    crop = cv2.getRectSubPix(rot, (max(iw, 1), max(ih, 1)), (side / 2, side / 2))
    if crop.shape[1] > crop.shape[0]:  # normalise: long axis vertical
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop, {"center": [float(cx), float(cy)], "min_rect": [float(w), float(h), float(ang)]}


def segment(scan_paths: list[Path], out: Path, min_area_px: int = 400) -> list[dict]:
    out = ensure_dir(out)
    frag_dir = ensure_dir(out / "fragments")
    frags: list[dict] = []
    for si, path in enumerate(scan_paths):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        th_val = _bg_threshold(gray)
        mask = (cv2.GaussianBlur(gray, (5, 5), 0) > th_val).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Stable reading order: top-to-bottom bands, then left-to-right.
        boxes = [(cv2.boundingRect(c), c) for c in contours if cv2.contourArea(c) >= min_area_px]
        boxes.sort(key=lambda b: (b[0][1] // 200, b[0][0]))
        for (_, cnt) in boxes:
            crop, meta = _extract(img, cnt)
            fid = f"F{len(frags) + 1:04d}"
            cv2.imwrite(str(frag_dir / f"{fid}.png"), crop)
            frags.append({"id": fid, "scan": si, "scan_file": str(path), "file": f"fragments/{fid}.png",
                          "w": crop.shape[1], "h": crop.shape[0], **meta})
    (out / "fragments.json").write_text(json.dumps(frags, indent=1))
    return frags


def contact_sheets(frags: list[dict], root: Path, out: Path, max_w: int = 2000, max_h: int = 2000,
                   gap: int = 14) -> list[dict]:
    """Tile fragments at native resolution onto sheets, each labelled with its ID."""
    out = ensure_dir(out)
    font = load_font("mono", 15)
    label_h = 20
    sheets, cur, x, y, row_h = [], [], gap, gap, 0

    def flush():
        if not cur:
            return
        H = max(yy + hh for _, _, yy, _, hh in cur) + gap
        sheet = Image.new("RGB", (max_w, H), (0, 0, 0))
        d = ImageDraw.Draw(sheet)
        for f, xx, yy, ww, hh in cur:
            im = Image.open(root / f["file"]).convert("RGB")
            sheet.paste(im, (xx, yy + label_h))
            d.text((xx, yy), f["id"], font=font, fill=(255, 220, 0))
        name = f"sheet_{len(sheets):02d}.png"
        sheet.save(out / name)
        sheets.append({"file": str(out / name), "ids": [f["id"] for f, *_ in cur]})
        cur.clear()

    for f in frags:
        cell_w = max(f["w"], 50)
        cell_h = f["h"] + label_h
        if x + cell_w + gap > max_w:
            x, y, row_h = gap, y + row_h + gap, 0
        if y > gap and y + cell_h + gap > max_h:  # a too-tall first row still shares one sheet
            flush()
            x, y, row_h = gap, gap, 0
        cur.append((f, x, y, cell_w, cell_h))
        x += cell_w + gap
        row_h = max(row_h, cell_h)
    flush()
    return sheets

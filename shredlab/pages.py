"""Generate the four Phase 0 test pages with exact ground-truth text.

All names, places and numbers are fictional and written for this test.
Each page records every rendered line with its bounding box so scoring
(and the mock model) know exactly what text sits where.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .imgutil import ensure_dir, load_font, mm_to_px

A4_MM = (210, 297)

LETTER = """14 March 1987

Dear Walter,

I am writing this from the back room of the shop because the front is still full of crates from the Tuesday delivery. You asked me to put down what I saw on the night of the ninth, so here it is, as plainly as I can manage.

At about twenty past eleven a grey estate car stopped outside the laundry on Fenwick Row. Two people got out. The taller one carried a long canvas bag and walked toward the canal path without looking back. The other stayed by the car and smoked three cigarettes, one after another, before driving off toward the ring road.

I did not see the taller one return. The next morning there was a green parcel tied with string on the step of number forty-two, and nobody on the row will admit to having left it there.

I have kept the receipt from the petrol station that the driver dropped. It is dated the ninth and shows pump four. I will give it to you on Friday if you still want it.

Yours, with apologies for the handwriting on the envelope,
Margaret Ellery"""

NOTE = """Thurs. - ring Dennis before 6
not the office number, use 0471 338 902
Tell him the van is at the Coldharbour yard,
bay 7, keys under the left wheel arch.
Do NOT mention the blue folder.
If he asks about Saturday say I was at
my sister's in Ashby until late.
Meet 9:15 at the bridge cafe, back table.
Bring the second set of plans + the cash
envelope (count it first - should be 1,850).
Burn this after."""

MEMO_HEAD = "INTERNAL MEMORANDUM"
MEMO_META = [
    "To: Site Security, Dock 3",
    "From: R. Okafor, Operations",
    "Ref: SEC-0412 / camera fault log",
]
MEMO_BODY = """Camera 3B on the east fence has failed four times since the start of the month, each time between 01:40 and 02:10. Maintenance found the cable cut cleanly on two occasions, which is not consistent with weather damage.

The still above was recovered from the last frame before the outage on the 22nd. It shows a figure near the fuel store, but the image is too dark to identify anyone.

Please log all vehicle movements at the east gate by hand until the camera is replaced, and report any further faults to me directly rather than through the helpdesk."""

LEDGER_ITEMS = [
    "Cash deposit", "Transfer to K. Varga", "Storage unit rent", "Fuel card",
    "Cheque 00418", "Transfer from Holt Ltd", "Hardware supplies", "Courier fee",
    "Cash withdrawal", "Transfer to Brightwater", "Vehicle hire", "Insurance",
    "Phone bill", "Consulting fee", "Refund", "Bank charge",
]


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    out: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        words, line = para.split(), ""
        for w in words:
            trial = (line + " " + w).strip()
            if draw.textlength(trial, font=font) <= width:
                line = trial
            else:
                out.append(line)
                line = w
        out.append(line)
    return out


class _Page:
    def __init__(self, dpi: int, size_mm: tuple[float, float] = A4_MM, paper=(250, 249, 245)):
        self.dpi = dpi
        self.size_mm = size_mm
        self.w, self.h = mm_to_px(size_mm[0], dpi), mm_to_px(size_mm[1], dpi)
        self.img = Image.new("RGB", (self.w, self.h), paper)
        self.draw = ImageDraw.Draw(self.img)
        self.margin = mm_to_px(20, dpi)
        self.lines: list[dict] = []

    def pt(self, points: float) -> int:
        return int(round(points / 72 * self.dpi))

    def text_line(self, x: int, y: int, text: str, font, fill=(20, 20, 25)) -> int:
        if text:
            self.draw.text((x, y), text, font=font, fill=fill)
            x0, y0, x1, y1 = self.draw.textbbox((x, y), text, font=font)
            self.lines.append({"text": text, "bbox": [x0, y0, x1, y1]})
        asc, desc = font.getmetrics()
        return y + int((asc + desc) * 1.35)


def _letter(dpi: int) -> _Page:
    p = _Page(dpi)
    font = load_font("serif", p.pt(11.5))
    y = p.margin
    for line in _wrap(p.draw, LETTER, font, p.w - 2 * p.margin):
        y = p.text_line(p.margin, y, line, font)
    return p


def _ledger(dpi: int, seed: int) -> _Page:
    rng = random.Random(seed)
    p = _Page(dpi)
    head = load_font("mono", p.pt(13))
    font = load_font("mono", p.pt(10))
    y = p.text_line(p.margin, p.margin, "LEDGER - HARBOUR STREET ACCOUNT 7731", head)
    y = p.text_line(p.margin, y, "Statement period 01/02/1987 - 31/03/1987", font)
    y += p.pt(6)
    cols = [p.margin, p.margin + p.pt(80), p.margin + p.pt(140), p.margin + p.pt(380)]
    hdr = ["DATE", "REF", "DESCRIPTION", "AMOUNT"]
    row_y = y
    for cx, t in zip(cols, hdr):
        y = p.text_line(cx, row_y, t, font)
    p.draw.line([(p.margin, y - p.pt(3)), (p.w - p.margin, y - p.pt(3))], fill=(40, 40, 40), width=2)
    balance = 0.0
    for i in range(30):
        day, month = rng.randint(1, 28), rng.choice([2, 3])
        amt = round(rng.choice([-1, 1]) * rng.uniform(12, 2400), 2)
        balance += amt
        cells = [f"{day:02d}/{month:02d}/87", f"R{rng.randint(1000, 9999)}",
                 rng.choice(LEDGER_ITEMS), f"{amt:>10,.2f}"]
        row_y = y
        for cx, t in zip(cols, cells):
            y = p.text_line(cx, row_y, t, font)
    y += p.pt(4)
    p.text_line(cols[2], y, "CLOSING BALANCE", head)
    p.text_line(cols[3], y, f"{balance:>10,.2f}", head)
    return p


def _note(dpi: int, seed: int) -> _Page:
    """Handwriting-style note: script font, uneven baseline, slight per-line slant."""
    rng = random.Random(seed)
    p = _Page(dpi)
    p.img.paste((246, 240, 214), (0, 0, p.w, p.h))  # yellowish legal-pad paper
    for ly in range(p.margin, p.h, p.pt(24)):  # ruled lines
        p.draw.line([(0, ly), (p.w, ly)], fill=(170, 195, 225), width=2)
    font = load_font("hand", p.pt(17))
    y = p.margin + p.pt(4)
    for text in NOTE.split("\n"):
        x = p.margin + rng.randint(-p.pt(4), p.pt(10))
        # Render each line on its own layer, rotate slightly, paste
        tw = int(p.draw.textlength(text, font=font)) + 40
        th = p.pt(30)
        layer = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(layer).text((10, 4), text, font=font, fill=255)
        layer = layer.rotate(rng.uniform(-1.2, 1.2), resample=Image.Resampling.BICUBIC, expand=False)
        ink = Image.new("RGB", layer.size, (25, 40, 120))  # blue ballpoint
        p.img.paste(ink, (x, y), layer)
        bbox = layer.getbbox()
        if bbox:
            p.lines.append({"text": text, "bbox": [x + bbox[0], y + bbox[1], x + bbox[2], y + bbox[3]]})
        y += p.pt(24) + rng.randint(-p.pt(1), p.pt(1))
    return p


def _photo(w: int, h: int, seed: int) -> Image.Image:
    """A synthetic, low-light 'CCTV still': gradients, shapes, noise. Kept above ~70 luminance
    at the edges so fragments of it still separate from a dark scanner background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 95 + 60 * (xx / w) + 30 * np.sin(yy / h * 3.1)
    img = np.stack([base * 0.9, base, base * 0.85], -1)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.rectangle([int(w * .55), int(h * .35), int(w * .9), int(h * .85)], fill=(120, 118, 105))  # fuel store
    d.polygon([(int(w * .55), int(h * .35)), (int(w * .725), int(h * .2)), (int(w * .9), int(h * .35))], fill=(105, 100, 95))
    d.ellipse([int(w * .38), int(h * .42), int(w * .43), int(h * .5)], fill=(70, 70, 75))  # head
    d.rectangle([int(w * .37), int(h * .5), int(w * .44), int(h * .78)], fill=(72, 72, 78))  # body
    for i in range(0, w, max(4, w // 60)):
        d.line([(i, int(h * .9)), (i, h)], fill=(110, 110, 100), width=2)  # fence
    arr = np.asarray(pil).astype(np.float32) + rng.normal(0, 9, (h, w, 1))
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    ImageDraw.Draw(pil).text((10, 8), "CAM 3B  22/03/87  01:41:07", fill=(235, 235, 235),
                             font=load_font("mono", max(12, h // 22)))
    return pil


def _memo(dpi: int, seed: int) -> _Page:
    p = _Page(dpi)
    head = load_font("sans", p.pt(16))
    font = load_font("sans", p.pt(10.5))
    y = p.text_line(p.margin, p.margin, MEMO_HEAD, head)
    for m in MEMO_META:
        y = p.text_line(p.margin, y, m, font)
    p.draw.line([(p.margin, y), (p.w - p.margin, y)], fill=(30, 30, 30), width=3)
    y += p.pt(10)
    pw, ph = p.w - 2 * p.margin, int((p.w - 2 * p.margin) * 0.5)
    photo = _photo(pw, ph, seed)
    p.img.paste(photo, (p.margin, y))
    # The overlay text in the photo is part of the page text.
    p.lines.append({"text": "CAM 3B 22/03/87 01:41:07", "bbox": [p.margin, y, p.margin + pw // 2, y + ph // 10]})
    y += ph + p.pt(6)
    y = p.text_line(p.margin, y, "Fig. 1 - last frame before outage, 22 March", load_font("sans", p.pt(9)))
    y += p.pt(6)
    for line in _wrap(p.draw, MEMO_BODY, font, p.w - 2 * p.margin):
        y = p.text_line(p.margin, y, line, font)
    return p


def generate_pages(out: Path, dpi: int = 300, seed: int = 7, which: str = "phase0", n: int = 12) -> dict:
    """which: "phase0" (the original four test pages), "thijs" (pages like the viral demo: a form,
    an ID-style card, an invoice, a colour photo) or "corpus" (n random pages, held out from every
    test set, for calibrating thresholds and training edge models)."""
    if which == "phase0":
        makers = [("p1", "typed letter", lambda: _letter(dpi)),
                  ("p2", "ledger table", lambda: _ledger(dpi, seed)),
                  ("p3", "handwritten note", lambda: _note(dpi, seed)),
                  ("p4", "memo with photo", lambda: _memo(dpi, seed))]
    else:
        from .pagesets import corpus_makers, thijs_makers, train_makers
        makers = (thijs_makers(dpi, seed) if which == "thijs" else
                  train_makers(dpi, seed, n) if which == "train" else corpus_makers(dpi, seed, n))
    return write_set(out, dpi, makers)


def write_set(out: Path, dpi: int, makers) -> dict:
    out = ensure_dir(out)
    truth = {"dpi": dpi, "page_mm": A4_MM, "pages": []}
    images = []
    for pid, kind, make in makers:
        page = make()
        fname = f"{pid}.png"
        page.img.save(out / fname, dpi=(dpi, dpi))
        images.append(page.img)
        truth["pages"].append({
            "id": pid, "kind": kind, "file": fname,
            "size": [page.w, page.h], "size_mm": list(page.size_mm),
            "text": "\n".join(l["text"] for l in page.lines),
            "lines": page.lines,
        })
    # Pages of different sizes (card, photo) print at their true size: one PDF page each.
    images[0].save(out / "print_me.pdf", save_all=True, append_images=images[1:], resolution=dpi)
    (out / "pages_truth.json").write_text(json.dumps(truth, indent=2))
    return truth

"""Sealed three-document test in the style of the viral post: a colour photo print, a typed letter
and a card statement, cross-cut shredded together, laid out flat and photographed from above with a
phone (one JPEG). Everything is made from a secret seed; the answer key is encrypted as in
sealed.py. The agent is told nothing about how many documents there are or what they are.

  shredlab seal-test --kind three --out ~/shred_sealed3
  shredlab seal-score --sealed ~/shred_sealed3/sealed/answer_key.tar.enc --results ~/shred_sealed3/agent
"""
from __future__ import annotations

import io
import json
import math
import re
import secrets
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .imgutil import ensure_dir, load_font
from .pages import _Page

# ---------------------------------------------------------------- page 1: a photo print (no text)


def photo_page(dpi: int, rng) -> _Page:
    """A 6 x 4 inch colour print of a made-up outdoor scene: sky, hills, a house, trees, a dog,
    a ball, a fence. Every colour, size and position comes from rng."""
    p = _Page(dpi, size_mm=(152, 102), paper=(255, 255, 255))
    W, H = p.w, p.h
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    top = np.array([rng.uniform(60, 140), rng.uniform(120, 190), rng.uniform(200, 250)])
    bot = np.array([rng.uniform(170, 230), rng.uniform(190, 235), rng.uniform(220, 255)])
    t = (yy / H)[..., None]
    img = top * (1 - t) + bot * t
    # hills: two layers of smooth ridges
    for layer, (base, amp, col) in enumerate(((0.45, 0.08, (rng.uniform(70, 110), rng.uniform(120, 160), rng.uniform(60, 90))),
                                              (0.62, 0.06, (rng.uniform(60, 90), rng.uniform(130, 175), rng.uniform(40, 70))))):
        ph1, ph2, f1, f2 = rng.uniform(0, 6.3), rng.uniform(0, 6.3), rng.uniform(2, 5), rng.uniform(6, 11)
        ridge = H * (base + amp * np.sin(xx / W * f1 + ph1) + amp / 3 * np.sin(xx / W * f2 + ph2))
        tex = 10 * np.sin(xx / rng.uniform(5, 11)) * np.cos(yy / rng.uniform(4, 9))
        img = np.where((yy > ridge)[..., None], np.array(col) + tex[..., None] * np.array([0.6, 1, 0.4]), img)
    nrng = np.random.default_rng(rng.randrange(2**32))
    pil = Image.fromarray(np.clip(img + nrng.normal(0, 5, (H, W, 1)), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)

    def box(x0, y0, x1, y1):
        return [int(W * x0), int(H * y0), int(W * x1), int(H * y1)]
    sx, sy, sr = rng.uniform(0.05, 0.95), rng.uniform(0.06, 0.2), rng.uniform(0.04, 0.07)
    d.ellipse(box(sx - sr * 0.67, sy - sr, sx + sr * 0.67, sy + sr), fill=(255, int(rng.uniform(200, 240)), 90))
    for _ in range(rng.randint(1, 3)):                                     # clouds
        cx, cy = rng.uniform(0.05, 0.9), rng.uniform(0.05, 0.25)
        for k in range(3):
            d.ellipse(box(cx + 0.05 * k, cy - 0.04 * (k == 1), cx + 0.05 * k + 0.1, cy + 0.08), fill=(248, 249, 252))
    hx, hy, hw = rng.uniform(0.05, 0.3), rng.uniform(0.38, 0.48), rng.uniform(0.18, 0.25)
    wall = tuple(int(rng.uniform(150, 240)) for _ in range(3))
    roof = (int(rng.uniform(120, 190)), int(rng.uniform(30, 70)), int(rng.uniform(30, 60)))
    d.rectangle(box(hx, hy, hx + hw, hy + 0.25), fill=wall)
    d.polygon([(int(W * (hx - 0.02)), int(H * hy)), (int(W * (hx + hw / 2)), int(H * (hy - 0.14))),
               (int(W * (hx + hw + 0.02)), int(H * hy))], fill=roof)
    d.rectangle(box(hx + hw * 0.42, hy + 0.12, hx + hw * 0.58, hy + 0.25), fill=(90, 60, 40))   # door
    for wx in (0.1, 0.7):
        d.rectangle(box(hx + hw * wx, hy + 0.05, hx + hw * (wx + 0.2), hy + 0.12), fill=(180, 210, 235))
    for _ in range(rng.randint(2, 4)):                                     # trees
        tx, ty, ts = rng.uniform(0.35, 0.97), rng.uniform(0.35, 0.5), rng.uniform(0.06, 0.1)
        d.rectangle(box(tx - 0.008, ty, tx + 0.008, ty + 0.2), fill=(95, 65, 40))
        d.ellipse(box(tx - ts / 2, ty - ts * 1.2, tx + ts / 2, ty + 0.05),
                  fill=(int(rng.uniform(30, 70)), int(rng.uniform(100, 150)), int(rng.uniform(30, 60))))
    fy = rng.uniform(0.7, 0.8)                                             # fence
    for fx in np.arange(0, 1, 0.035):
        d.rectangle(box(fx, fy, fx + 0.012, fy + 0.1), fill=(235, 230, 220))
    d.rectangle(box(0, fy + 0.02, 1, fy + 0.035), fill=(235, 230, 220))
    dx, dy = rng.uniform(0.45, 0.7), rng.uniform(0.62, 0.7)               # dog
    fur = (int(rng.uniform(120, 200)), int(rng.uniform(80, 140)), int(rng.uniform(30, 80)))
    d.ellipse(box(dx, dy, dx + 0.2, dy + 0.14), fill=fur)
    for lx in (0.02, 0.06, 0.13, 0.17):
        d.rectangle(box(dx + lx, dy + 0.1, dx + lx + 0.025, dy + 0.22), fill=fur)
    d.ellipse(box(dx + 0.16, dy - 0.1, dx + 0.27, dy + 0.06), fill=fur)
    d.ellipse(box(dx + 0.2, dy - 0.05, dx + 0.215, dy - 0.03), fill=(20, 20, 20))
    d.ellipse(box(dx + 0.245, dy - 0.01, dx + 0.265, dy + 0.015), fill=(30, 20, 20))
    bx = rng.uniform(0.75, 0.9)
    d.ellipse(box(bx, 0.82, bx + 0.05, 0.89), fill=(int(rng.uniform(180, 240)), int(rng.uniform(20, 80)), 40))
    p.img = pil.filter(ImageFilter.GaussianBlur(0.8))
    p.draw = ImageDraw.Draw(p.img)
    return p


# ---------------------------------------------------------------- page 3: a card statement (fictional)

MERCHANTS = ("CORNER BAKERY|FUEL STATION 24|GREENLEAF GROCERS|CITY PARKING|BOOKSHOP ON MAIN|RIVERSIDE CAFE|"
             "HARDWARE DEPOT|PHARMACY PLUS|TRAIN TICKETS|ONLINE MARKET|PIZZA KITCHEN|GARDEN CENTRE|"
             "MOBILE TOP-UP|CINEMA 6|POST OFFICE|DRY CLEANERS|SPORTS SHOP|HOTEL LAKEVIEW|"
             "TAXI SERVICES|FLOWER STALL|MUSIC STREAMING|WATER BILL|BUTCHER & DELI|PET SUPPLIES").split("|")
STREETS = "Albion Street|Bramley Lane|Cotton Row|Elm Terrace|Foundry Road|Kiln Street|Linden Close|Orchard Row".split("|")
TOWNS = "Ashford Vale|Brookminster|Coldharbour|Dunmere|Eastwick Cross|Fallowfield".split("|")
NAMES = ("ALICE BARLOW|ARTHUR CARVER|CLARA DUNMORE|EDWIN FARRANT|GRACE HOLLINS|HAROLD INGRAM|IRENE JESSOP|"
         "LEONARD MALLORY|NORA OAKLEY|PERCY RADLEY|SYLVIA TOLLEY|VICTOR WARDLE").split("|")


class _TextPage(_Page):
    def row(self, y: int, cells: list[tuple[int, str, str]], font, fill=(20, 20, 25)) -> int:
        """Draw cells (x, text, align) on one row; record the row as ONE truth line."""
        parts = []
        for x, text, align in cells:
            if not text:
                continue
            tw = self.draw.textlength(text, font=font)
            xx = x - tw if align == "r" else x
            self.draw.text((xx, y), text, font=font, fill=fill)
            parts.append(text)
        if parts:
            self.lines.append({"text": "  ".join(parts), "bbox": [0, y, self.w, y + font.size]})
        asc, desc = font.getmetrics()
        return y + int((asc + desc) * 1.35)


def statement_page(dpi: int, rng) -> _Page:
    p = _TextPage(dpi)
    m = p.margin
    big, head = load_font("sans", p.pt(16)), load_font("sans", p.pt(10.5))
    font, small = load_font("sans", p.pt(9.5)), load_font("sans", p.pt(8))
    R = p.w - m
    blue = (20, 50, 120)
    p.draw.rectangle([m, m, R, m + p.pt(34)], fill=blue)
    p.draw.text((m + p.pt(10), m + p.pt(8)), "FERNHOLLOW CARD SERVICES", font=big, fill=(255, 255, 255))
    p.lines.append({"text": "FERNHOLLOW CARD SERVICES", "bbox": [m, m, R, m + p.pt(34)]})
    y = m + p.pt(44)
    name = rng.choice(NAMES)
    addr = [name, f"{rng.randint(2, 98)} {rng.choice(STREETS)}", rng.choice(TOWNS),
            f"{''.join(rng.choice('ABDEFGHJLNPRSTUWXYZ') for _ in range(2))}{rng.randint(1, 19)} "
            f"{rng.randint(1, 9)}{''.join(rng.choice('ABDEFGHJLNPRSTUWXYZ') for _ in range(2))}"]
    month = rng.randint(1, 12)
    year = rng.randint(2019, 2025)
    mname = "January February March April May June July August September October November December".split()[month - 1]
    last4 = f"{rng.randint(0, 9999):04d}"
    right = [f"Statement date: 28 {mname} {year}", f"Card number: **** **** **** {last4}",
             f"Account reference: {rng.randint(10**7, 10**8 - 1)}"]
    for k in range(max(len(addr), len(right))):
        y = p.row(y, [(m, addr[k] if k < len(addr) else "", "l"),
                      (m + int((R - m) * 0.5), right[k] if k < len(right) else "", "l")], head)
    y += p.pt(10)
    limit = rng.choice([1500, 2000, 2500, 3000, 4000, 5000])
    prev = round(rng.uniform(0, limit * 0.5), 2)
    p.draw.line([(m, y), (R, y)], fill=blue, width=3)
    y += p.pt(6)
    y = p.row(y, [(m, "TRANSACTIONS", "l")], head)
    y += p.pt(2)
    cx = [m, m + p.pt(70), m + p.pt(140), R]
    y = p.row(y, [(cx[0], "Date", "l"), (cx[1], "Posted", "l"), (cx[2], "Description", "l"),
                  (cx[3], "Amount", "r")], head, fill=blue)
    p.draw.line([(m, y - p.pt(3)), (R, y - p.pt(3))], fill=(120, 120, 130), width=2)
    spend = refunds = 0.0
    n = rng.randint(18, 24)
    days = sorted(rng.randint(1, 27) for _ in range(n))
    for dd in days:
        refund = rng.random() < 0.08
        amt = round(rng.uniform(2, 60) if rng.random() < 0.7 else rng.uniform(60, 400), 2)
        desc = rng.choice(MERCHANTS) + (" REFUND" if refund else "")
        if refund:
            refunds += amt
        else:
            spend += amt
        mon = mname[:3]
        y = p.row(y, [(cx[0], f"{dd:02d} {mon}", "l"), (cx[1], f"{min(28, dd + rng.randint(0, 2)):02d} {mon}", "l"),
                      (cx[2], desc, "l"), (cx[3], f"{'-' if refund else ''}{amt:,.2f}", "r")], font)
    paid = round(min(prev, rng.uniform(prev * 0.3, prev)), 2) if prev else 0.0
    new = round(prev - paid + spend - refunds, 2)
    y = p.row(y, [(cx[0], f"{rng.randint(1, 27):02d} {mname[:3]}", "l"), (cx[2], "PAYMENT RECEIVED - THANK YOU", "l"),
                  (cx[3], f"-{paid:,.2f}", "r")], font)
    p.draw.line([(m, y + p.pt(2)), (R, y + p.pt(2))], fill=blue, width=3)
    y += p.pt(10)
    y = p.row(y, [(m, "ACCOUNT SUMMARY", "l")], head)
    for label, val in (("Previous balance", prev), ("Payments", -paid), ("New purchases", spend),
                       ("Refunds", -refunds), ("New balance", new), ("Credit limit", float(limit)),
                       ("Available credit", round(limit - new, 2)),
                       ("Minimum payment due", round(max(5.0, new * 0.03), 2) if new > 0 else 0.0)):
        y = p.row(y, [(cx[0], label, "l"), (cx[3], f"{val:,.2f}", "r")], head if label == "New balance" else font)
    y = p.row(y, [(cx[0], f"Payment due by: 21 {('January February March April May June July August September October November December'.split()[month % 12])} {year + (month == 12)}", "l")], head)
    y += p.pt(14)
    for t in ("SPECIMEN - fictional statement made for a shredder test. Not a real account.",
              "Fernhollow Card Services is not a real company."):
        y = p.row(y, [(m, t, "l")], small, fill=(110, 110, 120))
    return p


# ---------------------------------------------------------------- phone photo of the laid-out shreds


def phone_photo(scan: Image.Image, rng, out_size=(8064, 6048), quality: int = 90) -> tuple[Image.Image, list]:
    """Turn a flat 300 dpi 'scanner bed' image into an overhead phone photo: the bed fills most of
    the frame with a slight perspective tilt and rotation, on a table, with uneven light, a warm
    colour cast, mild blur, sensor noise and JPEG compression. Returns the photo and the 3x3
    homography (scan px -> photo px) for the answer key."""
    import cv2
    W, H = out_size
    a = np.asarray(scan.convert("RGB")).astype(np.float32)
    h, w = a.shape[:2]
    scale = min(W * 0.9 / w, H * 0.9 / h)
    cx, cy = W / 2 + rng.uniform(-0.02, 0.02) * W, H / 2 + rng.uniform(-0.02, 0.02) * H
    ang = math.radians(rng.uniform(-3, 3))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = []
    for (x, y) in corners:
        dx, dy = (x - w / 2) * scale, (y - h / 2) * scale
        dst.append([cx + dx * math.cos(ang) - dy * math.sin(ang), cy + dx * math.sin(ang) + dy * math.cos(ang)])
    dst = np.array(dst, np.float32)
    k = 0.03 * min(W, H)                                   # keystone: the phone is not quite level
    dst += np.array([[rng.uniform(-k, k), rng.uniform(-k, k)] for _ in range(4)], np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    nrng = np.random.default_rng(rng.randrange(2**32))
    yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)     # table: dark wood-like grain, low resolution
    warp = 3 * np.sin(xx / rng.uniform(80, 140)) + 1.5 * np.sin(xx / rng.uniform(23, 37) + yy / rng.uniform(150, 260))
    grain = (30 + 6 * np.sin(yy / rng.uniform(9, 15) + warp) + 3 * np.sin(yy / rng.uniform(3, 5) + 2 * warp)
             + nrng.normal(0, 2.5, yy.shape))
    table = np.stack([grain * 1.25, grain * 0.95, grain * 0.75], -1)
    table = cv2.resize(table.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    # paper mask: bright pixels, closed so dark ink inside a piece stays paper; soft at the edges
    paper = (a.mean(2) > 60).astype(np.uint8)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    alpha = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), 0.8)
    photo = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    alpha = cv2.warpPerspective(alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
    # a faint contact shadow just below and right of each piece
    shadow = cv2.GaussianBlur(np.roll(np.roll(alpha[..., 0], 4, 0), 3, 1), (0, 0), 4)[..., None]
    table = table * (1 - 0.45 * shadow * (1 - alpha))
    photo = photo * alpha + table * (1 - alpha)
    # light: a broad gradient from one side plus vignette, and a warm cast
    gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    Y, X = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
    u, v = X / W - 0.5, Y / H - 0.5
    light = 1.0 + 0.12 * (gx * u + gy * v) * 2 - 0.35 * (u ** 2 + v ** 2)
    light = cv2.resize(light, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    cast = np.array([1.0, rng.uniform(0.96, 0.99), rng.uniform(0.88, 0.94)], np.float32)  # RGB, warm
    photo = photo * light * cast
    photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 0.9))
    photo += nrng.normal(0, 2.5, (H, W, 1)).astype(np.float32) + nrng.normal(0, 1.5, (H, W, 3)).astype(np.float32)
    img = Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0)
    return Image.open(io.BytesIO(buf.getvalue())), M.tolist()


PROMPT3 = """shreds.jpg is an overhead phone photo of paper that went through a cross-cut shredder. The
pieces were laid out flat, face up, on a table. Some pieces are upside down. You are not told how
many documents there were or what they were.

Reconstruct every document. You may write and run code and iterate as long as you need. Use only
shreds.jpg: do not read any other file on this computer.

Deliver, for each document you find (N = 1, 2, ...):
1. doc_N.png - the reassembled document
2. doc_N.txt - all of its text, line by line, in reading order; put [?] wherever you cannot read
   the pieces, and do not fill in words or numbers that are not visible (empty file if no text)
3. notes.md - one file: how many documents you found, what each is, your method, how long it
   took, and how confident you are in each part
"""


def make_three(tmp: Path, level: str) -> tuple[dict, dict, Image.Image, list]:
    """Pages from a secret seed, shredded together onto one bed, photographed. Returns
    (pages truth, shred truth, photo, homography)."""
    import random

    from .pages import write_set
    from .sealed import sealed_page
    from .shredder import shred
    rng = random.Random(secrets.randbits(64))
    makers = [("d_photo", "colour photo print", lambda: photo_page(300, rng)),
              ("d_letter", "typed letter", lambda: sealed_page(300, rng)),
              ("d_statement", "card statement", lambda: statement_page(300, rng))]
    rng.shuffle(makers)                                    # page ids do not reveal the order
    pt = write_set(tmp / "pages", 300, makers)
    seed = secrets.randbelow(10**9)
    for bed in ((520, 440), (560, 470), (600, 500), (640, 540), (700, 580)):
        st = shred(tmp / "pages" / "pages_truth.json", tmp / "shreds", level, seed=seed, bed_mm=bed, gap_mm=2.0)
        if len(st["scans"]) == 1:
            break
    else:
        raise SystemExit("pieces did not fit on one bed")
    scan = Image.open(tmp / "shreds" / "scan_00.png")
    a = np.asarray(scan.convert("L"))
    rows = np.nonzero((a > 80).any(1))[0]
    scan = scan.crop((0, 0, scan.width, min(scan.height, int(rows.max()) + 60)))
    photo, M = phone_photo(scan, rng)
    return pt, st, photo, M


def seal_three(out: Path, level: str, pw: str) -> dict:
    from .sealed import _openssl
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pt, st, photo, M = make_three(tmp, level)
        agent = ensure_dir(out / "agent")
        photo.save(agent / "shreds.jpg", format="JPEG", quality=95, subsampling=0)
        (agent / "PROMPT.txt").write_text(PROMPT3)
        st["pages_truth"] = "pages_truth.json"
        st["photo_homography"] = M
        files = [("pages_truth.json", (tmp / "pages" / "pages_truth.json").read_bytes()),
                 ("shred_truth.json", json.dumps(st).encode())]
        files += [(p["file"], (tmp / "pages" / p["file"]).read_bytes()) for p in pt["pages"]]
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in files:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        sealed = ensure_dir(out / "sealed")
        (sealed / "answer_key.tar.enc").write_bytes(_openssl([], buf.getvalue(), pw))
    return {"agent_folder": str(agent), "sealed": str(sealed / "answer_key.tar.enc"),
            "documents": 3, "pieces": len(st["pieces"]),
            "inked": int(sum(p["ink"] > 0.005 for p in st["pieces"])),
            "photo_px": list(photo.size)}


# ---------------------------------------------------------------- scoring


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def score_text(truth: str, hyp: str) -> dict:
    from rapidfuzz.distance import Levenshtein
    tl = [_norm(l) for l in truth.split("\n") if l.strip()]
    hl = [_norm(l) for l in hyp.split("\n") if l.strip()]
    tw = set(re.findall(r"[\w'&-]+", truth.lower()))
    hw = re.findall(r"[\w'&-]+", hyp.replace("[?]", " ").lower())
    num = re.compile(r"\d[\d,]*(?:\.\d+)?")
    tn = num.findall(truth)
    hn = num.findall(hyp.replace("[?]", " "))
    pool = list(tn)
    found = 0
    for x in hn:
        if x in pool:
            pool.remove(x)
            found += 1
    hs = set(hl)
    return {"truth_chars": len(_norm(truth)), "cer": round(Levenshtein.normalized_distance(_norm(truth), _norm(hyp)), 4),
            "truth_lines": len(tl), "lines_found_exactly": sum(l in hs for l in tl),
            "invented_words": sum(w not in tw for w in hw),
            "truth_numbers": len(tn), "numbers_found": found, "invented_numbers": len(hn) - found,
            "unreadable_marks": hyp.count("[?]")}


def _photo_similarity(truth_png: bytes, cand: Path) -> float:
    """Rough match of a reconstructed photo to the original: best normalised correlation of
    small grey thumbnails over the four right-angle rotations. 1 = identical, ~0 = unrelated."""
    t = Image.open(io.BytesIO(truth_png)).convert("L")
    c = Image.open(cand).convert("L")
    best = -1.0
    for k in range(4):
        cc = c.rotate(90 * k, expand=True)
        a = np.asarray(t.resize((96, 64), Image.Resampling.LANCZOS), np.float32).ravel()
        b = np.asarray(cc.resize((96, 64), Image.Resampling.LANCZOS), np.float32).ravel()
        a, b = a - a.mean(), b - b.mean()
        best = max(best, float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    return round(best, 3)


def score_three(key: dict[str, bytes], results: Path, reveal: Path | None = None) -> dict:
    pt = json.loads(key["pages_truth.json"])
    docs = sorted(results.glob("doc_*.txt"))
    texts = {d.stem: d.read_text(errors="replace") for d in docs}
    out = {"documents_returned": len(docs), "documents_true": len(pt["pages"]), "per_document": {}}
    from rapidfuzz.distance import Levenshtein
    used = set()
    for page in pt["pages"]:
        kind = page["kind"]
        if page["text"].strip():
            cands = [(Levenshtein.normalized_distance(_norm(page["text"]), _norm(t)), n) for n, t in texts.items() if n not in used]
            if not cands:
                out["per_document"][kind] = {"matched": None}
                continue
            d, name = min(cands)
            used.add(name)
            out["per_document"][kind] = {"matched": name, **score_text(page["text"], texts[name])}
        else:
            pngs = [p for p in results.glob("doc_*.png") if p.stem not in used]
            sims = sorted(((_photo_similarity(key[page["file"]], p), p.stem) for p in pngs), reverse=True)
            out["per_document"][kind] = {"matched": sims[0][1] if sims else None,
                                         "photo_similarity": sims[0][0] if sims else None,
                                         "note": "rough thumbnail correlation; compare by eye with --reveal"}
            if sims:
                used.add(sims[0][1])
    if reveal:
        reveal = ensure_dir(Path(reveal).expanduser())
        for page in pt["pages"]:
            (reveal / f"original_{page['kind'].replace(' ', '_')}.png").write_bytes(key[page["file"]])
            (reveal / f"original_{page['kind'].replace(' ', '_')}.txt").write_text(page["text"])
        out["revealed_to"] = str(reveal)
    return out

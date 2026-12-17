"""Extra page sets.

thijs: four pages that resemble the *kind* of material in the viral Astra demo (a tax-style form,
an ID-style card, an invoice and a colour photo of a dog), so we can test whether visually distinct,
colourful, graphic pages are easier than our dense Phase 0 pages. Everything is fictional and
generic: no real form, agency, company or card design is copied.

corpus: random pages for calibrating thresholds and training edge models. They never reuse the
test-page text, so nothing tuned on them leaks into a test score.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .imgutil import load_font
from .pages import _Page, _wrap


# ---------------------------------------------------------------- thijs-like set

def _form(dpi: int, seed: int) -> _Page:
    rng = random.Random(seed)
    p = _Page(dpi, paper=(252, 252, 250))
    W, m = p.w, p.margin
    green = (24, 92, 64)
    p.draw.rectangle([0, 0, W, p.pt(70)], fill=green)
    head = load_font("sans", p.pt(20))
    small = load_font("sans", p.pt(8.5))
    label = load_font("sans", p.pt(9))
    fill = load_font("mono", p.pt(11))
    p.draw.text((m, p.pt(18)), "SUPPLIER REGISTRATION FORM", font=head, fill=(255, 255, 255))
    p.lines.append({"text": "SUPPLIER REGISTRATION FORM", "bbox": [m, p.pt(18), W - m, p.pt(48)]})
    y = p.text_line(m, p.pt(84), "Northgate Freight Co. - Form NF-7 (rev. 2026)", label, fill=green)
    y = p.text_line(m, y, "Complete every box in capitals. Return to accounts within 14 days.", small)
    y += p.pt(8)
    fields = [("1 Legal name", "HOLLIS & DRAKE PRINTING LTD"), ("2 Trading name", "HD PRINT"),
              ("3 Street address", "17 QUARRY LANE, UNIT 4"), ("4 Town and postcode", "MARLOW HEATH  MH4 2QT"),
              ("5 Contact person", "PRIYA ANAND"), ("6 Telephone", "0193 552 0718"),
              ("7 Supplier tax reference", "77-4410938"), ("8 Bank sort code", "40-12-77"),
              ("9 Account number", "51883206")]
    box_h = p.pt(42)
    for lab, val in fields:
        p.draw.rectangle([m, y, W - m, y + box_h], outline=(60, 60, 60), width=3)
        p.text_line(m + p.pt(6), y + p.pt(4), lab, label, fill=(70, 70, 70))
        p.text_line(m + p.pt(12), y + p.pt(18), val, fill, fill=(20, 40, 140))
        y += box_h + p.pt(6)
    y += p.pt(6)
    y = p.text_line(m, y, "10 Business type (tick one)", label, fill=(70, 70, 70))
    opts = ["Sole trader", "Partnership", "Limited company", "Charity", "Other"]
    x = m
    pick = rng.randrange(len(opts))
    for i, o in enumerate(opts):
        b = p.pt(12)
        p.draw.rectangle([x, y, x + b, y + b], outline=(40, 40, 40), width=3)
        if i == pick:
            p.draw.line([(x + 3, y + b // 2), (x + b // 2, y + b - 3), (x + b + 4, y - 6)], fill=(20, 40, 140), width=5)
        p.text_line(x + b + p.pt(4), y - p.pt(1), o, small)
        x += p.pt(95)
    y += p.pt(30)
    p.draw.rectangle([m, y, W - m, y + p.pt(70)], fill=(232, 242, 236))
    y2 = p.text_line(m + p.pt(6), y + p.pt(6), "Declaration", label, fill=green)
    for line in _wrap(p.draw, "I confirm the details above are correct and that I am authorised to sign "
                      "for the business named in box 1.", small, W - 2 * m - p.pt(12)):
        y2 = p.text_line(m + p.pt(6), y2, line, small)
    y += p.pt(84)
    p.draw.line([(m, y + p.pt(40)), (m + p.pt(220), y + p.pt(40))], fill=(40, 40, 40), width=2)
    p.draw.line([(m + p.pt(260), y + p.pt(40)), (W - m, y + p.pt(40))], fill=(40, 40, 40), width=2)
    hand = load_font("hand", p.pt(22))
    p.draw.text((m + p.pt(10), y + p.pt(8)), "P. Anand", font=hand, fill=(20, 40, 140))
    p.lines.append({"text": "P. Anand", "bbox": [m, y, m + p.pt(200), y + p.pt(40)]})
    p.text_line(m + p.pt(270), y + p.pt(18), "09/11/2026", fill, fill=(20, 40, 140))
    p.text_line(m, y + p.pt(44), "Signature", small)
    p.text_line(m + p.pt(260), y + p.pt(44), "Date", small)
    return p


def _card(dpi: int, seed: int) -> _Page:
    rng = np.random.default_rng(seed)
    p = _Page(dpi, size_mm=(85.6, 54.0), paper=(214, 228, 240))
    W, H = p.w, p.h
    # guilloche-style background so every fragment carries some pattern
    yy, xx = np.mgrid[0:H, 0:W]
    wave = 0.5 + 0.5 * np.sin(xx / 23.0 + 3 * np.sin(yy / 41.0)) * np.cos(yy / 17.0)
    base = np.stack([200 + 20 * wave, 218 + 18 * wave, 236 + 10 * wave], -1)
    p.img = Image.fromarray(np.clip(base + rng.normal(0, 2, (H, W, 1)), 0, 255).astype(np.uint8))
    p.draw = ImageDraw.Draw(p.img)
    p.draw.rectangle([0, 0, W, int(H * 0.22)], fill=(150, 30, 45))
    big = load_font("sans", p.pt(11))
    f = load_font("sans", p.pt(7.5))
    num = load_font("mono", p.pt(10))
    m = p.pt(8)
    p.text_line(m, p.pt(5), "RIVERSIDE LIBRARY MEMBER", big, fill=(255, 255, 255))
    px0, py0 = m, int(H * 0.3)
    p.draw.rectangle([px0, py0, px0 + int(W * 0.26), H - m], fill=(120, 150, 175))
    p.draw.ellipse([px0 + p.pt(13), py0 + p.pt(8), px0 + p.pt(46), py0 + p.pt(44)], fill=(232, 196, 160))
    p.draw.rectangle([px0 + p.pt(8), py0 + p.pt(44), px0 + p.pt(52), H - m], fill=(40, 70, 110))
    x = px0 + int(W * 0.3)
    y = p.text_line(x, py0, "Name", f, fill=(90, 90, 90))
    y = p.text_line(x, y, "TOMAS VELLACOTT", big)
    y = p.text_line(x, y + p.pt(3), "Member number", f, fill=(90, 90, 90))
    y = p.text_line(x, y, "4182 2709 115", num, fill=(10, 10, 10))
    y = p.text_line(x, y + p.pt(3), "Valid to 31/08/2029", f)
    return p


def _invoice(dpi: int, seed: int) -> _Page:
    rng = random.Random(seed)
    p = _Page(dpi, paper=(254, 254, 254))
    W, m = p.w, p.margin
    orange = (230, 120, 30)
    p.draw.ellipse([m, m, m + p.pt(60), m + p.pt(60)], fill=orange)
    p.draw.rectangle([m + p.pt(18), m + p.pt(18), m + p.pt(42), m + p.pt(42)], fill=(255, 255, 255))
    head = load_font("sans", p.pt(24))
    f = load_font("sans", p.pt(10))
    fb = load_font("sans", p.pt(11))
    p.text_line(m + p.pt(72), m + p.pt(4), "BRAMBLE & CO. CATERING", fb)
    p.text_line(m + p.pt(72), m + p.pt(22), "3 Mill Yard, Easton Vale  EV9 1LB", f)
    p.text_line(W - m - p.pt(150), m, "INVOICE", head, fill=orange)
    y = m + p.pt(80)
    for t in ["Invoice no. BC-20931", "Date: 28/10/2026", "Bill to: Hartwell Rowing Club",
              "Boathouse Road, Easton Vale  EV2 6PD"]:
        y = p.text_line(m, y, t, f)
    y += p.pt(14)
    cols = [m, m + p.pt(250), m + p.pt(320), m + p.pt(400)]
    p.draw.rectangle([m, y - p.pt(2), W - m, y + p.pt(16)], fill=(250, 226, 200))
    row_y = y
    for cx, t in zip(cols, ["ITEM", "QTY", "UNIT", "TOTAL"]):
        y = p.text_line(cx, row_y, t, fb)
    items = ["Buffet lunch (per head)", "Hot drinks urn", "Sandwich platter", "Fruit bowl",
             "Waiting staff (hours)", "Linen hire", "Delivery and set-up", "Cake, two tier"]
    total = 0.0
    for i, it in enumerate(items):
        q = rng.randint(1, 40)
        u = round(rng.uniform(2, 60), 2)
        total += q * u
        row_y = y + p.pt(4)
        if i % 2:
            p.draw.rectangle([m, row_y - p.pt(2), W - m, row_y + p.pt(15)], fill=(246, 246, 246))
        for cx, t in zip(cols, [it, str(q), f"{u:.2f}", f"{q * u:,.2f}"]):
            y = p.text_line(cx, row_y, t, f)
    p.draw.line([(cols[2], y + p.pt(6)), (W - m, y + p.pt(6))], fill=(60, 60, 60), width=3)
    y += p.pt(12)
    vat = total * 0.2
    for lab, v in [("Subtotal", total), ("VAT 20%", vat), ("Amount due", total + vat)]:
        row_y = y
        p.text_line(cols[2], row_y, lab, fb if lab == "Amount due" else f)
        y = p.text_line(cols[3], row_y, f"{v:,.2f}", fb if lab == "Amount due" else f)
    y += p.pt(30)
    for line in _wrap(p.draw, "Payment within 30 days please. Thank you for choosing Bramble & Co. "
                      "Questions about this invoice: accounts line 0175 330 2211.", f, W - 2 * m):
        y = p.text_line(m, y, line, f, fill=(90, 90, 90))
    return p


def _dog_photo(dpi: int, seed: int) -> _Page:
    """A synthetic colour 'photo' of a dog on grass. Smooth colour fields plus texture, no text."""
    rng = np.random.default_rng(seed)
    p = _Page(dpi, size_mm=(152, 102), paper=(255, 255, 255))
    W, H = p.w, p.h
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sky = np.stack([120 + 60 * yy / H, 170 + 40 * yy / H, 235 - 10 * yy / H], -1)
    grass = np.stack([60 + 30 * np.sin(xx / 9) * np.cos(yy / 7), 140 + 25 * np.sin(xx / 13 + yy / 5), 50 + 0 * xx], -1)
    horizon = H * 0.45 + 30 * np.sin(xx / W * 6)
    img = np.where((yy > horizon)[..., None], grass, sky)
    pil = Image.fromarray(np.clip(img + rng.normal(0, 6, (H, W, 1)), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.ellipse([int(W * .78), int(H * .06), int(W * .9), int(H * .24)], fill=(255, 225, 90))  # sun
    d.ellipse([int(W * .1), int(H * .15), int(W * .3), int(H * .27)], fill=(245, 248, 252))  # cloud
    d.ellipse([int(W * .2), int(H * .1), int(W * .4), int(H * .24)], fill=(245, 248, 252))
    brown, dark = (150, 95, 50), (90, 55, 30)
    d.ellipse([int(W * .3), int(H * .45), int(W * .66), int(H * .75)], fill=brown)        # body
    for lx in (.34, .42, .54, .61):                                                         # legs
        d.rectangle([int(W * lx), int(H * .68), int(W * (lx + .04)), int(H * .9)], fill=brown)
    d.ellipse([int(W * .58), int(H * .28), int(W * .78), int(H * .55)], fill=brown)        # head
    d.ellipse([int(W * .58), int(H * .26), int(W * .64), int(H * .45)], fill=dark)         # ear
    d.ellipse([int(W * .72), int(H * .26), int(W * .78), int(H * .45)], fill=dark)         # ear
    d.ellipse([int(W * .64), int(H * .36), int(W * .665), int(H * .4)], fill=(20, 20, 20))  # eyes
    d.ellipse([int(W * .7), int(H * .36), int(W * .725), int(H * .4)], fill=(20, 20, 20))
    d.ellipse([int(W * .665), int(H * .44), int(W * .7), int(H * .48)], fill=(30, 20, 20))  # nose
    d.polygon([(int(W * .3), int(H * .55)), (int(W * .2), int(H * .4)), (int(W * .23), int(H * .38)),
               (int(W * .32), int(H * .5))], fill=brown)                                    # tail
    d.ellipse([int(W * .8), int(H * .75), int(W * .88), int(H * .87)], fill=(210, 30, 40))  # ball
    d.rectangle([int(W * .6), int(H * .53), int(W * .75), int(H * .57)], fill=(40, 90, 200))  # collar
    p.img = pil.filter(ImageFilter.GaussianBlur(0.8))
    p.draw = ImageDraw.Draw(p.img)
    return p


def thijs_makers(dpi: int, seed: int):
    return [("t1", "fictional supplier form", lambda: _form(dpi, seed)),
            ("t2", "fictional ID-style card", lambda: _card(dpi, seed)),
            ("t3", "fictional invoice", lambda: _invoice(dpi, seed)),
            ("t4", "synthetic colour photo of a dog", lambda: _dog_photo(dpi, seed))]


# ---------------------------------------------------------------- held-out corpus

_WORDS = ("account agree almost answer appear apple autumn basket beside bicycle borrow bottle branch bright "
          "button candle carry castle cellar chapter circle clever cloud coast collect corner cotton county "
          "garden gentle glass gravel harbour harvest hollow island jacket kettle kitchen ladder lantern letter "
          "market meadow mirror morning narrow notice orchard paper parcel pencil pepper pillow planet pocket "
          "quiet rabbit railway ribbon river saddle season shadow silver simple spring station stone summer "
          "table tailor thunder timber tower travel valley velvet village wagon walnut window winter wooden "
          "yellow the and of to in a was for on with as by at from that it this they were which had").split()


def _random_text(rng: random.Random, n_par: int) -> str:
    pars = []
    for _ in range(n_par):
        sents = []
        for _ in range(rng.randint(2, 6)):
            ws = [rng.choice(_WORDS) for _ in range(rng.randint(6, 16))]
            if rng.random() < 0.25:
                ws.insert(rng.randrange(len(ws)), str(rng.randint(1, 9999)))
            sents.append(" ".join(ws).capitalize() + rng.choice([".", ".", ".", "?", ";"]))
        pars.append(" ".join(sents))
    return "\n\n".join(pars)


def _corpus_page(dpi: int, seed: int) -> _Page:
    rng = random.Random(seed)
    kind = rng.choice(["prose", "prose", "table", "hand"])
    paper = rng.choice([(250, 249, 245), (255, 255, 255), (244, 240, 228), (246, 240, 214)])
    p = _Page(dpi, paper=paper)
    m = p.margin + p.pt(rng.randint(-20, 20))
    if kind == "hand":
        for ly in range(p.margin, p.h, p.pt(24)):
            p.draw.line([(0, ly), (p.w, ly)], fill=(170, 195, 225), width=2)
        font = load_font("hand", p.pt(rng.randint(15, 19)))
        ink = rng.choice([(25, 40, 120), (20, 20, 25), (120, 20, 30)])
        y = p.margin + p.pt(4)
        for line in _wrap(p.draw, _random_text(rng, 3), font, p.w - 2 * m)[:30]:
            y = p.text_line(m, y, line, font, fill=ink)
            if y > p.h - p.margin:
                break
    elif kind == "table":
        font = load_font("mono", p.pt(rng.choice([9, 10, 11])))
        y = p.text_line(m, m, _random_text(rng, 1)[:50].upper(), load_font("sans", p.pt(13)))
        cols = [m, m + p.pt(90), m + p.pt(170), m + p.pt(390)]
        for _ in range(rng.randint(20, 40)):
            cells = [f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}", f"N{rng.randint(100, 999)}",
                     " ".join(rng.choice(_WORDS) for _ in range(3)), f"{rng.uniform(1, 5000):>9,.2f}"]
            row_y = y
            for cx, t in zip(cols, cells):
                y = p.text_line(cx, row_y, t, font)
            if y > p.h - p.margin:
                break
    else:
        font = load_font(rng.choice(["serif", "sans", "mono"]), p.pt(rng.choice([9.5, 10.5, 11.5, 12.5])))
        y = m
        for line in _wrap(p.draw, _random_text(rng, rng.randint(3, 8)), font, p.w - 2 * m):
            y = p.text_line(m, y, line, font)
            if y > p.h - p.margin:
                break
    return p


def corpus_makers(dpi: int, seed: int, n: int):
    return [(f"c{i:02d}", "random corpus page", (lambda i=i: _corpus_page(dpi, seed * 1000 + i))) for i in range(n)]


# ---------------------------------------------------------------- varied training set (Stage 1b)
# Procedural pages for training the learned edge model. Deliberately broader than the corpus
# (forms, colour bands, shaded rows, procedural colour pictures, small coloured cards) and built
# from different code than every test page, so the edge model meets graphics without seeing any
# test design. Pictures are random blobs and gradients, never the test photos' scenes.

def _rand_colour(rng: random.Random, lo: int = 30, hi: int = 230) -> tuple[int, int, int]:
    return tuple(rng.randint(lo, hi) for _ in range(3))  # type: ignore[return-value]


def _picture(w: int, h: int, rng: random.Random) -> Image.Image:
    nr = np.random.default_rng(rng.randrange(1 << 30))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c0, c1 = np.array(_rand_colour(rng, 60, 240), np.float32), np.array(_rand_colour(rng, 60, 240), np.float32)
    ang = rng.uniform(0, np.pi)
    t = ((np.cos(ang) * xx / w + np.sin(ang) * yy / h) % 1.0)[..., None]
    img = Image.fromarray(np.clip(c0 * (1 - t) + c1 * t, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(6, 30)):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        x1, y1 = x0 + rng.randint(w // 30 + 1, w // 2 + 2), y0 + rng.randint(h // 30 + 1, h // 2 + 2)
        shape, col = rng.random(), _rand_colour(rng)
        if shape < 0.4:
            d.ellipse([x0, y0, x1, y1], fill=col)
        elif shape < 0.7:
            d.rectangle([x0, y0, x1, y1], fill=col)
        elif shape < 0.9:
            d.polygon([(x0, y0), (x1, y0 + rng.randint(-h // 8, h // 8)), (rng.randint(x0, x1), y1)], fill=col)
        else:
            d.line([(x0, y0), (x1, y1)], fill=col, width=rng.randint(2, 12))
    arr = np.asarray(img).astype(np.float32) + nr.normal(0, rng.uniform(2, 12), (h, w, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 3)))


def _train_page(dpi: int, seed: int):
    rng = random.Random(seed)
    kind = rng.choice(["prose", "table", "hand", "form", "form", "picture", "mixed", "mixed", "card"])
    paper = rng.choice([(250, 249, 245), (255, 255, 255), (244, 240, 228), (246, 240, 214), (236, 242, 248)])
    if kind == "card":
        size = (rng.uniform(70, 160), rng.uniform(45, 110))
        paper = _rand_colour(rng, 170, 250)
        p = _Page(dpi, size_mm=size, paper=paper)
    elif kind == "picture" and rng.random() < 0.5:
        p = _Page(dpi, size_mm=(rng.uniform(100, 180), rng.uniform(80, 130)), paper=paper)
    else:
        p = _Page(dpi, paper=paper)
    W, H = p.w, p.h
    m = max(p.pt(12), p.margin + p.pt(rng.randint(-30, 20)))
    ink = rng.choice([(20, 20, 25), (20, 20, 25), (25, 40, 120), (120, 20, 30), (30, 60, 40)])
    fnt = lambda: load_font(rng.choice(["serif", "sans", "mono"]), p.pt(rng.choice([8, 9, 10, 11, 12, 14])))  # noqa: E731

    def band(y0, y1, col=None):
        p.draw.rectangle([0 if rng.random() < 0.5 else m, y0, W if rng.random() < 0.5 else W - m, y1],
                         fill=col or _rand_colour(rng, 60, 245))

    def text_block(y, ymax, width_px, x=m):
        f = fnt()
        for line in _wrap(p.draw, _random_text(rng, rng.randint(1, 4)), f, width_px):
            if y > ymax:
                break
            y = p.text_line(x, y, line, f, fill=ink)
        return y

    if kind in ("prose", "table", "hand"):
        return _corpus_page(dpi, seed)
    if kind == "picture":
        p.img.paste(_picture(W, H, rng), (0, 0))
        if rng.random() < 0.5:
            p.text_line(p.pt(8), p.pt(6), _random_text(rng, 1)[:30].upper(), fnt(), fill=_rand_colour(rng, 200, 255))
        return p
    if kind == "card":
        band(0, int(H * rng.uniform(0.12, 0.3)))
        pw = int(W * rng.uniform(0.2, 0.35))
        p.img.paste(_picture(pw, int(H * 0.5), rng), (W - m - pw, int(H * 0.35)))
        y = int(H * 0.35)
        while y < H - m:
            f = fnt()
            y = p.text_line(m, y, _random_text(rng, 1)[:rng.randint(8, 24)].upper(), f, fill=ink)
        return p
    # form / mixed
    y = m
    if rng.random() < 0.7:
        hb = p.pt(rng.randint(30, 80))
        band(0, hb)
        p.text_line(m + p.pt(6), p.pt(8), _random_text(rng, 1)[:30].upper(), load_font("sans", p.pt(rng.randint(14, 22))),
                    fill=rng.choice([(255, 255, 255), (20, 20, 25)]))
        y = hb + p.pt(10)
    while y < H - m:
        r = rng.random()
        if kind == "form" and r < 0.45:                       # labelled box with a filled answer
            bh = p.pt(rng.randint(22, 60))
            x1 = rng.choice([W - m, m + (W - 2 * m) // 2])
            p.draw.rectangle([m, y, x1, y + bh], outline=_rand_colour(rng, 20, 120), width=rng.randint(1, 4))
            p.text_line(m + p.pt(3), y + p.pt(2), _random_text(rng, 1)[:24], load_font("sans", p.pt(7)), fill=ink)
            p.text_line(m + p.pt(10), y + bh // 2 - p.pt(2), _random_text(rng, 1)[:rng.randint(6, 30)],
                        load_font(rng.choice(["hand", "mono", "sans"]), p.pt(11)), fill=rng.choice([(20, 40, 140), (20, 20, 25)]))
            y += bh + p.pt(rng.randint(4, 14))
        elif kind == "form" and r < 0.6:                      # tick boxes
            b = p.pt(rng.randint(8, 14))
            for k in range(rng.randint(2, 6)):
                x = m + k * p.pt(80)
                if x + b > W - m:
                    break
                p.draw.rectangle([x, y, x + b, y + b], outline=(40, 40, 40), width=2)
                if rng.random() < 0.4:
                    p.draw.line([(x + 2, y + b // 2), (x + b // 2, y + b - 2), (x + b + 3, y - 4)], fill=(20, 40, 140), width=4)
                p.text_line(x + b + p.pt(4), y, _random_text(rng, 1)[:10], load_font("sans", p.pt(8)), fill=ink)
            y += b + p.pt(12)
        elif r < 0.75:                                       # shaded table rows
            f = load_font(rng.choice(["mono", "sans"]), p.pt(rng.choice([8, 9, 10])))
            shade = _rand_colour(rng, 200, 250)
            for k in range(rng.randint(3, 12)):
                if y > H - m:
                    break
                rh = p.pt(15)
                if k % 2 == 0 or rng.random() < 0.2:
                    p.draw.rectangle([m, y - p.pt(2), W - m, y + rh - p.pt(2)], fill=shade)
                cells = [f"{rng.randint(1, 99):02d}", " ".join(rng.choice(_WORDS) for _ in range(2)),
                         f"{rng.uniform(1, 9999):,.2f}"]
                for cx, t in zip([m + p.pt(4), m + p.pt(60), W - m - p.pt(80)], cells):
                    p.draw.text((cx, y), t, font=f, fill=ink)
                y += rh
            if rng.random() < 0.5:
                p.draw.line([(m, y), (W - m, y)], fill=(40, 40, 40), width=rng.randint(1, 4))
            y += p.pt(8)
        elif r < 0.88 and kind == "mixed":                   # picture block
            ph = min(int(H * rng.uniform(0.12, 0.35)), H - m - y)
            pw = int((W - 2 * m) * rng.uniform(0.4, 1.0))
            if ph > p.pt(20):
                p.img.paste(_picture(pw, ph, rng), (m, y))
            y += ph + p.pt(8)
        else:
            y = text_block(y, H - m, W - 2 * m) + p.pt(6)
    return p


def train_makers(dpi: int, seed: int, n: int):
    return [(f"g{i:02d}", "varied training page", (lambda i=i: _train_page(dpi, seed * 1000 + i))) for i in range(n)]

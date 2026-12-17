"""Sealed test: a shredded page whose answer nobody but the user can read until scoring.

Why: an agent with file access read the answer key of an earlier test (see RESULTS.md). Here the
page text is generated from a random seed that is never printed or saved, the answer key is
encrypted with a passphrase typed by the user (never stored, never on the command line), and the
agent gets a folder holding only the scan and the prompt.

  shredlab seal-test  --out ~/shred_sealed          (run in YOUR terminal: it asks for a passphrase)
  shredlab seal-score --sealed ~/shred_sealed/sealed/answer_key.tar.enc --transcription .../transcription.txt
"""
from __future__ import annotations

import getpass
import io
import json
import os
import re
import secrets
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .imgutil import ensure_dir, load_font
from .pages import _Page, _wrap

# ---------------------------------------------------------------- letter text from a secret seed

FIRST = ("Alice Arthur Beatrice Bernard Clara Cyril Dorothy Douglas Edith Edwin Florence Frank Grace Gordon "
         "Harriet Harold Irene Ivor Joan Julian Kathleen Kenneth Lilian Leonard Mabel Martin Nora Neville "
         "Olive Oswald Phyllis Percy Rosalind Ronald Sylvia Stanley Thelma Trevor Vera Victor Winifred Walter").split()
LAST = ("Abbott Barlow Carver Dunmore Ellison Farrant Garside Hollins Ingram Jessop Kettle Lambourne Mallory "
        "Norcott Oakley Pembury Quayle Radley Sheldon Tolley Underhill Varley Wardle Yelland Ashcroft Brindley").split()
STREET = ("Albion Street|Bramley Lane|Cotton Row|Dyer's Yard|Elm Terrace|Foundry Road|Granary Walk|Hatter's Lane|"
          "Kiln Street|Linden Close|Mill Race|Northgate|Orchard Row|Potter's Hill|Quarry Lane|Rope Walk|Salt Street|"
          "Tanner's Court|Union Place|Weaver Street").split("|")
PLACE = ("the bakery|the post office|the bus shelter|the chapel|the garage|the bowling green|the timber yard|"
         "the corner shop|the railway arches|the old cinema|the allotments|the canal lock|the depot|the library|"
         "the launderette|the café|the station car park|the footbridge|the hardware shop|the school gates").split("|")
FEM = "Alice Beatrice Clara Dorothy Edith Florence Grace Harriet Irene Joan Kathleen Lilian Mabel Nora Olive Phyllis Sylvia Vera".split()
VEHICLE = "van|estate car|motorbike|lorry|saloon|taxi|pickup|minibus".split("|")
COLOUR = "blue|red|white|black|green|maroon|silver|cream|brown|yellow".split("|")
THING = ("a brown envelope|a cardboard box|a leather case|a set of keys|a folded map|a toolbag|a suitcase|"
         "a bundle of papers|a tin box|a camera|a parcel|a holdall").split("|")
MONTH = "January February March April May June July August September October November December".split()
DAYW = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUMW = "two three four five six seven eight nine ten eleven twelve".split()

SENTENCES = [
    "I am writing because you asked me to set down what I remember about {dayw} evening.",
    "It was a little after {numw} o'clock when I noticed a {colour} {vehicle} parked on {street}.",
        "{fem} from number {num} says she heard raised voices but did not go to the window.",
    "A man in a long coat carried {thing} across the road and went into {place}. He came out again "
    "about twenty minutes later without it. I did not recognise him, though he seemed to know his way "
    "around {street}.",
    "The lights at {place} stayed on until well after midnight, which is unusual.",
    "On the {ord} of {month} the same {vehicle} was back, this time parked facing the other way.",
    "Mr {last} at {place} keeps a book of deliveries and may be able to say more.",
    "I have written down the registration as best I could, but the last two letters were hidden.",
    "There was {thing} left on the step of number {num} the next morning, and nobody on {street} will "
    "admit to knowing anything about it.",
    "I asked {fem} {last} whether she had seen anything, and she said only that the dog barked for an hour.",
    "The rain had stopped by then, so I could see quite clearly from my kitchen.",
    "I am fairly sure there were two of them, although only one got out. The second person stayed in "
    "the {vehicle} and kept the radio on.",
    "I kept the receipt that was dropped near {place}; it is dated the {ord} and shows {numw} items.",
    "You may wish to speak to the caretaker at {place}, who locks up at {numw}.",
    "I would rather my name was not mentioned to anyone on {street}.",
    "If it helps, I can come in on {dayw} morning before I start work.",
    "I have told nobody else about this, not even {first}.",
]


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def letter_text(rng) -> str:
    """A plausible, fictional letter assembled from templates. rng: random.Random with a secret seed."""
    story = {"street": rng.choice(STREET), "vehicle": rng.choice(VEHICLE), "colour": rng.choice(COLOUR)}
    fill = lambda s: s.format(  # noqa: E731  (one street and one vehicle per letter, so it reads as one story)
        first=rng.choice(FIRST), fem=rng.choice(FEM), last=rng.choice(LAST), place=rng.choice(PLACE),
        thing=rng.choice(THING), month=rng.choice(MONTH), **story,
        dayw=rng.choice(DAYW), numw=rng.choice(NUMW), num=rng.randint(2, 98), ord=_ordinal(rng.randint(1, 28)))
    # keep the story order (sentences are listed in narrative order) and drop a random third
    pool = [s for s in SENTENCES[1:] if rng.random() < 0.67]
    sizes, k = [], 0
    while k < len(pool):
        sizes.append(min(rng.randint(2, 4), len(pool) - k))
        k += sizes[-1]
    paras, k = [], 0
    for size in sizes:
        paras.append(" ".join(fill(s) for s in pool[k:k + size]))
        k += size
    paras[0] = fill(SENTENCES[0]) + " " + paras[0]
    date = f"{rng.randint(1, 28)} {rng.choice(MONTH)} {rng.randint(1979, 1994)}"
    sign = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    return "\n".join([date, "", f"Dear {rng.choice(FIRST)},", "", "\n\n".join(paras), "", "Yours sincerely,", sign])


def sealed_page(dpi: int, rng) -> _Page:
    p = _Page(dpi)
    font = load_font("serif", p.pt(11.5))
    y = p.margin
    for line in _wrap(p.draw, letter_text(rng), font, p.w - 2 * p.margin):
        y = p.text_line(p.margin, y, line, font)
    return p


# ---------------------------------------------------------------- encryption (openssl, passphrase via stdin)

def _passphrase(confirm: bool) -> str:
    env = os.environ.get("SHREDLAB_TEST_PASSPHRASE")  # self-tests only
    if env:
        return env
    p = getpass.getpass("Passphrase for the answer key (not shown, not stored): ")
    if confirm and getpass.getpass("Again: ") != p:
        raise SystemExit("passphrases differ")
    if len(p) < 8:
        raise SystemExit("use at least 8 characters")
    return p


def _openssl(args: list[str], data: bytes, pw: str) -> bytes:
    r = subprocess.run(["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-salt", *args,
                        "-pass", "stdin"], input=pw.encode() + b"\n" + data, capture_output=True)
    if r.returncode:
        raise SystemExit("openssl failed (wrong passphrase?): " + r.stderr.decode()[:200])
    return r.stdout


PROMPT = """shreds.png is a 300 dpi flatbed scan of one A4 page (a typed letter) that went through a P-4
cross-cut shredder. Every piece is about 4 x 40 mm. The pieces lie on a dark background; some are
upside down and all are slightly rotated. Many pieces are blank margin.

Reconstruct the page. You may write and run code and iterate as long as you need. Use only
shreds.png: do not read any other file on this computer.

Deliver:
1. reconstructed.png - the reassembled page
2. transcription.txt - the text line by line; put [?] wherever you cannot read the pieces, and
   do not fill in words that are not visible
3. notes.md - your method, how long it took, and how confident you are in each part
"""


def seal_test(out: Path, level: str = "P-4", kind: str = "letter") -> dict:
    """Make the page from a secret seed, shred it, give the agent folder only the scan and prompt,
    and keep everything else only inside an encrypted tar. Nothing secret is printed."""
    import random

    from PIL import Image

    from .pages import write_set
    from .shredder import shred
    out = Path(out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    here = Path.cwd().resolve()
    if out == here or here in out.parents:
        raise SystemExit("put --out outside this project: an agent opened there could read the project")
    pw = _passphrase(confirm=True)
    if kind == "three":
        from .sealed3 import seal_three
        return seal_three(out, level, pw)
    rng = random.Random(secrets.randbits(64))           # the seed lives only in this process
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_set(tmp / "page", 300, [("s1", "sealed typed letter", lambda: sealed_page(300, rng))])
        st = shred(tmp / "page" / "pages_truth.json", tmp / "shreds", level, seed=secrets.randbelow(10**9),
                   bed_mm=(400, 400), gap_mm=2.0)
        if len(st["scans"]) != 1:
            raise SystemExit("pieces did not fit on one scan")
        agent = ensure_dir(out / "agent")
        im = Image.open(tmp / "shreds" / "scan_00.png")
        import numpy as np
        rows = np.nonzero((np.asarray(im.convert("L")) > 80).any(1))[0]
        im.crop((0, 0, im.width, min(im.height, int(rows.max()) + 40))).save(agent / "shreds.png", dpi=(300, 300))
        (agent / "PROMPT.txt").write_text(PROMPT)
        st["pages_truth"] = "pages_truth.json"            # paths inside the tar
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in (("pages_truth.json", (tmp / "page" / "pages_truth.json").read_bytes()),
                               ("shred_truth.json", json.dumps(st).encode()),
                               ("s1.png", (tmp / "page" / "s1.png").read_bytes())):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        sealed = ensure_dir(out / "sealed")
        (sealed / "answer_key.tar.enc").write_bytes(_openssl([], buf.getvalue(), pw))
    n_ink = sum(p["ink"] > 0.005 for p in st["pieces"])
    return {"agent_folder": str(agent), "sealed": str(sealed / "answer_key.tar.enc"),
            "pieces": len(st["pieces"]), "inked": int(n_ink)}


def _open_key(sealed: Path, pw: str) -> dict[str, bytes]:
    data = _openssl(["-d"], Path(sealed).read_bytes(), pw)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        return {m.name: tf.extractfile(m).read() for m in tf.getmembers()}  # type: ignore[union-attr]


def seal_score(sealed: Path, transcription: Path | None = None, show_diff: bool = False,
               results: Path | None = None, reveal: Path | None = None) -> dict:
    """Decrypt in memory and score the agent's output. Prints numbers only, unless show_diff
    (single letter) or reveal (three documents: writes the originals to that folder)."""
    from rapidfuzz.distance import Levenshtein
    key = _open_key(sealed, _passphrase(confirm=False))
    if len(json.loads(key["pages_truth.json"])["pages"]) > 1:
        from .sealed3 import score_three
        if results is None:
            raise SystemExit("three-document test: pass --results <agent folder with doc_N.txt / doc_N.png>")
        return score_three(key, Path(results).expanduser(), reveal)
    if transcription is None:
        raise SystemExit("pass --transcription")
    truth = json.loads(key["pages_truth.json"])["pages"][0]["text"]
    hyp = Path(transcription).read_text()
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    tl = [l.strip() for l in truth.split("\n") if l.strip()]
    hl = [l.strip() for l in hyp.split("\n") if l.strip()]
    tw = set(re.findall(r"[\w'-]+", truth.lower()))
    hw = re.findall(r"[\w'-]+", hyp.replace("[?]", " ").lower())
    res = {"truth_chars": len(norm(truth)), "cer": round(Levenshtein.normalized_distance(norm(truth), norm(hyp)), 4),
           "truth_lines": len(tl), "agent_lines": len(hl),
           "exact_lines": sum(a == b for a, b in zip(tl, hl)),
           "invented_words": sum(w not in tw for w in hw), "unreadable_marks": hyp.count("[?]")}
    if show_diff:
        res["truth_text"] = truth
    return res

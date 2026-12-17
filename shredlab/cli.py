"""shredlab command line.

  shredlab pages     --out data/pages
  shredlab shred     --pages data/pages/pages_truth.json --level P-4 --out data/sim_P-4
  shredlab run       --scans data/sim_P-4/scan_*.png --out runs/astra_P-4 [--mock --shred-truth ...]
  shredlab score     runs/astra_P-4 --pages-truth data/pages/pages_truth.json [--shred-truth ...]
  shredlab log-human runs/astra_P-4 --minutes 0.5 --action confirm --fragments F0012 F0340 --rank 2 --note "..."
  shredlab solve     --scans data/sim_P-4/scan_*.png --out runs/solver_P-4   (free, no API)
  shredlab edge-eval runs/solver_P-4 --shred-truth data/sim_P-4/shred_truth.json [--model models/edge/edge_model.pt]
  shredlab train-data --scans data/train_P-4_k1/scan_*.png --shred-truth data/train_P-4_k1/shred_truth.json
  shredlab train-edge --data data/train_*/seg/strips.npz --out models/edge   (Stage 1b, needs the learn extra)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=value lines from .env into the environment. Variables already set in the
    shell win, so `OPENAI_API_KEY=... shredlab run ...` still overrides the file."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.removeprefix("export ").strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


def _scans(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        out += [Path(h) for h in hits] if hits else [Path(p)]
    missing = [p for p in out if not p.exists()]
    if missing:
        sys.exit(f"scan not found: {missing[0]}")
    return out


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="shredlab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("pages", help="generate printable test pages + ground truth")
    a.add_argument("--out", type=Path, default=Path("data/pages"))
    a.add_argument("--set", dest="which", default="phase0", choices=["phase0", "thijs", "corpus", "train"],
                   help="phase0: original 4 pages; thijs: form, ID-style card, invoice, colour photo; "
                        "corpus: random held-out pages for calibration; "
                        "train: varied procedural pages (forms, colour, pictures, cards) for the edge model")
    a.add_argument("-n", type=int, default=12, help="corpus pages")
    a.add_argument("--dpi", type=int, default=300)
    a.add_argument("--seed", type=int, default=7)

    a = sub.add_parser("shred", help="simulate a cross-cut shredder and a scan of the pieces")
    a.add_argument("--pages", type=Path, default=Path("data/pages/pages_truth.json"))
    a.add_argument("--level", default="P-4", choices=["strip-6", "P-3", "P-4", "P-5", "P-6"])
    a.add_argument("--out", type=Path)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--rot-jitter", type=float, default=4.0)
    a.add_argument("--kerf", type=int, default=1, help="px destroyed on each side of every cut")

    a = sub.add_parser("run", help="run the reconstruction protocol on scans")
    a.add_argument("--scans", nargs="+", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--mode", choices=["assisted", "raw"], default="assisted")
    a.add_argument("--rounds", type=int, default=2, help="refinement rounds after the first layout")
    a.add_argument("--keep-blank", action="store_true", help="also send fragments detected as blank")
    a.add_argument("--particle-mm", help='e.g. "4x40 mm", told to the model if given')
    a.add_argument("--model", default="gpt-6.3-astra")
    a.add_argument("--background", action="store_true", help="use Responses API background mode + polling")
    a.add_argument("--extra", default="{}", help='extra JSON for responses.create, e.g. \'{"reasoning":{"effort":"high"}}\'')
    a.add_argument("--scan-max-side", type=int, default=None, help="downscale scans in raw mode")
    a.add_argument("--budget", type=float, default=10.0, help="USD: no new call starts once spend reaches this")
    a.add_argument("--max-output-tokens", type=int, default=64000, help="per-call cap on reasoning + answer tokens")
    a.add_argument("--price", default="8,40", help="USD per 1M input,output tokens")
    a.add_argument("--mock", action="store_true", help="dry run with a fake model built from ground truth")
    a.add_argument("--shred-truth", type=Path, help="required with --mock")
    a.add_argument("--mock-error", type=float, default=0.15)

    a = sub.add_parser("probe", help="one small paid call: check the model works and measure image tokens")
    a.add_argument("--image", type=Path, required=True)
    a.add_argument("--model", default="gpt-6.3-astra")
    a.add_argument("--out", type=Path, default=Path("runs/probe"))
    a.add_argument("--price", default="8,40")
    a.add_argument("--extra", default="{}")

    a = sub.add_parser("solve", help="Stage 1 classical solver: free, no API calls")
    a.add_argument("--scans", nargs="+", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--params", default="{}", help='JSON overrides, e.g. \'{"lr_ratio_max": 0.9}\'')

    a = sub.add_parser("edge-eval", help="grade the solver's edge scorer against truth (simulated runs)")
    a.add_argument("run", type=Path)
    a.add_argument("--shred-truth", type=Path, required=True)
    a.add_argument("--model", type=Path, help="grade a learned edge model instead of the classical scorer")

    a = sub.add_parser("train-data", help="Stage 1b: segment and label simulated shreds of NON-test pages")
    a.add_argument("--scans", nargs="+", required=True)
    a.add_argument("--shred-truth", type=Path, required=True)
    a.add_argument("--work", type=Path, help="default: <shred dir>/seg")

    a = sub.add_parser("train-edge", help="Stage 1b: train the learned edge model on train-data output")
    a.add_argument("--data", nargs="+", type=Path, required=True)
    a.add_argument("--out", type=Path, default=Path("models/edge"))
    a.add_argument("--steps", type=int, default=3000)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--axis", default="lr", choices=["lr", "tb"], help="lr: left-right edges; tb: top-bottom edges")
    a.add_argument("--init", type=Path, help="continue training from this checkpoint")

    a = sub.add_parser("train-upright", help="Stage 1b: train the which-way-up classifier (needs train-data dirs)")
    a.add_argument("--work", nargs="+", type=Path, required=True, help="train-data work dirs (<shred dir>/seg)")
    a.add_argument("--out", type=Path, default=Path("models/edge"))
    a.add_argument("--steps", type=int, default=3000)

    a = sub.add_parser("judge-select", help="Stage 2: pick unresolved joins and render top-5 questions (free)")
    a.add_argument("run", type=Path, help="a Stage 1b solver run on a simulated set")
    a.add_argument("--shred-truth", type=Path, required=True)
    a.add_argument("--edge-model", type=Path, default=Path("models/edge_v1/edge_model.pt"))
    a.add_argument("--upright-model", type=Path, default=Path("models/edge_v2/upright_model.pt"))
    a.add_argument("--out", type=Path, default=Path("runs/stage2/P-4"))
    a.add_argument("-n", type=int, default=100)
    a.add_argument("--seed", type=int, default=0)

    a = sub.add_parser("judge-ask", help="Stage 2: ask the model (PAID unless --mock), under the Stage 2 cap")
    a.add_argument("questions", type=Path, help="judge-select output dir")
    a.add_argument("--ids", default="0-9", help='question numbers, e.g. "0-9" or "3,5,7"')
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--scale", type=int, default=1, choices=[1, 2], help="2 = images upscaled 2x")
    a.add_argument("--mock", action="store_true")
    a.add_argument("--model", default="gpt-6.3-astra")
    a.add_argument("--extra", default='{"reasoning": {"effort": "low"}}')
    a.add_argument("--cap", type=float, default=8.0, help="USD, total across ALL Stage 2 runs (ledger)")
    a.add_argument("--ledger", type=Path, default=Path("runs/stage2/ledger.json"))
    a.add_argument("--max-output-tokens", type=int, default=4000)

    a = sub.add_parser("judge-score", help="Stage 2: grade answers against truth and the learned top-1")
    a.add_argument("questions", type=Path)
    a.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("hybrid-prepare", help="Stage 3: confident solver joins + questions for the judge (free)")
    a.add_argument("--scans", nargs="+", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--params", default='{"edge_model": "models/edge_v1/edge_model.pt", '
                   '"edge_model_tb": "models/edge_v1/edge_model_tb.pt", "upright_model": "models/edge_v2/upright_model.pt"}')
    a.add_argument("--shred-truth", type=Path, help="simulated runs: store an answer key for grading/mock only")
    a.add_argument("-k", type=int, default=8, help="candidates per question")

    a = sub.add_parser("hybrid-finish", help="Stage 3: apply filtered judgements and write the layout (free)")
    a.add_argument("out", type=Path, help="the hybrid-prepare directory")
    a.add_argument("--answers", type=Path, required=True, help="the judge-ask output directory")
    a.add_argument("--accept-conf", type=float, default=0.9)
    a.add_argument("--rank-max", type=int, default=2, help="accept only picks the learned model ranks this high (2: chosen on Stage 2 data)")

    a = sub.add_parser("stack-prepare", help="row-stacking judge: questions 'which row goes under this one?' (free)")
    a.add_argument("hybrid", type=Path, help="the hybrid-prepare directory")
    a.add_argument("--answers", type=Path, required=True, help="the left-right judge-ask output directory")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--shred-truth", type=Path)
    a.add_argument("-k", type=int, default=6)

    a = sub.add_parser("stack-finish", help="row-stacking judge: apply filtered stackings and write the layout (free)")
    a.add_argument("stack", type=Path, help="the stack-prepare directory")
    a.add_argument("--answers", type=Path, required=True, help="the stacking judge-ask output directory")
    a.add_argument("--accept-conf", type=float, default=0.9)
    a.add_argument("--rank-max", type=int, default=2)

    a = sub.add_parser("seal-test", help="sealed agent test: secret page, encrypted answer key (asks a passphrase)")
    a.add_argument("--out", type=Path, required=True, help="an empty folder OUTSIDE this project")
    a.add_argument("--level", default="P-4", choices=["strip-6", "P-3", "P-4", "P-5"])
    a.add_argument("--kind", default="letter", choices=["letter", "three"],
                   help="letter: one typed page, flatbed scan; three: photo + letter + statement, phone photo")

    a = sub.add_parser("seal-score", help="score an agent's transcription against the sealed answer key")
    a.add_argument("--sealed", type=Path, required=True)
    a.add_argument("--transcription", type=Path, help="single-letter test: the agent's transcription.txt")
    a.add_argument("--results", type=Path, help="three-document test: the agent folder with doc_N files")
    a.add_argument("--reveal", type=Path, help="three-document test: after scoring, write the originals here")
    a.add_argument("--show-truth", action="store_true", help="also print the true text (after scoring)")

    a = sub.add_parser("score", help="score a run and write report.md")
    a.add_argument("run", type=Path)
    a.add_argument("--pages-truth", type=Path, default=Path("data/pages/pages_truth.json"))
    a.add_argument("--shred-truth", type=Path, help="simulated runs only: enables placement metrics")
    a.add_argument("--price", default="8,40", help="USD per 1M input,output tokens")

    a = sub.add_parser("log-human", help="record one human action (and its minutes) during a run")
    a.add_argument("run", type=Path)
    a.add_argument("--minutes", type=float, required=True)
    a.add_argument("--note", required=True)
    a.add_argument("--action", default="other", choices=["confirm", "reject", "move", "place", "rotate", "other"])
    a.add_argument("--fragments", nargs="*", default=[], help="fragment IDs the action touched")
    a.add_argument("--rank", type=int, help="rank of the accepted candidate in the list shown (1 = top)")
    a.add_argument("--who", help="reviewer initials, for second-reviewer checks")

    args = ap.parse_args(argv)

    if args.cmd == "pages":
        from .pages import generate_pages
        t = generate_pages(args.out, args.dpi, args.seed, args.which, args.n)
        print(f"wrote {len(t['pages'])} pages to {args.out} (print {args.out / 'print_me.pdf'} at 100% scale)")

    elif args.cmd == "shred":
        from .shredder import shred
        out = args.out or Path(f"data/sim_{args.level}")
        t = shred(args.pages, out, args.level, args.seed, rot_jitter_deg=args.rot_jitter, kerf_px=args.kerf)
        print(f"{len(t['pieces'])} pieces on {len(t['scans'])} scans -> {out}")

    elif args.cmd == "run":
        from .model import AstraClient, MockClient
        from .reconstruct import run
        scans = _scans(args.scans)
        if args.mock:
            if not args.shred_truth:
                sys.exit("--mock needs --shred-truth")
            from .truthmap import build_truth_map
            st = json.loads(args.shred_truth.read_text())
            pt = json.loads(Path(st["pages_truth"]).read_text())

            def make(log_dir, root, frags):
                return MockClient(log_dir, build_truth_map(root, frags, args.shred_truth), pt, args.mock_error)
        else:
            load_dotenv()
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("OPENAI_API_KEY is not set: copy .env.example to .env and add your key "
                         "(or use --mock for a dry run)")
            extra = json.loads(args.extra)

            price = tuple(float(x) for x in args.price.split(","))
            print(f"budget cap ${args.budget:.2f}, max {args.max_output_tokens:,} output tokens per call, "
                  f"price ${price[0]}/${price[1]} per 1M tokens")

            def make(log_dir, root, frags):
                return AstraClient(log_dir, args.model, args.background, extra, budget_usd=args.budget,
                                   price=price, max_output_tokens=args.max_output_tokens)  # type: ignore[arg-type]
        s = run(scans, args.out, make, args.mode, args.rounds, not args.keep_blank, args.particle_mm,
                scan_max_side=args.scan_max_side,
                config={"model": "MOCK" if args.mock else args.model, "extra": args.extra})
        print(json.dumps({k: s[k] for k in ("n_fragments", "n_sent", "usage", "wall_seconds")}, indent=1))
        bad = {k: v for k, v in s["issues"].items() if v}
        if bad:
            print("layout issues:", json.dumps(bad)[:1000])

    elif args.cmd == "probe":
        load_dotenv()
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set: copy .env.example to .env and add your key")
        from .model import AstraClient, Part
        price = tuple(float(x) for x in args.price.split(","))
        c = AstraClient(args.out / "log", args.model, extra=json.loads(args.extra), budget_usd=1.0,
                        price=price, max_output_tokens=2000)  # type: ignore[arg-type]
        c.ask("probe_text", "Reply with one word.", [Part("Say OK.")])
        text_only = c.usage["input_tokens"]
        c.ask("probe_image", "Reply with JSON only.",
              [Part('Say OK.'), Part(image=args.image)])
        img_tokens = c.usage["input_tokens"] - 2 * text_only
        print(json.dumps({"approx_tokens_per_image": img_tokens, "spent_usd": c.usage["cost_usd"]}, indent=1))

    elif args.cmd == "solve":
        from .solver import Params, solve
        s = solve(_scans(args.scans), args.out, Params(**json.loads(args.params)))
        print(json.dumps(s["solver_log"]), f"{s['wall_seconds']} s")

    elif args.cmd == "edge-eval":
        from .solver import edge_eval
        print(json.dumps(edge_eval(args.run, args.shred_truth, args.model)))

    elif args.cmd == "train-data":
        from .learn import build_dataset
        work = args.work or args.shred_truth.parent / "seg"
        print("wrote", build_dataset(_scans(args.scans), args.shred_truth, work))

    elif args.cmd == "train-edge":
        from .learn import train
        print(json.dumps(train(args.data, args.out, args.steps, seed=args.seed, lr=args.lr, axis=args.axis, init=args.init)))

    elif args.cmd == "train-upright":
        from .learn import build_upright_dataset, train_upright
        data = []
        for w in args.work:
            p = w / "upright.npz"
            if not p.exists():
                build_upright_dataset(w, w.parent / "shred_truth.json")
            data.append(p)
        print(json.dumps(train_upright(data, args.out, args.steps)))

    elif args.cmd == "judge-select":
        from .judge import select
        print(json.dumps(select(args.run, args.shred_truth, args.edge_model, args.upright_model, args.out,
                                args.n, args.seed)))

    elif args.cmd == "judge-ask":
        from .judge import ask
        ids: list[int] = []
        for part in args.ids.split(","):
            lo, _, hi = part.partition("-")
            ids += list(range(int(lo), int(hi or lo) + 1))
        if not args.mock:
            load_dotenv()
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("OPENAI_API_KEY is not set")
        print(json.dumps(ask(args.questions, ids, args.out, args.scale, args.mock, args.model,
                             json.loads(args.extra), args.cap, args.ledger, args.max_output_tokens)))

    elif args.cmd == "judge-score":
        from .judge import score as jscore
        print(json.dumps(jscore(args.questions, args.out), indent=1))

    elif args.cmd == "hybrid-prepare":
        from .hybrid import prepare
        from .solver import Params
        print(json.dumps(prepare(_scans(args.scans), args.out, Params(**json.loads(args.params)), args.shred_truth, args.k)))

    elif args.cmd == "hybrid-finish":
        from .hybrid import finish_run
        s = finish_run(args.out, args.answers, args.accept_conf, args.rank_max)
        print(json.dumps(s["solver_log"]))

    elif args.cmd == "stack-prepare":
        from .stack import prepare as sprep
        print(json.dumps(sprep(args.hybrid, args.answers, args.out, args.shred_truth, args.k)))

    elif args.cmd == "stack-finish":
        from .stack import finish_stack
        print(json.dumps(finish_stack(args.stack, args.answers, args.accept_conf, args.rank_max)["solver_log"]))

    elif args.cmd == "seal-test":
        from .sealed import seal_test
        print(json.dumps(seal_test(args.out, args.level, args.kind), indent=1))

    elif args.cmd == "seal-score":
        from .sealed import seal_score
        print(json.dumps(seal_score(args.sealed, args.transcription, args.show_truth, args.results, args.reveal), indent=1))

    elif args.cmd == "score":
        from .score import score
        price = tuple(float(x) for x in args.price.split(","))
        r = score(args.run, args.pages_truth, args.shred_truth, price)  # type: ignore[arg-type]
        print((args.run / "report.md").read_text())
        print("verdict:", r["verdict"])

    elif args.cmd == "log-human":
        from .score import log_human
        log_human(args.run, args.minutes, args.note, args.action, args.fragments, args.rank, args.who)
        print("logged")


if __name__ == "__main__":
    main()

# unshred-truth

**Can GPT-6.3 Astra really put cross-cut shredded paper back together?** In December 2026 a viral
post claimed Astra rebuilt four P-4 shredded documents "perfectly in just 20 minutes" from one
overhead photo. This repository is the lab we built to test that claim on simulated shreds with
exact ground truth: a shredder simulator, a classical solver, learned edge models, Astra as a judge
of individual seams, and **sealed tests** for Astra running as a coding agent.

Short answer: **the claim reproduces, but only when the model runs as an agent.** The same model,
asked through single API calls or used as a seam-by-seam judge inside our own pipeline, placed at
most a fifth of the pieces.

## Results

All documents are fictional. P-4 means 4 × 40 mm particles (DIN 66399).

| Approach | Test | Result |
|---|---|---|
| Single Astra API calls (sheets of pieces, two refinement rounds) | 4 pages, P-4 | 5.7% of inked pieces placed |
| Classical solver (no AI) | 4 pages, P-4 | 1.3% placed |
| Solver + learned edge model | 4 pages, P-4 | 20.4% placed, 95% precision on confident joins |
| Solver + learned model + Astra judging hard seams | 4 pages, P-4 | 22.5% placed |
| **Astra as an agent in the Codex app, sealed** | 1 letter, P-4, flatbed scan | **all text exact** (19/19 lines), ~5 min |
| **Astra as an agent in the Codex app, sealed** | picture + letter + card statement, P-4, one phone photo, no context | **all text and 76/76 numbers exact**, picture 0.995 similar, ~16 min |

What made the difference (see [RESULTS.md](RESULTS.md) for every stage, number and caveat):

- The agent's own edge matching was not the edge: our trained model already ranked the true
  neighbour first 89% of the time on the single page.
- It sorted pieces into page rows by where text lines fall inside each piece, solved each row with
  one global assignment, and then **read whole rendered rows and fixed the order itself**. Its
  final row orders are typed into its code by hand ([agent_runs/](agent_runs/)).
- Copying the row-sorting trick into our solver ("rows-first" mode) lifted single-page placement
  from 39% to 70%, but hurt on mixed pages.

## Sealed tests

The first agent run was perfect but did not count: the agent could read the answer key on disk.
The sealed tests fix that:

- each page is generated from a random seed that is never printed or saved;
- the answer key is encrypted with a passphrase typed by the person running the test;
- the agent gets a folder holding only the image and a prompt;
- afterwards, file access times show whether the generator code was read during the run.

```bash
uv sync
uv run shredlab seal-test --kind three --out ~/shred_sealed3     # picture + letter + statement, phone photo
# give ~/shred_sealed3/agent/ (shreds.jpg + PROMPT.txt) to the agent, outside this repository
uv run shredlab seal-score --sealed ~/shred_sealed3/sealed/answer_key.tar.enc --results ~/shred_sealed3/agent
```

`--kind letter` (the default) makes a single typed page from a flatbed scan. Full instructions:
[handoff/SEALED_TEST.md](handoff/SEALED_TEST.md).

## Repository layout

| Path | Contents |
|---|---|
| `shredlab/` | the package: page generators, shredder simulator, segmentation, classical and learned solvers, Astra client, judge, scoring, sealed tests |
| `models/` | trained edge models (left-right, top-bottom) and the which-way-up classifier |
| `agent_runs/` | what the Codex agent wrote in each run: notes, transcriptions, scripts |
| `experiments/` | the comparison of the agent's method with our solver |
| `handoff/` | sealed-test instructions and prompts |
| `reports/` | background research on shred reconstruction and the viral claim |
| `RESULTS.md` | the full lab notebook, stage by stage |
| `FEASIBILITY.md` | why we tested on simulated shreds before any real case |

Generated data (`data/`, `runs/`) is not included; the commands below recreate it.

## Setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                    # add --extra learn for the PyTorch models
cp .env.example .env       # only for paid runs: put your OpenAI key in .env (git-ignored)
```

Everything except the Astra API runs is free and local. Paid commands enforce hard spending caps.

## Usage reference

### 1. Test pages

```bash
uv run shredlab pages            # -> data/pages/{p1..p4}.png, print_me.pdf, pages_truth.json
```

There are four fictional pages, each testing a different difficulty:
- **p1**: a typed letter (serif)
- **p2**: a ledger table (monospace digits; similar-looking rows)
- **p3**: a handwriting-style note on ruled yellow paper (blue ink)
- **p4**: a memo with a dark CCTV-style photo

`pages_truth.json` holds the exact text and the position of every line.

Two more sets:

```bash
uv run shredlab pages --set thijs --out data/pages_thijs      # form, ID-style card, invoice, colour photo
uv run shredlab pages --set corpus -n 20 --out data/pages_corpus  # random held-out pages
```

- **thijs**: four fictional pages that resemble the kind of material in the viral demo, which was visually varied and colourful. Use it to test whether that material is easier than ours.
- **corpus**: for tuning thresholds and training edge models. Never tune on the test sets.

### 2a. Simulated run (do this first: it's cheap and fully scored)

```bash
uv run shredlab shred --level P-4                      # also: strip-6, P-3, P-5, P-6; --kerf 0 for no blade loss
uv run shredlab run --scans 'data/sim_P-4/scan_*.png' --out runs/astra_sim_P-4 --particle-mm "4x40 mm"
uv run shredlab score runs/astra_sim_P-4 --shred-truth data/sim_P-4/shred_truth.json
```

The simulator gives exact ground truth for every fragment, so the score includes **placement accuracy** as well as text accuracy. At P-4 and 300 dpi the four pages make 1,696 fragments, of which 548 have ink. Blank ones are filtered out automatically and not sent to the model.

Suggested order: `strip-6` → `P-3` → `P-4` → `P-5`. Stop at the first level that fails.

#### Free classical solver (Stage 1, no API)

```bash
uv run shredlab solve --scans 'data/sim_P-4/scan_*.png' --out runs/solver_P-4
uv run shredlab score runs/solver_P-4 --shred-truth data/sim_P-4/shred_truth.json
uv run shredlab edge-eval runs/solver_P-4 --shred-truth data/sim_P-4/shred_truth.json
```

`solve` writes `layout_final.json` in the same schema as model runs, so everything is scored the same way. Each join it asserts carries a `conf` and a status. It produces no transcription, so its verdict is placement-only.

`edge-eval` reports how often each fragment's true right-hand neighbour gets the best edge score (top-1, top-5). Any new edge scorer must raise top-1 to about 90% before placement improves (see RESULTS.md).

#### Learned edge models (Stage 1b, free, local)

Needs the `learn` extra (PyTorch; uses the Apple GPU if present): `uv sync --extra learn`.

```bash
## training pages: never the test pages (corpus = text; train = forms, colour, pictures, cards)
uv run shredlab pages --set corpus -n 48 --seed 101 --out data/train_pages
uv run shredlab pages --set train  -n 64 --seed 202 --out data/train2_pages
uv run shredlab shred --pages data/train_pages/pages_truth.json --level P-4 --kerf 1 --seed 21 --out data/train_P-4_k1
uv run shredlab train-data --scans "data/train_P-4_k1/scan_*.png" --shred-truth data/train_P-4_k1/shred_truth.json
##   (repeat shred + train-data for kerf 0 and 2, P-3, and the train2 pages)
uv run shredlab train-edge --data data/train*_*/seg/strips.npz --out models/edge_v1 --steps 3000           # left-right, ~1.8 h
uv run shredlab train-edge --data data/train*_*/seg/strips.npz --out models/edge_v1 --steps 3000 --axis tb # top-bottom, ~5 min
uv run shredlab train-upright --work data/train*_*/seg --out models/edge_v2                                # which way up, ~5 min
uv run shredlab edge-eval runs/solver_P-4 --shred-truth data/sim_P-4/shred_truth.json --model models/edge_v1/edge_model.pt
uv run shredlab solve --scans "data/sim_P-4/scan_*.png" --out runs/s1b_P-4 \
  --params '{"edge_model": "models/edge_v1/edge_model.pt", "edge_model_tb": "models/edge_v1/edge_model_tb.pt",
             "upright_model": "models/edge_v2/upright_model.pt"}'
```

Tunable params (choose them on calibration shreds, never on test sets): `orient_join_w` (0.5),
`v_p_min` (0.5), `v_l_min` (-3). `train-edge --init <checkpoint>` continues an earlier run.

Joins the solver asserts with a learned model carry `conf` = a probability-like score (both
pieces must pick each other). The training data takes about 8 GB in `data/train*`; delete it
after training if space matters (`train-data` can rebuild it).

#### Rows-first mode (single pages)

`"rows_first": true` (needs `upright_model`) does what the Codex agent did: it sorts the inked
pieces into page rows by where the text lines fall inside each piece, matches left-right edges only
within a row (one global assignment), links each row's chains end to end, and stacks whole rows
using the fact that typed lines continue at an even pitch across a cut. Use it for **one page of
evenly spaced typed text at a time**: on the single P-4 letter, placement rises from 39% to 70%;
on the mixed 4-page set it is worse than the default (rows of different pages get merged).
Params: `band_tol` (15 px), `band_seed_u` (2), `band_link` (true), `band_link_p` (0),
`page_width_px` (2480), `stack_gap_tol` (10 px), `stack_e_min` (5). Off by default.

#### Astra as judge of unresolved joins (Stage 2, paid)

```bash
uv run shredlab judge-select runs/s1b_P-4 --shred-truth data/sim_P-4/shred_truth.json --out runs/stage2/P-4 -n 100  # free
uv run shredlab judge-ask runs/stage2/P-4 --ids 0-99 --out runs/stage2/mock --mock                               # free dry run
uv run shredlab judge-ask runs/stage2/P-4 --ids 0-9 --out runs/stage2/pilot_x1                                   # PAID
uv run shredlab judge-score runs/stage2/P-4 --out runs/stage2/pilot_x1
```

`judge-ask` enforces one cap across all Stage 2 runs (`--cap`, default $8) through the ledger
`runs/stage2/ledger.json`, stops $0.25 short of it, and resumes an interrupted run without
re-asking answered questions. Low reasoning effort costs about $0.012 per question.

#### Hybrid run (Stage 3: solver + Astra judge)

```bash
uv run shredlab hybrid-prepare --scans "data/sim_P-4/scan_*.png" --out runs/s3_P-4 --shred-truth data/sim_P-4/shred_truth.json  # free
uv run shredlab judge-ask runs/s3_P-4 --ids 0-290 --out runs/s3_P-4/mock --mock                                                  # free dry run
uv run shredlab judge-ask runs/s3_P-4 --ids 0-290 --out runs/s3_P-4/astra --cap 6 --ledger runs/stage3/ledger.json             # PAID
uv run shredlab hybrid-finish runs/s3_P-4 --answers runs/s3_P-4/astra       # accepts picks with conf >= 0.9 and learned rank <= 2
uv run shredlab score runs/s3_P-4 --pages-truth data/pages/pages_truth.json --shred-truth data/sim_P-4/shred_truth.json
```

`--shred-truth` on `hybrid-prepare` only stores an answer key for grading and mock runs; it is never
sent to the model. Judged joins carry status `ai_judged`, so the score report shows their precision
separately. The number of questions printed by `hybrid-prepare` sets the `--ids` range.

### 2b. Physical run (the real test)

1. Print `data/pages/print_me.pdf` at **100% scale** on plain A4.
2. Shred all four pages together with a cross-cut shredder. Note its DIN level and particle size.
3. Lay the pieces on a **black matte cloth or card**, flat and **at least 3 mm apart**. Don't sort them by page, colour or anything else. Any sorting counts as human help.
4. Scan at **300 dpi** in colour with the lid open or a black lid. Scan as many beds as you need; don't move pieces between scans.
5. Run and score. Only text metrics are available, because physical shreds have no placement ground truth:
   ```bash
   uv run shredlab run --scans scans/real_P-4/*.png --out runs/astra_real_P-4 --particle-mm "4x40 mm"
   uv run shredlab score runs/astra_real_P-4
   ```
6. Check `runs/<name>/fragments/` first. If pieces are merged or split, fix the layout and rescan. Don't edit the images.

### Spend controls

- `shredlab probe --image data/.../sheet_00.png` makes two tiny calls, capped at $1. It confirms the model works and measures how many tokens one image costs.
- `--budget 10` (the default) means no new call starts once the total reaches $10. A call already running can finish, so the overshoot is at most one call.
- `--max-output-tokens 64000` (the default) caps reasoning plus answer tokens per call. At $40/M that's at most $2.56 of output per call.
- Every call prints its tokens and cost as it finishes. `runs/<name>/log/spend.json` holds the running total.
- Cached input is counted at the full price, so the numbers err high.
- If a run stops early (budget, truncated answer or bad JSON), everything up to that point is kept, and `score` grades whatever layout exists.

### Modes

- `--mode assisted` (default): fragments get IDs and are sent as contact sheets. The model then produces a layout, refines it over `--rounds` rounds by looking at renders of its own layout, and finally gives a transcription that cites fragment IDs for every line.
- `--mode raw`: the scans go straight to the model, which returns a transcription only. This copies the setup in the viral X post. It can only be scored on text.

Other options: `--background` (Responses API background mode, for long runs), `--extra '{"reasoning":{"effort":"high"}}'` (passed straight to `responses.create`), `--model`.

### Human help must be logged

If a person does anything mid-run (re-prompting, hinting, sorting or editing output), log one row per action:

```bash
uv run shredlab log-human runs/astra_real_P-4 --minutes 0.5 --action confirm --fragments F0012 F0340 \
    --rank 2 --who reviewer1 --note "accepted 2nd candidate as right neighbour"
```

Actions are `confirm`, `reject`, `move`, `place`, `rotate` and `other`. `--rank` is the position of the accepted candidate in the list shown (1 = the system's top choice). `--who` lets a second reviewer's checks be told apart.

### Go / no-go (in `shredlab/score.py`, `GO_RULES`)

| Check | Threshold | Why |
|---|---|---|
| Placement accuracy on fragments with ink | ≥ 90% | Below this the result isn't usable |
| Human help | 0 min | A human-edited result can give leads but can't be used as evidence |
| Invented-word rate | ≤ 1% | Words that don't appear on any source page and aren't close to a real word |
| Fabricated lines | 0 | Lines with no close match anywhere on the source page |

Misreads (words close to a real word, e.g. "statemeot") are reported separately, along with CER (character error rate).

This original rule is kept so earlier runs score the same. The verdict now uses **tiers** (`TIER_RULES`):

| Tier | Human time | Extra requirement |
|---|---|---|
| A, automatic | 0 | ≥ 99% precision on joins marked confident (`conf` ≥ 0.9, or every asserted join if none is given) |
| B, assisted | ≤ 10 logged min per 100 inked fragments | same |
| C, manual | timed human-only baseline (`mode: manual`) | reported, never a GO |

Every tier keeps the placement and text rules above. Reports also list **false joins** (pieces asserted as neighbours that weren't: these create text that never existed) separately from **missing joins** (gaps).

### Outputs per run

`runs/<name>/` contains:
- `log/`: every request and response in full (images as file paths)
- `fragments/` and `sheets/`
- `layout_round*.json` and `renders/`
- `transcription.json`, `run_summary.json` (tokens, time), `score.json`, `report.md`

### Mock runs

`--mock --shred-truth ...` swaps the model for a fake one built from ground truth, with errors injected at `--mock-error` (and one fabricated line planted on purpose). Use it only to test the pipeline. Mock results, token counts and costs say **nothing** about any real model, and every mock report is labelled that way.

### Known limitations

- The blank filter drops a few fragments that carry only a sliver of ink. So even a perfect model tops out at about 99.5% placement accuracy in simulation. Use `--keep-blank` to send everything.
- Segmentation assumes the pieces aren't touching and sit on a dark background. Overlapping pieces will merge.
- Contact sheets are 2000 px. If the API downscales images, very small particles (P-5, P-6) may become unreadable. Check `log/*_response.json` for the token usage per image.

## Limits

- Shreds are simulated: an exact cutting grid, identical pieces, 1 px blade loss, flat pieces with
  clean edges, clean fonts. Real shredded and photographed paper is still untested.
- The picture in the three-document test is a drawn scene, not a real photograph.
- The agent runs were done by hand in the Codex app; their API cost was not recorded.

## Responsible use

Only fictional documents were ever used. Shred reconstruction can expose private information.
**Don't run real documents through this or any third-party API without permission from whoever
holds them**, and for evidence, written approval from the agency that holds it.

## License

[MIT](LICENSE)

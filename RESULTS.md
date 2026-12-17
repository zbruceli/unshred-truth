# Phase 0 results: simulated shreds on GPT-6.3 Astra

_Run on 2026-12-16 in assisted mode: 4 calls per run (layout, 2 refine rounds, transcribe), no human help. Fictional test pages only. Reports: `runs/astra_sim_*/report.md`._

| Level | Particle | Fragments sent | Exact placement (with ink) | Neighbour accuracy | Character error rate | Fabricated lines | Cost | Verdict |
|---|---|---|---|---|---|---|---|---|
| strip-cut | 6 × 297 mm | 95 | **89.4%** | 98.9% | **12.1%** | 0 | $1.89 | NO-GO (just below 90%) |
| P-3 | 4 × 60 mm | 442 | 22.9% | 25.3% | 42.5% | 1 | $4.25 | NO-GO |
| P-4 | 4 × 40 mm | 560 | 5.7% | 6.0% | 70.2% | 0 | $3.09 | NO-GO |

Total spent: **$9.26** ($0.02 probe + three runs). These are the costs printed by the tool, with cached input counted at full price. The OpenAI dashboard is the authoritative figure.

## Findings

1. **The ability collapses once paper is cut across as well as along.** Strip-cut is nearly solved: the letter, the handwritten note and the memo each came back at 100% placement with almost no text errors. Adding cross-cuts at 60 mm drops placement to 23%, and at 40 mm (P-4) to 6%.
2. **Sorting pieces into pages is easy for it.** At every level the model assigned fragments to the right page almost without error, and it inferred the number of pages and the grid size correctly. The hard part is ordering pieces within a page.
3. **Tables are the weak spot.** Even at strip-cut, the ledger page was only 44% placed, with whole columns in the wrong order. The text was still right, just rearranged.
4. **Misplacement creates plausible false numbers.** At P-3, wrongly joined ledger fragments produced reference numbers and amounts that never existed (e.g. `R94983`, `436.86`). This is not invention from nothing, but for evidence work it is just as dangerous: the output looks like data.
5. **It barely invents text.** In every run it marked gaps with `[?]` and cited fragments for every line. Only one invented token appeared ("9:00" for "9:15"), plus the stitched numbers above.
6. **This doesn't match the viral claim.** The claim was cross-cut rebuilt in 20 minutes. In this setup cross-cut fails clearly. Our setup is stricter, though: there's no human help, placement is scored exactly, and the model gets no measuring tools.

## Decision

At the moment Astra is useful only for **strip-cut** reconstruction, and only with a human checking any table or numeric content. Cross-cut (P-3 and finer) isn't feasible with this approach. Phase 1 (the DARPA puzzles, which are cross-cut) shouldn't go ahead unless a different approach does better. Options are an agent loop with edge-matching tools, or more refine rounds. Either needs its own budget.

---

# Stages 0 and 1: new metrics and a free classical solver

_Run on 2026-12-16. No API calls, $0 spent. Plan from [the research report](reports/Shredder%20reconstruction%20best%20practice.md)._

## Stage 0: instrumentation (gate passed)

- **Join metrics.** Every run now reports false joins separately from missing joins, the precision of joins the system marks confident, and precision by status (`ai_unreviewed`, `human_confirmed`, `human_made`).
- **Tiered verdicts.**
  - Tier A, automatic: the old rule plus ≥99% precision on confident joins.
  - Tier B, assisted: up to 10 logged minutes per 100 inked fragments.
  - Tier C, manual: a human-only baseline.
  - Solver runs with no transcription get a placement-only verdict.
- **Per-action human log.** `log-human --action confirm|reject|move|place|rotate --fragments ... --rank N --who XY`.
- **New page sets.**
  - `pages --set thijs`: a fictional supplier form, ID-style card, invoice and colour dog photo, resembling the viral demo's material.
  - `pages --set corpus`: random held-out pages for calibration and training.
- **Gate result.** All five earlier runs rescore **identically** (placement, text, checks and verdict). The new join metrics on old runs:

| Run | Joins asserted (inked) | Precision | False joins |
|---|---|---|---|
| Astra strip-6 | 87 | 98.9% | 1 |
| Astra P-3 | 701 | 25.7% | 521 |
| Astra P-4 | 326 | 16.9% | 271 |

## Stage 1: classical solver (gate failed, with a clear diagnosis)

**Solver (`shredlab solve`):** in about 4 s per run, with no API calls, it:
1. Measures left-right ink compatibility along fitted paper boundaries, in both orientations, aligning each section of the edge separately.
2. Joins pieces into chains using a global assignment plus a margin test.
3. Stacks chains into blocks by their top/bottom edges, with a column-offset search.
4. Takes an orientation vote per block.

| Run | Exact placement (inked) | Neighbour acc. | Join precision | True neighbour scores best (top-1) | In top 5 |
|---|---|---|---|---|---|
| strip-6 | 9.6% | 21.8% | 46.3% | 41.6% | 64.0% |
| P-3 | 1.4% | 4.8% | 18.2% | 21.8% | 38.5% |
| P-4 | 1.3% | 4.7% | 20.1% | 18.0% | 33.1% |
| P-4, no kerf | 6.8% | 18.2% | 46.4% | 52.8% | 71.0% |
| Thijs-like set, P-4 | 3.9% | 7.7% | 13.7% | 20.4% | 40.5% |
| Thijs-like set, P-4, no kerf | 6.1% | 16.0% | 28.0% | 37.8% | 56.8% |

Gate: P-4 ≥ 50% placement **or** a clear diagnosis. Placement fails. The diagnosis is below.

### Where it fails

1. **Assembly works; edge evidence does not.**
   - **Perfect scores:** when the solver is fed perfect edge scores from ground truth and given the true block orientation, every join it asserts is correct (100% precision, left-right and vertical). P-4 placement reaches **58.6%** and neighbour accuracy 84%.
   - **Noisy scores:** with noisy synthetic scores, placement holds only while roughly **90%** of true neighbours score best. At 57% it falls to about 1%.
   - **Real features:** our hand-crafted edge features give 18% at P-4.
2. **The cut destroys the pixel evidence.** In our simulator about 4–6 px of paper is lost between neighbours: the 1 px blade kerf per side, plus edge blending from scanning and deskewing. Inside a single piece, columns 1 px apart correlate 0.93, 4 px apart 0.43, and 6 px apart 0.34. 0.34 is the floor every piece in the same row band shares, because they all have ink on the same text-line rows. So pixel continuity barely separates the true neighbour from 1,100 candidates.
3. **The simulated kerf matters a lot.** Removing it nearly triples P-4 top-1 (18% → 53%). We don't yet know which is closer to a real shredder. Scanning a few physically shredded P-4 pages would settle it, at no API cost.
4. **Blank pieces cap placement at about 59% even with perfect scores.** Blank regions split each page into separate blocks (12 blocks for 4 pages), and nothing yet places blocks relative to each other.
5. **Orientation is solved per band, not per piece.** The ascender/descender vote is right for 363 of 433 inked pieces when applied to whole true row bands, but only 57–79% per single piece. Photo regions give no signal.
6. **Colourful, varied pages are not easier for pixel matching.** The Thijs-like set scores about the same as our pages. Its photo page is the best, at 21% placement.
7. **Reading beats pixel matching.** On the same strip-cut fragments, Astra placed 89% by reading the text, against 10% for this solver. The evidence that survives the cut is letter and word continuity, not pixels.

### What this means for the next stages

- **Stage 1b (learned edge model) has a concrete gate:** `shredlab edge-eval` top-1 of at least about 90% at P-4 on held-out corpus pages, up from 18%. Anything lower won't move placement.
- **Stage 2 (Astra as judge of candidate joins) needs a better shortlist first.** At P-4 the true neighbour is in our top 5 only 33% of the time, so a judge shown the top 5 can't pick it two times in three. Show it longer lists, or join larger units (whole chains), or rely on Astra's reading of words across the cut. Strip-cut shows reading is its real strength.
- **Add a block-placement step,** using margins, line pitch, or a model or human, to get past the roughly 59% ceiling.
- **Calibrate the simulator** against a few real shredded and scanned pages before trusting any absolute number.

## Stage 1b: learned edge model (gate not met, large gain)

**Built:** `shredlab/learn.py` + `train-data`, `train-edge`, `edge-eval --model`, `solve --params '{"edge_model": ...}'`.
A Siamese CNN reads 12 px strips going inward from each cut edge and turns each into one feature
vector per row; two edges score by the summed dot product with a small per-segment shift search.
It was trained on simulated shreds of 112 **non-test** pages: 48 text pages and 64 procedural pages
(forms, colour bands, shaded tables, random colour pictures, small coloured cards), at P-4 with
kerf 0, 1 and 2 px, and at P-3. Negatives were hard: the same row band, every candidate turned
180°, and random pieces. Training ran locally on the Apple GPU: left-right ≈1.8 h, top-bottom ≈5 min. Cost $0.
A first model trained only on text pages reached 56% at P-4 but fell to 10% on the Thijs-like set
(0% on the card, 3% on the photo); adding the varied pages fixed most of that.

**Edge-eval (true right neighbour ranked first / in top 5, all ~1,100 candidates):**

| Test set | Classical top-1 | Learned top-1 | Learned top-5 |
|---|---|---|---|
| strip-6 | 41.6% | **97.8%** | 98.9% |
| P-3 | 21.8% | 71.8% | 84.2% |
| P-4 | 18.0% | **68.0%** | 84.3% |
| P-4, kerf 0 | 52.8% | 72.3% | 86.9% |
| Thijs-like P-4 | 20.4% | 40.3% | 62.1% |
| Thijs-like P-4, kerf 0 | 37.8% | 44.3% | 64.7% |

Top-bottom edges (47 px long, cut through the text lines) are much weaker: 18% top-1 on held-out P-4 pages.

**Full solver with both models:**

| Run | Placement (inked) | Neighbour acc. | Joins asserted / false | Confident joins (p ≥ 0.9) | Confident precision: strict / pair-correct |
|---|---|---|---|---|---|
| strip-6 | **87.2%** (classical 9.6%, Astra 89%) | 94.3% | 84 / 2 | 55 | 100% / 100% |
| P-3 | 14.3% (1.4%) | 29.8% | — / 83 | 212 | 74.1% / 98.1% |
| P-4 | **16.1%** (1.3%; Astra 5.7%) | 34.0% | 408 / 98 | 261 | 84.3% / 98.5% |
| P-4, kerf 0 | 15.0% | 31.3% | — / 120 | 258 | 80.6% / 99.2% |
| Thijs-like P-4 | 6.7% (3.9%) | 15.4% | 232 / 103 | 103 | 64.1% / 99.0% |

"Pair-correct" (new orientation-free metric in `score.py`; strict fields unchanged and the old runs
still rescore identically) counts a join as right when the two pieces really are neighbours but
their block was placed upside down. That gap is almost all of the strict false joins.

**Gate (confident-join precision ≥ 99% and ≤ 300 residual joins at P-4): not met.**
- Confident left-right joins are 98.5–99.2% pair-correct on every P-4 set — at the Tier A bar,
  but the *strict* number is 84% because the block orientation vote is wrong on many small blocks.
- Residual: 911 true inked pairs at P-4, ~257 confidently found, so ~650 remain (target ≤ 300).
- Vertical stacking barely happens: 10 merges at P-4 (now 88% precise vs 25% classical), so 184
  blocks remain. Chains are short and the top-bottom evidence is weak.

**What to do next (all free):**
1. Orientation: decide each chain's orientation with a learned "upright" classifier or by the
   learned edge scores of both orientations, instead of the ink-profile vote. Biggest single gain on strict precision.
2. Train longer / wider: left-right validation was still rising at 3,000 steps.
3. Vertical: score chain-against-chain (whole rows of pieces) rather than summing per-piece p, and relax the stacking thresholds for learned scores.
4. Stage 2 is now viable as a *judge of residuals*: the true neighbour is in the learned top-5 84% of the time at P-4 (vs 33% classical).

### Stage 1b fixes (free): orientation, longer training, vertical stacking

1. **Orientation.** A which-way-up classifier (`shredlab train-upright`, small CNN on half-size
   whole pieces, 86% per piece on held-out pages) plus the asymmetry of each left-right join
   (the edge model prefers a true pair upright over turned: 80% of true pairs on text) now vote
   per block, replacing the ink-profile vote. A first classifier scored a suspicious 100%: it had
   learned the zero-padding side, not the text; inputs are now cropped and centred symmetrically.
2. **Longer training: no gain.** Continuing the left-right model from 3,000 steps at a lower rate
   left held-out accuracy flat (P-4 text 77%, varied 47–48% after 1,000 more steps), so the run was
   stopped. The model is at its capacity for this input, not short of training.
3. **Vertical stacking.** Fixed a bug: an upper chain stored upside down was never tried on top,
   missing about a quarter of true vertical pairs (classical path fixed too). With learned scores,
   stacking now sums per-column log-evidence over the shared columns and keeps a stacking only if
   both chain ends pick it (softmax against every alternative and "nothing fits").

Thresholds (orientation weight 0.5, stacking p ≥ 0.5) were chosen on two calibration shreds of
pages in neither the training nor the test sets (`data/cal_text_P-4`, `data/cal_varied_P-4`).

| Run | Placement before → after | Neighbour acc. | False joins | Confident joins: strict precision before → after (pair-correct) |
|---|---|---|---|---|
| strip-6 | 87.2% → 87.2% | 95.4% | 2 → 1 | 100% → 100% |
| P-3 | 14.3% → **31.8%** | 42.1% | 83 → 35 | 74.1% → 97.2% (98.1%) |
| P-4 | 16.1% → **20.4%** | 38.6% | 98 → 62 | 84.3% → **95.0%** (98.5%) |
| P-4, kerf 0 | 15.0% → 15.3% | 38.8% | 120 → 57 | 80.6% → 95.0% (99.2%) |
| Thijs-like P-4 | 6.7% → 8.1% | 19.2% | 103 → 84 | 64.1% → 82.5% (99.0%) |
| Thijs-like P-4, kerf 0 | 2.5% → 15.1% | 23.4% | 124 → 67 | 52.5% → 85.0% (98.3%) |

Classical solver with the stacking fix: P-4 placement 1.3% → 1.6%, unchanged otherwise.

**Gate still not met at P-4.** Confident joins are 98.5% pair-correct but 95.0% strict, because
some small blocks are still turned the wrong way (worse on the Thijs-like set, where the
classifier meets forms and pictures). About 650 of 911 true pairs remain unresolved (target ≤ 300),
and vertical stacking still merges only ~11 chains at P-4: top-bottom edges are the weak link.

**Where the remaining free gains are:** a stronger top-bottom signal (wider context than a 12 px
strip, e.g. a pair model that sees both whole pieces, or text-line geometry); a bigger or deeper
left-right model, since more steps did not help; more varied orientation training (forms,
pictures). Otherwise the residual joins are where Stage 2 (Astra as judge) would come in: the
true right neighbour is in the learned top 5 for 84% of P-4 pieces.

## Stage 2: Astra as judge of unresolved joins (gate: one half passed, one half missed by a hair)

_Run on 2026-12-17. Separate Stage 2 hard cap $8 (ledger `runs/stage2/ledger.json`); spent **$1.51**._

**Setup** (`shredlab judge-select / judge-ask / judge-score`). From the Stage 1b P-4 run, every
inked piece whose right-hand join was *not* made confidently and whose true right neighbour is inked
(270 such "residuals"); 100 sampled at random. Each question is one image: the anchor piece with up
to 3 pieces the solver had already placed to its left (so words are readable), butted against each
of the learned model's top 5 candidates (each with up to 2 of its own right-hand pieces), seam
marked in red, options shuffled, plus "F = none". Only fictional simulated pages were sent.
GPT-6.3 Astra, low reasoning effort, one question per call, ~1,000 input and ~60 output tokens:
**about $0.012 per question**.

| | Astra | Learned model's first choice |
|---|---|---|
| Top-1 on all 100 residuals | **68%** | 39% |
| Top-1 when the true piece is in the shortlist (68 of 100) | **92.6%** | 57.4% |
| Answered "none" (32 should have) | 5, all right | — |
| Confident answers (≥ 0.9) | 57, precision **94.7%** (54 right) | — |

- **Gate part 1 (beat the learned top-1 by ≥ 10 points): passed, by 29 points.**
- **Gate part 2 (≥ 95% precision when confident): missed by one answer** (94.7%). Breaking it
  down: when the true piece was in the shortlist, **all 54 confident answers were right (100%)**.
  All 3 confident errors were questions where no option was correct and Astra picked a plausible
  one anyway (one rationalised a fake "ICD-style code" across the seam). It said "none" only 5 of
  the 32 times it should have. At a 0.95 threshold precision is 96% (51/53), but that threshold
  was picked after seeing the data, so it does not count as a pass.
- **Resolution probe:** 2× upscaled images doubled the cost ($0.023 vs $0.012 per question) with
  the same 50% on the 10-question pilot, so 1× is enough.
- **Medium reasoning effort** (10-question pilot, $0.14): no better than low (one answer fixed, one
  broken, one turned confidently wrong), so not run further.

**What it means for Stage 3.** Astra is an excellent judge *when the answer is on the list* and a
poor detector of "none of these". So the hybrid should (a) widen the shortlist where the learned
model is unsure, so the true piece is more often present (the learned top 5 holds it for only 68% of
residuals); (b) treat an Astra pick as confident only when the learned model also ranks it in its
top 3, or ask a separate yes/no "does this seam join?" check on the pick; and (c) keep humans on
the remainder. Tier A needs 99%, and the in-shortlist confident answers (54/54) suggest that is
reachable with such a filter. Expected Stage 3 cost at this price: ~270 residuals × $0.012 ≈ $3.5
per P-4 run, plus the existing transcription call.

## Stage 3: hybrid run at P-4 (solver + Astra as judge)

_Run on 2026-12-17. Separate Stage 3 hard cap $6 (ledger `runs/stage3/ledger.json`); spent **$3.71**
for 291 questions (≈ $0.013 each). No transcription call (placement too low for it to mean anything)._

**Pipeline** (`hybrid-prepare` → `judge-ask` → `hybrid-finish`): keep only the solver's confident
left-right joins (p ≥ 0.9: 261 joins, 299 rows of pieces); ask Astra about every row end with ink
at the cut (291 questions), offering the learned top 8 among the starting ends of other rows; accept
a pick only if Astra's confidence ≥ 0.9 **and** the learned model ranks it 1st or 2nd (filter chosen
on Stage 2 data, where it gave 46/46). Fixed on the way: replaying confident joins lost 48 of 261
when a chain had been flipped.

**The judge on these questions** (harder than Stage 2's: every row end, including line ends):

| | Astra | Learned top-1 |
|---|---|---|
| Top-1, all 291 | **57.4%** | 34.7% |
| Top-1 when the true piece was offered (70%) | **79.4%** | 49.5% |
| Confident answers | 153, precision 86.3% | — |
| Said "none" | 5 (of 87 where it was right to) | — |

Its in-list accuracy dropped from 92.6% (Stage 2) to 79.4% here, and confident precision from 94.7%
to 86.3%: with 8 options and every row end asked, the "none" weakness matters more. The filter did
its job: **115 judged joins applied, 95.7% pair-correct** (93.0% strict).

**Result against the Stage 1b solver on the same scans:**

| P-4 | Stage 1b solver | Stage 3 hybrid |
|---|---|---|
| Placement (inked) | 20.4% | **22.5%** |
| Neighbour accuracy | 38.6% | **44.1%** |
| Joins asserted / false | 408 / 62 | 429 / **27** |
| Join precision (strict) | 85.0% | **93.7%** |
| Confident joins / strict precision | 261 / 95.0% | 376 / **96.3%** |
| API cost | $0 | $3.71 |

**Verdict: no Tier A at P-4**, as expected (it needs ≥ 90% placement and ≥ 99% confident
precision). The hybrid more than halves false joins and adds 115 joins, but placement barely moves,
because the bottleneck is now vertical: only 8 rows were stacked, and those vertical joins are just
75% right. Left-right, the combination is strong: solver joins 98.5% and judged joins 95.7%
pair-correct.

**Where this leaves the project.**
1. Vertical stacking is the single biggest blocker. It is free to work on (a better top-bottom
   model, or text-line geometry), or it could be the next thing to put in front of Astra:
   "which row goes under this one?" with whole rows shown, where its reading strength should help most.
2. Tier B (a human resolves what is left, timed with `log-human`) is now practical: 376 confident
   joins are already in place and the remaining questions come as ready-made top-k images.
3. Total API spend for the whole project: $9.26 (Phase 0) + $1.51 (Stage 2) + $3.71 (Stage 3) = **$14.48**.

## Row-stacking judge: built, not run (shortlist too weak to be worth paying for)

_2026-12-17, $0 spent._ Built `shredlab stack-prepare / stack-finish` (and a stacking prompt in
`judge-ask`): for each row of ≥ 2 pieces from the Stage 3 hybrid, show Astra the lower part of the
row and the upper part of k candidate rows below it at a sideways offset, ranked by the learned
top-bottom evidence; accepted picks would be forced first in block building as `ai_judged` joins.

At P-4 this gives 61 questions, but only 39 rows have a real row beneath them in the solver's rows,
and the true arrangement is in the learned top 6 for just **38%** of those (top 12: also ~38–44%;
otherwise median rank ≈ 90). The learned top-1 alone already gets 33%, so even a perfect judge could
add only about 2 correct stackings. A text-line-rhythm cue (the row below must continue the line
spacing) did not raise the shortlist recall either (38% at every weight). These checks looked at
the test set, so they are diagnostics, not tuned results.

**Conclusion:** vertical placement is blocked by candidate generation, not by judging. The next
useful work is free: a top-bottom model that sees more than a 12 px strip (e.g. a pair model over
both pieces' whole width and several text lines, trained like the left-right one), evaluated with a
"true row below in top 6" target before any further paid judging.

## Agentic run: Codex + GPT-6.3 Astra on one P-4 page (result not valid: answer key was reachable)

_2026-12-17. Run by the user in Codex, not under our caps. Input: `handoff/p4_single_letter/shreds.png`
(the Phase 0 typed letter, 424 pieces, 134 inked) and the short prompt in `PROMPT.md`._

**What it produced** (in `agent_runs/run1_unsealed_letter/`): a perfect transcription (CER 0.0, 15/15 lines exact, no
invented words), every inked piece in exactly the right grid cell (134/134; blank pieces 4/290, which
cannot be ordered from content), in about 4 minutes by its own account. Its scripts segment the
scan with OpenCV and then hard-code the piece order and the 65 pieces to turn.

**Why it does not count yet.** Codex read the image from inside this project folder, so the whole
project was readable, and file access times show the answer key was opened during the run, after
we last touched it: `data/sim_single_letter_P-4/shred_truth.json` (every piece's true position) at
09:59:58 and `data/pages_single_letter/p1.png` (the original page) at 10:00:43; `reconstructed.png`
was written at 10:01. The letter's text is also in plain text in `shredlab/pages.py`. None of the
saved scripts reads these files, but ad-hoc shell commands would not be saved. This does not prove
the agent used them; it means the result cannot be told apart from one that did.

**For a valid run:** a page whose text exists nowhere on disk in plain form (random text, secret
seed), its answer key encrypted with a passphrase only the user holds, and the image given to the
agent in an empty folder outside this project.

## Sealed agentic run: Codex + GPT-6.3 Astra, one P-4 page — **perfect, and valid**

_2026-12-17. Made with `shredlab seal-test` by the user (secret random seed, answer key encrypted
with the user's passphrase), run by the user in Codex in the `agent/` folder only, scored with
`shredlab seal-score`. Not under our API caps; cost not recorded._

| Measure | Result |
|---|---|
| Characters in the true text | 1,265 (19 lines, new random letter) |
| Character error rate | **0.0** |
| Exact lines | **19 / 19** |
| Invented words / `[?]` marks | 0 / 0 |
| Time | test made 10:10:25, scan first read 10:11:45, outputs written 10:17 (agent reports 4 min 23 s) |
| Pieces | 424, of which the agent found 145 inked (the simulator counts 133 above its ink threshold) |

**Validity checks.** The page text existed only inside the encrypted key. The generator
(`shredlab/sealed.py`, which holds the sentence templates) was last opened at 10:08:17, before the
test was made, so the agent did not read it. (Its compiled `.pyc` shows only the later scoring read,
which would hide an earlier read; a source read is the likely route and did not happen.) The agent
also reported the template's odd phrase "stayed in the motorbike" exactly as printed, rather than
smoothing it, which is what reading rather than guessing looks like.

**What it did** (its notes): segment and straighten pieces; group inked pieces into five line bands
by text-line positions (75 px pitch); score edge pairs against intact letter shapes from the same
scan; minimum-cost assignment for sequences; then inspect every join visually, re-read names and
numbers at 2×, check each piece is used once in a 53 × 8 grid, and render the page. That is the
same pipeline the research report recommended (solver for search, model for local judgement), but
written and supervised by the agent itself, with free iteration.

**What it means.** On this setup the agentic loop does what our single-shot run (5.7% placement)
and our own hybrid (22.5%) could not: a complete, exact reconstruction of a P-4 typed page in
minutes. It also suggests the earlier, unsealed run (also perfect) was probably genuine, though it
still cannot be counted. Limits: one page (about 140 inked pieces, not 560 across four pages),
simulated shreds with an exact grid, identical piece sizes and 1 px blade loss, and clean serif
type. Harder sealed tests are the next step: several mixed pages, P-5, more blade loss,
handwriting and number-heavy pages, and finally real shredded and scanned paper.

## Why the agent won: its code against ours

_2026-12-17. Read the agent's scripts in `agent_runs/run1_unsealed_letter/work/` (about 200 lines in all) and re-ran its
two main ideas on top of our own segmentation and learned edge model
(`experiments/codexway.py`). Same P-4 letter page; the 4-page P-4 set for scale._

**What the agent's code does.** It deskews pieces, then sorts the inked pieces into **page-row
bands by where the text lines sit inside each piece** (a 40 mm piece holds 5–6 lines at a 75 px
pitch, and each row of the page has its own pattern of line positions). Within each band it scores
every edge pair against intact letter shapes sampled from the same scan, runs **one global
assignment** (Hungarian), and cuts each cycle at its weakest link. The final row orders and the 65
pieces to turn are **typed in by hand** in `order.py` and `lib.py`, after the agent looked at
rendered sheets: the model read the text across the joins and fixed the order. Blank pieces were
filled in by size, and the page is placed with 5 blank columns of margin.

**Measured on our pipeline** (right-neighbour pairs found, single page, 130 true pairs):

| Method | Pairs |
|---|---|
| Our solver as it stands (greedy chains) | 110 (85%) |
| Line-position bands + one assignment per band, our edge model | 120 (92%) |
| Same, with the true rows given (upper bound) | 122 (94%) |
| Agent, after reading and hand-fixing | 130 (100%) |

Bands found on one page: 4 of 4, with 133 of 134 pieces in the right row (line tolerance 15 px).
On the 4-page set the banding breaks down: 33 bands for 18 true rows, 58% purity, and only 55% of
pairs (our solver: 63%), because rows from different pages share similar line positions.

**Where the gap comes from, in order:**
1. **Reading the page, not judging seams.** The last 8% and all of the line order came from the
   model looking at whole rendered rows and fixing them itself, as often as it liked. Our Stage 2/3
   judge saw one seam at a time in a fixed multiple-choice format, with no view of the line.
2. **Rows first.** Text-line positions put every piece in its page row before any edge matching.
   That removes vertical stacking, our weakest step (vertical joins 75% correct, row-stacking recall
   38%), and shrinks each search to about 40 pieces.
3. **One global assignment per row** instead of greedy chain building: 85% → 92% here.
4. **Edge scoring is not the edge.** Our learned model already ranks the true neighbour first 89%
   of the time on this page; the agent's ad-hoc scorer was not measured, and its final order was
   hand-set anyway.

**Limits.** These tricks rely on things the test page gives away: one page, regular line spacing,
an exact piece grid and identical piece sizes. The agent's code would not run on a new page
unchanged; the method transfers, the script does not. Mixed pages (where banding already fails
above), handwriting and real shredder output are where the difference should be tested next.

## Rows-first mode in our solver

_2026-12-17. `"rows_first": true` in `shredlab/solver.py`: the agent's method, automated. No API
calls. Same learned models as Stage 1b. Default mode re-checked: P-4 reproduces exactly (20.4%
placement, join precision 85.0%)._

Steps: put each inked piece in a page-row band by its text-line positions (bands seeded by pieces
the upright classifier is sure of; the rest choose the orientation their lines fit); one global
left-right assignment inside each band; link the band's chains end to end; stack whole rows where
the last line above and the first line below are a whole number of line pitches apart (cuts through
blank space carry no edge evidence, so this gate does the work), aligning rows by top-bottom
evidence or, when that is weak, at their left ends.

| Set | Mode | Placement (inked) | Neighbours | Join precision | Confident precision |
|---|---|---|---|---|---|
| single P-4 letter | default | 38.8% | 56.1% | 93.2% | 98.9% (91) |
| single P-4 letter | rows first | **70.1%** | **77.8%** | 79.6% | 100% (90) |
| 4-page P-4 | default | **20.4%** | **38.6%** | **85.0%** | 95.0% (261) |
| 4-page P-4 | rows first | 13.5% | 33.3% | 63.8% | 96.9% (227) |
| 4-page P-4 | rows first, link only p ≥ 0.01 | 17.9% | 36.2% | 67.4% | 96.9% (227) |

**Single page:** the 4 bands are the 4 inked rows (131 of 134 pieces right), all rows end up in one
block in the right top-to-bottom order. What is still wrong: in the bottom row (all 41 pieces
present, no gaps) the end-to-end linking put a short segment in the wrong place, so most of the row
sits 2 columns off and its vertical joins are wrong. The 44 false joins are nearly all those; the
linked joins carry low confidence, so confident precision stays 100%.

**Four mixed pages:** worse than the default. Rows of different pages with similar line spacing
fall into one band (17 bands for 18 rows, many mixed), and linking a mixed band joins pieces from
different pages. Rows first needs pages separated first (by paper, ink, type size or layout) before
it helps; it is off by default.

**Next fixes, in order:** order a band's segments as one path problem (every segment once, best
total link score) instead of greedy linking, then separate pages before banding. The agent's other advantage, reading
whole rows and fixing them, would be the Stage 2/3 judge shown a whole rendered row instead of one
seam.

## Sealed three-document run (like the viral post): Codex + GPT-6.3 Astra — **perfect, and valid**

_2026-12-17. `shredlab seal-test --kind three` made by the user at 11:52: a 6 × 4 inch colour
picture print, a typed letter and a fictional card statement, P-4 shredded together (965 pieces),
photographed from above as one 8064 × 6048 phone-style JPEG. The prompt gave no count or types.
Run by the user in the Codex app in the agent folder only; scored with `seal-score --results`._

| Document | Result |
|---|---|
| Typed letter (1,115 characters, 17 lines) | CER 0.0, 17/17 lines, 0 invented words, 5/5 numbers |
| Card statement (1,254 characters, 39 lines) | CER 0.0, 39/39 lines, 0 invented words, **76/76 numbers, 0 invented** |
| Colour picture | similarity 0.995 (thumbnail correlation); checked by eye: same scene, layout right |
| Documents found | 3 of 3, with no hint of how many; every one of the 965 pieces used once |
| Time | about 16 minutes by its notes (outputs written 12:11) |

**Validity.** The generators (`sealed.py`, `sealed3.py`) were last read at 11:48 and 11:49, while the
user ran `seal-test` (11:52); nothing read them during the run. The key was opened only by scoring
(12:33). The texts existed only inside the encrypted key.

**What the agent did** (notes): separated paper from table, fitted each piece's position, tilt and
the photo's changing scale; split the colour picture from the paper pages; grouped strips by
typeface, rules and text-line heights; letter as before (edge patches against intact print,
minimum-cost assignment, visual checks); statement by the blue band, rules, date columns and
decimal-point alignment, and it **checked the statement's arithmetic** (purchases, payment, refund,
balance, available credit) to confirm figures; picture by following outlines and the fence and
grass pattern. It said plainly what it cannot know: positions of blank pieces and of interchangeable
plain sky or fence strips.

**What it means.** The viral claim reproduces under sealed conditions on a comparable set (three
mixed documents, P-4, one overhead photo, no context): exact text, exact numbers, ~16 minutes.
Limits remain: simulated cuts (exact grid, identical pieces, 1 px blade loss, flat pieces, no
real paper fibre, curl or print offset), clean fonts, and a drawn picture rather than a real
photograph. Real shredded paper is the test that is still missing.

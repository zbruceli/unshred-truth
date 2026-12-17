# Agentic un-shred test: one typed page, P-4

Give the agent (Codex with GPT-6.3 Astra, agentic / code execution on) **only** `shreds.png` and
the prompt below. Do not give it anything from `data/` — the answer key is there.

## Prompt (copy from here)

```
shreds.png is a 300 dpi flatbed scan of one A4 page (a typed letter) that went through a P-4
cross-cut shredder. Every piece is about 4 x 40 mm. The pieces lie on a dark background; some are
upside down and all are slightly rotated. Many pieces are blank margin.

Reconstruct the page. You may write and run code and iterate as long as you need.

Deliver:
1. reconstructed.png - the reassembled page
2. transcription.txt - the text line by line; put [?] wherever you cannot read the pieces, and
   do not fill in words that are not visible
3. notes.md - your method, how long it took, and how confident you are in each part
```

## What it is (for us, not the agent)

- Page: the fictional typed letter from Phase 0 (`p1`), shredded with the simulator at P-4
  (4 x 40 mm, 1 px blade loss each side, ±4° jitter, random 180° flips), seed 5.
- 424 pieces in an 8 x 53 grid, 134 with ink. One image, 4724 x 4000 px, 9.7 MB.
- Answer key: `data/sim_single_letter_P-4/shred_truth.json` and `data/pages_single_letter/`.

## Bring back

The three deliverables, plus the session's token use and cost if Codex shows them. We score the
transcription against the true text (character error rate, invented words, fabricated lines)
and look at the page image by eye.

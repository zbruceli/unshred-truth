# Testing GPT-6.3 Astra's un-shredding on cold cases: feasibility study

_Research date: 2026-12-16_

## 1. What has actually been shown

- **The model exists.** OpenAI released GPT-6.3 Astra on 2026-12-11. It's available in ChatGPT, in Codex and through the API as `gpt-6.3-astra`. It adds native audio and video, plus a "persistent mode" that can run for hours. API pricing is about $8 / $40 per million input / output tokens.
- **The shredding claim is a single anecdote.** On about 2026-12-15, Thijs Simonian posted on X that he cross-cut shredded **4 documents**, uploaded **one overhead scan** of the pile, and Astra rebuilt all four in about 20 minutes.
  - No one has verified the result independently.
  - He hasn't published the prompts or the intermediate steps.
  - TechRadar reports that a human helped.
  - Another report says the reconstruction video took hours of editing.
  - The shred level (P-4?) and the number of pieces are not confirmed.
- **The research record is more cautious.** ShredBench (ACL Findings 2026) found that multimodal LLMs do much worse as the number of fragments grows. The best forensic results so far are about 87–95% accuracy on *strip* shredding, not cross-cut.

**Conclusion:** Treat the capability as *plausible but unproven*. The first thing to do is measure it ourselves.

## 2. Main feasibility problem: is there any shredded evidence we can get?

Un-shredding needs **images of the fragments**. I found **no unsolved cold case where police have released shredded or torn evidence to the public.** That evidence stays with the investigating agency, partly to protect the chain of custody and partly to keep back details that only the perpetrator would know.

Here's what that means:

| Route | Data available? | Legal and ethical status | Verdict |
|---|---|---|---|
| Police shredded evidence (homicide etc.) | No, held by the agency | Needs a formal partnership with the agency | Only possible through partnership |
| Released *intact* cryptic documents (e.g. McCormick notes) | Yes, the FBI published them and asked for help | Fine | Feasible, but it tests **decipherment**, not un-shredding |
| Historical shredded or torn archives (Stasi files) | Held by the archive | Needs a research agreement | Strong long-term target |
| Public shred puzzles with known answers (DARPA 2011) | Possibly, via archived DARPA pages | Fine | **Best PoC** |

## 3. Proposed plan

### Phase 0: check the claim ourselves (1–2 days, low cost)
1. Print 4 pages of known text: typed prose, a handwritten note, a table and a page with a photo.
2. Shred them at **P-4** (about 4×40 mm) and **P-5** (about 2×15 mm) cross-cut. Scan the shreds flat on a dark background at 600 dpi, both stacked and scattered.
3. Give each scan to `gpt-6.3-astra` through the API, with no hints about the content. Log every prompt and every output.
4. Score the results by character error rate against the originals, the fraction of fragments placed correctly, and how many minutes of human help were needed.
5. **Go / no-go:** for evidence-grade use, require at least 90% correct placement at P-4 with **no human help**. A result that a human has fixed up can't be used as evidence.

### Phase 1: PoC on a real, solved historical puzzle: DARPA Shredder Challenge 2011
- There were 5 puzzles made from real shredded handwritten notes, from Puzzle 1 (about 192 pieces) to Puzzle 5 (about 6,600 pieces across 20 images). A team won in 2011 after about 600 person-hours. **The solutions are public**, so we can grade the output exactly.
- Run Puzzles 1–3, then 4–5 if the earlier ones work. Compare Astra's time and accuracy with the 2011 team's.
- **Unknown:** whether the original puzzle images are still in the Wayback Machine copy of `archive.darpa.mil/shredderchallenge`. My quick check was inconclusive, so this needs to be done by hand first.

### Phase 2: an unsolved real case. Two tracks:

**2A. With public data: Ricky McCormick's encrypted notes (FBI, St. Louis, 1999 homicide)**
- The killer has never been identified. The FBI's cryptanalysis unit (CRRU) still lists the two notes as one of its top unsolved cases, and the FBI asked the public for help.
- This **does not test un-shredding.** It tests Astra's vision and reasoning on handwriting and possible shorthand or cipher. It's the most realistic unsolved case we can legally work on from public material.
- Success criterion: a reading that can be **checked independently** (for example, it names places or people that public records confirm). A plausible-sounding story doesn't count. The risk of LLM *apophenia* (finding patterns that aren't there) is very high.

**2B. The un-shredding version: partner with an archive or agency**
- **Stasi Records Archive (Bundesarchiv):** about 1.7M pages have been rebuilt by hand from hand-torn fragments, and thousands of bags are still unprocessed. Earlier machine reconstruction projects stalled. This is an unsolved, high-value and legitimate un-shredding target.
- **A US cold case unit** (state or county): offer to run Phase 0 and 1 results as a demonstration, then work on images of fragmented evidence under their supervision. The work stays inside their custody and nothing is published.

## 4. Risks and guardrails

- **Confabulation:** a generative model can produce *convincing but invented* text where fragments are missing. Every reconstructed line must be traced back to specific fragment IDs, and the model must not fill gaps with made-up content.
- **Evidentiary value:** if a human cleaned up the result, it can give investigators leads but can't be used as evidence in court.
- **Victims and families:** don't publish theories naming real people. Send any findings to the agency in charge (for McCormick, FBI tips at tips.fbi.gov). Don't post them.
- **Data governance:** sending agency evidence to a third-party API needs the agency's approval. A zero-data-retention or enterprise agreement may be required.

## 5. What's needed from you
- An OpenAI API key with access to `gpt-6.3-astra`. I can build the harness: fragment segmentation, the prompting loop, logging and scoring.
- A cross-cut shredder and a flatbed scanner for Phase 0.

## Sources
- [OpenAI: Introducing GPT-6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra/)
- [VentureBeat launch coverage](https://venturebeat.com/technology/openai-launches-gpt-6-3-astra-with-native-audio-video-perception-and-24-hour-persistent-mode)
- [TechRadar: shredded docs in 20 minutes](https://www.techradar.com/ai-platforms-assistants/chatgpt/think-your-paper-shredder-keeps-your-personal-information-safe-gpt-6-3-astra-reconstructed-4-shredded-documents-from-a-pile-of-paper-fragments-in-just-20-minutes)
- [Pillitteri: "unverified test"](https://pasqualepillitteri.it/en/news/43108/gpt-6-3-astra-shredded-documents-unverified-test)
- [BusinessToday](https://www.businesstoday.in/technology/news/story/hundreds-of-paper-scraps-four-documents-20-minutes-openais-gpt-6-3-astra-pulls-off-a-shocker-573710-2026-12-16)
- [ShredBench (arXiv 2604.23813)](https://arxiv.org/abs/2604.23813)
- [DARPA Shredder Challenge 2011 (Wikipedia)](https://en.wikipedia.org/wiki/DARPA_Shredder_Challenge_2011)
- [Bundesarchiv: reconstruction of torn Stasi documents](https://www.bundesarchiv.de/en/stasi-records-archive/the-reconstruction-of-torn-documents/)
- [Ricky McCormick's encrypted notes (Wikipedia)](https://en.wikipedia.org/wiki/Ricky_McCormick%27s_encrypted_notes)

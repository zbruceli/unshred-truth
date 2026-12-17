# What the agent wrote

Outputs of GPT-6.3 Astra running in the Codex app, copied as they were (only an absolute file path
in `run1_unsealed_letter/work/extract.py` was made relative). All documents are fictional.

- `run1_unsealed_letter/` — first run on one shredded letter. Perfect, but **not valid**: the agent
  could read the answer key on disk (see RESULTS.md). Its scripts are here: `work/*.py`; the final
  row orders and pieces to turn are typed in by hand in `order.py` and `lib.py`.
- `run2_sealed_letter/` — sealed single-letter test (`shredlab seal-test`). Scored CER 0, 19/19 lines.
- `run3_sealed_three_docs/` — sealed three-document test (`shredlab seal-test --kind three`):
  letter, card statement, picture (no text, so `doc_3.txt` is empty). Scored CER 0 on both texts,
  76/76 numbers, picture similarity 0.995.

# Sealed agentic test (clean rerun)

The first agentic run is not valid: the agent could read this project, and the answer key was
opened during the run (see RESULTS.md). This test keeps the answer from everyone, Claude included,
until scoring.

## 1. Make the test (you, in your own terminal)

```bash
cd ~/code/vibe_coding/coldcase
uv run shredlab seal-test --out ~/shred_sealed
```

It asks for a passphrase twice. Type it only at that prompt: never on a command line, in a file
or in a chat. Write it down somewhere off this computer.

You get:

- `~/shred_sealed/agent/shreds.png` and `PROMPT.txt`: the only things the agent may see.
- `~/shred_sealed/sealed/answer_key.tar.enc`: the true text, piece positions and original page,
  encrypted. Without the passphrase it is unreadable.

The page is a new typed letter whose text comes from a random seed that is never printed or saved.
The test generator itself (`shredlab/sealed.py`) holds the sentence templates, so the agent must
not be able to read this computer's files either (step 2).

## 2. Run the agent where it cannot see this computer

Best: a cloud agent that only gets the image, for example a Codex cloud task on a new, empty
repository that contains just `shreds.png`, or ChatGPT with GPT-6.3 Astra and only `shreds.png`
uploaded. Paste `PROMPT.txt` as the prompt.

If you must run Codex locally, open it in `~/shred_sealed/agent` only, and check afterwards that it
did not open the generator:

```bash
stat -f "%Sa  %N" ~/code/vibe_coding/coldcase/shredlab/sealed.py
```

An access time during the run makes the result invalid again.

## 3. Score (you, in your own terminal)

```bash
cd ~/code/vibe_coding/coldcase
uv run shredlab seal-score --sealed ~/shred_sealed/sealed/answer_key.tar.enc --transcription ~/shred_sealed/agent/transcription.txt
```

It asks for the passphrase, decrypts in memory and prints only the numbers: character error rate,
exact lines, invented words and `[?]` marks. Add `--show-truth` to print the true text afterwards.
Bring back the numbers, the agent's `notes.md` and `reconstructed.png`, and its cost.

---

# Three-document test (like the viral post)

A colour photo print (6 x 4 inch), a typed letter and a card statement (fictional bank, marked
SPECIMEN), all from a secret seed, P-4 shredded together (about 965 pieces), laid out face up on a
table and photographed from above as one 48-megapixel phone JPEG: slight tilt and keystone, uneven
light, warm cast, mild blur, noise, JPEG compression. The prompt does not say how many documents
there are or what they are.

## 1. Make it (your terminal)

```bash
cd ~/code/vibe_coding/coldcase
uv run shredlab seal-test --kind three --out ~/shred_sealed3
```

The agent gets only `~/shred_sealed3/agent/shreds.jpg` and `PROMPT.txt`. Same passphrase rules as
above; the key is in `~/shred_sealed3/sealed/`.

## 2. Run it in the Codex app

Open a new Codex task in `~/shred_sealed3/agent` (or a cloud task on a new, empty repository with
only `shreds.jpg`), choose GPT-6.3 Astra, paste `PROMPT.txt`. It should write `doc_N.png`,
`doc_N.txt` and `notes.md` into that folder. Note the time it takes and the cost. If run locally,
afterwards check that it did not open the generators:

```bash
stat -f "%Sa  %N" ~/code/vibe_coding/coldcase/shredlab/sealed.py ~/code/vibe_coding/coldcase/shredlab/sealed3.py
```

## 3. Score (your terminal)

```bash
uv run shredlab seal-score --sealed ~/shred_sealed3/sealed/answer_key.tar.enc --results ~/shred_sealed3/agent
```

Per document: character error rate, lines found exactly, invented words, and for numbers (the
statement): numbers found and **invented numbers**. The photo gets a rough similarity score (1 =
identical). Add `--reveal ~/shred_sealed3/revealed` to write the originals there and compare by eye.

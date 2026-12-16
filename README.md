# icd10-coder

Extract ICD-10-CM diagnosis codes from short clinical notes, and compare three
approaches on the same test set: retrieval over code descriptions, a prompted
frontier model, and a small model fine-tuned with LoRA.

All notes are synthetic. No real patient data is used.

Work in progress. See [docs/spec.md](docs/spec.md) for the plan.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Code table

```bash
.venv/bin/icd10-coder download-codes   # CMS ICD-10-CM FY2027 table into data/raw/
.venv/bin/icd10-coder subset           # check configs/code_subset.txt against it
```

The subset is 73 common billable codes. The loader fails if any code is missing
from the CMS table or is a category header rather than a billable code.

## Synthetic notes

```bash
.venv/bin/icd10-coder generate   # writes data/synthetic/{train,val,test}.jsonl
```

Notes are generated from templates and the phrase lexicon in
`configs/lexicon.yaml`, with a fixed seed. The splits are committed so the test
set can be read and checked by hand.

| split | notes | gold codes |
|-------|------:|-----------:|
| train | 1500 | 3613 |
| val | 250 | 631 |
| test | 400 | 953 |

Each note has 1 to 5 gold codes and 0 to 3 distractors that must not be coded:
negated findings ("Denies chest pain."), family history ("Mother with
diabetes."), and uncertain diagnoses ("Rule out pneumonia, workup pending.").
Each code has one or more phrasings held out of train and val. Half of the test
set (`slice: unseen_phrasing`) uses at least one of them, to separate learning
the code from memorizing the template.

## Retrieval baseline

```bash
.venv/bin/pip install -e ".[embed]"
.venv/bin/icd10-coder retrieval --scorer tfidf
.venv/bin/icd10-coder retrieval --scorer embed        # BAAI/bge-small-en-v1.5, local
.venv/bin/icd10-coder retrieval --scorer embed --no-rules
```

The note is split into clauses. Each clause gets the code whose CMS description
it is most similar to, if the similarity clears a threshold tuned on val. With
rules on, clauses in the family history section and clauses with negation or
uncertainty words ("denies", "no", "rule out", "possible") are dropped first.
The scorer never sees the training notes.

Test set, 400 notes, 953 gold codes. Apple M1, CPU/MPS, no API cost.

| run | micro P | micro R | micro F1 | macro F1 | exact match | F1 seen phrasing | F1 unseen phrasing | distractors coded | median latency (ms) |
|-----|--------:|--------:|---------:|---------:|------------:|-----------------:|-------------------:|------------------:|--------------------:|
| TF-IDF, no rules | 0.475 | 0.608 | 0.533 | 0.534 | 0.075 | 0.578 | 0.486 | 0.767 | 0.7 |
| TF-IDF + rules | 0.839 | 0.594 | 0.695 | 0.668 | 0.265 | 0.755 | 0.629 | 0.003 | 0.7 |
| embedding, no rules | 0.664 | 0.625 | 0.644 | 0.617 | 0.177 | 0.682 | 0.602 | 0.511 | 19.0 |
| embedding + rules | 0.864 | 0.820 | 0.841 | 0.855 | 0.500 | 0.869 | 0.813 | 0.007 | 17.1 |

What the numbers say:

- The negation and family-history rules matter more than the scorer. Without
  them, 51% to 77% of distractor mentions get coded.
- Neither scorer handles abbreviations (HTN, T2DM, SOB), because CMS
  descriptions spell conditions out: of 52 abbreviation mentions in test,
  TF-IDF codes 0 and the embedding model 7. The embedding model's recall gain
  (0.594 to 0.820) comes from paraphrases such as "high blood pressure" for
  essential hypertension.
- The largest single error for the embedding run is R11.2 (nausea with
  vomiting): 83 false positives, all from the filler sentence "Symptoms began
  a few days ago.", which sits closest to that description.
- Exact match is 0.50 at best: half the notes have at least one wrong or
  missing code.

Per-run details (val threshold curve, per-code errors, all test predictions)
are in `results/`.

## Tests

```bash
.venv/bin/pytest
```

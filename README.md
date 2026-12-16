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

## Tests

```bash
.venv/bin/pytest
```

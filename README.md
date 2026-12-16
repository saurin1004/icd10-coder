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

## Tests

```bash
.venv/bin/pytest
```

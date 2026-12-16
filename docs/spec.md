# icd10-coder spec

## Problem

Medical coders read a clinical note and assign ICD-10-CM diagnosis codes. It is
slow, and a wrong code costs money (denied claims) or creates compliance risk
(upcoding). The interesting question for an engineer is not "can an LLM do this"
but "which approach is worth its cost": a cheap retrieval system, a prompted
frontier model, or a small model fine-tuned for the task.

Goal: extract ICD-10-CM codes from short clinical notes, and compare three
approaches on the same fixed test set with the same metrics.

## Data

No real patient data is used anywhere in this project. MIMIC and similar
credentialed datasets are out of scope.

- **Code table:** the CMS ICD-10-CM FY2027 code descriptions in tabular order
  (public domain). Downloaded by a script into `data/raw/`, not committed.
- **Code subset:** a hand-picked list of common billable codes in
  `configs/code_subset.txt` (outpatient and inpatient conditions, symptoms,
  a few Z codes). The loader checks every code exists and is billable in the
  CMS table.
- **Notes:** synthetic notes generated from templates with a fixed seed. Each
  note has a chief complaint, history, and assessment, with 1 to 4 gold codes.
  The generator adds the cases that make coding hard:
  - synonyms and abbreviations ("HTN", "high blood pressure"),
  - negated conditions ("denies chest pain") that must not be coded,
  - family history ("mother had a stroke") that must not be coded,
  - uncertain diagnoses ("rule out pneumonia") that must not be coded
    (outpatient coding guideline),
  - mutually exclusive codes (E11.9 vs E11.65, J44.9 vs J44.1),
  - paired codes (insulin use Z79.4 only with diabetes).
- **Splits:** train / val / test, fixed seed, written to `data/synthetic/` and
  committed so the test set can be spot-checked. Some phrasings for each code
  are held out of train and val and appear only in the test set; test notes
  are tagged `seen_phrasing` or `unseen_phrasing`, so the results show whether
  a model learned the code or memorized the template.

Known limitation: template notes are much cleaner and more repetitive than
real notes. Absolute scores here will be higher than on real data. The
comparison between approaches, and the unseen-phrasing slice, are the useful
part.

## Approaches

1. **Retrieval baseline.** Split the note into clauses, drop negated and
   family-history clauses with simple rules, score each clause against the
   CMS code descriptions (TF-IDF and a small local embedding model), and keep
   codes above a threshold tuned on val.
2. **Prompted frontier model.** Zero-shot and few-shot, with the allowed code
   list in the prompt, JSON output.
3. **LoRA fine-tuned small model.** A 0.5B to 3B instruct model trained on the
   train split with LoRA. Training config lives in `configs/*.yaml`, runs are
   logged to `results/`.

## Metrics

All computed on the test split:

- micro and macro precision, recall, F1 over codes,
- exact match (predicted code set equals gold set),
- per-code false positives and false negatives,
- invalid-code rate (predicted codes outside the subset),
- latency per note (median, p95) and cost per note.

Thresholds and prompts are tuned on val only.

## Deliverable

`results/` holds one JSON file per run. The README has a single comparison
table and a section on when fine-tuning was or was not worth it, written from
the numbers.

## Non-goals

- Production coding. This is a benchmark on synthetic data, not a coding tool.
- Procedure codes (ICD-10-PCS, CPT), code sequencing, DRG assignment.

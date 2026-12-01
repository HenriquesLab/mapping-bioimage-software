# Reproducibility audit validation: provenance

Round 1 (2026-12-01). 50 items (36 from 2025, 14 from 2015 and 2020), drawn with per-stratum seeds after the patterns were frozen (commit a488b3f).

- `responses_annotator.jsonl`: house lane `annotator`, written by the annotator itself (50 items). It answered dl_model and dl_training for whichever deep-learning model the paper used, not only the audited package.
- `responses_scout.jsonl`: house lane `scout`. Lines 1-36 (2025) were written by the annotator. Lines 37-50 (2015 and 2020): the annotator could not write the file, so it returned its labels as text, one call per batch file, and the orchestrating session appended them unchanged.
- Scores: `data/processed/reproducibility/reproducibility_audit_validation.csv`. Parameters (precision 45%, recall 42%) and thresholds (62%, 62%) fell short; decision on revision pending with Ricardo.

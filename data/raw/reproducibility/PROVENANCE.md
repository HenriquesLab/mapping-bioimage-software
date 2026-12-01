# Reproducibility audit validation: provenance

Round 1 (2026-12-01). 50 items (36 from 2025, 14 from 2015 and 2020), drawn with per-stratum seeds after the patterns were frozen (commit a488b3f).

- `responses_annotator.jsonl`: house lane `annotator`, written by the annotator itself (50 items). It answered dl_model and dl_training for whichever deep-learning model the paper used, not only the audited package.
- `responses_scout.jsonl`: house lane `scout`. Lines 1-36 (2025) were written by the annotator. Lines 37-50 (2015 and 2020): the annotator could not write the file, so it returned its labels as text, one call per batch file, and the orchestrating session appended them unchanged.
- Scores: `data/processed/reproducibility/reproducibility_audit_validation.csv`. Parameters (precision 45%, recall 42%) and thresholds (62%, 62%) fell short; Ricardo chose revision (option a, 2026-12-01).

Round 2 (2026-12-01). The round-1 items served as a development set: the threshold and parameter patterns were revised (metric guard, non-image-context guards, Sigma-reagent guard, pixel-size and training-setting handling) and re-frozen (commit 3eee59a) before any round-2 label was drawn. Definitions given to the annotators were sharpened at the same time (any analysis software counts; acquisition settings and model-evaluation metrics do not; training settings of a model used in the analysis count).

- Fresh sample: 60 items drawn with per-stratum seeds (`--round2`, seed suffix `-r2`), per stratum 2025: 7, 2020: 2, 2015: 4, excluding every pmcid already drawn in round 1 (42/10/8). Written to `validation_items.jsonl` with `"round": 2`. One 2020-cellpose item was redrawn on 2026-12-01 after review found it shared PMCID PMC7576117 with a round-1 stardist item: the exclusion now holds at the article level (a paper drawn once, in any stratum or round, never enters again), and the replacement 2020-cellpose-PMC7771960 was labelled by the delegate and scout lanes.
- `responses_round2_annotator.jsonl` and `responses_round2_scout.jsonl`: house lanes `annotator` and `scout`, each child writing its own file (60 items each).
- Scores: `data/processed/reproducibility/reproducibility_audit_validation_r2.csv`. Thresholds kappa 0.80, precision 82%, recall 61%; parameters kappa 0.75, precision 74%, recall 90%. All other signals at kappa 0.70-1.00.
- The published round-1 label CSVs are rescored under the revised patterns; the scores under the frozen patterns that drew that sample are at commit 8767db2.

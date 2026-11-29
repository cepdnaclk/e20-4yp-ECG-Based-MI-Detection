# Cohort files

Lists of PTB-XL ECGs used in *Quality Over Quantity: The Impact of Diagnostic Certainty of Data
in Deep Learning for ECG Analysis* (IEEE CBMS 2026). Each file says **which ECGs** belong to a
training, validation or test set. The ECG signals themselves come from PTB-XL (column `filename_lr`).

These files are generated. Do not edit them by hand. Rebuild them with:

```bash
python scripts/01_build_cohorts.py
```

This needs the PTB-XL v1.0.3 metadata files (`ptbxl_database.csv`, `scp_statements.csv`) in
`data/raw/ptbxl/` (or pass `--ptbxl-root`). The script checks the counts against the paper before
saving. The test `tests/test_cohorts_regression.py` checks that a rebuild reproduces these files exactly.

## Files

| File | ECGs | Pure normal | Certain MI | Uncertain MI | Used for |
|---|---|---|---|---|---|
| `ptbxl_datasetA_train.csv` | 5,645 | 4,451 | 1,194 | 0 | Training, Dataset A (certain MI only) |
| `ptbxl_datasetB_train.csv` | 5,644 | 4,451 | 0 | 1,193 | Training, Dataset B (uncertain MI only, exploratory) |
| `ptbxl_datasetC_train.csv` | 6,838 | 4,451 | 1,194 | 1,193 | Training, Dataset C (all MI) |
| `ptbxl_datasetD_train.csv` | 5,645 | 4,451 | 597 | 597 | Training, Dataset D (size-matched mix) |
| `ptbxl_dataset_val_certain_vs_normal.csv` | 977 | 694 | 283 | 0 | Validation, shared by all datasets |
| `ptbxl_dataset_test_certain_vs_normal.csv` | 971 | 703 | 268 | 0 | Test, shared by all datasets |
| `ptbxl_dataset_test_certain_vs_normal_with_mi_subclass.csv` | 971 | 703 | 268 | 0 | Test set with MI subclasses, for the explainability analysis |

Counts match the paper's Table II.

## How the ECGs are chosen

- Only ECGs whose diagnostic statements were validated by a cardiologist (`validated_by_human`) are used.
- **Pure normal**: NORM at 100% likelihood, no MI and no other diagnostic statement.
- **Certain MI**: at least one MI statement at 100% likelihood.
- **Uncertain MI**: MI statements present, all below 100%.
- **Splits** follow the official PTB-XL folds, so all ECGs of a patient are in the same split:
  folds 1–8 train, 9 validation, 10 test. Uncertain MI is removed from validation and test.
- **Dataset D** picks 597 certain and 597 uncertain MI ECGs patient-wise with fixed seeds
  (42 and 43, see `configs/cohorts.yaml`), so it has the same size as Dataset A.

## Columns

| Column | Meaning |
|---|---|
| `ecg_id`, `patient_id` | PTB-XL identifiers |
| `main_3group` | `pure_normal`, `certain_mi` or `uncertain_mi` |
| `label_mi_vs_normal` | Training target: 0 = normal, 1 = MI |
| `mi_prob_max` | Highest MI likelihood for the ECG (0–100) |
| `validated_by_human` | Always `True` here |
| `strat_fold`, `split` | PTB-XL fold and the resulting split (train / val / test) |
| `filename_lr`, `filename_hr` | Paths to the 100 Hz / 500 Hz signal files inside PTB-XL |
| `mi_codes_100` | *(subclass file only)* MI statements at 100% likelihood |
| `mi_diagnostic_subclass` | *(subclass file only)* MI territory of those statements, e.g. `AMI`, `IMI`, `AMI; IMI` |

"""Step 01: build the cohort CSVs (which ECGs go into which dataset and split).

Reads the PTB-XL metadata (ptbxl_database.csv, scp_statements.csv), labels every ECG,
checks the counts against the paper and writes 7 CSV files: validation/test sets
(certain labels only), training sets A/B/C/D, and the test set with MI subclasses.
Every step prints what it produced.

Usage (from anywhere):
    python scripts/01_build_cohorts.py
    python scripts/01_build_cohorts.py --ptbxl-root /path/to/ptb-xl-1.0.3 --out data/cohorts
"""

import argparse
import sys
from pathlib import Path

# Make the ecg_mi package in src/ importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_mi.config import load_yaml, resolve_path  # noqa: E402
from ecg_mi.cohorts import (  # noqa: E402
    build_all,
    build_master_table,
    check_counts,
    experiment_base,
    load_ptbxl,
    split_summary,
    write_all,
)


def parse_args() -> argparse.Namespace:
    paths = load_yaml("configs/paths.yaml")
    parser = argparse.ArgumentParser(description="Build the cohort CSVs from PTB-XL metadata.")
    parser.add_argument("--ptbxl-root", default=paths["ptbxl_root"],
                        help="folder with ptbxl_database.csv and scp_statements.csv")
    parser.add_argument("--config", default="configs/cohorts.yaml",
                        help="cohort settings (splits, dataset D, expected counts)")
    parser.add_argument("--out", default=paths["cohorts_dir"],
                        help="folder to write the cohort CSVs to")
    return parser.parse_args()


def group_counts(df) -> str:
    counts = df["main_3group"].value_counts()
    return (f"pure_normal {counts.get('pure_normal', 0):,}, "
            f"certain_mi {counts.get('certain_mi', 0):,}, "
            f"uncertain_mi {counts.get('uncertain_mi', 0):,}")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    ptbxl_root = resolve_path(args.ptbxl_root)
    out_dir = resolve_path(args.out)

    # 1. Read PTB-XL metadata
    db, scp = load_ptbxl(ptbxl_root)
    print(f"Loaded PTB-XL from {ptbxl_root}: {len(db):,} ECGs")

    # 2. Label every ECG (pure_normal / certain_mi / uncertain_mi / other)
    master = build_master_table(db, scp)
    print("\nAll ECGs by group:")
    print(master["main_3group"].value_counts().to_string())

    # 3. Human-validated ECGs of the 3 main groups, with train/val/test split
    base = experiment_base(master, cfg["splits"])
    print(f"\nHuman-validated ECGs used in the study: {len(base):,}")
    print(split_summary(base).to_string())

    # Paper check: stop here (before anything is saved) if counts differ from the paper
    expected = cfg.get("expected")
    if expected is None:
        print("WARNING: no 'expected' counts in config - paper checks skipped.")
    else:
        check_counts(base, expected)
        print("OK: counts match the paper (Table I / II)")

    # 4. Build all cohort tables. Everything printed below comes from these tables,
    #    i.e. exactly what gets saved.
    frames = build_all(base, master, scp, cfg["dataset_d"])

    # 5. Training sets of datasets A, B, C, D (val/test are shared by all datasets)
    d = cfg["dataset_d"]
    print("\nTraining sets:")
    for name in ["A", "B", "C", "D"]:
        train = frames[f"ptbxl_dataset{name}_train.csv"]
        print(f"  Dataset {name}: {len(train):,} ECGs  ({group_counts(train)})")
    train_d = frames["ptbxl_datasetD_train.csv"]
    mi_d = train_d[train_d["main_3group"] != "pure_normal"]
    print(f"  Dataset D: MI picked patient-wise (seeds {d['seed_certain']} / {d['seed_uncertain']}), "
          f"from {mi_d['patient_id'].nunique():,} patients")

    # 6. Shared validation / test sets: uncertain MI removed
    print("\nValidation / test sets (shared by all datasets, uncertain MI removed):")
    for split in ["val", "test"]:
        full = base[base["split"] == split]
        certain = frames[f"ptbxl_dataset_{split}_certain_vs_normal.csv"]
        print(f"  {split:4s}: {len(full):,} ECGs -> {len(certain):,}  ({group_counts(certain)})")

    # 7. MI subclasses (AMI / IMI / ...) on the test set, for explainability
    test_sub = frames["ptbxl_dataset_test_certain_vs_normal_with_mi_subclass.csv"]
    print("\nMI subclasses in the test set:")
    print(test_sub["mi_diagnostic_subclass"].value_counts().to_string())

    # 8. Save
    write_all(frames, out_dir)
    print(f"\nSaved {len(frames)} files to {out_dir}:")
    width = max(len(name) for name in frames)
    for name, df in frames.items():
        print(f"  {name:<{width}}  {len(df):>6,} rows")


if __name__ == "__main__":
    main()

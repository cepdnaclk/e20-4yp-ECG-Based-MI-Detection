"""Step 01: build the cohort CSVs (which ECGs go into which dataset and split).

Usage (from anywhere):
    python scripts/01_build_cohorts.py
    python scripts/01_build_cohorts.py --ptbxl-root /path/to/ptb-xl-1.0.3

Work in progress: the script grows as each cohort function is added.
"""

import argparse
import sys
from pathlib import Path

# Make the ecg_mi package in src/ importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_mi.config import load_yaml, resolve_path  # noqa: E402
from ecg_mi.cohorts import (  # noqa: E402
    add_mi_subclass,
    build_master_table,
    certain_only,
    check_counts,
    dataset_d,
    experiment_base,
    load_ptbxl,
    split_summary,
    train_variant,
)


def parse_args() -> argparse.Namespace:
    paths = load_yaml("configs/paths.yaml")
    parser = argparse.ArgumentParser(description="Build the cohort CSVs from PTB-XL metadata.")
    parser.add_argument("--ptbxl-root", default=paths["ptbxl_root"],
                        help="folder with ptbxl_database.csv and scp_statements.csv")
    parser.add_argument("--config", default="configs/cohorts.yaml",
                        help="cohort settings (splits, dataset D, expected counts)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    ptbxl_root = resolve_path(args.ptbxl_root)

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

    # 4. Training sets of datasets A, B, C (val/test are shared by all datasets)
    print("\nTraining sets:")
    for name in ["A", "B", "C"]:
        train = train_variant(base, name)
        counts = train["main_3group"].value_counts()
        print(f"  Dataset {name}: {len(train):,} ECGs  "
              f"(pure_normal {counts.get('pure_normal', 0):,}, "
              f"certain_mi {counts.get('certain_mi', 0):,}, "
              f"uncertain_mi {counts.get('uncertain_mi', 0):,})")

    # 5. Shared validation / test sets: full, and certain-only (uncertain MI removed)
    print("\nValidation / test sets (shared by all datasets):")
    for split in ["val", "test"]:
        full = base[base["split"] == split]
        certain = certain_only(full)
        counts = certain["main_3group"].value_counts()
        print(f"  {split:4s}: {len(full):,} ECGs -> certain-only {len(certain):,} "
              f"(pure_normal {counts.get('pure_normal', 0):,}, "
              f"certain_mi {counts.get('certain_mi', 0):,})")

    # 6. Dataset D: size-matched mix, MI picked patient-wise with fixed seeds
    d = cfg["dataset_d"]
    train_d = dataset_d(base, d)
    counts = train_d["main_3group"].value_counts()
    print(f"\nDataset D: {len(train_d):,} ECGs  "
          f"(pure_normal {counts.get('pure_normal', 0):,}, "
          f"certain_mi {counts.get('certain_mi', 0):,} [seed {d['seed_certain']}], "
          f"uncertain_mi {counts.get('uncertain_mi', 0):,} [seed {d['seed_uncertain']}])")
    mi = train_d[train_d["main_3group"] != "pure_normal"]
    print(f"  MI cases come from {mi['patient_id'].nunique():,} patients")

    # 7. MI subclasses (AMI / IMI / ...) on the certain-only test set, for explainability
    test_sub = add_mi_subclass(certain_only(base[base["split"] == "test"]), master, scp)
    print("\nMI subclasses in the certain-only test set:")
    print(test_sub["mi_diagnostic_subclass"].value_counts().to_string())


if __name__ == "__main__":
    main()

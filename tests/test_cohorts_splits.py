"""Checks for splits, dataset variants A/B/C, certain-only filtering and the split summary."""

import pandas as pd
import pytest

from ecg_mi.cohorts import (
    EXPERIMENT_COLUMNS,
    certain_only,
    experiment_base,
    split_summary,
    train_variant,
)

SPLITS = {"train": [1, 2, 3, 4, 5, 6, 7, 8], "val": [9], "test": [10]}

# Made-up labelled ECGs: (ecg_id, validated_by_human, strat_fold, main_3group)
ECGS = [
    (1, True,  3,  "pure_normal"),    # train
    (2, True,  3,  "certain_mi"),     # train
    (3, True,  4,  "uncertain_mi"),   # train
    (4, True,  9,  "pure_normal"),    # val
    (5, True,  9,  "uncertain_mi"),   # val
    (6, True,  10, "certain_mi"),     # test
    (7, True,  10, "uncertain_mi"),   # test
    (8, False, 3,  "certain_mi"),     # not human-validated -> dropped
    (9, True,  3,  "other"),          # not one of the 3 groups -> dropped
]


def make_master() -> pd.DataFrame:
    rows = []
    for ecg_id, validated, fold, group in ECGS:
        rows.append({
            "ecg_id": ecg_id, "patient_id": 100 + ecg_id,
            "validated_by_human": validated, "strat_fold": fold,
            "filename_lr": f"lr/{ecg_id}", "filename_hr": f"hr/{ecg_id}",
            "normal_group": None, "mi_group": None, "main_3group": group,
            "label_mi_vs_normal": {"pure_normal": 0.0, "other": float("nan")}.get(group, 1.0),
            "mi_prob_max": 0.0, "mi_codes_100": [],
        })
    return pd.DataFrame(rows)


@pytest.fixture
def base() -> pd.DataFrame:
    return experiment_base(make_master(), SPLITS)


# --- experiment_base -------------------------------------------------------

def test_base_drops_unvalidated_and_other(base):
    assert set(base["ecg_id"]) == {1, 2, 3, 4, 5, 6, 7}


def test_base_maps_folds_to_splits(base):
    split = base.set_index("ecg_id")["split"]
    assert split[1] == "train"   # fold 3
    assert split[4] == "val"     # fold 9
    assert split[6] == "test"    # fold 10


def test_base_has_experiment_columns_in_order(base):
    assert list(base.columns) == EXPERIMENT_COLUMNS


# --- train_variant -----------------------------------------------------------

@pytest.mark.parametrize("name, expected_ids", [
    ("A", {1, 2}),       # pure_normal + certain_mi
    ("B", {1, 3}),       # pure_normal + uncertain_mi
    ("C", {1, 2, 3}),    # all three
])
def test_train_variant_groups(base, name, expected_ids):
    assert set(train_variant(base, name)["ecg_id"]) == expected_ids


def test_train_variant_uses_train_split_only(base):
    assert set(train_variant(base, "C")["split"]) == {"train"}


def test_train_variant_rejects_unknown_name(base):
    with pytest.raises(ValueError, match="Unknown variant 'E'"):
        train_variant(base, "E")


# --- certain_only -------------------------------------------------------------

def test_certain_only_removes_uncertain_mi(base):
    test = certain_only(base[base["split"] == "test"])
    assert set(test["ecg_id"]) == {6}                  # 7 (uncertain) removed
    assert "uncertain_mi" not in set(certain_only(base)["main_3group"])


# --- split_summary -------------------------------------------------------------

def test_split_summary_counts(base):
    summary = split_summary(base)
    assert list(summary.index) == ["train", "val", "test"]
    assert list(summary.columns) == ["pure_normal", "certain_mi", "uncertain_mi", "total"]
    assert summary.loc["train"].tolist() == [1, 1, 1, 3]
    assert summary.loc["val"].tolist() == [1, 0, 1, 2]     # empty group -> 0, not missing
    assert summary.loc["test"].tolist() == [0, 1, 1, 2]

"""Checks for the patient-wise sampler and dataset D."""

import pandas as pd
import pytest

from ecg_mi.cohorts import dataset_d, sample_patient_wise_exact


def make_pool(ecgs_per_patient: list[int]) -> pd.DataFrame:
    """A pool where patient i has ecgs_per_patient[i] ECGs."""
    rows, ecg_id = [], 0
    for patient, k in enumerate(ecgs_per_patient):
        for _ in range(k):
            ecg_id += 1
            rows.append({"ecg_id": ecg_id, "patient_id": 1000 + patient})
    return pd.DataFrame(rows)


# --- sample_patient_wise_exact ------------------------------------------------

def test_returns_exactly_n():
    pool = make_pool([1, 2, 3, 1, 2, 3, 1, 2, 3, 1])  # 19 ECGs, 10 patients
    assert len(sample_patient_wise_exact(pool, n=7, seed=42)) == 7


def test_same_seed_same_ecgs():
    pool = make_pool([1, 2, 3, 1, 2, 3, 1, 2, 3, 1])
    first = sample_patient_wise_exact(pool, n=7, seed=42)
    second = sample_patient_wise_exact(pool, n=7, seed=42)
    assert first["ecg_id"].tolist() == second["ecg_id"].tolist()


def test_different_seed_different_ecgs():
    pool = make_pool([1] * 50)  # 50 patients, 1 ECG each
    a = set(sample_patient_wise_exact(pool, n=10, seed=42)["ecg_id"])
    b = set(sample_patient_wise_exact(pool, n=10, seed=43)["ecg_id"])
    assert a != b


def test_takes_whole_patients():
    # Every patient has 2 ECGs and n is even, so no trimming: each chosen patient
    # must contribute both ECGs.
    pool = make_pool([2] * 10)
    result = sample_patient_wise_exact(pool, n=6, seed=42)
    assert result.groupby("patient_id").size().tolist() == [2, 2, 2]


def test_overshoot_is_trimmed_within_selected_patients():
    # Patients have 3 ECGs; n=4 needs 2 patients (6 ECGs), then 2 ECGs are dropped.
    pool = make_pool([3] * 10)
    result = sample_patient_wise_exact(pool, n=4, seed=42)
    assert len(result) == 4
    assert result["patient_id"].nunique() <= 2


def test_pool_too_small_raises():
    with pytest.raises(ValueError, match="only 3 ECGs"):
        sample_patient_wise_exact(make_pool([1, 1, 1]), n=5, seed=42)


# --- dataset_d -----------------------------------------------------------------

CFG_D = {"n_certain": 2, "n_uncertain": 2,
         "seed_certain": 42, "seed_uncertain": 43, "seed_shuffle": 42}


def make_base() -> pd.DataFrame:
    rows = []
    groups = (["pure_normal"] * 5 + ["certain_mi"] * 4 + ["uncertain_mi"] * 4  # train
              + ["certain_mi"] * 2)                                            # test
    for i, group in enumerate(groups):
        rows.append({"ecg_id": i + 1, "patient_id": 500 + i, "main_3group": group,
                     "split": "test" if i >= 13 else "train"})
    return pd.DataFrame(rows)


def test_dataset_d_composition():
    d = dataset_d(make_base(), CFG_D)
    assert d["main_3group"].value_counts().to_dict() == {
        "pure_normal": 5, "certain_mi": 2, "uncertain_mi": 2}


def test_dataset_d_uses_train_split_only():
    assert set(dataset_d(make_base(), CFG_D)["split"]) == {"train"}


def test_dataset_d_is_reproducible():
    first = dataset_d(make_base(), CFG_D)
    second = dataset_d(make_base(), CFG_D)
    assert first["ecg_id"].tolist() == second["ecg_id"].tolist()

"""Checks for the MI subclass labelling of the test set (used by the explainability analysis)."""

import pandas as pd

from ecg_mi.cohorts import add_mi_subclass

SCP = pd.DataFrame({
    "scp_code":            ["NORM", "ASMI", "IMI", "INJAL", "LVH"],
    "diagnostic_class":    ["NORM", "MI",   "MI",  "MI",    "HYP"],
    "diagnostic_subclass": ["NORM", "AMI",  "IMI", "AMI",   "LVH"],
})

# Made-up ECGs: (ecg_id, main_3group, MI codes at 100 as found by build_master_table)
ECGS = [
    (1, "pure_normal",  []),
    (2, "certain_mi",   ["ASMI"]),
    (3, "certain_mi",   ["ASMI", "IMI"]),
    (4, "certain_mi",   ["INJAL"]),
    (5, "uncertain_mi", []),
    # Artificial: a non-certain row that does carry an MI code. Pins the rule that only
    # certain_mi rows get a subclass, independent of what mi_codes_100 contains.
    (6, "uncertain_mi", ["IMI"]),
]


def run() -> pd.DataFrame:
    master = pd.DataFrame({"ecg_id": [e[0] for e in ECGS], "mi_codes_100": [e[2] for e in ECGS]})
    df = pd.DataFrame({"ecg_id": [e[0] for e in ECGS], "main_3group": [e[1] for e in ECGS]})
    return add_mi_subclass(df, master, SCP).set_index("ecg_id")


def test_adds_two_columns_at_the_end():
    assert list(run().columns[-2:]) == ["mi_codes_100", "mi_diagnostic_subclass"]


def test_single_code_subclass():
    assert run().loc[2, "mi_diagnostic_subclass"] == "AMI"


def test_two_territories_are_joined_sorted():
    assert run().loc[3, "mi_diagnostic_subclass"] == "AMI; IMI"


def test_injury_code_maps_to_its_territory():
    assert run().loc[4, "mi_diagnostic_subclass"] == "AMI"   # INJAL -> AMI


def test_non_certain_rows_have_no_subclass():
    out = run()
    assert pd.isna(out.loc[1, "mi_diagnostic_subclass"])     # pure_normal
    assert pd.isna(out.loc[5, "mi_diagnostic_subclass"])     # uncertain_mi
    assert pd.isna(out.loc[6, "mi_diagnostic_subclass"])     # uncertain_mi, even with a code


def test_mi_codes_100_written_like_paper_csv():
    out = run()
    assert out.loc[1, "mi_codes_100"] == "[]"
    assert out.loc[3, "mi_codes_100"] == "['ASMI', 'IMI']"

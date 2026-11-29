"""Rule checks for the cohort labelling, on tiny made-up ECGs.

Each test ECG has hand-picked SCP codes whose correct group follows directly from
the paper's definitions, so a failure means a labelling rule has changed.
"""

import pandas as pd
import pytest

from ecg_mi.cohorts import build_master_table, load_ptbxl

# Minimal scp_statements: two MI codes, NORM, one other diagnosis, one rhythm code.
SCP = pd.DataFrame({
    "scp_code":            ["NORM", "IMI", "ASMI", "LVH", "SR"],
    "diagnostic":          [1.0,    1.0,   1.0,    1.0,   None],
    "diagnostic_class":    ["NORM", "MI",  "MI",   "HYP", None],
    "diagnostic_subclass": ["NORM", "IMI", "AMI",  "LVH", None],
})


def label(codes: dict) -> pd.Series:
    """Run build_master_table on a single made-up ECG and return its row."""
    db = pd.DataFrame({
        "ecg_id": [1],
        "patient_id": [100],
        "scp_codes": [str(codes)],
        "validated_by_human": [True],
        "strat_fold": [1],
        "filename_lr": ["records100/x_lr"],
        "filename_hr": ["records500/x_hr"],
    })
    return build_master_table(db, SCP).iloc[0]


# --- group rules -----------------------------------------------------------

@pytest.mark.parametrize("codes, expected_group", [
    ({"NORM": 100.0},                 "pure_normal"),   # basic normal
    ({"NORM": 100.0, "SR": 0.0},      "pure_normal"),   # rhythm codes are ignored
    ({"NORM": 80.0},                  "other"),         # NORM must be at 100
    ({"NORM": 100.0, "LVH": 50.0},    "other"),         # any other diagnosis ruins "pure"
    ({"NORM": 100.0, "IMI": 15.0},    "uncertain_mi"),  # any MI rules out normal
    ({"IMI": 100.0, "LVH": 100.0},    "certain_mi"),    # MI + other disease still certain (M3)
    ({"IMI": 50.0, "ASMI": 100.0},    "certain_mi"),    # one MI code at 100 is enough
    ({},                              "other"),         # no codes at all
])
def test_main_3group(codes, expected_group):
    assert label(codes)["main_3group"] == expected_group


def test_certain_mi_details():
    row = label({"IMI": 50.0, "ASMI": 100.0})
    assert row["mi_prob_max"] == 100.0
    assert row["label_mi_vs_normal"] == 1.0


def test_mi_codes_100_keeps_paper_pairing():
    # Paper-faithful (notebook 09): MI codes are sorted (ASMI, IMI) but their likelihoods keep
    # PTB-XL order (50, 100), so the code at 100 is reported as IMI although PTB-XL says ASMI.
    # Kept on purpose so cohort files match the published ones (decision 2026-11-30).
    assert label({"IMI": 50.0, "ASMI": 100.0})["mi_codes_100"] == ["IMI"]
    # When PTB-XL order is already alphabetical, the pairing is correct.
    assert label({"ASMI": 100.0, "IMI": 50.0})["mi_codes_100"] == ["ASMI"]


def test_pure_normal_details():
    row = label({"NORM": 100.0})
    assert row["label_mi_vs_normal"] == 0.0
    assert row["mi_prob_max"] == 0.0
    assert row["mi_codes_100"] == []


# --- loader ----------------------------------------------------------------

def write_inputs(folder, db_text=None, scp_text=None):
    if db_text is not None:
        (folder / "ptbxl_database.csv").write_text(db_text)
    if scp_text is not None:
        (folder / "scp_statements.csv").write_text(scp_text)


SCP_TEXT = ",description,diagnostic,diagnostic_class,diagnostic_subclass\nNORM,normal ECG,1.0,NORM,NORM\n"
DB_TEXT = "ecg_id,patient_id,scp_codes\n1,15709.0,\"{'NORM': 100.0}\"\n"


def test_load_ptbxl_missing_file_names_it(tmp_path):
    write_inputs(tmp_path, db_text=DB_TEXT)  # scp_statements.csv missing
    with pytest.raises(FileNotFoundError, match="scp_statements.csv"):
        load_ptbxl(tmp_path)


def test_load_ptbxl_float_patient_id_becomes_int(tmp_path):
    write_inputs(tmp_path, db_text=DB_TEXT, scp_text=SCP_TEXT)
    db, scp = load_ptbxl(tmp_path)
    assert db["patient_id"].dtype == "int64"
    assert db["patient_id"].iloc[0] == 15709
    assert scp.columns[0] == "scp_code"

"""Regression check: rebuilding the cohorts from PTB-XL must give exactly the committed files.

data/cohorts/ holds the 7 cohort CSVs used in the paper (verified byte-identical to the
original notebook outputs). If any code or config change alters them, this test fails and
names the file. Skipped when the PTB-XL metadata is not available on this machine.
"""

import pytest

from ecg_mi.cohorts import (
    build_all,
    build_master_table,
    experiment_base,
    load_ptbxl,
    write_all,
)
from ecg_mi.config import load_yaml, resolve_path

PATHS = load_yaml("configs/paths.yaml")
PTBXL_ROOT = resolve_path(PATHS["ptbxl_root"])
COHORTS_DIR = resolve_path(PATHS["cohorts_dir"])
HAVE_PTBXL = (PTBXL_ROOT / "ptbxl_database.csv").is_file() and \
             (PTBXL_ROOT / "scp_statements.csv").is_file()


def read_text(path) -> str:
    # Ignore Windows line endings that Git may add on checkout
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


@pytest.mark.skipif(not HAVE_PTBXL, reason=f"PTB-XL metadata not found in {PTBXL_ROOT}")
def test_outputs_match_paper_csvs(tmp_path):
    cfg = load_yaml("configs/cohorts.yaml")
    db, scp = load_ptbxl(PTBXL_ROOT)
    master = build_master_table(db, scp)
    base = experiment_base(master, cfg["splits"])
    write_all(build_all(base, master, scp, cfg["dataset_d"]), tmp_path)

    built = sorted(p.name for p in tmp_path.glob("*.csv"))
    committed = sorted(p.name for p in COHORTS_DIR.glob("*.csv"))
    assert built == committed, "the set of cohort files changed"

    different = [name for name in built
                 if read_text(tmp_path / name) != read_text(COHORTS_DIR / name)]
    assert not different, f"these files differ from data/cohorts/: {different}"

from pathlib import Path

from ecg_mi.config import REPO_ROOT, load_yaml, resolve_path


def test_load_yaml_reads_repo_configs():
    cohorts = load_yaml("configs/cohorts.yaml")
    paths = load_yaml("configs/paths.yaml")

    assert cohorts["dataset_d"]["n_certain"] == 597
    assert paths["cohorts_dir"] == "data/cohorts"


def test_resolve_path_relative_goes_inside_repo():
    assert resolve_path("data/cohorts") == REPO_ROOT / "data" / "cohorts"


def test_resolve_path_absolute_is_unchanged(tmp_path):
    assert resolve_path(tmp_path) == Path(tmp_path)

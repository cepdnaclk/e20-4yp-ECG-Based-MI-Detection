"""Loading of the YAML files in configs/."""

from pathlib import Path

import yaml

# Repository root: src/ecg_mi/config.py -> parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Relative paths -> inside the repository; absolute paths (e.g. on the cluster) -> unchanged."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_yaml(path: str | Path) -> dict:
    """Read a YAML file. Relative paths are resolved against the repository root."""
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)

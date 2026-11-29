"""Cohort construction for the label-certainty study (IEEE CBMS 2026).

Faithful port of the local notebook `ptbxl_ihd/notebooks/09_ptbxl_build_all_csvs.ipynb`
(cells 5-24). Every PTB-XL ECG is labelled as one of:

    pure_normal   NORM at 100, no MI at any likelihood, no other diagnostic class
    certain_mi    at least one MI-class code at likelihood 100        (groups M1-M3)
    uncertain_mi  MI-class codes present, all below 100                (group M4)
    other         everything else (excluded from the experiments)
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

DB_FILE = "ptbxl_database.csv"
SCP_FILE = "scp_statements.csv"

CERTAIN_MI_GROUPS = ["M1_mi_pure_single", "M2_mi_pure_multi", "M3_mi_plus_other"]
UNCERTAIN_MI_GROUP = "M4_mi_uncertain_only"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_ptbxl(ptbxl_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ptbxl_database.csv and scp_statements.csv from the PTB-XL folder.

    Returns (db, scp). `patient_id` is cast to int, because the official PhysioNet file
    stores it as float (15709.0), and the scp table's unnamed first column is renamed
    to `scp_code`.
    """
    ptbxl_root = Path(ptbxl_root)
    for name in (DB_FILE, SCP_FILE):
        if not (ptbxl_root / name).is_file():
            raise FileNotFoundError(f"{name} not found in {ptbxl_root}")

    db = pd.read_csv(ptbxl_root / DB_FILE)
    db["patient_id"] = db["patient_id"].astype("int64")

    scp = pd.read_csv(ptbxl_root / SCP_FILE)
    scp = scp.rename(columns={scp.columns[0]: "scp_code"})
    return db, scp


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------

def _parse_scp_codes(s) -> dict:
    """"{'NORM': 100.0, 'SR': 0.0}" -> dict. Unparseable values give {}."""
    try:
        return ast.literal_eval(s)
    except Exception:
        return {}


def _per_row(df: pd.DataFrame, rule) -> list:
    """Apply a row rule to every row. Unlike DataFrame.apply, an empty table gives []."""
    return [rule(row) for _, row in df.iterrows()]


def _unique_sorted(values) -> list:
    return sorted(v for v in set(values) if pd.notna(v))


def _diagnostic_long_table(db: pd.DataFrame, scp: pd.DataFrame) -> pd.DataFrame:
    """One row per (ECG, diagnostic SCP code) with its likelihood and diagnostic class."""
    rows = [
        {"ecg_id": ecg_id, "patient_id": patient_id, "scp_code": code, "prob": prob}
        for ecg_id, patient_id, codes in zip(db["ecg_id"], db["patient_id"], db["scp_codes"])
        for code, prob in _parse_scp_codes(codes).items()
    ]
    scp_long = pd.DataFrame(rows, columns=["ecg_id", "patient_id", "scp_code", "prob"]).merge(
        scp[["scp_code", "diagnostic", "diagnostic_class", "diagnostic_subclass"]],
        on="scp_code",
        how="left",
    )
    # Only diagnostic statements count; rhythm/form statements (e.g. SR) are ignored.
    return scp_long[scp_long["diagnostic"] == 1].copy()


def _classes_per_ecg(scp_diag: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic classes per ECG at any likelihood and at likelihood 100."""
    keys = ["ecg_id", "patient_id"]
    agg_any = (
        scp_diag.groupby(keys, as_index=False)
        .agg({"diagnostic_class": _unique_sorted, "diagnostic_subclass": _unique_sorted})
        .rename(columns={"diagnostic_class": "diag_classes_any",
                         "diagnostic_subclass": "diag_subclasses_any"})
    )
    agg_100 = (
        scp_diag[scp_diag["prob"] == 100]
        .groupby(keys, as_index=False)
        .agg({"diagnostic_class": _unique_sorted, "diagnostic_subclass": _unique_sorted})
        .rename(columns={"diagnostic_class": "diag_classes_100",
                         "diagnostic_subclass": "diag_subclasses_100"})
    )
    return agg_any.merge(agg_100, on=keys, how="left")


def _normal_group(row) -> str:
    classes_any = set(row["diag_classes_any"])
    classes_100 = row["diag_classes_100"]
    has_norm_100 = isinstance(classes_100, list) and "NORM" in classes_100
    has_mi_any = "MI" in classes_any
    if has_norm_100 and not has_mi_any:
        return "pure_normal" if not (classes_any - {"NORM", "MI"}) else "norm_plus_other_diag"
    return "other"


def _mi_codes_100(codes, probs) -> list:
    if not isinstance(codes, list) or not isinstance(probs, list):
        return []
    # Paper-faithful (notebook 09): `codes` is sorted while `probs` keeps the original
    # order, so for ECGs with several MI codes the pairing can differ from PTB-XL.
    # Kept on purpose so the cohort files match the published ones byte-for-byte.
    return sorted({c for c, p in zip(codes, probs) if p == 100})


def _mi_group(row) -> str:
    if not row["has_mi_any"]:
        return "M5_no_mi"
    if row["has_mi_only_lowprob"]:
        return UNCERTAIN_MI_GROUP
    if set(row["diag_classes_any"]) - {"MI"}:
        return "M3_mi_plus_other"
    return "M1_mi_pure_single" if row["n_mi_100"] == 1 else "M2_mi_pure_multi"


def _main_3group(row) -> str:
    if row["normal_group"] == "pure_normal":
        return "pure_normal"
    if row["mi_group"] in CERTAIN_MI_GROUPS:
        return "certain_mi"
    if row["mi_group"] == UNCERTAIN_MI_GROUP:
        return "uncertain_mi"
    return "other"


def build_master_table(db: pd.DataFrame, scp: pd.DataFrame) -> pd.DataFrame:
    """Label every ECG in `db` (one row per ECG, in `db` order).

    Columns: ecg_id, patient_id, validated_by_human, strat_fold, filename_lr, filename_hr,
    normal_group, mi_group, main_3group, label_mi_vs_normal (0.0 / 1.0 / NaN),
    mi_prob_max, mi_codes_100 (list).
    """
    scp_diag = _diagnostic_long_table(db, scp)
    ecg_diag = _classes_per_ecg(scp_diag)
    ecg_diag["normal_group"] = _per_row(ecg_diag, _normal_group)

    # MI codes and their likelihoods per ECG
    mi_agg = (
        scp_diag[scp_diag["diagnostic_class"] == "MI"]
        .groupby(["ecg_id", "patient_id"], as_index=False)
        .agg({"scp_code": lambda x: sorted(set(x)), "prob": list})
        .rename(columns={"scp_code": "mi_codes_any", "prob": "mi_probs_any"})
    )
    ecg_diag = ecg_diag.merge(mi_agg, on=["ecg_id", "patient_id"], how="left")

    ecg_diag["mi_codes_100"] = [
        _mi_codes_100(c, p) for c, p in zip(ecg_diag["mi_codes_any"], ecg_diag["mi_probs_any"])
    ]
    n_mi_any = ecg_diag["mi_codes_any"].apply(lambda x: len(x) if isinstance(x, list) else 0)
    ecg_diag["n_mi_100"] = ecg_diag["mi_codes_100"].apply(len)
    ecg_diag["has_mi_any"] = n_mi_any > 0
    ecg_diag["has_mi_only_lowprob"] = ecg_diag["has_mi_any"] & (ecg_diag["n_mi_100"] == 0)
    ecg_diag["mi_prob_max"] = ecg_diag["mi_probs_any"].apply(
        lambda p: max(p) if isinstance(p, list) and p else 0.0
    )
    ecg_diag["mi_group"] = _per_row(ecg_diag, _mi_group)

    # Attach metadata; left join keeps every ECG (those without diagnostic codes -> other)
    meta_cols = ["ecg_id", "patient_id", "validated_by_human", "strat_fold",
                 "filename_lr", "filename_hr"]
    master = db[meta_cols].merge(ecg_diag, on=["ecg_id", "patient_id"], how="left")

    master["main_3group"] = _per_row(master, _main_3group)
    master["label_mi_vs_normal"] = master["main_3group"].map(
        {"pure_normal": 0, "certain_mi": 1, "uncertain_mi": 1}
    ).astype(float)

    return master[meta_cols + ["normal_group", "mi_group", "main_3group",
                               "label_mi_vs_normal", "mi_prob_max", "mi_codes_100"]]


# ---------------------------------------------------------------------------
# Splits and dataset variants
# ---------------------------------------------------------------------------

# Columns of every cohort CSV, in this order
EXPERIMENT_COLUMNS = [
    "ecg_id", "patient_id", "main_3group", "label_mi_vs_normal", "mi_prob_max",
    "validated_by_human", "strat_fold", "split", "filename_lr", "filename_hr",
]
MAIN_GROUPS = ["pure_normal", "certain_mi", "uncertain_mi"]


def experiment_base(master: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Human-validated ECGs of the three main groups, with a train/val/test `split` column.

    `splits` maps split name -> list of PTB-XL strat_folds, e.g.
    {"train": [1, ..., 8], "val": [9], "test": [10]} (configs/cohorts.yaml).
    """
    fold_to_split = {fold: name for name, folds in splits.items() for fold in folds}

    keep = (master["validated_by_human"] == True) & master["main_3group"].isin(MAIN_GROUPS)  # noqa: E712
    base = master[keep].copy()
    base["split"] = base["strat_fold"].map(fold_to_split)
    return base[EXPERIMENT_COLUMNS]


# Which groups each training-set variant contains (D is built by dataset_d, it needs sampling)
TRAIN_VARIANT_GROUPS = {
    "A": ["pure_normal", "certain_mi"],                  # certain MI only
    "B": ["pure_normal", "uncertain_mi"],                # uncertain MI only (exploratory)
    "C": ["pure_normal", "certain_mi", "uncertain_mi"],  # all MI
}


def train_variant(base: pd.DataFrame, name: str) -> pd.DataFrame:
    """Training set of dataset A, B or C: the train split restricted to that variant's groups."""
    if name not in TRAIN_VARIANT_GROUPS:
        raise ValueError(f"Unknown variant {name!r}; expected one of {sorted(TRAIN_VARIANT_GROUPS)}")
    train = base[base["split"] == "train"]
    return train[train["main_3group"].isin(TRAIN_VARIANT_GROUPS[name])].copy()


def certain_only(df: pd.DataFrame) -> pd.DataFrame:
    """Remove uncertain MI, keeping pure_normal and certain_mi (used for val and test)."""
    return df[df["main_3group"].isin(["pure_normal", "certain_mi"])].copy()


def sample_patient_wise_exact(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick exactly `n` ECGs from `pool`, taking whole patients at a time.

    1. Shuffle the pool's patients (random order fixed by `seed`).
    2. Add patients, with all their ECGs, until there are at least `n` ECGs.
    3. If that overshoots, randomly drop ECGs from the selected patients to get exactly `n`.
    """
    if len(pool) < n:
        raise ValueError(f"Pool has only {len(pool)} ECGs but {n} were requested.")

    patient_ids = pool["patient_id"].unique().copy()
    np.random.default_rng(seed).shuffle(patient_ids)
    ecgs_per_patient = pool.groupby("patient_id")["ecg_id"].count().to_dict()

    selected, running = [], 0
    for pid in patient_ids:
        selected.append(pid)
        running += ecgs_per_patient[pid]
        if running >= n:
            break

    chosen = pool[pool["patient_id"].isin(selected)].copy()
    if len(chosen) > n:
        chosen = chosen.sample(n=n, random_state=seed).copy()
    return chosen


def dataset_d(base: pd.DataFrame, cfg_d: dict) -> pd.DataFrame:
    """Training set of dataset D: all train pure_normal + a size-matched certain/uncertain MI mix.

    `cfg_d` is the `dataset_d` section of configs/cohorts.yaml
    (n_certain, n_uncertain, seed_certain, seed_uncertain, seed_shuffle).
    """
    train = base[base["split"] == "train"]
    pure = train[train["main_3group"] == "pure_normal"]
    certain = sample_patient_wise_exact(
        train[train["main_3group"] == "certain_mi"], cfg_d["n_certain"], cfg_d["seed_certain"])
    uncertain = sample_patient_wise_exact(
        train[train["main_3group"] == "uncertain_mi"], cfg_d["n_uncertain"], cfg_d["seed_uncertain"])

    combined = pd.concat([pure, certain, uncertain], axis=0)
    # Shuffle rows so normal and MI are not grouped in blocks
    return combined.sample(frac=1.0, random_state=cfg_d["seed_shuffle"]).reset_index(drop=True)


def add_mi_subclass(df: pd.DataFrame, master: pd.DataFrame, scp: pd.DataFrame) -> pd.DataFrame:
    """Add the MI codes at 100 and their MI subclass (AMI / IMI / LMI / PMI) to each ECG.

    New columns (notebook 11):
      mi_codes_100            list of MI codes at likelihood 100, written like "['ASMI', 'IMI']"
      mi_diagnostic_subclass  for certain_mi rows, the subclasses of those codes joined with "; "
                              (e.g. "AMI; IMI"); empty for all other rows
    Used for the subclass-aware explainability analysis (AMI vs IMI).
    """
    # SCP code -> MI subclass, e.g. ASMI -> AMI, ILMI -> IMI
    mi_scp = scp[scp["diagnostic_class"] == "MI"]
    code_to_subclass = dict(zip(mi_scp["scp_code"], mi_scp["diagnostic_subclass"]))

    codes = df["ecg_id"].map(master.set_index("ecg_id")["mi_codes_100"])

    def subclass(codes_100, group):
        if group != "certain_mi":
            return pd.NA
        found = []
        for code in codes_100:
            sub = code_to_subclass.get(code)
            if sub and sub not in found:
                found.append(sub)
        return "; ".join(sorted(found)) if found else pd.NA

    out = df.copy()
    out["mi_codes_100"] = codes.apply(str)
    out["mi_diagnostic_subclass"] = [
        subclass(c, g) for c, g in zip(codes, out["main_3group"])
    ]
    return out


def check_counts(base: pd.DataFrame, expected: dict) -> None:
    """Compare group counts with the paper's numbers; raise ValueError listing every mismatch.

    `expected` is the `expected` section of configs/cohorts.yaml. Each part is optional:
      human_validated: {group: count}   all splits together (paper Table I)
      train / val / test: {group: count} per split (paper Table II / Fig. 1)
    """
    summary = split_summary(base)
    actual = {split: summary.loc[split].to_dict() for split in summary.index}
    actual["human_validated"] = summary.drop(columns="total").sum().to_dict()

    problems = []
    for section, groups in expected.items():
        for group, exp in groups.items():
            got = int(actual.get(section, {}).get(group, 0))
            if got != exp:
                problems.append(f"{section} / {group}: got {got}, expected {exp}")
    if problems:
        raise ValueError("Cohort counts differ from the paper:\n  " + "\n  ".join(problems))


def build_all(base: pd.DataFrame, master: pd.DataFrame, scp: pd.DataFrame,
              cfg_d: dict) -> dict[str, pd.DataFrame]:
    """The 7 cohort tables used by the paper, keyed by their CSV file name.

    `base` comes from experiment_base, `master` from build_master_table,
    `cfg_d` is the `dataset_d` section of configs/cohorts.yaml.
    """
    val = certain_only(base[base["split"] == "val"])
    test = certain_only(base[base["split"] == "test"])
    return {
        # shared validation / test sets, certain labels only (what every model is evaluated on)
        "ptbxl_dataset_val_certain_vs_normal.csv": val,
        "ptbxl_dataset_test_certain_vs_normal.csv": test,
        # training sets
        "ptbxl_datasetA_train.csv": train_variant(base, "A"),
        "ptbxl_datasetB_train.csv": train_variant(base, "B"),
        "ptbxl_datasetC_train.csv": train_variant(base, "C"),
        "ptbxl_datasetD_train.csv": dataset_d(base, cfg_d),
        # certain-only test set with MI subclasses, for the explainability analysis
        "ptbxl_dataset_test_certain_vs_normal_with_mi_subclass.csv":
            add_mi_subclass(test, master, scp),
    }


def write_all(frames: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    """Save each table as `out_dir/<name>` (no index column, Unix line endings on every OS)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(out_dir / name, index=False, lineterminator="\n")


def split_summary(base: pd.DataFrame) -> pd.DataFrame:
    """Number of ECGs per split (rows) and group (columns), with totals (paper Fig. 1 / Table II)."""
    table = pd.crosstab(base["split"], base["main_3group"])
    table = table.reindex(index=["train", "val", "test"], columns=MAIN_GROUPS, fill_value=0)
    table["total"] = table.sum(axis=1)
    table.index.name = None
    table.columns.name = None
    return table

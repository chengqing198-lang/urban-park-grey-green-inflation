"""Shared definitions for park and housing inference."""
from pathlib import Path
from typing import Sequence
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
STRICT = ("Strict_Threshold_0.5", "strict_stratum", "Strict_Zero_VIIRS", "Positive_VIIRS_CoTreated")
MEDIAN = ("National_Median", "median_stratum", "Pure_Eco_Low_VIIRS", "Bundled_Renewal_High_VIIRS")
REG_MEDIAN = ("Regional_Median", "region_median_stratum", *MEDIAN[2:])


def read(name):
    return pd.read_csv(DATA / name, float_precision="round_trip")


def stable_seed(*parts: object) -> int:
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**32 - 1)


def design_matrix(data: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]) -> pd.DataFrame:
    columns = [pd.Series(1.0, index=data.index, name="const")]
    for name in numeric:
        values = pd.to_numeric(data[name], errors="coerce").astype(float)
        if name not in {"within_1000m", "ring_1000_1500m", "within_1500m", "treatment", "post", "did", "exposure_share", "metro_exposure_share"}:
            scale = float(values.std(ddof=0))
            if np.isfinite(scale) and scale > 0:
                values = (values - float(values.mean())) / scale
        columns.append(values.rename(name))
    for name in categorical:
        dummies = pd.get_dummies(data[name].fillna("MISSING").astype(str), prefix=name, drop_first=True, dtype=float)
        columns.append(dummies)
    matrix = pd.concat(columns, axis=1).astype(float)
    return matrix.loc[:, matrix.nunique(dropna=False) > 1].assign(const=1.0) if "const" in matrix else matrix


def gelbach_decomposition(
    data: pd.DataFrame,
    outcome: str,
    short_numeric: Sequence[str],
    added_groups: dict[str, Sequence[str]],
    categorical: Sequence[str],
    cluster_col: str,
    bootstrap_reps: int = 1000,
    focal: str = "within_1000m",
) -> tuple[list[dict], dict]:
    added = [name for names in added_groups.values() for name in names]
    required = [outcome, cluster_col, *short_numeric, *added, *categorical]
    clean = data.dropna(subset=required).copy().reset_index(drop=True)
    x_short = design_matrix(clean, short_numeric, categorical)
    if "const" in x_short.columns:
        x_short = x_short[["const"] + [column for column in x_short.columns if column != "const"]]
    z = clean[added].astype(float).copy()
    for column in z:
        scale = float(z[column].std(ddof=0))
        if np.isfinite(scale) and scale > 0:
            z[column] = (z[column] - float(z[column].mean())) / scale
    y = clean[outcome].astype(float).to_numpy()
    xs = x_short.to_numpy(float)
    za = z.to_numpy(float)
    full = np.column_stack([xs, za])
    beta_short = np.linalg.lstsq(xs, y, rcond=None)[0]
    beta_full = np.linalg.lstsq(full, y, rcond=None)[0]
    focal_index = list(x_short.columns).index(focal)
    pi = np.linalg.lstsq(xs, za, rcond=None)[0][focal_index, :]
    gamma = beta_full[len(x_short.columns) :]
    item_components = pi * gamma
    group_components = {}
    cursor = 0
    for group_name, names in added_groups.items():
        group_components[group_name] = float(item_components[cursor : cursor + len(names)].sum())
        cursor += len(names)
    difference = float(beta_short[focal_index] - beta_full[focal_index])

    cluster_values = clean[cluster_col].astype(str)
    clusters = sorted(cluster_values.unique())
    rng = np.random.default_rng(stable_seed(outcome, cluster_col, focal, "gelbach"))
    boot = {name: [] for name in [*added_groups.keys(), "Total_Explained"]}
    cluster_indices = {cluster: np.flatnonzero(cluster_values.to_numpy() == cluster) for cluster in clusters}
    for _ in range(bootstrap_reps):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        index = np.concatenate([cluster_indices[cluster] for cluster in sampled])
        xsb, zab, yb = xs[index], za[index], y[index]
        try:
            b_short = np.linalg.lstsq(xsb, yb, rcond=None)[0]
            b_full = np.linalg.lstsq(np.column_stack([xsb, zab]), yb, rcond=None)[0]
            pi_b = np.linalg.lstsq(xsb, zab, rcond=None)[0][focal_index, :]
            gamma_b = b_full[xsb.shape[1] :]
            components_b = pi_b * gamma_b
            cursor = 0
            for group_name, names in added_groups.items():
                boot[group_name].append(float(components_b[cursor : cursor + len(names)].sum()))
                cursor += len(names)
            boot["Total_Explained"].append(float(b_short[focal_index] - b_full[focal_index]))
        except np.linalg.LinAlgError:
            continue

    rows = []
    for name, estimate in {**group_components, "Total_Explained": difference}.items():
        values = np.asarray(boot[name], dtype=float)
        rows.append({
            "component": name,
            "estimate": estimate,
            "bootstrap_se": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "bootstrap_ci95_lo": float(np.quantile(values, 0.025)) if len(values) else np.nan,
            "bootstrap_ci95_hi": float(np.quantile(values, 0.975)) if len(values) else np.nan,
            "bootstrap_reps": len(values),
            "short_beta": float(beta_short[focal_index]),
            "full_beta": float(beta_full[focal_index]),
            "identity_error": float(difference - sum(group_components.values())),
            "n_obs": len(clean),
            "n_clusters": len(clusters),
        })
    diagnostics = {"data": clean, "short_beta": float(beta_short[focal_index]), "full_beta": float(beta_full[focal_index]), "identity_error": float(difference - sum(group_components.values()))}
    return rows, diagnostics

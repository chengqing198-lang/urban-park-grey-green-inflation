"""Shared definitions for park and housing inference."""
from pathlib import Path
from typing import Sequence
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
def read(name):
    return pd.read_csv(DATA / name, float_precision="round_trip")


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



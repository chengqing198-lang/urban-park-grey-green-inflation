"""Support-checked proximity regressions and residual decomposition."""
import numpy as np
import pandas as pd
from scipy import stats
from analysis_common import design_matrix
ALL61_PARK = "nearest_park_id"
FOCAL = "within_1000m"
SHORT = [FOCAL, "ring_1000_1500m"]
ECOLOGY = ["d_ndvi_ring", "d_lst_ring", "d_ae64_ring"]
def sample_info(data, sample, outcome, categories):
    return dict(sample=sample, outcome=outcome, fixed_effects=" + ".join(categories), n_obs=len(data),
                n_clusters=data[ALL61_PARK].nunique(), n_city_nodes=data.city_fe.nunique(),
                n_within_1000m=int(data[FOCAL].sum()), max_distance_m=5000)


def residual_decomposition(base, variables):
    """FWL-residualize y, the focal regressor, and both mediator blocks together."""
    resid = variables - base @ np.linalg.lstsq(base, variables, rcond=None)[0]
    y, x, z = resid[:, 0], resid[:, 1], resid[:, 2:]
    full = resid[:, 1:]
    # Absolute tolerance also catches a focal variable fully absorbed by FE.
    tol = np.finfo(float).eps * max(variables.shape) * max(1., np.linalg.norm(variables))
    rank = np.linalg.matrix_rank(full, tol=tol)
    if rank < full.shape[1] or len(x) <= np.linalg.matrix_rank(base) + rank:
        return None
    xx = x @ x
    short = (x @ y) / xx
    beta = np.linalg.lstsq(full, y, rcond=None)[0]
    items = (x @ z / xx) * beta[1:]
    return short, beta[0], items


def proximity(frame, sample, outcome, categories, label, stratum, region):
    if ALL61_PARK not in frame:raise KeyError(ALL61_PARK)
    data = frame.dropna(subset=[outcome, *SHORT, *categories, ALL61_PARK])
    row = dict(**sample_info(data, sample, outcome, categories), analysis="Stratified_Proximity",
               term=FOCAL, split=label, stratum=stratum, region=region, status="insufficient_identifying_support")
    if row["n_clusters"] < 5 or min(row["n_within_1000m"],len(data)-row["n_within_1000m"]) < 5 or data[FOCAL].nunique() < 2:
        return row
    base = design_matrix(data, [SHORT[1]], categories).to_numpy(float)
    v = data[[outcome, FOCAL]].to_numpy(float)
    y, x = (v - base @ np.linalg.lstsq(base, v, rcond=None)[0]).T
    xx = x @ x
    p = np.linalg.matrix_rank(base) + 1
    n, g = len(data), row["n_clusters"]
    if xx <= np.finfo(float).eps * n or n <= p:
        return row
    beta = x @ y / xx
    scores = pd.Series(x * (y - beta * x), index=data.index).groupby(data[ALL61_PARK]).sum()
    se = np.sqrt((scores @ scores) * g / (g - 1) * (n - 1) / (n - p)) / xx
    if not np.isfinite(se) or se<=1e-12:return row
    t = beta / se if se > 0 else np.nan
    width = stats.t.ppf(.975, g - 1) * se
    row.update(status="estimated", estimate=beta, se_cluster=se, p_cluster=2 * stats.t.sf(abs(t), g - 1),
               ci95_cluster_lo=beta - width, ci95_cluster_hi=beta + width)
    return row



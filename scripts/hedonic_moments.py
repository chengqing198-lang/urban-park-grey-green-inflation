"""City fixed effects and cluster inference from public records and pooled moments."""
import numpy as np
import pandas as pd
from scipy import stats
from analysis_common import DATA, read

COOL, EMBEDDING, VHR = "local_cool_post_c", "delta_ae64_eco_z", "vhr1m_cov_z"
WATER = "narrow_vec_x_turbidity"
BASIC = ["ln_area", "ln_viirs", "ghsl_built_h_m"]
TERRAIN = ["dem_elev_m", "dem_slope_deg", "near_narrow_vec_250m"]


def specifications():
    for market in ["rent", "sale"]:
        for label, proxy in [("3d", [EMBEDDING]), ("1m", [VHR]), ("joint", [VHR, EMBEDDING])]:
            yield market + "_" + label, market, [COOL, *proxy]
    yield "water", "housing", ["near_major_river_1km", WATER, COOL, EMBEDDING, VHR]
    for period in ["nb250", "3d", "7d"]:
        yield "effective_" + period, "sale", [COOL, "ae64_eco_eff_" + period + "_z"]
    for period in ["3d", "7d"]:
        yield "clean_leaf_" + period, "sale", [COOL, "cool_window_" + period, EMBEDDING, "embedding_window_" + period]


def sample_design(frame, market, focal):
    eligible = frame.price_valid_for_hedonic & frame.asset_class.isin(["Residential_Sale", "Residential_Rent"])
    eligible &= frame.sub_asset_type.ne("District_Bench_Sale")
    if market != "housing":
        eligible &= frame.asset_class.eq("Residential_" + market.title())
    sub = frame[eligible].dropna(subset=["log_price", *focal]).copy()
    fe = pd.get_dummies(sub.city_id, dtype=float)
    if market == "housing":
        fe["tenure"] = sub.asset_class.eq("Residential_Rent").astype(float)
    # The waterway interaction is a focal term in the joint water model.
    public = ["log_price", *focal, *[c for c in BASIC if sub[c].notna().mean() >= .65 and sub[c].std() > 1e-9]]
    if WATER not in focal:
        public.append(WATER)
    return sub, fe.to_numpy(), public


def within_cluster_products(sub, fe, columns, n_focal):
    values = sub[columns].copy()
    controls = columns[n_focal+1:]
    for col in controls:
        if values[col].notna().mean() < .65:
            raise ValueError(f"Insufficient control coverage: {col}")
        values[col] = values[col].fillna(values[col].median())
    x = values.to_numpy(dtype=float)
    within = x - fe @ np.linalg.lstsq(fe, x, rcond=None)[0]
    # Column-major triangular order keeps all public products before any omitted control.
    pairs = [(i, j) for j in range(x.shape[1]) for i in range(j+1)]
    left, right = np.transpose(pairs)
    products = pd.DataFrame(within[:, left] * within[:, right], index=sub.index)
    clusters = products.groupby(sub.spatial_fold_fe, dropna=False, sort=True).sum()
    return clusters.to_numpy(), pairs


def add_windows(frame):
    for p in ["3d", "7d"]:
        frame["cool_window_" + p] = frame[COOL] * frame["clean_leaf_" + p + "_z"]
        frame["embedding_window_" + p] = frame[EMBEDDING] * frame["clean_leaf_" + p + "_z"]
    return frame


def multimarket():
    frame = add_windows(read("deidentified_multimarket_hedonics.csv"))
    rows = []
    with np.load(DATA / "pooled_control_moments.npz", allow_pickle=False) as moments:
        for label, market, focal in specifications():
            sub, fe, columns = sample_design(frame, market, focal)
            public, _ = within_cluster_products(sub, fe, columns, len(focal))
            totals = np.r_[public.sum(axis=0), moments[label + "_sum"]]
            cross = moments[label + "_cross"]
            gram = np.block([[public.T @ public, cross], [cross.T, moments[label + "_gram"]]])
            n = len(columns) + len(TERRAIN)
            ids = np.empty((n,n), dtype=int)

            k = 0
            for j in range(n):
                for i in range(j+1):
                    ids[i,j] = ids[j,i] = k
                    k += 1
            normal = totals[ids]
            inv = np.linalg.inv(normal[1:,1:])
            beta = inv @ normal[1:,0]
            # Each cluster score is X_g' y_g - X_g' X_g beta after absorbing FE.
            transform = np.zeros((len(beta), len(totals)))
            for i in range(len(beta)):
                transform[i, ids[i+1,0]] = 1
                transform[i, ids[i+1,1:]] = -beta
            g, obs = len(public), len(sub)
            correction = (g / (g-1)) * (obs-1) / (obs-len(beta)-np.linalg.matrix_rank(fe))
            covariance = correction * inv @ (transform @ gram @ transform.T) @ inv.T
            names = [*columns[1:], *TERRAIN]
            reported = [*focal, "near_narrow_vec_250m"] if label == "water" else focal
            for term in reported:
                i = names.index(term)
                se = np.sqrt(covariance[i,i])
                rows.append(dict(model=label, predictor=term, n_obs=obs, n_cities=sub.city_id.nunique(),
                                 n_clusters=g, beta=beta[i], se_cluster=se, p_cluster=2*stats.norm.sf(abs(beta[i]/se)),
                                 pct_effect=100*np.expm1(beta[i])))
    return pd.DataFrame(rows)


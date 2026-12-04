"""Park-clustered capitalization models and multi-market hedonic estimates."""
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits
from hedonic_moments import multimarket
from analysis_common import (TABLES, STRICT, MEDIAN, REG_MEDIAN, read, stable_seed,
                             design_matrix, gelbach_decomposition)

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


def gelbach(frame, sample, outcome, renewal, categories, frozen=False):
    required = [outcome, *SHORT, *renewal, *ECOLOGY, *categories, ALL61_PARK]
    data = frame.dropna(subset=required).reset_index(drop=True)
    info = dict(**sample_info(data, sample, outcome, categories), analysis="Gelbach", bootstrap_requested=1000,
                renewal_variables="|".join(renewal), ecology_variables="|".join(ECOLOGY))
    blocks = {"Renewal_VIIRS_Built": renewal, "Pure_Ecology": ECOLOGY}
    if frozen:
        rows, _ = gelbach_decomposition(data, outcome, SHORT, blocks, categories, "nearest_park_id",
                                              bootstrap_reps=1000)
        total = rows[-1]["estimate"]
        return [dict(**info, **{k: v for k, v in row.items() if k not in info}, status="estimated",
                     share_pct=100 * row["estimate"] / total) for row in rows]
    missing = [dict(**info, component=name, status="insufficient_identifying_support", bootstrap_reps=0)
               for name in [*blocks, "Total_Explained"]]
    if data[FOCAL].nunique() < 2 or info["n_clusters"] < 2:
        return missing
    base = design_matrix(data, [SHORT[1]], categories).to_numpy(float)
    z = data[[*renewal, *ECOLOGY]].to_numpy(float)
    scale = z.std(axis=0)
    z = (z - z.mean(axis=0)) / np.where(scale > 0, scale, 1)
    variables = np.column_stack([data[outcome], data[FOCAL], z])
    point = residual_decomposition(base, variables)
    if point is None:
        # A singular mediator design can still identify the short coefficient.
        # Check the focal regressor after the full controls separately as well.
        for field, controls in [("short_beta", base), ("full_beta", np.column_stack([base, z]))]:
            y, x = (variables[:, :2] - controls @ np.linalg.lstsq(controls, variables[:, :2], rcond=None)[0]).T
            if x @ x > np.finfo(float).eps * len(x):
                for row in missing:
                    row[field] = (x @ y) / (x @ x)
        return missing

    def components(fit):
        short, full, items = fit
        return np.array([items[:len(renewal)].sum(), items[len(renewal):].sum(), short - full])

    values = components(point)
    identity_error = values[2] - values[:2].sum()
    if abs(identity_error) > 1e-8:
        raise ValueError(f"Gelbach identity failed for {sample}: {identity_error}")
    rng = np.random.default_rng(stable_seed(sample, outcome, "park-pairs-bootstrap"))
    indices = list(data.groupby(ALL61_PARK, sort=True).indices.values())
    boot = []
    for _ in range(1000):
        idx = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
        fit = residual_decomposition(base[idx], variables[idx])
        if fit is not None:
            boot.append(components(fit))
    draws = np.asarray(boot).reshape(-1, 3)
    rows = []
    for i, name in enumerate([*blocks, "Total_Explained"]):
        valid = len(draws) >= 2
        lo, hi = np.quantile(draws[:, i], [.025, .975]) if valid else (np.nan, np.nan)
        rows.append(dict(**info, component=name, status="estimated", estimate=values[i],
                         share_pct=100 * values[i] / values[2] if abs(values[2]) > 1e-12 else np.nan,
                         short_beta=point[0], full_beta=point[1], identity_error=identity_error,
                         bootstrap_reps=len(draws), bootstrap_unidentified=1000 - len(draws),
                         bootstrap_se=draws[:, i].std(ddof=1) if valid else np.nan,
                         bootstrap_ci95_lo=lo, bootstrap_ci95_hi=hi))
    return rows


def proximity(frame, sample, outcome, categories, label, stratum, region):
    data = frame.dropna(subset=[outcome, *SHORT, *categories, ALL61_PARK])
    row = dict(**sample_info(data, sample, outcome, categories), analysis="Stratified_Proximity",
               term=FOCAL, split=label, stratum=stratum, region=region, status="insufficient_identifying_support")
    if row["n_clusters"] < 2 or data[FOCAL].nunique() < 2:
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
    t = beta / se if se > 0 else np.nan
    width = stats.t.ppf(.975, g - 1) * se
    row.update(status="estimated", estimate=beta, se_cluster=se, p_cluster=2 * stats.t.sf(abs(t), g - 1),
               ci95_cluster_lo=beta - width, ci95_cluster_hi=beta + width)
    return row


def housing_models(a, b, b_old, h):
    national_renewal = ["d_viirs_ring", "built_height_m", "built_cover_frac"]
    ten_renewal = ["d_viirs_ring", "built_height_m", "built_cover_frac"]
    sale = a[a.market_type.eq("resale")]
    rows = []
    cohorts = [
        ("All61_Resale_5km", sale, ["city_fe"]),
        ("All61_Housing_SalePlusRent_5km", a, ["city_fe", "market_type"]),
        ("All61_Resale_Qinling_South_5km", sale[sale.qinling_region.eq("Qinling_South")], ["city_fe"]),
        ("All61_Resale_Qinling_North_5km", sale[sale.qinling_region.eq("Qinling_North")], ["city_fe"]),
        ("All61_Resale_CoreCities_5km", sale[sale.is_core_city], ["city_fe"]),
        ("All61_Resale_MetroSatellites_5km", sale[~sale.is_core_city], ["city_fe"]),
    ]
    for name, frame, fe in cohorts:
        rows.extend(gelbach(frame, name, "log_price", national_renewal, fe))
    rows.extend(gelbach(b, "TenCity_All61_5km", "log_price", ten_renewal, ["city_fe", "district_fe"]))
    rows.extend(gelbach(b_old, "TenCity_Core36_Replication_5km", "log_price", ten_renewal,
                        ["city_fe", "district_fe"], frozen=True))
    for name, flag, outcome in [
        ("Hangzhou_Resale_LongDiff_5km", "sale_balanced", "delta_log_sale_2019_2026"),
        ("Hangzhou_RentYield_5km", "rent_crosscheck", "log_rent_to_2019_price"),
    ]:
        models = gelbach(h[h[flag].eq(True)], name, outcome, ["d_viirs_ring", "metro_access", "cbd_access"],
                         ["district_fe"])
        for row in models:
            if row["component"] == "Renewal_VIIRS_Built":
                row["component"] = "Renewal_VIIRS_Access"
        rows.extend(models)
    for market, sample in [("resale", "All61_Resale_5km"), ("rent", "All61_Rent_5km")]:
        frame = a[a.market_type.eq(market)]
        for region in ["Nationwide", "Qinling_North", "Qinling_South"]:
            group = frame if region == "Nationwide" else frame[frame.qinling_region.eq(region)]
            for label, col, pure, bundled in (STRICT, MEDIAN, REG_MEDIAN):
                for stratum in (pure, bundled):
                    rows.append(proximity(group[group[col].eq(stratum)], sample, "log_price", ["city_fe"],
                                          label, stratum, region))
    # The national resale and its two Qinling subsets already appear above.
    additional = [(name, frame, "log_price", fe) for name, frame, fe in cohorts
                  if name in {"All61_Housing_SalePlusRent_5km", "All61_Resale_CoreCities_5km",
                              "All61_Resale_MetroSatellites_5km"}]
    additional.extend([
        ("TenCity_All61_5km", b, "log_price", ["city_fe", "district_fe"]),
        ("TenCity_Core36_Replication_5km", b_old, "log_price", ["city_fe", "district_fe"]),
        ("Hangzhou_Resale_LongDiff_5km", h[h.sale_balanced.eq(True)], "delta_log_sale_2019_2026", ["district_fe"]),
        ("Hangzhou_RentYield_5km", h[h.rent_crosscheck.eq(True)], "log_rent_to_2019_price", ["district_fe"]),
    ])
    for sample, frame, outcome, fe in additional:
        for label, col, pure, bundled in (STRICT, MEDIAN, REG_MEDIAN):
            for stratum in (pure, bundled):
                rows.append(proximity(frame[frame[col].eq(stratum)], sample, outcome, fe,
                                      label, stratum, "Full_cohort"))
    return pd.DataFrame(rows)
def main():
    frame = read("deidentified_park_housing_cohorts.csv")
    classes = pd.read_csv(TABLES / "park_classification.csv")
    frame = frame.merge(classes[["park_id", STRICT[1], MEDIAN[1], REG_MEDIAN[1]]],
                        left_on="nearest_park_id", right_on="park_id", validate="many_to_one", how="left")
    groups = [frame[frame.cohort.eq(label)] for label in
              ["All61_Benchmark", "TenCity_All61", "TenCity_Core36_Benchmark", "Hangzhou_Panel"]]
    housing_models(*groups).to_csv(TABLES / "housing_capitalization.csv", index=False)
    multimarket().to_csv(TABLES / "multimarket_hedonics.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

"""Paired outer-ring cohort-time effects, co-treatment contrasts and moderation."""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from threadpoolctl import threadpool_limits
from analysis_common import DATA, TABLES, STRICT, MEDIAN, REG_MEDIAN, read, stable_seed

RINGS = ["R0_Footprint", "R1_0_300m", "R2_300_600m", "R3_600_1000m", "R4_1000_1500m", "C_1500_3000m"]
R0, R1, R2, R3, R4, CONTROL = RINGS
CONTROL_RING = CONTROL
BOOTSTRAPS, PERMUTATIONS = 2000, 5000
EVENT_TIMES = list(range(-5, 5))
INNER = [R1, R2, R3]
OUTCOMES = {"summer_lst_c": "d_lst", "l89_ndvi": "d_ndvi", "l89_mndwi": "d_mndwi",
            "ae_l2_shift_from_2017": "d_ae64", "viirs_ntl_rad": "d_viirs"}
REGIONAL_OUTCOMES = [(R1, v) for v in ("summer_lst_c", "l89_ndvi", "ae_l2_shift_from_2017", "viirs_ntl_rad")]
REGIONAL_OUTCOMES += [(R0, v) for v in ("summer_lst_c", "l89_ndvi", "l89_mndwi")]
NATIONAL, BENCHMARK, NEW = "All_Parks_All61Nodes", "Core_36Parks_11Cities", "NewlyAdded_Parks_50Nodes"
VIIRS = "d_viirs_0_1km_equal_weight"
OLD_MEDIAN = ("Core36_Median_Replication", "core_median_stratum", *MEDIAN[2:])
LEGACY_SPLIT = {STRICT[0]: "Strict_Threshold_12v24", OLD_MEDIAN[0]: "Primary_Median_18v18"}
def park_att(panel: pd.DataFrame, parks: list[str], outcome: str, ring: str) -> pd.DataFrame:
    data = panel.loc[panel["park_id"].isin(parks) & panel["ring_id"].isin([ring, CONTROL_RING]), ["park_id", "year", "open_year", "ring_id", outcome]].copy()
    wide = data.pivot(index=["park_id", "year", "open_year"], columns="ring_id", values=outcome).reset_index()
    wide["excess"] = wide[ring] - wide[CONTROL_RING]
    indexed = wide.set_index(["park_id", "year"])["excess"]
    rows = []
    for park_id, group in wide.groupby("park_id"):
        cohort = int(group["open_year"].iloc[0])
        baseline_key = (park_id, cohort - 1)
        if baseline_key not in indexed.index:
            continue
        baseline = float(indexed.loc[baseline_key])
        for event_time in EVENT_TIMES:
            key = (park_id, cohort + event_time)
            if key in indexed.index and np.isfinite(indexed.loc[key]):
                rows.append({"park_id": park_id, "cohort": cohort, "event_time": event_time, "att_gt": float(indexed.loc[key] - baseline)})
    return pd.DataFrame(rows)


def park_post_pre(panel: pd.DataFrame, parks: list[str], outcome: str, ring: str) -> pd.Series:
    data = panel.loc[panel["park_id"].isin(parks) & panel["ring_id"].isin([ring, CONTROL_RING]), ["park_id", "year", "open_year", "ring_id", outcome]].copy()
    wide = data.pivot(index=["park_id", "year", "open_year"], columns="ring_id", values=outcome).reset_index()
    wide["excess"] = wide[ring] - wide[CONTROL_RING]
    effects = {}
    for park_id, group in wide.groupby("park_id"):
        open_year = int(group["open_year"].iloc[0])
        effects[park_id] = float(group.loc[group["year"] >= open_year, "excess"].mean() - group.loc[group["year"] < open_year, "excess"].mean())
    return pd.Series(effects, dtype=float)


def mean_wild(values: np.ndarray, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    estimate = float(values.mean()) if n else np.nan
    se = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    if not n:
        return {"estimate": np.nan, "se": np.nan, "p_t": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_wild": np.nan, "support": 0}
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(BOOTSTRAPS, n))
    residual = values - estimate
    boot = estimate + signs @ (residual / n)
    null = signs @ (values / n)
    df = max(1, n - 1)
    p_t = float(2 * stats.t.sf(abs(estimate / se), df)) if np.isfinite(se) and se > 0 else np.nan
    ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
    p_wild = float((1 + np.sum(np.abs(null) >= abs(estimate))) / (BOOTSTRAPS + 1))
    return {"estimate": estimate, "se": se, "p_t": p_t, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_wild": p_wild, "support": n}


def joint_pretrend(att: pd.DataFrame, parks: list[str], seed: int) -> dict:
    times = sorted(k for k in att["event_time"].unique() if k <= -2)
    if not times:
        return {"stat": np.nan, "df": 0, "wald_p": np.nan, "wild_p": np.nan}
    park_index = {park: index for index, park in enumerate(parks)}
    centered = np.zeros((len(parks), len(times)))
    raw = np.zeros_like(centered)
    beta = np.zeros(len(times))
    for column, event_time in enumerate(times):
        group = att.loc[att["event_time"] == event_time]
        beta[column] = group["att_gt"].mean()
        n = len(group)
        for _, row in group.iterrows():
            position = park_index[row["park_id"]]
            centered[position, column] = (row["att_gt"] - beta[column]) / n
            raw[position, column] = row["att_gt"] / n
    covariance = centered.T @ centered
    if len(parks) > 1:
        covariance *= len(parks) / (len(parks) - 1)
    rank = int(np.linalg.matrix_rank(covariance))
    if not rank:
        return {"stat": np.nan, "df": 0, "wald_p": np.nan, "wild_p": np.nan}
    inverse = np.linalg.pinv(covariance)
    statistic = float(beta @ inverse @ beta)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(BOOTSTRAPS, len(parks)))
    boot_beta = signs @ raw
    boot_stats = np.einsum("bi,ij,bj->b", boot_beta, inverse, boot_beta)
    return {
        "stat": statistic,
        "df": rank,
        "wald_p": float(stats.chi2.sf(statistic, rank)),
        "wild_p": float((1 + np.sum(boot_stats >= statistic)) / (BOOTSTRAPS + 1)),
    }
def park_effects(panel, parks):
    """Cache each ring/outcome once, using consistent floating-point reductions."""
    ids = sorted(parks.park_id)
    events, shifts = {}, []
    for ring in RINGS[:-1]:
        block = pd.DataFrame(index=pd.Index(ids, name="park_id"))
        block["ring_id"] = ring
        for outcome, name in OUTCOMES.items():
            events[ring, outcome] = park_att(panel, ids, outcome, ring)
            block[name + "_ring"] = park_post_pre(panel, ids, outcome, ring)
        shifts.append(block.reset_index())
    zero = pd.DataFrame({"park_id": ids, "ring_id": CONTROL})
    for name in OUTCOMES.values():
        zero[name + "_ring"] = 0.0
    shifts = pd.concat([*shifts, zero], ignore_index=True)
    if not np.isfinite(shifts.filter(regex="_ring$")).all().all():
        raise ValueError("Missing post-minus-pre excess shift")
    return events, shifts


def wild(values, seed):
    values = np.asarray(values, float)
    summary = mean_wild(values, seed)
    if len(values) < 2:
        for key in ["p_wild", "ci_lo", "ci_hi"]:
            summary[key] = np.nan
    return summary


def dynamic_rows(att, ids, label, seed_tag, stratum, ring, outcome, replicate):
    selected = att.loc[att.park_id.isin(ids)]
    joint = joint_pretrend(selected, ids, stable_seed(seed_tag, stratum, outcome, ring, "joint"))
    rows = []
    for e in EVENT_TIMES:
        cell = selected.loc[selected.event_time.eq(e)]
        seed = stable_seed(seed_tag, stratum, outcome, ring, e)
        # The frozen tables publish a degenerate wild interval in five
        # single-park cells. Preserve those cells and disclose their support.
        summary = mean_wild(cell.att_gt.to_numpy(), seed) if replicate else wild(cell.att_gt, seed)
        cohorts = cell.groupby("cohort").att_gt.agg(["mean", "count"])
        mix = {int(g): {"att": float(row["mean"]), "n": int(row["count"]),
                        "weight": float(row["count"] / len(cell))} for g, row in cohorts.iterrows()}
        rows.append(dict(split=label, stratum=stratum, outcome=outcome, ring_id=ring, event_time=e,
                         estimator="CS_paired_never_treated_outer_ring", reference_event_time=-1,
                         estimate=summary["estimate"], se_park_cluster=summary["se"],
                         p_park_cluster_t=summary["p_t"], ci95_wild_lo=summary["ci_lo"],
                         ci95_wild_hi=summary["ci_hi"], p_wild_point=summary["p_wild"],
                         n_parks_support=len(cell), n_parks_stratum=len(ids),
                         support_status=("no_observations" if cell.empty else
                                         "one_park" if len(cell) == 1 else "multiple_parks"),
                         cohort_att_weight_json=json.dumps(mix, sort_keys=True),
                         pretrend_wald_stat=joint["stat"], pretrend_df=joint["df"],
                         pretrend_wald_p=joint["wald_p"], pretrend_wild_p=joint["wild_p"],
                         bootstrap_reps=BOOTSTRAPS))
    return rows


def two_groups(left, right, seed):
    a, b = np.asarray(left, float), np.asarray(right, float)
    diff = a.mean() - b.mean() if min(len(a), len(b)) else np.nan
    result = dict(delta_pure_minus_bundled=diff, welch_cluster_t=np.nan,
                  welch_cluster_p_two_sided=np.nan, permutation_p_two_sided=np.nan)
    if min(len(a), len(b)) < 2:
        return result
    test = stats.ttest_ind(a, b, equal_var=False)
    rng = np.random.default_rng(seed)
    combined = np.concatenate((a, b))
    count = 0
    for start in range(0, PERMUTATIONS, 250):
        size = min(250, PERMUTATIONS - start)
        draws = rng.permuted(np.broadcast_to(combined, (size, len(combined))), axis=1)
        contrast = draws[:, :len(a)].mean(axis=1) - draws[:, len(a):].mean(axis=1)
        count += np.count_nonzero(np.abs(contrast) >= abs(diff))
    pval = (1 + count) / (1 + PERMUTATIONS)
    result.update(welch_cluster_t=test.statistic, welch_cluster_p_two_sided=test.pvalue,
                  permutation_p_two_sided=pval)
    return result


def post_summary(values, prefix, seed):
    s = wild(values, seed)
    return {prefix + "_" + name: s[key] for name, key in [
        ("post_att", "estimate"), ("se_park_cluster", "se"), ("ci95_wild_lo", "ci_lo"),
        ("ci95_wild_hi", "ci_hi"), ("p_wild", "p_wild"), ("n_parks", "support")]}


def stratified(events, shifts, cls):
    dynamic, decay = [], []
    for sample, parks in [(NATIONAL, cls), (BENCHMARK, cls[cls.in_11city_core_benchmark]), (NEW, cls[cls.is_new_node])]:
        specs = [("Pooled", None, "All", None), STRICT, MEDIAN]
        if sample == BENCHMARK:
            specs.append(OLD_MEDIAN)
        for label, column, pure, bundled in specs:
            replicate = sample == BENCHMARK and label in LEGACY_SPLIT
            seed_sample = "Frozen_36Parks_11Cities" if sample == BENCHMARK else sample
            tag = LEGACY_SPLIT[label] if replicate else f"{seed_sample}|{label}"
            groups = {s: sorted(parks.loc[parks[column].eq(s), "park_id"]) for s in [pure, bundled]} if column else {
                pure: sorted(parks.park_id)}
            for (ring, outcome), att in events.items():
                effect = shifts.loc[shifts.ring_id == ring].set_index("park_id")[OUTCOMES[outcome] + "_ring"]
                row = dict(sample=sample, split=label, outcome=outcome, ring_id=ring,
                           pure_stratum=pure if column else None, bundled_stratum=bundled,
                           permutation_reps=PERMUTATIONS, bootstrap_reps=BOOTSTRAPS)
                arrays = []
                for stratum, ids in groups.items():
                    dynamic.extend(dict(sample=sample, **r) for r in
                                   dynamic_rows(att, ids, label, tag, stratum, ring, outcome, replicate))
                    values = effect.loc[ids].to_numpy()
                    arrays.append(values)
                    prefix = ("pure" if stratum == pure else "bundled") if column else "pooled"
                    row.update(post_summary(values, prefix, stable_seed(tag, outcome, ring, stratum, "decay")))
                seed = stable_seed(tag, outcome, ring, "perm")
                if column:
                    row.update(two_groups(*arrays, seed))
                    if sample in (NATIONAL, NEW) and ring in (R0, R1):
                        # Independent park multipliers for the two sample means.
                        # Center by stratum for the CI and by their common mean under H0.
                        a, b = arrays
                        signs = np.random.default_rng(stable_seed(tag, outcome, ring, "delta-wild")).choice(
                            [-1., 1.], size=(BOOTSTRAPS, len(a) + len(b)))
                        common = np.concatenate(arrays).mean()
                        delta = row["delta_pure_minus_bundled"]
                        draws = delta + signs @ np.r_[(a - a.mean()) / len(a), -(b - b.mean()) / len(b)]
                        null = signs @ np.r_[(a - common) / len(a), -(b - common) / len(b)]
                        row["delta_ci95_wild_lo"], row["delta_ci95_wild_hi"] = np.quantile(draws, [.025, .975])
                        row["delta_p_wild"] = (1 + (np.abs(null) >= abs(delta)).sum()) / (1 + len(null))
                else:
                    x = arrays[0]
                    signs = np.random.default_rng(seed).choice([-1, 1], size=(PERMUTATIONS, len(x)))
                    p = (1 + (abs((signs * x).mean(axis=1)) >= abs(x.mean())).sum()) / (1 + len(signs))
                    test = stats.ttest_1samp(x, 0)
                    row.update(pooled_sign_permutation_p=p, pooled_cluster_t=test.statistic,
                               pooled_cluster_p_two_sided=test.pvalue)
                decay.append(row)
    return pd.DataFrame(dynamic), pd.DataFrame(decay)


def regional_table(cls, shifts):
    rows = []
    for ring, outcome in REGIONAL_OUTCOMES:
        effect = shifts.loc[shifts.ring_id == ring].set_index("park_id")[OUTCOMES[outcome] + "_ring"]
        frame = cls.assign(effect=cls.park_id.map(effect))
        for dimension in ("qinling_region", "climate_heat_regime", "archetype_6", "rail_hierarchy",
                          "expansion_cohort", "urban_morphology", "urban_hierarchy_tier"):
            for level, group in frame.groupby(dimension, sort=True):
                for label, col, pure, bundled in (STRICT, MEDIAN, REG_MEDIAN):
                    key = (dimension, level, label, ring, outcome)
                    a = group.loc[group[col] == pure, "effect"]
                    b = group.loc[group[col] == bundled, "effect"]
                    comparison = two_groups(a, b, stable_seed(*key, "perm"))
                    rows.append(dict(row_type="within_region", dimension=dimension, level=level,
                                     ring_id=ring, outcome=outcome, split=label, n_parks_total=len(group),
                                     pct_commercial_bundled_gt05=100 * group[VIIRS].gt(.5).mean(),
                                     mean_d_viirs_0_1km=group[VIIRS].mean(),
                                     **post_summary(group.effect, "pooled", stable_seed(*key, "pooled")),
                                     **post_summary(a, "pure", stable_seed(*key, "pure")),
                                     **post_summary(b, "bundled", stable_seed(*key, "bundled")),
                                     **comparison, diff_perm_p=comparison["permutation_p_two_sided"]))
        for label, col, pure, bundled in [("Pooled", None, "All", None), STRICT, MEDIAN, REG_MEDIAN]:
            for stratum in ([pure, bundled] if col else [pure]):
                group = frame.loc[frame[col].eq(stratum)] if col else frame
                a = group.loc[group.is_north_qinling == 1, "effect"]
                b = group.loc[group.is_north_qinling == 0, "effect"]
                test = two_groups(a, b, stable_seed("north-south", label, stratum, ring, outcome))
                rows.append(dict(row_type="between_regions", dimension="qinling_region",
                                 level="Qinling_North_minus_Qinling_South", ring_id=ring, outcome=outcome,
                                 split=label, stratum=stratum, n_parks_total=len(group), north_n=len(a), south_n=len(b),
                                 north_post_att=a.mean(), south_post_att=b.mean(),
                                 delta_north_minus_south=test["delta_pure_minus_bundled"],
                                 welch_cluster_t=test["welch_cluster_t"],
                                 welch_cluster_p_two_sided=test["welch_cluster_p_two_sided"],
                                 diff_perm_p=test["permutation_p_two_sided"]))
    return pd.DataFrame(rows).assign(bootstrap_reps=BOOTSTRAPS, permutation_reps=PERMUTATIONS)


def fit_moderation(cls, temperature_spec):
    other = ["d_ndvi_R0", "d_mndwi_R0", "is_north_qinling", "city_summer_lst",
             "lai250_3d_deciduous_drop", "map_annual_mm", "pci_oliver", "is_new_town_or_satellite"]
    rows = []
    for outcome, predictors in [("d_lst_R1_0_300m", [VIIRS, *other]), (VIIRS, other)]:
        data = cls.dropna(subset=[outcome, *predictors])
        x = sm.add_constant(data[predictors].astype(float), has_constant="add")
        if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError(f"Moderation model unidentified: {outcome}")
        # Each city contributes total weight one regardless of its number of parks.
        weights = 1 / data.groupby("city_id").park_id.transform("size")
        for regression, model, weight_rule in [
            (sm.WLS(data[outcome], x, weights=weights), "park_WLS_HC3", "inverse_number_of_complete_parks_in_city"),
            (sm.OLS(data[outcome], x), "park_OLS_HC3", "equal_park"),
        ]:
            fit = regression.fit(cov_type="HC3", use_t=True)
            ci = fit.conf_int()
            for term in x.columns:
                rows.append(dict(outcome=outcome, term=term, estimate=fit.params[term], se_hc3=fit.bse[term],
                                 p_hc3=fit.pvalues[term], ci95_lo=ci.loc[term, 0], ci95_hi=ci.loc[term, 1],
                                 n_parks=len(data), n_cities=data.city_id.nunique(), r_squared=fit.rsquared,
                                 missing_city_ids="|".join(sorted(set(cls.city_id) - set(data.city_id))),
                                 weights=weight_rule, units="original", model=model, temperature_spec=temperature_spec))
    return pd.DataFrame(rows)

def classify(parks, shifts):
    cls = parks.copy()
    inner = shifts[shifts.ring_id.isin(INNER)]
    cls[VIIRS] = cls.park_id.map(inner.groupby("park_id").d_viirs_ring.mean())
    for ring, suffix in [(R0, "R0"), (R1, R1)]:
        values = shifts[shifts.ring_id.eq(ring)].set_index("park_id")
        for variable in OUTCOMES.values():
            cls[f"{variable}_{suffix}"] = cls.park_id.map(values[f"{variable}_ring"])
    cls["national_median_cutoff"] = cls[VIIRS].median()
    cls["region_median_cutoff"] = cls.groupby("qinling_region")[VIIRS].transform("median")
    cls["strict_cutoff"] = 0.50
    for spec, cutoff in [(STRICT, "strict_cutoff"), (MEDIAN, "national_median_cutoff"),
                         (REG_MEDIAN, "region_median_cutoff")]:
        cls[spec[1]] = np.where(cls[VIIRS] <= cls[cutoff], *spec[2:])
    core = cls.in_11city_core_benchmark
    cls.loc[core, OLD_MEDIAN[1]] = np.where(cls.loc[core, VIIRS] <= cls.loc[core, VIIRS].median(), *MEDIAN[2:])
    return cls


def main():
    TABLES.mkdir(exist_ok=True, parents=True)
    panel = read("park_ring_panel_2017_2025.csv")
    parks = read("parks_100_national_registry.csv")
    cities = read("city61_climate_phenology_air.csv")
    parks = parks.merge(cities, on=["city_id", "city_en", "climate_heat_regime"], validate="many_to_one")
    events, shifts = park_effects(panel, parks)
    cls = classify(parks, shifts)
    dynamic, decay = stratified(events, shifts, cls)
    regional = regional_table(cls, shifts)
    thermal = pd.concat([
        fit_moderation(cls.assign(city_summer_lst=cls.city_summer_lst_complete_cases), "benchmark_complete_cases"),
        fit_moderation(cls, "mean_2017_control_ring_lst_all61")], ignore_index=True)
    for name, table in [("park_classification", cls), ("event_study", dynamic), ("ring_decay", decay),
                        ("regional_heterogeneity", regional), ("park_moderation", thermal)]:
        table.to_csv(TABLES / (name + ".csv"), index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

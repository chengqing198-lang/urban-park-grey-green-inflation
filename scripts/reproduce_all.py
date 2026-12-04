"""Run the three analyses and compare the computed estimates with the paper."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

sys.dont_write_bytecode = True
for variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from analysis_common import ROOT, TABLES, STRICT

HERE = Path(__file__).resolve().parent


def check_housing(actual):
    keys = ["sample", "outcome", "analysis", "component", "split", "stratum", "region"]
    source = json.loads((ROOT / "reference" / "housing_ledger.json").read_text(encoding="utf-8"))
    expected = pd.DataFrame(source).set_index(keys).sort_index()
    fitted = actual.set_index(keys).sort_index()
    if not fitted.index.is_unique or not fitted.index.equals(expected.index):
        raise ValueError("Housing estimation cells disagree with the reference ledger")
    if not fitted.status.equals(expected.status):
        raise ValueError("Housing identification status differs")
    errors = {}
    for name in expected.columns.drop("status"):
        a, b = fitted[name].to_numpy(float), expected[name].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        error = float(np.nanmax(abs(a-b)))
        if error >= 1e-10:
            raise ValueError(f"Housing ledger discrepancy in {name}: {error}")
        errors[name] = error
    return {"rows": len(expected), "max_absolute_errors": errors}


def check_headlines(housing):
    def table(name):
        return pd.read_csv(TABLES / (name + ".csv"), float_precision="round_trip")

    def select(df, **filters):
        for col, value in filters.items():
            df = df.loc[df[col].eq(value)]
        return df

    def one(df, field, **filters):
        return float(select(df, **filters)[field].item())

    checks = {}
    def verify(label, value, expected, places):
        if round(value, places) != expected:
            raise ValueError(f"{label}: computed {value}, expected {expected}")
        checks[label] = {"computed": value, "published": expected, "decimal_places": places}

    national = "All_Parks_All61Nodes"
    r0, r1 = "R0_Footprint", "R1_0_300m"
    decay = select(table("ring_decay"), sample=national)
    for label, ring, outcome, field, split, value in [
        ("footprint_ndvi", r0, "l89_ndvi", "pooled_post_att", "Pooled", .0284),
        ("footprint_lst", r0, "summer_lst_c", "pooled_post_att", "Pooled", -.2641),
        ("adjacent_lst", r1, "summer_lst_c", "pooled_post_att", "Pooled", -.0600),
        ("adjacent_pure", r1, "summer_lst_c", "pure_post_att", STRICT[0], -.2163),
        ("adjacent_bundled", r1, "summer_lst_c", "bundled_post_att", STRICT[0], .0731),
    ]:
        verify(label, one(decay, field, split=split, outcome=outcome, ring_id=ring), value, 4)
    verify("year_plus_three", one(table("event_study"), "estimate", sample=national, split=STRICT[0],
           stratum=STRICT[2], event_time=3, ring_id=r1, outcome="summer_lst_c"), -.6671, 4)
    verify("hc3_radiance_slope", one(table("park_moderation"), "estimate", model="park_OLS_HC3", n_parks=100,
           outcome="d_lst_R1_0_300m", term="d_viirs_0_1km_equal_weight"), .0711, 4)
    regional = select(table("regional_heterogeneity"), ring_id=r1, outcome="summer_lst_c", split=STRICT[0])
    for level, pure, bundled in [("Qinling_South", -.3896, .1442), ("A2_Jiangnan_EastCoast_Canal", -.5226, .3642)]:
        for field, value in [("pure_post_att", pure), ("bundled_post_att", bundled)]:
            verify(level + "_" + field, one(regional, field, level=level), value, 4)
    for sample, renewal, ecology in [("All61_Resale_5km", -5.86, 105.86),
                                    ("TenCity_Core36_Replication_5km", 58.94, 41.06)]:
        for block, value in [("Pure_Ecology", ecology), ("Renewal_VIIRS_Built", renewal)]:
            verify(sample + "_" + block, one(housing, "share_pct", sample=sample, component=block), value, 2)
    for sample, region, pct in [("All61_Rent_5km", "Nationwide", 10.30), ("All61_Resale_5km", "Qinling_South", 21.42)]:
        beta = one(housing, "estimate", sample=sample, region=region, split=STRICT[0], stratum=STRICT[2])
        verify(sample + "_" + region, float(100*np.expm1(beta)), pct, 2)
    parks = table("park_classification")
    verify("national_median", float(parks.d_viirs_0_1km_equal_weight.median()), .7786, 4)
    return checks


def main():
    start = time.perf_counter()
    times = {}
    for file in ["01_park_event_study_and_regional_did.py", "02_gelbach_and_hedonic_models.py", "03_render_figures.py"]:
        t = time.perf_counter()
        runpy.run_path(str(HERE / file), run_name="__main__")
        times[file] = time.perf_counter()-t
    housing = pd.read_csv(TABLES / "housing_capitalization.csv", float_precision="round_trip")
    summary = {"status": "passed", "housing_ledger": check_housing(housing), "headlines": check_headlines(housing),
               "analysis_seconds": times, "elapsed_seconds": time.perf_counter()-start}
    (ROOT / "outputs" / "reproduction_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Passed {len(summary['headlines'])} headline checks and {len(housing)} housing cells in {summary['elapsed_seconds']:.2f} s.")


if __name__ == "__main__":
    main()


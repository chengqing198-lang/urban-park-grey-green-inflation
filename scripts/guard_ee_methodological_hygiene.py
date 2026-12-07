"""Preflight checks for park stratification, exposure, accounting, and spatial folds.

Run with --help for the CLI contracts. All commands are read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DOSE_TOL = 1e-20
IDENTITY_TOL = 1e-8
PHYSICAL = ("d_ndvi_ring", "d_lst_ring")
THERMAL = ("d_lst_ring",)
FULL = (*PHYSICAL, "d_ae64_ring")


class HygieneError(ValueError):
    """Input fails a methodological preflight check."""


def require(condition, message):
    if not condition:
        raise HygieneError(message)


def check_pre_treatment(frame, year="year", opening="open_year"):
    """Pass the actual source rows used to construct the strata."""
    years = frame[[year, opening]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(years).all(axis=1) & years[year].lt(years[opening])
    require(len(years) > 0 and valid.all(),
            f"Pre-treatment stratification requires year < open_year ({int((~valid).sum())} invalid rows)")
    return {"pre_treatment_rows": len(years)}


def check_binary_support(distance, cutoff=300, reference=(1500, 3000)):
    """Require both arms on the actual estimation sample, with reference (lo, hi]."""
    lo, hi = reference
    require(np.isfinite([cutoff, lo, hi]).all() and 0 < cutoff <= lo < hi,
            "Exposure and reference bounds must be finite, ordered, and disjoint")
    values = pd.to_numeric(pd.Series(distance), errors="raise")
    values = values[np.isfinite(values)]
    require(values.ge(0).all(), "Negative distance")
    near = int(values.lt(cutoff).sum())
    control = int(values.between(lo, hi, inclusive="right").sum())
    require(near > 0 and control > 0,
            f"Binary support fails: {near} near observations and {control} in the reference band")
    return {"near_count": near, "reference_count": control}


def dose_concentration(city, residual):
    """Summarize squared residual dose and its inverse-Herfindahl effective cities."""
    groups = pd.Series(city).reset_index(drop=True)
    values = pd.Series(residual, dtype=float).reset_index(drop=True)
    require(len(groups) == len(values) and groups.notna().all() and np.isfinite(values).all(),
            "Dose residuals and spatial IDs must be aligned, finite, and complete")
    energy = values.pow(2).groupby(groups).sum()
    total = float(energy.sum())
    top = energy.idxmax() if total > DOSE_TOL else None
    return dict(total_residual_dose_ss=total, informative_cities=int(energy.gt(DOSE_TOL).sum()),
                effective_dose_cities=float(total**2 / energy.pow(2).sum()) if top is not None else 0.0,
                top_dose_city=str(top) if top is not None else None,
                top_dose_share=float(energy.max() / total) if top is not None else None)


def check_city_concentration(city, residual, min_effective_cities=5, max_city_share=.50):
    require(np.isfinite(min_effective_cities) and min_effective_cities >= 1 and 0 < max_city_share <= 1,
            "Invalid city concentration thresholds")
    stats = dose_concentration(city, residual)
    require(stats["effective_dose_cities"] >= min_effective_cities and
            stats["top_dose_share"] is not None and stats["top_dose_share"] <= max_city_share,
            f"Dose concentration fails: {stats['effective_dose_cities']:.5g} effective cities, "
            f"largest city share {stats['top_dose_share']}")
    return stats


def check_gelbach(frame):
    """Check both the total and component sums on matched full and physical-only blocks.

    Required columns: sample, block, ecology_variables (pipe-separated), n_obs,
    sample_key (hash of estimation IDs), short_beta, full_beta, renewal, ecology.
    """
    terms = ["short_beta", "full_beta", "renewal", "ecology"]
    require(len(frame) > 0 and frame["sample"].notna().all(), "No Gelbach samples")
    numeric = frame[terms].apply(pd.to_numeric, errors="coerce")
    error = numeric.short_beta - numeric.full_beta - numeric.renewal - numeric.ecology
    require(np.isfinite(numeric).all().all() and error.abs().lt(IDENTITY_TOL).all(),
            "Gelbach accounting identity must hold to < 1e-8")
    if "total_explained" in frame:
        total = pd.to_numeric(frame.total_explained, errors="coerce")
        require((total - (numeric.short_beta - numeric.full_beta)).abs().lt(IDENTITY_TOL).all(),
                "Reported Gelbach total differs from short minus full")
    if "identity_error" in frame:
        recorded = pd.to_numeric(frame.identity_error, errors="coerce")
        require((recorded - error).abs().lt(IDENTITY_TOL).all(),
                "Reported Gelbach identity error differs from recomputed error")
    for name, group in frame.groupby("sample"):
        require(group.block.is_unique, f"Duplicate Gelbach blocks in {name}")
        blocks = group.set_index("block")
        require({"Published Full Block", "Pure Physical Sensors Only"} <= set(blocks.index),
                f"{name} requires full and parallel physical-only blocks")
        definitions = {"Published Full Block": FULL, "Pure Physical Sensors Only": PHYSICAL}
        if "Thermal-Only" in blocks.index:
            definitions["Thermal-Only"] = THERMAL
        for block, features in definitions.items():
            require(set(str(blocks.at[block, "ecology_variables"]).split("|")) == set(features),
                    f"{name}: invalid mediator provenance in {block}")
        counts = pd.to_numeric(group.n_obs, errors="coerce")
        require(counts.gt(0).all() and counts.mod(1).eq(0).all() and counts.nunique() == 1 and
                group.sample_key.notna().all() and group.sample_key.astype(str).str.strip().ne("").all() and
                group.sample_key.nunique() == 1 and
                numeric.loc[group.index, "short_beta"].max() - numeric.loc[group.index, "short_beta"].min() < IDENTITY_TOL,
                f"{name}: parallel blocks must use identical estimation rows and short model")
    return {"max_abs_identity_error": float(error.abs().max()), "gelbach_rows": len(frame)}


def check_spatial_folds(frame, fold="fold", role="role", spatial="city_id"):
    """Check train/test separation per fold and exclusive held-out group assignment."""
    data = frame[[fold, role, spatial]]
    require(len(data) > 0 and data.notna().all().all() and data[role].isin(["train", "test"]).all(),
            "Fold assignments require complete fold IDs, spatial IDs, and train/test roles")
    require(data[spatial].astype(str).str.strip().ne("").all(), "Empty spatial group ID")
    for name, group in data.groupby(fold):
        train = set(group.loc[group[role].eq("train"), spatial])
        test = set(group.loc[group[role].eq("test"), spatial])
        require(bool(train) and bool(test), f"Fold {name} needs both training and held-out groups")
        overlap = train & test
        require(not overlap, f"Fold {name} has {len(overlap)} overlapping spatial groups")
    held = data.loc[data[role].eq("test")]
    require(held.groupby(spatial)[fold].nunique().eq(1).all(),
            "A spatial group is held out in more than one fold")
    return {"folds": int(data[fold].nunique()), "spatial_overlap": 0}


def self_test():
    pre = pd.DataFrame({"year": [2017, 2018], "open_year": [2019, 2019]})
    full = dict(sample="S", block="Published Full Block", ecology_variables="|".join(FULL),
                n_obs=20, sample_key="same-rows", short_beta=.20, full_beta=.08,
                renewal=.08, ecology=.04)
    gelbach = pd.DataFrame([full, dict(full, block="Pure Physical Sensors Only",
                                      ecology_variables="|".join(PHYSICAL))])
    folds = pd.DataFrame({"fold": [0, 0, 1, 1], "role": ["train", "test", "train", "test"],
                          "city_id": ["A", "B", "B", "A"]})
    checks = [
        ("Check-1 timing", lambda: check_pre_treatment(pre),
         lambda: check_pre_treatment(pre.assign(year=[2017, 2019])), "year < open_year"),
        ("Check-2 identity", lambda: check_gelbach(gelbach),
         lambda: check_gelbach(gelbach.assign(renewal=.07)), "accounting identity"),
        ("Check-2 physical block", lambda: check_gelbach(gelbach),
         lambda: check_gelbach(gelbach.iloc[:1]), "parallel physical-only"),
        ("Check-3 near support", lambda: check_binary_support([100, 2000]),
         lambda: check_binary_support([300, 2000]), "0 near"),
        ("Check-3 reference support", lambda: check_binary_support([100, 2000]),
         lambda: check_binary_support([100, 1500]), "0 in the reference"),
        ("Check-3 concentration", lambda: check_city_concentration(list("ABCDEF"), [1]*6),
         lambda: check_city_concentration(list("ABCDEF"), [6, 0, 0, 0, 0, 0]), "Dose concentration"),
        ("Spatial overlap", lambda: check_spatial_folds(folds),
         lambda: check_spatial_folds(folds.assign(city_id=["A", "A", "B", "A"])), "overlapping"),
    ]
    for name, clean, bad, expected in checks:
        clean()
        try:
            bad()
        except HygieneError as exc:
            if expected not in str(exc):
                raise AssertionError(f"{name}: wrong failure: {exc}") from exc
        else:
            raise AssertionError(f"{name}: violation passed")
    kit = Path(__file__).resolve().parents[1] / "outputs" / "tables"
    gelbach_path = kit / "table_h3_gelbach_physical_vs_embedding.csv"
    result = {"synthetic_checks_passed": len(checks)}
    if gelbach_path.is_file():
        table = pd.read_csv(gelbach_path)
        result.update(check_gelbach(table.loc[table.analysis.eq("Gelbach")]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    commands = parser.add_subparsers(dest="command")
    timing = commands.add_parser("timing", help="Check the observations used to define strata")
    timing.add_argument("table", type=Path)
    timing.add_argument("--year", default="year")
    timing.add_argument("--opening", default="open_year")
    binary = commands.add_parser("binary", help="Check < cutoff and (reference-low, reference-high]")
    binary.add_argument("table", type=Path)
    binary.add_argument("--distance", default="distance_m")
    binary.add_argument("--cutoff", type=float, default=300)
    binary.add_argument("--reference", type=float, nargs=2, default=(1500, 3000))
    dose = commands.add_parser("dose", help="Check concentration after all model controls")
    dose.add_argument("table", type=Path)
    dose.add_argument("--city", default="city_id")
    dose.add_argument("--residual", default="dose_residual")
    dose.add_argument("--min-effective-cities", type=float, default=5)
    dose.add_argument("--max-city-share", type=float, default=.50)
    gelbach = commands.add_parser("gelbach", help="Check the accounting and same-sample physical block")
    gelbach.add_argument("table", type=Path)
    folds = commands.add_parser("folds", help="Check fold, role, and spatial-group assignments")
    folds.add_argument("table", type=Path)
    folds.add_argument("--fold", default="fold")
    folds.add_argument("--role", default="role")
    folds.add_argument("--spatial", default="city_id")
    args = parser.parse_args()
    if args.self_test and args.command or not (args.self_test or args.command):
        parser.error("choose --self-test or one subcommand")
    try:
        if args.self_test:
            result = self_test()
        else:
            frame = pd.read_parquet(args.table) if args.table.suffix.lower() == ".parquet" else pd.read_csv(args.table)
            if args.command == "timing":
                result = check_pre_treatment(frame, args.year, args.opening)
            elif args.command == "binary":
                result = check_binary_support(frame[args.distance], args.cutoff, args.reference)
            elif args.command == "dose":
                result = check_city_concentration(frame[args.city], frame[args.residual],
                                                  args.min_effective_cities, args.max_city_share)
            elif args.command == "gelbach":
                result = check_gelbach(frame.loc[frame.analysis.eq("Gelbach")] if "analysis" in frame else frame)
            else:
                result = check_spatial_folds(frame, args.fold, args.role, args.spatial)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(json.dumps(dict(status="pass", **result), allow_nan=False))


if __name__ == "__main__":
    main()


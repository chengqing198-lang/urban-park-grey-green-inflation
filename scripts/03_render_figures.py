"""Reconstruct the two park figures from the estimated tables."""
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from analysis_common import ROOT, TABLES

A4_W_IN = 180 / 25.4
STYLE = dict(font="DejaVu Sans", panel_bg="white", fig_bg="white", tick_dir="out",
             grid_col="#E5E7EB", eco="#0F766E", renew="#C2410C", neutral="#64748B")



NATIONAL = "All_Parks_All61Nodes"
BENCHMARK = "Core_36Parks_11Cities"
STRICT = "Strict_Threshold_0.5"
STRATA = ("Strict_Zero_VIIRS", "Positive_VIIRS_CoTreated")
HOUSING = ("All61_Resale_5km", "TenCity_Core36_Replication_5km")
BLOCKS = ("Renewal_VIIRS_Built", "Pure_Ecology")
RINGS = ("R0_Footprint", "R1_0_300m", "R2_300_600m", "R3_600_1000m", "R4_1000_1500m")
LST = "summer_lst_c"
EVENTS = tuple(range(-5, 5))


REGIONS = {
    "qinling_region": {"Qinling_North": "North", "Qinling_South": "South"},
    "climate_heat_regime": {
        "R1_Humid_Hot_Furnace": "R1  Humid-hot furnace",
        "R2_Arid_SemiArid_Hot_Oasis": "R2  Arid / semiarid oasis",
        "R3_Mild_Plateau_SpringCity": "R3  Mild plateau",
        "R4_Cold_HighLatitude": "R4  Cold high latitude",
        "R5_Temperate_Monsoon_Plain": "R5  Temperate monsoon",
    },
    "archetype_6": {
        "A1_Yangtze_Furnace": "A1  Yangtze furnace",
        "A2_Jiangnan_EastCoast_Canal": "A2  Jiangnan canals",
        "A3_Lingnan_SouthCoast": "A3  Lingnan coast",
        "A4_North_Haze_Storm_Oasis": "A4  Northern haze / oasis",
        "A5_Southwest_Mild": "A5  Mild southwest",
        "A6_Northeast_Heating_Belt": "A6  Northeast heating belt",
    },
    "rail_hierarchy": {"Core_Megacity_Hubs": "Core hubs",
                       "Metro_Rail_Satellites_and_OuterLines": "Rail satellites / outer lines"},
    "urban_morphology": {"Mature_Urban_Core": "Mature core",
                         "New_Town_or_Brownfield": "New town / brownfield"},
}


def ordered(frame, column, levels):
    """Reject a missing, extra or duplicated model cell before drawing it."""
    indexed = frame.set_index(column)
    if not indexed.index.is_unique or set(indexed.index) != set(levels):
        raise ValueError(f"{column}: expected {list(levels)}, found {indexed.index.tolist()}")
    return indexed.loc[list(levels)]


def load_estimates():
    tables = {key: pd.read_csv(TABLES / (name + ".csv")) for key, name in
              [("dynamic", "event_study"), ("decay", "ring_decay"),
               ("regional", "regional_heterogeneity"), ("housing", "housing_capitalization")]}


    table = tables["dynamic"]
    dynamic = table.loc[(table["sample"] == NATIONAL) & (table.split == STRICT) &
                        (table.outcome == LST) & (table.ring_id == RINGS[1])]
    if not (dynamic.reference_event_time.eq(-1).all() and
            dynamic.estimator.eq("CS_paired_never_treated_outer_ring").all()):
        raise ValueError("Unexpected event-study specification")
    events = {s: ordered(dynamic.loc[dynamic.stratum == s], "event_time", EVENTS) for s in STRATA}

    table = tables["decay"]
    decay = table.loc[(table.split == STRICT) & (table.outcome == LST)]
    rings = {s: ordered(decay.loc[decay["sample"] == s], "ring_id", RINGS) for s in (NATIONAL, BENCHMARK)}
    for frame in rings.values():
        if not (frame.pure_stratum.eq(STRATA[0]).all() and frame.bundled_stratum.eq(STRATA[1]).all()):
            raise ValueError("Ring estimates have inconsistent VIIRS strata")

    table = tables["regional"]
    regional = table.loc[(table.row_type == "within_region") & (table.split == STRICT) &
                         (table.outcome == LST) & (table.ring_id == RINGS[1])]
    regions = {dim: ordered(regional.loc[regional.dimension == dim], "level", names)
               for dim, names in REGIONS.items()}

    table = tables["housing"]
    gelbach = table.loc[(table.analysis == "Gelbach") & (table.outcome == "log_price") &
                        table.component.isin(BLOCKS)]
    shares = {}
    for sample in HOUSING:
        rows = ordered(gelbach.loc[gelbach["sample"] == sample], "component", BLOCKS)
        shares[sample] = rows.share_pct.where(rows.status.eq("estimated")).to_numpy(float)

    return events, rings, regions, shares


def apply_style_rc(st: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": st["font"],
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "legend.fontsize": 8.4,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#222222",
        "axes.facecolor": st["panel_bg"],
        "figure.facecolor": st["fig_bg"],
        "xtick.direction": st["tick_dir"],
        "ytick.direction": st["tick_dir"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def format_panel_ax(ax, tag, title, st):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color=st["grid_col"], linestyle="--", linewidth=.5)
    ax.set_title(f"{tag}  {title}", loc="left", fontsize=10.5, fontweight="bold", pad=7)



def save_pure_vec(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


def signed_shares(ax, st, shares):
    """Separate signed bars preserve suppression shares below 0 or above 100%."""
    x = np.arange(2)
    for i, (label, color) in enumerate([("Renewal + ΔVIIRS", st["renew"]), ("Pure ecology", st["eco"])]):
        values = np.array([shares[s][i] for s in HOUSING])
        bars = ax.bar(x + (i - .5) * .40, values, width=.33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1f}%" if np.isfinite(v) else "" for v in values],
                     padding=3, fontsize=8)
    for xi, s in zip(x, HOUSING):
        if not np.isfinite(shares[s]).any():
            ax.text(xi, .5, "Unavailable", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.axhline(0, color=st["neutral"], lw=.7)
    ax.set_xticks(x, ["National\nresale", "10-city\nbenchmark"])
    ax.set_xlim(-.58, 1.58)
    ax.margins(y=.22)
    ax.set_ylabel("Share of explained change (%)")
    ax.yaxis.set_major_locator(MaxNLocator(5))


def render_fig3(st, rings, shares, out_dir):
    apply_style_rc(st)
    fig, (left, right) = plt.subplots(1, 2, figsize=(A4_W_IN, 3.72),
                                     gridspec_kw={"width_ratios": [1.1, 1]})
    x = np.arange(len(RINGS))
    for prefix, label, color, marker in [("pure", "Pure", st["eco"], "o"), ("bundled", "Bundled", st["renew"], "s")]:
        y = rings[NATIONAL][f"{prefix}_post_att"].to_numpy(float)
        se = rings[NATIONAL][f"{prefix}_se_park_cluster"].to_numpy(float)
        baseline = rings[BENCHMARK][f"{prefix}_post_att"].to_numpy(float)
        left.fill_between(x, y - se, y + se, color=color, alpha=.15, lw=0)
        left.plot(x, baseline, "--", marker=marker, mfc="white", color=color, ms=3.7, lw=.85)
        left.plot(x, y, "-", marker=marker,
                  color=color, ms=4.6, lw=1.65, label=label)
    left.axhline(0, color=st["neutral"], lw=.7)
    left.set_xticks(x, ["Park", "0–300", "300–\n600", "600–\n1,000", "1,000–\n1,500"], fontsize=8.4)
    left.set_xlabel("Distance from park boundary (m)")
    left.set_ylabel("Post-opening summer ΔLST (°C)")
    format_panel_ax(left, "a", "Cooling across park rings", st)
    signed_shares(right, st, shares)
    format_panel_ax(right, "b", "Gelbach shares ≤1 km", st)
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False,
                  fontsize=8.2, columnspacing=.85, handlelength=1.35)
    fig.subplots_adjust(left=.105, right=.985, top=.88, bottom=.34, wspace=.42)
    fig.text(.5, .065, "Solid and shaded: 61 nodes, 100 parks (±1 SE).   Dashed: 11 cities, 36 parks.",
             ha="center", fontsize=8.5)
    fig.text(.5, .02, "Gelbach (2016) decomposes the ≤1 km resale coefficient in each 5 km estimation sample.",
             ha="center", fontsize=8.3)
    save_pure_vec(fig, out_dir / "Fig3_H1_CoProduction_Cooling_and_Gelbach")


def p_text(frame):
    p = frame.pretrend_wild_p.dropna().unique()
    if len(p) > 1:
        raise ValueError("A stratum has conflicting joint pretrend tests")
    return "unavailable" if not len(p) else (">0.999" if .999 < p[0] <= 1 else f"{p[0]:.3f}")


def regional_forest(fig, axes_rect, label_x, groups, regions, st, limits):
    """Two independently scaled columns with identical row positions."""
    left, top, width, height = axes_rect
    def make_axis(x):
        return fig.add_axes([x / 180, 1 - (top + height) / 268, width / 180, height / 268])
    axes = [make_axis(left), make_axis(124)]
    y = 0
    for dim in groups:
        for level, label in REGIONS[dim].items():
            row = regions[dim].loc[level]
            fig_y = 1 - (top + (y + .5) * height / (sum(len(REGIONS[g]) for g in groups) + .65)) / 268
            fig.text(label_x / 180, fig_y, label, ha="left", va="center", fontsize=8.4)
            for ax, value, se, color, marker in [
                (axes[0], row.pure_post_att, row.pure_se_park_cluster, st["eco"], "o"),
                (axes[1], row.mean_d_viirs_0_1km, np.nan, st["renew"], "s"),
            ]:
                if np.isfinite(value):
                    ax.plot(value, y, marker=marker, ms=4.2, color=color)
                    if np.isfinite(se):
                        ax.hlines(y, value - se, value + se, lw=1.1, color=color)
                else:
                    ax.text(.97, y, "n/e", transform=ax.get_yaxis_transform(),
                            ha="right", va="center", color=st["neutral"], fontsize=8)
            y += 1
        if dim != groups[-1]:
            for ax in axes:
                ax.axhline(y - .18, color="#D4D9DA", lw=.55)
            y += .65
    for ax, (low, high) in zip(axes, limits):
        ax.set_ylim(y - .5, -.5)
        ax.set_xlim(low, high)
        ax.axvline(0, color="#858D91", lw=.65, ls=":")
        ax.set_yticks([])
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8, length=2.5)


def render_s6(st, events, regions, shares, out):
    apply_style_rc(st)
    fig = plt.figure(figsize=(A4_W_IN, 268 / 25.4), dpi=300)
    def label(x, y, string, **style):
        fig.text(x / 180, 1 - y / 268, string, va="top", **style)

    title = {"fontsize": 10.6, "fontweight": "bold"}
    note = {"fontsize": 8.4, "color": "#38434A"}
    label(3, 2, "(a)  Nationwide park openings", **title)
    label(98, 2, "(b)  Qinling–Huaihe divide", **title)
    label(3, 9, "Callaway–Sant’Anna ATT at 0–300 m (°C)", **note)
    label(3, 14.5, "100 parks in 61 nodes · 95% wild-bootstrap CI", **note)
    label(3, 20, f"Joint pretrend p   Pure {p_text(events[STRATA[0]])}   ·   Bundled {p_text(events[STRATA[1]])}", **note)
    label(98, 9, "Post-opening ΔLST at 0–300 m (°C)", **note)
    label(98, 14.5, "Park means ±1 SE", **note)
    label(98, 20, "●  Pure", fontsize=8.7, color=st["eco"])
    label(125, 20, "■  Bundled", fontsize=8.7, color=st["renew"])
    a = fig.add_axes([15 / 180, 1 - 59 / 268, 67 / 180, 31 / 268])
    b = fig.add_axes([111 / 180, 1 - 59 / 268, 64 / 180, 31 / 268])
    for s, color, marker in zip(STRATA, [st["eco"], st["renew"]], ["o", "s"]):
        frame = events[s]
        a.fill_between(EVENTS, frame.ci95_wild_lo.to_numpy(float), frame.ci95_wild_hi.to_numpy(float),
                       color=color, alpha=.16, lw=0)
        a.plot(EVENTS, frame.estimate, color=color, marker=marker, ms=2.9, lw=1.25)
    a.axvline(0, ls="--", color="#53595C", lw=.8)
    a.set_xticks(EVENTS)
    a.set_xlabel("Years from opening (reference −1)", fontsize=8.5)
    north_south = regions["qinling_region"]
    x = np.arange(2)
    for prefix, dx, color, marker in [("pure", -.12, st["eco"], "o"), ("bundled", .12, st["renew"], "s")]:
        for xi, (_, row) in zip(x, north_south.iterrows()):
            value, se = row[f"{prefix}_post_att"], row[f"{prefix}_se_park_cluster"]
            if np.isfinite(value):
                b.plot(xi + dx, value, marker=marker, color=color, ms=5)
                if np.isfinite(se):
                    b.vlines(xi + dx, value - se, value + se, color=color, lw=1.25)
            else:
                b.text(xi + dx, .94, "n/e", ha="center", transform=b.get_xaxis_transform(), fontsize=8)
    b.set_xlim(-.52, 1.52)
    b.set_xticks(x, [f"{name}\n{pct:.0f}% bundled" for name, pct in
                     zip(REGIONS["qinling_region"].values(), north_south.pct_commercial_bundled_gt05)])
    for ax in (a, b):
        ax.axhline(0, lw=.65, color="#798185", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8.2, length=2.5)

    label(3, 77, "(c)  Macro-climate regimes and lived-experience urban archetypes", **title)
    label(3, 84, "Whiskers show ±1 SE for pure parks. Radiance dots average all parks in each group.", **note)
    label(3, 91, "Regime / archetype", fontsize=8.8, fontweight="bold")
    label(62, 91, "Pure ΔLST (°C)", fontsize=8.8, fontweight="bold", color=st["eco"])
    label(124, 91, "Mean ΔVIIRS", fontsize=8.8, fontweight="bold", color=st["renew"])
    label(62, 96, "0–300 m", **note)
    label(124, 96, "0–1 km (nW cm⁻² sr⁻¹)", **note)

    climate = ("climate_heat_regime", "archetype_6")
    hierarchy = ("rail_hierarchy", "urban_morphology")
    regional = pd.concat([regions[g] for g in (*climate, *hierarchy)])
    se = regional.pure_se_park_cluster.fillna(0)
    limits = []
    for values in [pd.concat([regional.pure_post_att - se, regional.pure_post_att + se]), regional.mean_d_viirs_0_1km]:
        lo, hi = min(0., values.min()), max(0., values.max())
        pad = .13 * (hi - lo) if hi > lo else 1.
        limits.append((lo - pad, hi + pad))
    regional_forest(fig, (62, 103, 48, 62), 3, climate, regions, st, limits)

    label(3, 176, "(d)  Urban hierarchy, development setting and resale decomposition", **title)
    label(3, 184, "Park setting", fontsize=8.8, fontweight="bold")
    label(62, 184, "Pure ΔLST (°C)", fontsize=8.8, fontweight="bold", color=st["eco"])
    label(124, 184, "Mean ΔVIIRS", fontsize=8.8, fontweight="bold", color=st["renew"])
    regional_forest(fig, (62, 191, 48, 24), 3, hierarchy, regions, st, limits)

    label(3, 226, "Gelbach (2016) · share of the explained ≤1 km resale coefficient", fontsize=9.2, fontweight="bold")
    for x_mm, name in [(3, "Estimation sample (5 km)"), (92, "Renewal + ΔVIIRS"), (144, "Pure ecology")]:
        label(x_mm, 234, name, fontsize=8.6, fontweight="bold")
    for y, sample, name in zip([240, 246], HOUSING, ["National resale (36 nodes)", "10-city 36-park benchmark"]):
        label(3, y, name, fontsize=8.7)
        for x_mm, val in zip([92, 144], shares[sample]):
            label(x_mm, y, f"{val:.1f}%" if np.isfinite(val) else "n/e", fontsize=8.7)
    label(3, 256, "Pure parks have 0–1 km ΔVIIRS ≤ 0.5. Bundled parks exceed 0.5.", **note)
    label(3, 261, "ΔVIIRS averages the three inner rings. n/e denotes an unavailable estimate.", **note)
    save_pure_vec(fig, out / "FigS6_AllCity_ParkDiD_Regional_Heterogeneity")
if __name__ == "__main__":
    events, rings, regions, shares = load_estimates()
    directory = ROOT / "outputs" / "figures"
    render_fig3(STYLE, rings, shares, directory)
    render_s6(STYLE, events, regions, shares, directory)

# Heat and tenure shift which park amenities Chinese property markets reward

[![Zenodo Preprint Concept DOI](https://img.shields.io/badge/Zenodo%20Preprint-10.5281%2Fzenodo.24814010-1682D4)](https://doi.org/10.5281/zenodo.24814010)
[![Zenodo Software Concept DOI](https://img.shields.io/badge/Zenodo%20Software-10.5281%2Fzenodo.24815145-1F6E5C)](https://doi.org/10.5281/zenodo.24815145)
[![SSRN earlier working paper](https://img.shields.io/badge/SSRN-7780418-214761)](https://ssrn.com/abstract=7780418)
[![License](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-386951)](LICENSE)

**Chenchen Wang · Working paper v3.2.0 · Replication release v1.3.0 · December 2026**  
[ORCID 0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861) · [Zenodo Preprint (Concept DOI)](https://doi.org/10.5281/zenodo.24814010) · [Zenodo Software Archive (Concept DOI)](https://doi.org/10.5281/zenodo.24815145) · [Earlier SSRN Version](https://ssrn.com/abstract=7780418)

In cooler Chinese housing markets, summer surface cooling leads urban park price gradients, whereas in the hottest cities vertical tree canopy takes the lead. Across a roster of 61 cities and metropolitan rail nodes, 1,389 resale records in 56 nodes place a fitted summer surface-temperature threshold at 38.3 °C. Across separate pre-defined thermal terciles, the resale gradient per degree of cooling moves from +4.20% (95% CI +1.18% to +7.31%) to −0.03% (−2.88% to +2.90%), while the canopy gradient rises from +1.13% to +6.22% per standard deviation. In Hangzhou, one standard deviation of 1-m crown cover corresponds to +13.57% in school-free rent (390 estates, 95% CI +7.47% to +20.02%), and across 36 nodes the satellite canopy index corresponds to +5.63% (633 leases). In 113 Beijing industrial land auctions, cooling prices negatively (−16.09% per degree, 95% CI −25.41% to −5.60%). Across 100 municipal park openings (5,400 ring-years, 2017–2025), adjacent summer surface temperature changed by −0.060 °C (city-cluster 95% CI −0.292 to +0.172 °C).

## What is new in v1.3.0 (accompanying Preprint v3.2.0)

1. **Reframed manuscript & full 11-figure publication vector set (`outputs/figures_v3_2/`)**: All five main figures (`Fig1`–`Fig5`) and six supplementary figures (`FigS1`–`FigS6`) are supplied as pure-vector 159.20 mm print-scale PDFs with embedded Times New Roman typography (`0` raster elements, `0` overlapping labels).
2. **Methodological hardening tables (`outputs/tables/hardening/`)**:
   - `table_h1_park_did_calendar_and_cohort.csv`: Park-and-year fixed-effect calendar adjustment for adjacent summer cooling and footprint embeddings (`+0.00205`, `p = 0.729`).
   - `table_h2_pre_vs_post_viirs_stratification.csv`: Side-by-side comparison of post-opening radiance change rules against pre-opening baseline nightlight strata (`52/100` park reclassifications; Jiangnan `−0.887` to `−0.056 °C`; Qinling South `−0.534` to `+0.572 °C`).
   - `table_h3_gelbach_physical_vs_embedding.csv`: Common-sample Gelbach allocations contrasting embedding-inclusive (`41.1%`) against direct physical-only (`15.8%`, national `−0.00310` log points) and thermal-only (`4.8%`) sensor blocks with explicit denominators.
   - `table_h4_distance_support_and_city_concentration.csv`: Unified multi-asset pure-park distance support (`2,176` of `3,025` records; minimum `381.48 m`; zero observations below `300 m`) and single-city residual-dose concentration (`C04` supplying `80.19%` of pooled residual dose and `391/392` rentals).
3. **Executable methodological hygiene guard (`scripts/guard_ee_methodological_hygiene.py`)**: Self-tested checks verifying pre-treatment stratification timing, physical-only sensor reporting, and near-ring distance support disclosure.
4. **Scenario-grid & flow-vs-stock discipline**: Housing-stock park-design scenarios are locked to one matched `0–300 m` exposure grid (`2,000` Monte Carlo draws, zero commercial nightlight weight) and separated explicitly from annual rental service flows.

## Reproduction

Use 64-bit Python 3.11+ and the packages listed in `requirements.txt`. Run the full local reproduction and methodological hygiene self-tests from the repository root:

```sh
python -B scripts/reproduce_all.py
python -B scripts/guard_ee_methodological_hygiene.py --self-test
```

All computations run on bundled de-identified local files with zero external downloads or paid compute.

## Repository layout

| Path | Description |
|---|---|
| `data/` | De-identified 61-node climate/phenology matrix, 100-park registry, 5,400 park–ring–years (2017–2025), housing cohorts (1,836 rows), multi-market hedonics (3,025 records), and pooled control moments |
| `scripts/01_park_event_study_and_regional_did.py` | Event-study DiD, ring decay, and regional heterogeneity estimators |
| `scripts/02_gelbach_and_hedonic_models.py` | Gelbach decomposition and 12 expanded-cohort multi-market hedonic models |
| `scripts/03_render_figures.py` | Reproducible figure renderer for event-study and Gelbach panels |
| `scripts/reproduce_all.py` | End-to-end replication driver verifying 18 headline figures and 108 housing model cells |
| `scripts/guard_ee_methodological_hygiene.py` | Executable methodological hygiene checks and unit self-tests |
| `outputs/tables/` | Core analytical CSV tables reproduced by `reproduce_all.py` |
| `outputs/tables/hardening/` | Four methodological sensitivity and identification-boundary tables (`table_h1`–`table_h4`) |
| `outputs/figures/` | Reproduced vector PDFs (`Fig3`, `FigS6`) updated to 159.20 mm Times New Roman pure-vector standard |
| `outputs/figures_v3_2/` | Complete 11-figure publication vector plate for Working Paper v3.2.0 (`Fig1`–`Fig5`, `FigS1`–`FigS6`) |
| `reference/housing_ledger.json` | Aggregate verification ledger checked after estimation |

## Privacy, declarations and licenses

Only public cities and public municipal parks carry geographic coordinates. Housing records use sequential release IDs, coded fixed effects, and broad distance bands; property names, addresses, contact details, listing URLs, and exact private coordinates are excluded.

- **Funding**: This research received no external funding.
- **Competing interests**: The author declares no competing interests.
- **Licenses**: Code is released under the MIT License; de-identified data, analytical tables, and figures are released under Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE` and `CITATION.cff`.

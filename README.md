# Grey-Green Inflation in Urban Park Valuation

[![Zenodo preprint DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24814011-1682D4)](https://doi.org/10.5281/zenodo.24814011)
[![SSRN earlier working paper](https://img.shields.io/badge/SSRN-7780418-214761)](https://ssrn.com/abstract=7780418)
[![License](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-386951)](LICENSE)

**Chenchen Wang · Working paper 2.9.0 · Replication release 1.0.0 · December 2026**  
[ORCID](https://orcid.org/0009-0005-4884-3861) · [Zenodo Preprint (v2.9.0)](https://doi.org/10.5281/zenodo.24814011) · [Earlier SSRN Version](https://ssrn.com/abstract=7780418)

Across 100 municipal park openings in 61 Chinese cities and metropolitan rail nodes, mean summer surface temperature fell by 0.2641 °C inside park footprints and by 0.0600 °C in the first 300 m. This package estimates how those changes vary with commercial co-development and how the ecological and built-environment components enter nearby rents and resale prices. The 36-park benchmark covers 11 cities. The 62 parks in 50 newly represented nodes form a second comparison. Two additional parks in the original cities appear only in the national sample.

## Reproduction

Use 64-bit Python 3.11 and the package versions in `requirements.txt`. With those packages installed, run the following command from the repository directory.

```sh
python -B scripts/reproduce_all.py
```

`python scripts/reproduce_all.py` is equivalent. A complete run on the reference Windows machine took 36.15 seconds including interpreter startup. It recomputes the bootstrap and permutation distributions, writes seven analytical tables and two vector PDFs, and checks 18 published values and all 108 housing model cells. Hardware, linear algebra libraries and font-cache initialization affect elapsed time. All computations use local files.

## Repository layout and exhibit concordance

| Script | Output under `outputs/` | Manuscript or supplement |
|---|---|---|
| `01_park_event_study_and_regional_did.py` | `tables/park_classification.csv` | Section 4.1 and SI S9. Equal-weight radiance changes, cutoffs and park classifications |
| Same | `tables/event_study.csv`, `tables/ring_decay.csv` | Main Fig. 3a, SI Fig. S6a, Tables S4 and S12A. Cohort-time effects, post-opening park means and inference |
| Same | `tables/regional_heterogeneity.csv`, `tables/park_moderation.csv` | SI Fig. S6b–d and Table S12B. Regional splits, HC3 OLS and city-balanced sensitivity estimates |
| `02_gelbach_and_hedonic_models.py` | `tables/housing_capitalization.csv` | Main Fig. 3b, SI Fig. S6d, Tables S4 and S12C. Short and full coefficients, signed shares, bootstrap intervals and stratified proximity gradients |
| Same | `tables/multimarket_hedonics.csv` | Core expanded-cohort housing specifications underlying Main Tables 1–2 and SI Table S11. Twelve fits report 34 coefficients for cooling, 1-m and 3D canopy, waterways, effective canopy and clean leaf-on windows |
| `03_render_figures.py` | `figures/Fig3_H1_CoProduction_Cooling_and_Gelbach.pdf`, `figures/FigS6_AllCity_ParkDiD_Regional_Heterogeneity.pdf` | Main Fig. 3 and SI Fig. S6, plotted from the fitted tables |
| `reproduce_all.py` | `reproduction_summary.json` | Computed and printed headline values, full-precision housing ledger discrepancies, timings and test status |

`scripts/analysis_common.py` defines fixed-effect designs, random seeds and the benchmark decomposition. `scripts/hedonic_moments.py` implements the expanded-cohort housing models. `reference/housing_ledger.json` contains published aggregate targets read only after fitting. Other exhibits in the complete working paper document earlier cohorts, validation, welfare and accounting analyses.

## Data dictionary

All CSVs use UTF-8. Empty numerical cells denote unavailable measurements, inapplicable fields or unidentified estimates. Distances are in metres, temperature in degrees Celsius and prices in natural logarithms. Identifiers distinguish sampling frames and determine the joins described below.

| File in `data/` | Unit and coverage | Fields and interpretation |
|---|---|---|
| `city61_climate_phenology_air.csv` | 61 design nodes keyed by `city_id` | English city name, public city centre, metro cluster, cohort, climate and hierarchy. `city_summer_lst` is the city mean of its parks’ 2017 outer-ring summer LST and covers Hegang and Fushun. `city_summer_lst_complete_cases` supplies the separate 98-park sensitivity. MAP is annual precipitation in mm, PCI is the Oliver concentration index, and particulate concentrations are in µg/m³. JJA and DJF denote summer and winter. LAI measures leaf loss and leaf-on ratios at 250 m. Clean-air and joint clean leaf-on shares use 3- or 7-day windows. |
| `parks_100_national_registry.csv` | 100 public municipal parks keyed by `park_id` | Opening calendar year, first treated summer, completion-year sensitivity, intervention, nominal and polygon area (ha), footprint source class and public centroid. The remaining fields assign the benchmark, new nodes, Qinling region, climate, archetype, rail hierarchy, development setting and expansion cohort. |
| `park_ring_panel_2017_2025.csv` | 5,400 distinct park–ring–years | Six zones per park per year. `ring_order`, `inner_m` and `outer_m` describe distance bands. `event_time` is year minus first treated summer. Summer LST, valid sampling fraction, Landsat and Sentinel vegetation/water indices, VIIRS radiance and embedding distance from 2017 are measured at the ring level. Embedding changes have support through 2024. |
| `deidentified_park_housing_cohorts.csv` | 1,836 cohort rows within 5 km of a public park | 689 national benchmark rows, 423 ten-city rows matched to all parks, 422 ten-city rows matched to the 36-park benchmark, and 302 Hangzhou panel rows. These counts include repeated ten-city observations across alternative matches. `nearest_park_id` is the clustering unit. Distance indicators distinguish ≤1 km and (1, 1.5] km. `log_price` is a market-specific log level. The two Hangzhou outcomes measure the change in log resale price and the log rent-to-2019-price ratio. Flags identify their eligible subsamples. The models use radiance, height, built cover, metro/CBD access, greenness, temperature and embedding shifts. |
| `deidentified_multimarket_hedonics.csv` | 3,025 observations, 59 represented nodes, 57 with hedonic-eligible prices | `MM_` codes identify rows. Asset, subtype, market and eligibility distinguish the estimation samples. `ln_area` and `ln_viirs` measure log area and log-transformed nightlights. Height and built fraction describe development. Cooling, greenness and embedding change describe ecological supply. The VHR measures are standardized cover, tall-tree cover and canopy height. Water variables distinguish proximity, optical quality and their interaction. Effective canopy, clean leaf-on, particulate, PCI and MAP variables are standardized. |
| `pooled_control_moments.npz` | Aggregate cross-products for 12 multi-market specifications | Preserves the published adjustment for elevation, slope and proximity to narrow waterways at 250 m. For each model, `_sum` contains sums of products involving these controls after fixed-effect removal. `_cross` and `_gram` contain sums of cross-products across spatial clusters for the cluster sandwich covariance. The file contains no row-level or cluster-specific arrays. The estimator constructs the remaining moments from the public housing CSV. |

### Identification and inference

The event study compares each treated ring with its own 1.5–3 km outer ring, using the last summer before treatment as the cohort-time baseline. Event-time aggregation weights cohorts by supported park counts. The ring-decay and regional tables instead average each park’s post-minus-pre change in the ring contrast. The strict co-treatment threshold is ΔVIIRS ≤ 0.50 nW cm⁻² sr⁻¹. Additional splits use the national and north/south medians. Classifications use realized post-opening radiance. Wild intervals use 2,000 park-level Rademacher draws and permutation tests use 5,000 draws.

The housing comparison band is (1.5, 5] km, with a separate (1, 1.5] km indicator. The renewal and ecology blocks decompose the change in the ≤1 km coefficient. Shares can be negative or exceed 100% when blocks offset one another. The 1,000-draw pairs bootstrap resamples sorted nearest-park clusters. Where a draw lacks identifying support, the ledger reports its exclusion. Proximity inference uses a finite-sample cluster correction and a t reference distribution with the number of parks minus one degrees of freedom. Reported percentage premia equal 100 × (exp(β) − 1).

### Privacy

Only cities and public parks have geographic coordinates in these files. Housing records carry sequential release IDs, coded fixed effects, broad distance bands and a public nearest-park identifier. District and spatial-fold codes retain the grouping needed for inference. Housing cohort fixed-effect codes apply within their sampling frame. Property-level names, addresses, contact details, listing links and exact private locations are excluded. The multi-market price eligibility flag retains the distinction between valuation and siting-only records.

## Citation, licenses and lineage

Cite Chenchen Wang and use the software metadata in `CITATION.cff`. Code is released under MIT. Data, analytical tables and figures are released under Creative Commons Attribution 4.0 International. See `LICENSE` for attribution terms. The complete preprint extends the earlier working paper to the 61-node park design. [Earlier working paper](https://ssrn.com/abstract=7780418)

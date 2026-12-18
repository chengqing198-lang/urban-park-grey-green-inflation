# Heat regimes, proxy divergence and spatial support bound urban park valuation in China

Chenchen Wang · Software v1.4.0 · Preprint 3.3.0

[Software collection](https://doi.org/10.5281/zenodo.24815145) · [Preprint collection](https://doi.org/10.5281/zenodo.24814010)

## Reproduce the estimates

Use a Python environment with the versions in requirements.txt. From the extracted repository root run

    python -B scripts/reproduce_all.py

No downloads or credentials are needed once dependencies are installed. The driver rewrites outputs/tables, writes every displayed table to outputs/printed_tables, checks sample sizes and numerical targets, and writes outputs/reproduction_summary.json. Run without Python optimization so assertions are active. A missing cluster column raises KeyError. The analysis never substitutes row numbers. Small floating-point differences between BLAS libraries may occur.

The separate command below draws Figures 2–5 and S1–S6 from these estimates. It requires licensed Times New Roman files times.ttf and timesbd.ttf in the system Windows fonts directory or in a directory specified by FONTDIR. Figure 1 is archived. The base map and spatial overlays are outside the estimation code.

    python -B scripts/figures.py

## Replication matrix

Each row below starts with derived observations unless otherwise indicated. CSV filenames omit their extension. The display_tables script formats estimates after the regressions finish.

| Display | Computation | Output and scope |
|---|---|---|
| 1, S1, Fig. 2b | thermal | thermal, exposure_summary. Refit four separate exposures on 489, 439 and 461 sales. |
| S2 | thermal | contrasts. Full group interactions with city clustering, including within-group gaps and changes. |
| Thermal grid | thermal | threshold. Refit 15 candidates on common sales. The selected candidate is at the lower boundary. |
| 2, S3, Fig. S1 | housing | markets. Area-complete, same rows without area, then expanded resales. |
| 3, S5, Fig. S2 | housing, estates | markets and blocks. Four partially overlapping rental samples and the separate 598 resales. |
| S4, Fig. 2a | estates | original and blocks. Source and within-cohort scaling with real 2 km blocks. |
| S6 | housing | paired. Refit outcome-specific and paired Hangzhou panels. |
| S7a, S7b, Fig. S3 | thermal | land. Commercial and industrial auctions. Common and original specifications use different controls and units. |
| S8, Fig. 3 | supply, proximity | decomposition. Residualized short and full regressions, identical observations within sample. |
| S9, Fig. S4 | parks, supply | calendar and dynamic. Event-time pairs against the preceding summer. |
| S10a, S10b | rings | rings. Footprint, five outcomes and six specifications. |
| S11a, S11b, Fig. 4a | rings, supply | rings and calendar. Adjacent ring, including the 88 paired parks for centered Sentinel-2. |
| S12, Figs. 4b and S6 | parks, supply | switches and splits. Rebuild baseline, 2017 and subsequent light classifications. |
| S13, Fig. S5 | parks | selection. Four steps in three scopes, city scores, lead tests and detectable changes. |
| S14 | parks | events. Counts at each event year for each scope and step. |
| S15 | supply | distance. Observed distances and residual dose concentration. |
| S16, Fig. 5 | sensitivity | calibration, covariance, draws, scenarios. Joint simulation from newly fitted slopes. |
| Regional proximity | supply, proximity | proximity. Withhold estimates with fewer than five clusters, exposed or unexposed observations, or insufficient residual variation. |
| Three- and seven-day interactions | hedonic_moments | windows. Reconstructed from released observations and pooled sufficient statistics for selected controls. |
| Geographic context | archived figure | Fig1.pdf. Includes the independently recalculated 38.33 °C cutoff rounded to one decimal. |

## Input dictionary and limits

- parks_100_national_registry and park_ring_panel_2017_2025 contain park and city identifiers, dates, ring definitions and summer observations. open_year denotes first treated summer. open_calendar_year is the official date year. Each change compares the ring with the 1,500–3,000 m ring before averaging across summers and parks. No untreated comparison cohort enters the calculations.
- deidentified_multimarket_hedonics and attributes join on anon_obs_id. The latter adds coded geography, address eligibility, the verified-source indicator, continuous environmental controls and distance in metres. Missing district codes retain zero indicator rows. The reference label follows the frozen ordering. The strict flag separates precise points or verified addresses from district benchmarks.
- local_cool_post_c measures local surface cooling in degrees Celsius. delta_ae64_eco_z is a signed standardized residual of the embedding shift. vhr1m_cov_pct is the share of mapped crowns in percentage points. s2_ndvi_post is a spectral index. Only the latter is rescaled by each heat group's SD in the thermal regressions. Re-estimating the joint proxy substitutions uses within-cohort SDs throughout.
- Estates, Units and Sales contain coded 2 km blocks, fixed effects, log outcomes and design controls described in design.json. The supplied-column degrees-of-freedom adjustment for the common-control models counts constant missing-value indicators. Estate rent is a mean per square metre. Unit rent is a total. The verified source contributes 389 of the 391 Hangzhou multi-market leases. They cannot serve as independent confirmation.
- deidentified_park_housing_cohorts contains housing outcomes linked to nearest parks, geographic indicators, changes and controls. pooled_control_moments.npz supplies aggregate products for the auxiliary seasonal regressions.
- The four supply assumptions are zero change, the 100-park mean, and baseline and subsequent classifications of the same 36 parks. Each draw shares city shocks across slopes and supply estimates. The random seed is 330140. The paired contrast is high minus low. Annual rent and capital value are separate partial-equilibrium illustrations. Distances below 300 m lack direct price support.
- The driver checks the lease overlap by matching multisets of area and monthly rent per square metre rounded to six decimals. resale_sources reports how area coverage aligns with the price source. Original listings, private coordinates, identity linkage, imagery and feature extraction are outside this release. The secondary 1,566-site distance count is an archived summary from a different park definition. Historical instruments, spatial prediction exercises, quantile bootstraps and older simulations are not outputs of this article. The driver starts with the released derived measurements and does not rebuild the raw imagery.

## Citation and terms

Use CITATION.cff for citation details. Software is licensed under MIT. The supplied data, tables and figures use CC BY 4.0 under the terms in LICENSE. This research received no external funding. The author declares no competing interests.

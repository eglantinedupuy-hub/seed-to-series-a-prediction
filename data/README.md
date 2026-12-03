# Seed → Series A dataset

Built by `prepare_data.py` (project root) from `UpdatedExport_Dealroom0311.xlsx`, which is left untouched.
Rerun any time with `python prepare_data.py` (about 30 seconds). Column meanings and roles are in `data_dictionary.csv`.

## Files

| File | Use | Companies | Series A in 30 months |
|---|---|---|---|
| `dev_2015_2020.csv` | All model building and tuning (Rest of Canada, seeds 2015–2020) | 3,027 | 233 (7.7%) |
| `test_2021_2023_FINAL_ONLY.csv` | Final evaluation only (Rest of Canada, 2021–2023) | 1,365 | 72 (5.3%) |
| `quebec_holdout_FINAL_ONLY.csv` | Final evaluation only (Quebec, 2015–2023) | 706 | 57 (8.1%) |
| `live_contenders_2024_2026.csv` | Live demo, outcome unknown (all regions) | 583 | – |
| `cohort_2015_2023_all.csv` | All labelled rows with `split` and `cv_eval_year` columns | 5,098 | 362 (7.1%) |
| `SeriesA_dataset.xlsx` | Same data for browsing | | |

Do not open the two `_FINAL_ONLY` files until the model and its settings are chosen.

## Validation design

Rolling year-by-year validation inside `dev_2015_2020.csv` (column `cv_eval_year`):

| Fold | Train on seeds | Evaluate on | Companies | Series A |
|---|---|---|---|---|
| 1 | 2015–2017 | 2018 | 527 | 32 |
| 2 | 2015–2018 | 2019 | 570 | 36 |
| 3 | 2015–2019 | 2020 | 573 | 55 |

Choose models and settings on the average across folds, retrain on all of 2015–2020, then evaluate once on the test file and once on the Quebec file. Report test results by year too.

## How the rows were built

- **Source**: `UpdatedExport_Dealroom0311.xlsx` (Transactions export, no round-size minimum).
- **Stage of each round**: the disclosed round type first (SEED → seed; Series A–G and Growth equity → Series A or later). Early VC and Late VC rounds use Dealroom's standardised label when present (seed-type → seed; SERIES … → Series A or later). Blank-label Early VC and Late VC: under \$3M → seed, \$3M+ → Series A or later (\$3M best separates disclosed seed from disclosed Series A amounts, all years pooled); undisclosed amount → stage unknown. Later rounds *disclosed* as seed stay seed whatever their size (seed sizes grew over time, so a size rule would change the label's meaning across years).
- **One row per company**, at its first seed-stage round in the export, any amount. Undisclosed seed amounts (~38%) are filled with the median disclosed seed-stage amount of that year, with `seed_amount_disclosed` = 0. Companies that had already raised a Series A or later are dropped.
- **Label (`label_series_a_30m`)**: a Series A-or-later round (per the rules above) within 30 months of the seed. `label_series_a_24m` is the comparison window; `label_broad_30m` also counts blank Early VC rounds with undisclosed amounts.
- **Company age**: launch month set to January when unknown; a launch date after the seed is treated as launch at the seed date.
- **Quebec**: HQ or founding location in Quebec, from the address, Dealroom's Quebec regions, or the HQ city. Companies with no usable location stay in Rest of Canada.
- **Industries** split into `industry_1`/`industry_2`; **sub-industries** keep the first two.
- **Investor features** come from the seed round only. `inv_prior_deals_24m_*` counts each investor's rounds in this export in the 24 months before the seed (time-safe).

## Removed columns

Leaky (reflect what happened after the seed): total amount raised, growth stage, total rounds number, valuations and past valuations, round valuation, EV multiples, downround/peakround, investors – all rounds, all investors HQ region, VC backed, public lists, unicorn year, all growth analytics (traffic, app downloads, ranks).
Irrelevant or personal: address, coordinates, world locations, custom regions, website, news link, team lists, founder names, SDGs, trade register fields, raw amount/currency.
Yearly employee counts were dropped: 90% empty for the year before the seed.
Outcome columns kept for analysis only are prefixed `post_`; founder gender is kept only as `ethics_*` columns.

## Caveats to discuss in the report

1. **Fewer positives in the downturn years.** Series A rates fall to 3.5–4.5% for 2022–2023 seeds, vs 6–10% before. Likely the funding downturn plus late reporting.
2. **Less reporting buffer for recent seeds.** A December 2023 seed reaches the end of its 30-month window in June 2026, about 5 months before the export. Late-reported Series A rounds may be missing, so test positives may be slightly undercounted relative to training. Report test results by year.
3. **Export filters on current state.** Dealroom excluded companies now classed as "Mature" or tagged "Outside tech".
4. **Current profiles.** Descriptions, industries, tags and founder fields are today's profile, not the profile at seed.
5. **Investor experience is understated for 2015–2016 seeds**, because the export starts in 2015.

"""
prepare_data.py — builds the modelling dataset for the Seed -> Series A project.

Input : UpdatedExport_Dealroom0311.xlsx (Dealroom Transactions export, no round-size minimum; left untouched)
Output: data/  (cohort CSVs per split, live 2024-2026 contenders, data dictionary, Excel copy)

One row = one company, at its FIRST seed-stage round in the export (any amount; see stage rules below).
Label   = raised a Series A or later round within 30 months of that seed round (median seed->A time in this data: 29 months).
Run     : python prepare_data.py
"""
import re, bisect
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "UpdatedExport_Dealroom0311.xlsx"   # no round-size minimum; $100K applied to seeds below
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

COHORT_YEARS = range(2015, 2024)     # seed rounds with a fully observed 30-month window (Dec 2023 + 30 = Jun 2026)
LIVE_YEARS = range(2024, 2027)       # seed rounds whose outcome is not yet known
WINDOW = 30

# ---------------------------------------------------------------- load
df = pd.read_excel(RAW, header=2)    # rows 0-1 are Dealroom's URL + filter description
df = df.rename(columns={"Employees (2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026)": "Employees"})
df = df[df["Dealroom URL"].notna()].copy()
df["company_id"] = df["Dealroom URL"]
df["month_imputed"] = df["Month"].isna().astype(int)   # 15 rounds have a year but no month
df["Month"] = df["Month"].fillna(6)                         # assume mid-year
df["month_idx"] = df["Year"].astype(int) * 12 + df["Month"].astype(int) - 1
df["Round"] = df["Round"].fillna("UNKNOWN")
df["Standardised round label"] = df["Standardised round label"].fillna("")

# ---------------------------------------------------------------- province / region
PROV = [
    ("Quebec", [r"qu[ée]bec"], [r"\bQC\b"]),
    ("Ontario", [r"\bontario\b"], [r"\bON\b"]),
    ("British Columbia", [r"british columbia"], [r"\bBC\b"]),
    ("Alberta", [r"\balberta\b"], [r"\bAB\b"]),
    ("Manitoba", [r"manitoba"], [r"\bMB\b"]),
    ("Saskatchewan", [r"saskatchewan"], [r"\bSK\b"]),
    ("Nova Scotia", [r"nova scotia"], [r"\bNS\b"]),
    ("New Brunswick", [r"new brunswick"], [r"\bNB\b"]),
    ("Newfoundland and Labrador", [r"newfoundland"], [r"\bNL\b"]),
    ("Prince Edward Island", [r"prince edward"], [r"\bPEI?\b"]),
    ("Yukon", [r"yukon"], []), ("Northwest Territories", [r"northwest territories"], []), ("Nunavut", [r"nunavut"], []),
]
QC_REGIONS = ["Montréal (CMM)", "Quebec City Area", "Laval, Québec", "Montérégie", "Outaouais", "Estrie",
              "Chaudiere-Appalaches", "Abitibi-Temiscamingue", "Mauricie", "Saguenay", "Lanaudière", "Laurentides",
              "Capitale-Nationale", "Bas-Saint-Laurent", "Centre-du-Québec", "Côte-Nord", "Gaspésie"]

def prov_from_text(s):
    if not isinstance(s, str):
        return None
    for name, ci, cs in PROV:
        if any(re.search(p, s, re.I) for p in ci) or any(re.search(p, s) for p in cs):
            return name
    return None

df["province"] = df["Address"].map(lambda a: prov_from_text(a) if isinstance(a, str) and "Canada" in a else None)
qc_custom = df["Custom HQ regions"].fillna("").map(lambda s: any(r in s.split(";") for r in QC_REGIONS))
df.loc[df["province"].isna() & qc_custom, "province"] = "Quebec"
# fall back on a city -> province map learned from rows where the province is known
city_map = (df.dropna(subset=["province"]).groupby("HQ city")["province"]
              .agg(lambda x: x.value_counts().index[0]).to_dict())
miss = df["province"].isna() & (df["HQ country"] == "Canada")
df.loc[miss, "province"] = df.loc[miss, "HQ city"].map(city_map)
# companies HQ'd abroad but founded in Canada: use the founding city
found_city = df["Founding location"].fillna("").map(lambda s: s.split(";")[1] if s.startswith("Canada;") and ";" in s else None)
miss = df["province"].isna() & found_city.notna()
df.loc[miss, "province"] = found_city[miss].map(lambda c: city_map.get(c, "Quebec" if c in ("Westmount", "Laval") else None))
# company-level: Quebec if any of its rows says Quebec (HQ or founding), else its most common province
comp_prov = df.groupby("company_id")["province"].agg(
    lambda x: "Quebec" if (x == "Quebec").any() else (x.dropna().value_counts().index[0] if x.notna().any() else "Unknown"))
df["province"] = df["company_id"].map(comp_prov)
df["region_group"] = np.where(df["province"] == "Quebec", "Quebec", "Rest of Canada")

# ---------------------------------------------------------------- round stages
# ---- stage of each round (decided with the project owner, Nov 16) ----
# * disclosed round type is used first: SEED -> seed; SERIES A-G, GROWTH EQUITY VC -> Series A or later
# * EARLY VC / LATE VC rounds use Dealroom's standardised label when it has one
#   (seed-type labels -> seed; SERIES ... labels -> Series A or later)
# * blank-label EARLY VC and LATE VC: amount < $3M -> seed, >= $3M -> Series A or later
#   ($3M best separates disclosed seed rounds from disclosed Series A rounds); undisclosed amount -> unknown
EARLY_VC_THRESHOLD = 3.0   # USD M
LATER_ROUNDS = {"SERIES A", "SERIES B", "SERIES C", "SERIES D", "SERIES E", "SERIES F", "SERIES G", "GROWTH EQUITY VC"}
SEED_LABELS = {"SEED", "PRE-SEED", "MICRO-SEED", "SEED+", "SEED EXTENSION"}
df["amt"] = pd.to_numeric(df["Amount (USD M)"], errors="coerce")

def stage(r):
    rnd, lab = r["Round"], r["Standardised round label"]
    if rnd == "SEED":
        return "seed", "disclosed SEED"
    if rnd in LATER_ROUNDS:
        return "series_a_plus", "disclosed " + rnd
    if rnd in ("EARLY VC", "LATE VC"):
        if lab in SEED_LABELS:
            return "seed", rnd + " labelled " + lab
        if lab.startswith("SERIES"):
            return "series_a_plus", rnd + " labelled " + lab
        if pd.isna(r["amt"]):
            return "unknown", rnd + " blank, amount undisclosed"
        return ("seed", rnd + " blank < $3M") if r["amt"] < EARLY_VC_THRESHOLD else ("series_a_plus", rnd + " blank >= $3M")
    return "other", rnd

df[["stage", "stage_source"]] = df.apply(lambda r: pd.Series(stage(r)), axis=1)
df["is_seed"] = df["stage"].eq("seed")                       # any amount, disclosed or not
df["is_series_a_plus"] = df["stage"].eq("series_a_plus")
# sensitivity label: also count blank Early/Late VC rounds whose stage cannot be determined (undisclosed amount)
df["is_series_a_plus_broad"] = df["is_series_a_plus"] | df["stage"].eq("unknown")
# yearly median of disclosed seed-stage amounts, used to fill undisclosed seed amounts (no outcomes used)
SEED_MEDIAN_BY_YEAR = df[df["is_seed"] & df["amt"].notna()].groupby("Year")["amt"].median().to_dict()

# ---------------------------------------------------------------- investor experience (time-safe)
inv = df[["month_idx", "Investors"]].dropna().copy()
inv["investor"] = inv["Investors"].str.split(";")
inv = inv.explode("investor")
inv["investor"] = inv["investor"].str.strip()
inv_months = inv.groupby("investor")["month_idx"].apply(lambda m: sorted(m)).to_dict()

def prior_deals(name, m, lookback=24):
    ms = inv_months.get(name.strip(), [])
    return bisect.bisect_left(ms, m) - bisect.bisect_left(ms, m - lookback)

# ---------------------------------------------------------------- helpers
def split_list(s, sep=";"):
    if not isinstance(s, str):
        return []
    return [x.strip() for x in s.split(sep) if x.strip() and x.strip().lower() != "n/a"]

def nth(s, i):
    lst = split_list(s)
    return lst[i] if len(lst) > i else None

TYPE_GROUPS = {
    "vc": ["venture_capital"], "angel": ["angel", "angel_fund"], "accelerator": ["accelerator", "incubator"],
    "corporate": ["corporate", "corporate_venture_fund"], "government": ["government", "non-profit", "university",
    "government & non-profit", "sovereign_wealth_fund"], "private_equity": ["private_equity", "family_office", "pension_fund"],
}

def type_counts(s):
    out = {f"n_inv_{g}": 0 for g in TYPE_GROUPS}
    for t in split_list(s):
        parts = t.split(",")
        for g, keys in TYPE_GROUPS.items():
            if any(p in keys for p in parts):
                out[f"n_inv_{g}"] += 1
    return out

def location_counts(s):
    locs = [x.strip() for x in s.split(";")] if isinstance(s, str) else []
    return {"n_inv_canada": sum(l.startswith("Canada") for l in locs),
            "n_inv_usa": sum(l.startswith("United States") for l in locs),
            "n_inv_other_country": sum(bool(l) and l != "n/a" and not l.startswith(("Canada", "United States")) for l in locs)}

# ---------------------------------------------------------------- build one row per company
rows = []
for cid, g in df.sort_values("month_idx").groupby("company_id", sort=False):
    seeds = g[g["is_seed"]]
    if seeds.empty:
        continue
    s = seeds.iloc[0]                                   # first seed in the export
    m = s["month_idx"]
    before = g[g["month_idx"] < m]
    # skip companies already past seed stage (a Series A+ before, or flagged as previous round)
    if before["is_series_a_plus"].any() or str(s["Previous round type"]).startswith("SERIES"):
        continue
    after = g[(g["month_idx"] >= m) & (g.index != s.name)]
    a = after[after["is_series_a_plus"]]
    ab = after[after["is_series_a_plus_broad"]]
    months_to_a = (a["month_idx"].min() - m) if len(a) else np.nan
    months_to_ab = (ab["month_idx"].min() - m) if len(ab) else np.nan
    investors = split_list(s["Investors"])
    leads = split_list(s["Lead investors"])
    exp = [prior_deals(i, m) for i in investors]
    lead_exp = [prior_deals(i, m) for i in leads]
    backgrounds = split_list(s["Founders backgrounds"])
    serial = split_list(s["Is serial founder"])
    genders = split_list(s["Founders genders"])
    seed_year = int(s["Year"])
    launch_year = s["Launch year"] if pd.notna(s["Launch year"]) else np.nan
    launch_month = s["Launch month"] if pd.notna(s["Launch month"]) else 1   # January if month unknown
    seed_idx = seed_year * 12 + int(s["Month"])
    if pd.notna(launch_year) and launch_year * 12 + launch_month > seed_idx:   # launched "after" the seed: data error
        launch_year, launch_month = seed_year, int(s["Month"])                 # -> treat launch as the seed date
    row = {
        # ids
        "company_id": cid, "name": s["Name"],
        # split / analysis-only location
        "province": s["province"], "region_group": s["region_group"], "hq_city": s["HQ city"], "hq_country": s["HQ country"],
        # seed round (known at seed)
        "seed_date": f"{seed_year}-{int(s['Month']):02d}", "seed_year": seed_year, "seed_month": int(s["Month"]),
        "seed_month_imputed": s["month_imputed"], "seed_amount_usd_m": s["amt"] if pd.notna(s["amt"]) else SEED_MEDIAN_BY_YEAR.get(seed_year),
        "seed_amount_disclosed": int(pd.notna(s["amt"])), "seed_round_type": s["Round"], "seed_stage_source": s["stage_source"],
        "seed_std_label": s["Standardised round label"] or "UNLABELLED",
        "previous_round_type": s["Previous round type"] if pd.notna(s["Previous round type"]) else "NONE",
        "months_since_previous_round": s["Months since previous round"],
        "n_rounds_before_seed_in_export": int((~before["Round"].isin(["SPINOUT"])).sum()),
        "n_investors": s["Number of investors"], "has_lead_investor": int(len(leads) > 0),
        **type_counts(s["Investors types"]), **location_counts(s["Investors HQ location"]),
        "inv_prior_deals_24m_max": max(exp) if exp else 0, "inv_prior_deals_24m_mean": float(np.mean(exp)) if exp else 0.0,
        "lead_prior_deals_24m": max(lead_exp) if lead_exp else 0,
        "investors": s["Investors"], "lead_investors": s["Lead investors"],
        # company attributes (current Dealroom profile, assumed stable)
        "tagline": s["Tagline"], "long_description": s["Long description"],
        "industry_1": nth(s["Industries"], 0), "industry_2": nth(s["Industries"], 1),
        "sub_industry_1": nth(s["Sub industries"], 0), "sub_industry_2": nth(s["Sub industries"], 1),
        "client_focus": s["Client focus"], "business_models": s["Business models"], "income_streams": s["Income streams"],
        "technologies": s["Technologies"], "tags": s["Tags"],
        "launch_year": launch_year,
        "company_age_at_seed_months": seed_idx - (launch_year * 12 + launch_month) if pd.notna(launch_year) else np.nan,
        # founder attributes (current profile — verify before using as features)
        "n_founders": len(split_list(s["Founders"])),
        "any_serial_founder": int("yes" in serial) if serial else np.nan,
        "any_technical_founder": int(any("technical" in b for b in backgrounds)) if backgrounds else np.nan,
        "any_business_founder": int(any("business" in b for b in backgrounds)) if backgrounds else np.nan,
        # ethics analysis only — never a feature
        "ethics_n_female_founders": sum(x == "female" for x in genders),
        "ethics_gender_known": int(len(genders) > 0),
        # labels
        "months_to_series_a": months_to_a,
        "label_series_a_30m": int(pd.notna(months_to_a) and months_to_a <= WINDOW),
        "label_series_a_24m": int(pd.notna(months_to_a) and months_to_a <= 24),
        "label_broad_30m": int(pd.notna(months_to_ab) and months_to_ab <= WINDOW),
        # analysis only (reflects what happened later — never a feature)
        "post_first_series_a_round": a.iloc[0]["Round"] if len(a) else None,
        "post_next_round_type_dealroom": s["Next round type"],
        "post_company_status": s["Company status"], "post_closing_year": s["Closing year"],
        "post_is_exited": s["Is exited"], "post_exit_types": s["Exits types"],
    }
    rows.append(row)

co = pd.DataFrame(rows)
for c in ["seed_year", "launch_year", "n_investors"]:
    co[c] = pd.to_numeric(co[c], errors="coerce").astype("Int64")

# ---------------------------------------------------------------- splits
def split(r):
    if r.seed_year in LIVE_YEARS:
        return "live"
    if r.seed_year not in COHORT_YEARS:
        return None
    if r.region_group == "Quebec":
        return "quebec_holdout"
    return "dev" if r.seed_year <= 2020 else "test"

co["split"] = co.apply(split, axis=1)
co = co[co["split"].notna()].sort_values(["split", "seed_date", "name"]).reset_index(drop=True)
# rolling year-by-year validation inside dev: fold k trains on seeds before year k, evaluates on year k
co["cv_eval_year"] = np.where((co["split"] == "dev") & co["seed_year"].isin([2018, 2019, 2020]), co["seed_year"], pd.NA)
# live contenders: keep the label columns only as a provisional check
live_mask = co["split"] == "live"
co.loc[live_mask, "provisional_series_a_so_far"] = co.loc[live_mask, "months_to_series_a"].notna().astype(int)
for c in ["label_series_a_30m", "label_series_a_24m", "label_broad_30m"]:
    co[c] = co[c].astype("Int64")
    co.loc[live_mask, c] = pd.NA

files = {"dev": "dev_2015_2020.csv", "test": "test_2021_2023_FINAL_ONLY.csv",
         "quebec_holdout": "quebec_holdout_FINAL_ONLY.csv", "live": "live_contenders_2024_2026.csv"}
co[co.split != "live"].to_csv(OUT / "cohort_2015_2023_all.csv", index=False)
for k, f in files.items():
    co[co.split == k].to_csv(OUT / f, index=False)

# ---------------------------------------------------------------- data dictionary
ROLES = {
    "id": ["company_id", "name"],
    "split / analysis only (not a feature: Quebec never appears in training)": ["province", "region_group", "hq_city", "hq_country", "split", "cv_eval_year"],
    "feature - seed round": ["seed_date", "seed_year", "seed_month", "seed_month_imputed", "seed_amount_usd_m", "seed_amount_disclosed",
        "previous_round_type", "months_since_previous_round", "n_rounds_before_seed_in_export"],
    "feature - investors at seed": ["n_investors", "has_lead_investor", "n_inv_vc", "n_inv_angel", "n_inv_accelerator", "n_inv_corporate",
        "n_inv_government", "n_inv_private_equity", "n_inv_canada", "n_inv_usa", "n_inv_other_country",
        "inv_prior_deals_24m_max", "inv_prior_deals_24m_mean", "lead_prior_deals_24m", "investors", "lead_investors"],
    "feature - text": ["tagline", "long_description"],
    "feature - company profile (current Dealroom profile, assumed stable)": ["industry_1", "industry_2", "sub_industry_1", "sub_industry_2",
        "client_focus", "business_models", "income_streams", "technologies", "tags", "launch_year", "company_age_at_seed_months"],
    "feature - VERIFY first (founder profile may reflect today, not seed)": ["n_founders", "any_serial_founder", "any_technical_founder", "any_business_founder"],
    "ethics analysis only - never a feature": ["ethics_n_female_founders", "ethics_gender_known"],
    "not a feature - how the seed round was identified (EDA only)": ["seed_std_label", "seed_round_type", "seed_stage_source"],
    "label": ["label_series_a_30m", "label_series_a_24m", "label_broad_30m", "months_to_series_a"],
    "analysis only - happened after seed, never a feature": ["post_first_series_a_round", "post_next_round_type_dealroom",
        "post_company_status", "post_closing_year", "post_is_exited", "post_exit_types", "provisional_series_a_so_far"],
}
DESC = {
    "company_id": "Dealroom company URL (unique key)",
    "seed_std_label": "Dealroom standardised label of the seed round (PRE-SEED, MICRO-SEED, SEED, ...; UNLABELLED if blank)",
    "seed_month_imputed": "1 if Dealroom gave only a year; month set to June",
    "previous_round_type": "Round before this seed (from Dealroom; NONE if blank). Known at seed time",
    "n_rounds_before_seed_in_export": "Rounds >= $100K in the export dated before the seed round",
    "n_inv_vc": "Seed investors whose type includes venture_capital (other n_inv_* columns: same logic per type group)",
    "n_inv_canada": "Seed investors headquartered in Canada (n_inv_usa / n_inv_other_country likewise)",
    "inv_prior_deals_24m_max": "Max, over seed investors, of their rounds in this export in the 24 months before the seed. Understated for 2015-2016 seeds (export starts 2015)",
    "lead_prior_deals_24m": "Same, for the lead investor(s); 0 if no lead recorded",
    "industry_1": "First Dealroom industry (industry_2 = second; ~20% of companies list two)",
    "sub_industry_1": "First Dealroom sub-industry (sub_industry_2 = second; 56% have none)",
    "company_age_at_seed_months": "Seed month minus launch month (January when the launch month is unknown; launch after the seed is treated as launch at the seed date)",
    "seed_amount_usd_m": "Seed amount in USD M; undisclosed amounts filled with the median disclosed seed-stage amount of the same year",
    "seed_amount_disclosed": "1 if Dealroom discloses the seed amount, 0 if filled with the yearly median",
    "seed_stage_source": "Why this round counts as a seed (disclosed SEED, Early/Late VC with a seed label, or blank Early/Late VC under $3M)",
    "region_group": "Quebec if HQ or founding location is in Quebec, else Rest of Canada",
    "label_series_a_30m": "MAIN LABEL. 1 = a Series A-or-later round (disclosed Series A-G or Growth equity; Early/Late VC with a SERIES label; blank Early/Late VC of $3M+) within 30 months of the seed. Empty for live contenders",
    "label_series_a_24m": "Comparison label: same with a 24-month window",
    "label_broad_30m": "Sensitivity label: 30 months, also counting blank Early/Late VC rounds with undisclosed amounts",
    "months_to_series_a": "Months from seed to first Series A+ round (any time); empty if none. Leaks the outcome",
    "provisional_series_a_so_far": "Live contenders only: 1 if a Series A+ round is already recorded",
    "split": "dev 2015-2020 / test 2021-2023 (Rest of Canada); quebec_holdout 2015-2023; live 2024-2026",
    "cv_eval_year": "Rolling validation: for fold year Y (2018, 2019, 2020) train on dev rows with seed_year < Y, evaluate on seed_year == Y",
}
dd = [{"column": c, "role": r, "description": DESC.get(c, "")} for r, cols in ROLES.items() for c in cols]
dd = pd.DataFrame(dd)
missing = set(co.columns) - set(dd["column"])
assert not missing, missing
dd.to_csv(OUT / "data_dictionary.csv", index=False)

# ---------------------------------------------------------------- summary + Excel copy
summ = (co.groupby("split").agg(companies=("company_id", "size"), series_a_30m=("label_series_a_30m", "sum"),
        rate_30m=("label_series_a_30m", "mean"), series_a_24m=("label_series_a_24m", "sum")).reindex(list(files)).reset_index())
summ["file"] = summ["split"].map(files)
summ.to_csv(OUT / "split_summary.csv", index=False)
with pd.ExcelWriter(OUT / "SeriesA_dataset.xlsx") as xw:
    summ.to_excel(xw, sheet_name="summary", index=False)
    dd.to_excel(xw, sheet_name="data_dictionary", index=False)
    for k, f in files.items():
        co[co.split == k].to_excel(xw, sheet_name=f.replace(".csv", "")[:31], index=False)
print(summ.to_string(index=False))

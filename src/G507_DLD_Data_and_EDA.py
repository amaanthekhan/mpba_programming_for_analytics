# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Dubai Property Market-Value & Mortgage Targeting Engine
# ## Part 1 (MPBA G507): data preparation, KPIs and exploratory analysis
#
# **Team:** Amaan (2026H1540064U) · Alex (2026H1540094U) · Sai Kumar (2026H1540025U) · **Instructor:** Dr Barsha Saha
#
# **Data:** Dubai Land Department (DLD) Real Estate Transactions, open data from data.dubai (data.dubai/en/l/470061), downloaded October 2026.
#
# This notebook answers the three descriptive business questions from our proposal:
#
# | # | Question | Method |
# |---|---|---|
# | Q1 | How have price per sqm and volume changed since 2021? | Time-series EDA, YoY growth |
# | Q2 | How large is the off-plan premium, and where? | EDA + Welch t-test |
# | Q3 | Does a listed nearby metro station raise price per sqm? | EDA + Welch t-test, ANOVA |
#
# It also produces the clean tables that the G513 notebook (models) reads.
#
# **Run order:** put the DLD CSV files (or their split parts) in the `data/` folder next to this notebook, then *Run all*.

# %%
import glob, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

DATA_GLOB = os.environ.get("DLD_DATA_GLOB", "data/*.csv")   # every DLD transactions CSV (or split part)
OUT_DIR, FIG_DIR = "output", "figures"
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)

# One palette for every chart
NAVY, AMBER, AMBER_DK, BLUE, GREY = "#0E1A2B", "#E3A548", "#9A5B12", "#3A6EA5", "#8A93A0"
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#CCCCCC", "grid.color": "#E6E6E6",
                                      "axes.titleweight": "bold", "axes.titlesize": 13,
                                      "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png", dpi=160, bbox_inches="tight")

# %% [markdown]
# ## 1. Load
# The raw files hold 47 columns (English and Arabic). We read only the English columns we need, in 200,000-row chunks, so the
# 1.1 GB of CSV fits comfortably in memory. Rows are de-duplicated on `transaction_id`, because the files can overlap.

# %%
USECOLS = ["transaction_id", "instance_date", "trans_group_en", "procedure_name_en", "reg_type_en",
           "property_usage_en", "property_type_en", "property_sub_type_en", "rooms_en", "has_parking",
           "procedure_area", "actual_worth", "area_id", "area_name_en", "project_number", "project_name_en",
           "master_project_en", "building_name_en", "nearest_metro_en", "nearest_mall_en", "nearest_landmark_en",
           "no_of_parties_role_1", "no_of_parties_role_2", "no_of_parties_role_3"]

files = sorted(glob.glob(DATA_GLOB))
assert files, f"No CSV files found for {DATA_GLOB}"
parts = []
for f in files:
    for chunk in pd.read_csv(f, usecols=lambda c: c.lstrip("﻿") in USECOLS, chunksize=200_000,
                             low_memory=False, encoding="utf-8-sig"):
        parts.append(chunk)
raw = pd.concat(parts, ignore_index=True)
raw.columns = [c.lstrip("﻿") for c in raw.columns]
# Numeric columns: strip stray byte-order marks or quotes that some exports leave in the first value
for c in ["procedure_area", "actual_worth", "area_id", "project_number", "has_parking",
          "no_of_parties_role_1", "no_of_parties_role_2", "no_of_parties_role_3"]:
    if raw[c].dtype == object:
        raw[c] = pd.to_numeric(raw[c].astype(str).str.replace('﻿', '').str.strip('"'), errors="coerce")
raw["transaction_id"] = raw["transaction_id"].astype(str).str.replace('﻿', '').str.strip('"')
n_loaded = len(raw)
raw = raw.drop_duplicates("transaction_id")
print(f"Files read: {len(files)}")
print(f"Rows loaded: {n_loaded:,} · after removing duplicate transaction IDs: {len(raw):,}")

# %%
raw["instance_date"] = pd.to_datetime(raw["instance_date"], errors="coerce")
raw["year"] = raw["instance_date"].dt.year
print("Date range:", raw["instance_date"].min().date(), "to", raw["instance_date"].max().date())
print("\nRecord types:\n", raw["trans_group_en"].value_counts().to_string())

# %% [markdown]
# ## 2. Filter
# Each filter has a business reason, and the row count is logged after each step.
#
# * **Purchases only.** Sales: *Sell*, *Sell - Pre registration* (off-plan), *Delayed Sell*, *Sale On Payment Plan*.
#   Mortgages: *Mortgage Registration*, *Delayed Mortgage*, *Mortgage Pre-Registration*. Refinance-type records
#   (*Modify Mortgage*, *Mortgage Transfer*), lease-to-own, development and portfolio deals are excluded.
# * **Residential units and villas** only (no land, offices or whole buildings).

# %%
SALE_PROCS = ["Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"]
MORT_PROCS = ["Mortgage Registration", "Delayed Mortgage", "Mortgage Pre-Registration"]

log = [("Loaded (unique transactions)", len(raw))]
df = raw[raw["procedure_name_en"].isin(SALE_PROCS + MORT_PROCS)].copy();           log.append(("Purchase sales + purchase mortgages", len(df)))
df = df[df["property_usage_en"] == "Residential"];                                 log.append(("Residential", len(df)))
df = df[df["property_type_en"].isin(["Unit", "Villa"])];                           log.append(("Units and villas", len(df)))
df = df[(df["procedure_area"] > 0) & (df["actual_worth"] > 0)];                    log.append(("Positive size and price", len(df)))
df["kind"] = np.where(df["procedure_name_en"].isin(SALE_PROCS), "sale", "mortgage")
df["off_plan"] = (df["reg_type_en"] == "Off-Plan Properties").astype(int)
pd.DataFrame(log, columns=["Step", "Rows"]).style.format({"Rows": "{:,}"})

# %% [markdown]
# ## 3. Clean
# * **Rooms** to a number (Studio = 0); penthouse and odd labels left missing.
# * **Price per sqm** = price ÷ size. Used for KPIs and EDA only, never as a model input (it contains the price).
# * **Impossible values:** sizes under 15 sqm or over 3,000 sqm, prices under AED 100,000.
# * **Outliers:** within each area, sales whose log price per sqm lies outside the IQR fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR).
#   This removes typos and non-market transfers without deleting whole luxury areas.

# %%
room_map = {"Studio": 0, "Single Room": 0, "1 B/R": 1, "2 B/R": 2, "3 B/R": 3, "4 B/R": 4, "5 B/R": 5,
            "6 B/R": 6, "7 B/R": 7, "8 B/R": 8, "9 B/R": 9}
df["rooms"] = df["rooms_en"].map(room_map)
df["ppsqm"] = df["actual_worth"] / df["procedure_area"]
df["has_metro"] = df["nearest_metro_en"].notna().astype(int)

before = len(df)
df = df[df["procedure_area"].between(15, 3000) & (df["actual_worth"] >= 100_000)]
log.append(("Plausible size and price", len(df)))

sales = df[df["kind"] == "sale"].copy()
mortgages = df[df["kind"] == "mortgage"].copy()
q = sales.groupby("area_id")["ppsqm"].transform(lambda s: np.log(s).quantile(0.25))
q3 = sales.groupby("area_id")["ppsqm"].transform(lambda s: np.log(s).quantile(0.75))
iqr = q3 - q
lp = np.log(sales["ppsqm"])
sales = sales[(lp >= q - 1.5 * iqr) & (lp <= q3 + 1.5 * iqr)]
log.append(("Sales after per-area IQR outlier rule", len(sales)))
log.append(("Mortgages (purchase-type)", len(mortgages)))
pd.DataFrame(log, columns=["Step", "Rows"]).style.format({"Rows": "{:,}"})

# %% [markdown]
# ### Missing values: one rule per column

# %%
miss = sales[["rooms", "building_name_en", "project_name_en", "nearest_metro_en", "nearest_mall_en"]].isna().mean()
rules = {"rooms": "Villas and penthouses often have no room label: kept as missing, model uses size instead",
         "building_name_en": "Fall back to project, then area, for comparable sales",
         "project_name_en": "Fall back to area",
         "nearest_metro_en": "Missing = no metro station listed nearby (used as the metro flag)",
         "nearest_mall_en": "Not used in models"}
pd.DataFrame({"Share missing": miss.round(3), "Rule": pd.Series(rules)})

# %% [markdown]
# ## 4. Full-history trend table (all years)
# Used for Q1 and, in G513, for the downturn history and to mark purchase prices to today's market.

# %%
hist = df[df["kind"] == "sale"].copy()
hist["month"] = hist["instance_date"].dt.to_period("M").dt.to_timestamp()
trend = (hist.groupby("month")
             .agg(sales=("transaction_id", "size"), median_ppsqm=("ppsqm", "median"),
                  offplan_share=("off_plan", "mean"))
             .reset_index())
mort_m = (df[df["kind"] == "mortgage"].assign(month=lambda d: d["instance_date"].dt.to_period("M").dt.to_timestamp())
            .groupby("month").size().rename("mortgages"))
trend = trend.merge(mort_m, on="month", how="left").fillna({"mortgages": 0})
trend.to_csv(f"{OUT_DIR}/monthly_trend_all_years.csv", index=False)
yearly = (hist.groupby("year").agg(sales=("transaction_id", "size"), median_ppsqm=("ppsqm", "median"),
                                    offplan_share=("off_plan", "mean"))
          .join(df[df["kind"] == "mortgage"].groupby("year").size().rename("mortgages")))
yearly["mortgages_per_100_sales"] = 100 * yearly["mortgages"] / yearly["sales"]
yearly = yearly[yearly.index >= 2007]
yearly.to_csv(f"{OUT_DIR}/yearly_all_years.csv")
yearly.style.format({"sales": "{:,.0f}", "mortgages": "{:,.0f}", "median_ppsqm": "{:,.0f}",
                     "offplan_share": "{:.0%}", "mortgages_per_100_sales": "{:.1f}"})

# %% [markdown]
# ## 5. Modelling period: 2021 onwards
# Recent enough to describe today's market, long enough to train on, with 2026 kept back as the test year in G513.

# %%
sales21 = sales[sales["year"] >= 2021].copy()
mort21 = mortgages[mortgages["year"] >= 2021].copy()
sales21["month"] = sales21["instance_date"].dt.to_period("M").dt.to_timestamp()
print(f"Sales 2021+: {len(sales21):,} · purchase mortgages 2021+: {len(mort21):,}")
print(f"Areas: {sales21['area_id'].nunique()} · projects: {sales21['project_number'].nunique()}")

sales21.to_parquet(f"{OUT_DIR}/sales_2021_clean.parquet", index=False)
mort21.to_parquet(f"{OUT_DIR}/mortgages_2021_clean.parquet", index=False)
# All purchase mortgages and sales (all years) are kept too, for the sale-to-mortgage matching in G513
df.to_parquet(f"{OUT_DIR}/residential_all_years.parquet", index=False)

# %% [markdown]
# ## 6. KPIs
# Medians, not means: prices are heavily right-skewed, and a few luxury sales pull the mean far above a typical deal.

# %%
def kpis(d):
    return pd.Series({
        "Sales": len(d),
        "Median price (AED)": d["actual_worth"].median(),
        "Median price per sqm (AED)": d["ppsqm"].median(),
        "Off-plan share": d["off_plan"].mean(),
    })
k_year = sales21.groupby("year").apply(kpis)
k_year["YoY growth, median price per sqm"] = k_year["Median price per sqm (AED)"].pct_change()
k_year = k_year.join(mort21.groupby("year").size().rename("Purchase mortgages"))
k_year["Mortgage share"] = k_year["Purchase mortgages"] / (k_year["Purchase mortgages"] + k_year["Sales"])
k_year.to_csv(f"{OUT_DIR}/kpis_by_year.csv")
k_year.style.format({"Sales": "{:,.0f}", "Median price (AED)": "{:,.0f}", "Median price per sqm (AED)": "{:,.0f}",
                     "Off-plan share": "{:.0%}", "YoY growth, median price per sqm": "{:+.1%}",
                     "Purchase mortgages": "{:,.0f}", "Mortgage share": "{:.1%}"})

# %% [markdown]
# ## 7. Q1: How have price per sqm and volume changed since 2021?

# %%
m = sales21.groupby("month").agg(sales=("transaction_id", "size"), median_ppsqm=("ppsqm", "median")).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
axes[0].plot(m["month"], m["median_ppsqm"], color=NAVY, lw=2.2)
axes[0].set_title("Median price per sqm, residential sales")
axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
axes[0].set_ylabel("AED per sqm")
axes[1].bar(m["month"], m["sales"], width=25, color=BLUE)
axes[1].set_title("Residential sales per month")
axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
for a in axes: a.set_xlabel("")
fig.tight_layout(); save(fig, "q1_trend"); plt.show()

# %%
top_areas = sales21["area_name_en"].value_counts().head(10).index
area_year = (sales21[sales21["area_name_en"].isin(top_areas)]
             .pivot_table(index="area_name_en", columns="year", values="ppsqm", aggfunc="median"))
area_year = area_year.loc[area_year[area_year.columns.max()].sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(11, 5))
sns.heatmap(area_year, annot=True, fmt=",.0f", cmap="YlOrBr", cbar_kws={"label": "AED per sqm"}, ax=ax)
ax.set_title("Median price per sqm, ten busiest areas"); ax.set_xlabel(""); ax.set_ylabel("")
fig.tight_layout(); save(fig, "q1_area_heatmap"); plt.show()

# %%
first, last = 2021, int(sales21.loc[sales21["year"] < sales21["year"].max(), "year"].max())
g = area_year[[first, last]].dropna()
g["growth"] = g[last] / g[first] - 1
print(f"Median price per sqm growth {first}→{last}, ten busiest areas:")
print(g["growth"].sort_values(ascending=False).map("{:+.0%}".format).to_string())
area_year.to_csv(f"{OUT_DIR}/top_area_ppsqm_by_year.csv")
m.to_csv(f"{OUT_DIR}/monthly_2021.csv", index=False)

# %% [markdown]
# ## 8. Q2: How large is the off-plan premium, and where?
# Off-plan homes are bought before completion. We compare price per sqm of off-plan and ready sales. Because the mix differs
# (off-plan is mostly new apartments in growth areas), we compare **within the same area** as well as overall.
#
# **Test:** Welch two-sample t-test on log price per sqm (unequal variances), H0: no difference in mean log price per sqm.

# %%
recent = sales21[sales21["year"] >= last - 1]          # the last two full years, so prices are comparable
op, rd = np.log(recent.loc[recent.off_plan == 1, "ppsqm"]), np.log(recent.loc[recent.off_plan == 0, "ppsqm"])
t, p = stats.ttest_ind(op, rd, equal_var=False)
overall_prem = np.exp(op.mean() - rd.mean()) - 1
print(f"Off-plan vs ready, {last-1}–{last}: geometric-mean premium {overall_prem:+.1%} · Welch t = {t:.1f}, p = {p:.2g}")

within = (recent.groupby(["area_name_en", "off_plan"])["ppsqm"].agg(["median", "size"]).unstack())
within = within[(within[("size", 0)] >= 100) & (within[("size", 1)] >= 100)]
within["premium"] = within[("median", 1)] / within[("median", 0)] - 1
within = within.sort_values(("size", 1), ascending=False).head(15)
print(f"Areas with 100+ sales of each kind: median within-area premium {within['premium'].median():+.1%}")

fig, ax = plt.subplots(figsize=(10, 5.5))
w = within["premium"].sort_values()
ax.barh(w.index, w.values * 100, color=[AMBER if v >= 0 else BLUE for v in w.values])
ax.axvline(0, color=NAVY, lw=1)
ax.set_title(f"Off-plan premium over ready homes, same area ({last-1}–{last})")
ax.set_xlabel("Off-plan median price per sqm vs ready (%)")
fig.tight_layout(); save(fig, "q2_offplan_premium"); plt.show()
within["premium"].to_csv(f"{OUT_DIR}/offplan_premium_by_area.csv")

# %% [markdown]
# ## 9. Q3: Does a listed nearby metro station raise price per sqm?
# DLD lists the nearest metro station for a transaction only when one is close by; a blank means none is listed.
# Again we compare overall and **within the same area**, since metro lines run through older, central districts.

# %%
mt, nm = np.log(recent.loc[recent.has_metro == 1, "ppsqm"]), np.log(recent.loc[recent.has_metro == 0, "ppsqm"])
t2, p2 = stats.ttest_ind(mt, nm, equal_var=False)
metro_prem = np.exp(mt.mean() - nm.mean()) - 1
print(f"Metro listed vs not: geometric-mean premium {metro_prem:+.1%} · Welch t = {t2:.1f}, p = {p2:.2g}")

wm = recent.groupby(["area_name_en", "has_metro"])["ppsqm"].agg(["median", "size"]).unstack()
wm = wm[(wm[("size", 0)] >= 50) & (wm[("size", 1)] >= 50)]
wm["premium"] = wm[("median", 1)] / wm[("median", 0)] - 1
print(f"Areas with 50+ sales both with and without a listed metro: {len(wm)}; "
      f"median within-area premium {wm['premium'].median():+.1%}" if len(wm) else "Too few mixed areas for a within-area test")

# %% [markdown]
# **Q3, like for like.** Off-plan homes sell higher per sqm and are less often listed near a metro station, so the overall
# gap mixes two different groups. We repeat the Welch test separately for ready and off-plan homes (a Simpson's-paradox check).

# %%
rows = []
for status, grp in recent.groupby("off_plan"):
    a, b = np.log(grp.loc[grp.has_metro == 1, "ppsqm"]), np.log(grp.loc[grp.has_metro == 0, "ppsqm"])
    t_s, p_s = stats.ttest_ind(a, b, equal_var=False)
    w = grp.groupby(["area_name_en", "has_metro"])["ppsqm"].agg(["median", "size"]).unstack()
    w = w[(w[("size", 0)] >= 50) & (w[("size", 1)] >= 50)]
    rows.append({"Homes": "Off-plan" if status == 1 else "Ready", "Sales": len(grp), "Metro listed": grp["has_metro"].mean(),
                 "Premium near metro": np.exp(a.mean() - b.mean()) - 1, "Welch t": t_s, "p": p_s,
                 "Areas compared": len(w), "Median within-area premium": (w[("median", 1)] / w[("median", 0)] - 1).median()})
metro_split = pd.DataFrame(rows).set_index("Homes")
metro_split.to_csv(f"{OUT_DIR}/q3_metro_by_status.csv")
metro_split.style.format({"Sales": "{:,}", "Metro listed": "{:.0%}", "Premium near metro": "{:+.1%}", "Welch t": "{:.1f}",
                          "p": "{:.2g}", "Median within-area premium": "{:+.1%}"})

# %%
# One-way ANOVA: does price per sqm differ by number of bedrooms? (log scale)
groups = [np.log(g["ppsqm"]) for _, g in recent[recent["rooms"].between(0, 4)].groupby("rooms")]
F, pF = stats.f_oneway(*groups)
print(f"ANOVA, log price per sqm across studio–4 bed: F = {F:.0f}, p = {pF:.2g}")

fig, ax = plt.subplots(figsize=(8, 4.5))
plot = recent.assign(Metro=recent["has_metro"].map({1: "Metro listed", 0: "No metro listed"}))
sns.boxplot(data=plot, x="Metro", y="ppsqm", showfliers=False, palette=[BLUE, AMBER], ax=ax)
ax.set_title(f"Price per sqm by metro access ({last-1}–{last})"); ax.set_xlabel(""); ax.set_ylabel("AED per sqm")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
fig.tight_layout(); save(fig, "q3_metro"); plt.show()

# %% [markdown]
# ## 10. The market's financing mix (feeds G513)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
y = yearly.loc[2010:]
axes[0].plot(y.index, y["offplan_share"] * 100, color=AMBER_DK, lw=2.4, marker="o")
axes[0].set_title("Off-plan share of residential sales"); axes[0].set_ylabel("%")
axes[1].plot(y.index, y["mortgages_per_100_sales"], color=BLUE, lw=2.4, marker="o")
axes[1].set_title("Purchase mortgages per 100 sales")
fig.tight_layout(); save(fig, "financing_mix"); plt.show()

# %% [markdown]
# ## 11. Summary of findings (full DLD export to 30 Nov 2026)
# * **Q1, trend:** median price per sqm rose from AED 11,336 (2021) to 18,209 (2025), **+61% in four years**, while annual
#   sales almost quadrupled (44.6k → 176.5k clean sales). **2026 is the turn:** price per sqm is up only +1.6% and the
#   11 months to November ran at about 130k sales a year, roughly a quarter below 2025.
# * **Q2, off-plan:** off-plan homes sold at **+33.8%** per sqm over ready homes in 2024–25 (Welch t = 196, p ≈ 0) and +39.7%
#   within the same area. The premium is about *which* homes are off-plan (newer projects, smaller units), not off-plan
#   itself: once the G513 model compares homes in the same building or project, off-plan is about 3% **cheaper**.
# * **Q3, metro:** homes near a listed metro station sold for **−2.2%** per sqm overall (p = 1.9e-71) and −7.8% within the
#   32 areas that have both. Statistically significant, practically small, and the wrong sign for a "metro premium".
#   Like for like, the sign flips: ready homes near a listed station sell **+20.3%** higher per sqm and off-plan homes **+2.0%**.
#   The overall gap is a mix effect (Simpson's paradox): most ready homes have a listed station, and ready homes sell for
#   less per sqm. Inside the same area the premium mostly disappears (off-plan +0.9%, ready −10.2%), so location, not
#   the station itself, drives it; the G513 model, with the building held equal, finds about zero.
# * **Rooms:** price per sqm differs across studio to 4-bed (ANOVA F = 924, p ≈ 0).
# * **Financing:** off-plan rose from 49% of sales (2021) to 73–74% (2025–26). Purchase mortgages per 100 sales fell from
#   22–29 before 2021 to about 16 in 2022–25, so the boom was cash- and payment-plan-funded. In 2026 it is back to 21:
#   as cash buyers slow down, mortgage buyers are a larger share of a smaller market.
#
# The clean tables in `output/` feed the G513 notebook.

# %%
metro_within = wm["premium"] if len(wm) else pd.Series(dtype=float)
summary = pd.DataFrame({
    "Metric": ["Sales 2021+ (clean)", "Purchase mortgages 2021+", f"Off-plan premium {last-1}–{last} (overall)",
               "Off-plan premium, median within area", f"Metro premium {last-1}–{last} (overall)",
               "Off-plan t-test p-value", "Metro t-test p-value"],
    "Value": [f"{len(sales21):,}", f"{len(mort21):,}", f"{overall_prem:+.1%}", f"{within['premium'].median():+.1%}",
              f"{metro_prem:+.1%}", f"{p:.2g}", f"{p2:.2g}"]})
summary.to_csv(f"{OUT_DIR}/g507_summary.csv", index=False)
summary

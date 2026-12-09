# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Dubai Property Market-Value & Mortgage Targeting Engine
# ## Part 2 (MPBA G513): predictive models, downturn stress test and the calculator
#
# **Team:** Amaan (2026H1540064U) · Alex (2026H1540094U) · Sai Kumar (2026H1540025U) · **Instructor:** Dr Barsha Saha
#
# Reads the clean tables produced by the G507 notebook (`output/`).
#
# | # | Question | Method | Evaluated by |
# |---|---|---|---|
# | Q4 | What is a property's market value, and is a deal above market? | Simple → multiple regression (log price), regression tree; logistic regression and decision tree for the flag | RMSE, MAE, MAPE, % within ±10%, range coverage; confusion matrix, precision, recall, ROC-AUC |
# | Q5 | Which segments are mortgage-financed rather than cash? | Logistic regression, decision tree, Naive Bayes | ROC-AUC, precision, recall, lift |
# | Q6 | How do Dubai's areas group into segments? | PCA, then k-means | Elbow, silhouette |
# | Addition | How exposed is each segment if prices fall? | Scenario stress test (CBUAE LTV caps, past falls) | Share of mortgaged homes underwater |
#
# **Validation design:** time split, train on 2021–2025 and test on 2026. Price per sqm is never a model input (it contains the answer).
#
# **Monthly re-anchoring:** the market moves every month. Each test month, every valuation model is shifted by the median error
# it made on the *previous* month's registered sales (DLD publishes them daily, so this information exists when we value).
# This is a walk-forward step: no sale's own price, and no later sale, is ever used.

# %%
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, roc_curve,
                             precision_score, recall_score, f1_score, confusion_matrix, silhouette_score)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 160)
OUT_DIR, FIG_DIR = "output", "figures"
os.makedirs(FIG_DIR, exist_ok=True)
RNG = 42
NAVY, AMBER, AMBER_DK, BLUE, GREY = "#0E1A2B", "#E3A548", "#9A5B12", "#3A6EA5", "#8A93A0"
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#CCCCCC", "grid.color": "#E6E6E6",
                                      "axes.titleweight": "bold", "axes.titlesize": 13, "font.family": "DejaVu Sans"})
def save(fig, name): fig.savefig(f"{FIG_DIR}/{name}.png", dpi=160, bbox_inches="tight")
aed = mtick.FuncFormatter(lambda v, _: f"{v:,.0f}")

# %%
sales = pd.read_parquet(f"{OUT_DIR}/sales_2021_clean.parquet")
allres = pd.read_parquet(f"{OUT_DIR}/residential_all_years.parquet")   # sales + purchase mortgages, all years
TEST_YEAR = int(sales["year"].max())
sales = sales.sort_values("instance_date").reset_index(drop=True)
print(f"Clean sales 2021+: {len(sales):,} · test year {TEST_YEAR}: {(sales.year == TEST_YEAR).sum():,} sales "
      f"(to {sales.instance_date.max().date()})")

# %% [markdown]
# ## 1. Linking each sale to its mortgage
# DLD records a sale and its mortgage as two rows with no unit ID. We match them on **same registration date, same area and
# same size (sqm)**. A sale with a matching purchase mortgage is labelled **financed**. Where exactly one sale and one mortgage
# share the key, the pair gives a loan-to-value ratio: **LTV = mortgage value ÷ sale price**.

# %%
def key(d):
    return (d["instance_date"].dt.strftime("%Y-%m-%d") + "|" + d["area_id"].astype("Int64").astype(str) + "|"
            + d["procedure_area"].round(2).astype(str))

s_all = allres[(allres["kind"] == "sale") & (allres["year"] >= 2021)].copy()
m_all = allres[(allres["kind"] == "mortgage") & (allres["year"] >= 2021)].copy()
s_all["k"], m_all["k"], sales["k"] = key(s_all), key(m_all), key(sales)
m_count, s_count = m_all["k"].value_counts(), s_all["k"].value_counts()

sales["financed"] = sales["k"].map(m_count).fillna(0).gt(0).astype(int)
mort_matched = m_all["k"].isin(s_count.index).mean()
print(f"Purchase mortgages 2021+ that find a same-day sale: {mort_matched:.1%}")
print(f"Clean sales labelled financed: {sales['financed'].mean():.1%}")

uniq = set(m_count[m_count == 1].index) & set(s_count[s_count == 1].index)
pairs = (s_all[s_all["k"].isin(uniq)][["k", "actual_worth"]]
         .merge(m_all[m_all["k"].isin(uniq)][["k", "actual_worth"]], on="k", suffixes=("_sale", "_loan")))
pairs["ltv"] = pairs["actual_worth_loan"] / pairs["actual_worth_sale"]
ltv_map = pairs.set_index("k")["ltv"]
pairs[["ltv"]].to_csv(f"{OUT_DIR}/ltv_pairs.csv", index=False)
sales["ltv"] = sales["k"].map(ltv_map)
print(f"Unique 1-to-1 pairs: {len(pairs):,} · median LTV {pairs.ltv.median():.2f} · "
      f"share at or below 0.85: {(pairs.ltv <= 0.85 + 1e-9).mean():.0%}")
print(f"Share of matched loans above 67.5% LTV (only allowed for a first home): {(pairs.ltv > 0.675).mean():.0%}")

# %%
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.hist(pairs["ltv"].clip(0.25, 1.05), bins=np.arange(0.275, 1.076, 0.05), color=AMBER, edgecolor="white")
for x, lab in [(0.6, "60% investment cap"), (0.8, "80% expat cap"), (0.85, "85% national cap")]:
    ax.axvline(x, color=NAVY, ls="--", lw=1.4); ax.text(x + 0.005, ax.get_ylim()[1] * 0.93, lab, fontsize=10)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("LTV of matched sale-mortgage pairs: the peaks sit on the CBUAE caps")
ax.set_xlabel("Mortgage ÷ sale price"); ax.set_ylabel("Matched pairs")
fig.tight_layout(); save(fig, "ltv_hist"); plt.show()

# %% [markdown]
# ## 2. Features for the market-value model
# * `log_size`, `rooms` (missing → filled by property type, with a flag), `is_villa`, `off_plan`, `has_metro`, `has_parking`
# * `t`: months since January 2021, the market trend
# * `area`: one dummy per area with 30+ training sales (others pooled)
# * `loc_level`: the **comparable-sales price level**, median log price per sqm of earlier sales in the same building
#   (falling back to project, then area). For training rows it is computed **out of fold** (5 folds), so a sale never sees its
#   own price; for 2026 it uses training sales only. This is how valuers price a home: from what similar homes nearby sold for.

# %%
sales["y"] = np.log(sales["actual_worth"])
sales["log_size"] = np.log(sales["procedure_area"])
sales["is_villa"] = (sales["property_type_en"] == "Villa").astype(int)
sales["rooms_missing"] = sales["rooms"].isna().astype(int)
sales["rooms_f"] = sales["rooms"].fillna(sales.groupby("is_villa")["rooms"].transform("median")).fillna(2)
sales["has_parking"] = sales["has_parking"].fillna(0).astype(int)
sales["t"] = (sales["instance_date"].dt.year - 2021) * 12 + sales["instance_date"].dt.month - 1
sales["lppsqm"] = np.log(sales["ppsqm"])
sales["bld"] = sales["building_name_en"].fillna("").str.upper().str.strip()
sales["prj"] = sales["project_number"]
sales["qtr"] = sales["instance_date"].dt.to_period("Q")

train_mask = sales["year"] < TEST_YEAR
train, test = sales[train_mask].copy(), sales[~train_mask].copy()
print(f"Train 2021–{TEST_YEAR-1}: {len(train):,} · Test {TEST_YEAR}: {len(test):,}")

def level_tables(ref):
    """Median log price per sqm, de-trended to Jan 2021 money, at building / project / area level."""
    r = ref.assign(adj=ref["lppsqm"] - TREND_SLOPE * ref["t"])
    out = {}
    for lvl, col, mn in [("bld", "bld", 5), ("prj", "prj", 5), ("area", "area_id", 1)]:
        g = r[r[col].notna() & (r[col] != "")].groupby(col)["adj"].agg(["median", "size"])
        out[lvl] = (col, g.loc[g["size"] >= mn, "median"])
    return out

def apply_levels(target, tables, fallback):
    lvl = pd.Series(np.nan, index=target.index)
    for name in ["bld", "prj", "area"]:
        col, tab = tables[name]
        lvl = lvl.fillna(target[col].map(tab))
    return lvl.fillna(fallback)

# market-wide monthly drift, estimated on training data only, so levels from different months are comparable
TREND_SLOPE = np.polyfit(train["t"], train["lppsqm"], 1)[0]
print(f"Training-period price trend: {np.expm1(TREND_SLOPE*12):+.1%} per year")

train["loc_level"] = np.nan
for tr_idx, va_idx in KFold(5, shuffle=True, random_state=RNG).split(train):
    tabs = level_tables(train.iloc[tr_idx])
    train.iloc[va_idx, train.columns.get_loc("loc_level")] = apply_levels(
        train.iloc[va_idx], tabs, train.iloc[tr_idx]["lppsqm"].median()).values
TABS_FULL = level_tables(train)
test["loc_level"] = apply_levels(test, TABS_FULL, train["lppsqm"].median())

area_counts = train["area_id"].value_counts()
KEEP_AREAS = area_counts[area_counts >= 30].index
NUM = ["log_size", "rooms_f", "rooms_missing", "is_villa", "off_plan", "has_metro", "has_parking", "t", "loc_level"]

def design(d, with_area=True):
    X = d[NUM].astype(float).copy()
    if with_area:
        a = d["area_id"].where(d["area_id"].isin(KEEP_AREAS), -1).astype(int).astype(str)
        dummies = pd.get_dummies(a, prefix="area", dtype=float)
        cols = [f"area_{x}" for x in sorted(KEEP_AREAS.astype(int).astype(str))]
        X = pd.concat([X, dummies.reindex(columns=cols, fill_value=0.0)], axis=1)
    return X

Xtr, Xte = design(train), design(test)
ytr, yte = train["y"].values, test["y"].values
print("Design matrix:", Xtr.shape)

# %% [markdown]
# ## 3. Q4: Market value. Baseline, multiple regression, regression tree
# Metrics are computed in AED on the 2026 test year. `% within ±10%` is the usual way automated valuation models are judged.

# %%
def reg_metrics(name, y_log, p_log):
    a, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(a - p) / a
    return {"Model": name, "RMSE (AED)": np.sqrt(mean_squared_error(a, p)), "MAE (AED)": mean_absolute_error(a, p),
            "MAPE": ape.mean(), "Median APE": np.median(ape), "Within ±10%": (ape <= 0.10).mean(),
            "R² (log price)": r2_score(y_log, p_log)}

def reanchor(d_hist, r_hist, d_new, p_new):
    """Walk-forward re-anchoring. Shift each prediction in d_new by the median error (actual − predicted, log scale)
    of the PREVIOUS calendar month in the history (d_hist, r_hist). Returns the shifted predictions and the offsets."""
    prev = pd.Series(r_hist).groupby(np.asarray(d_hist["t"])).median()
    off = d_new["t"].map(lambda m: prev.get(m - 1, 0.0)).values
    return p_new + off, off

def evaluate(name, p_train, p_test):
    """Re-anchor a model's 2026 predictions with the previous month's errors, then score it."""
    hist = pd.concat([train[["t"]], test[["t"]]])
    p_ra, _ = reanchor(hist, np.r_[ytr - p_train, yte - p_test], test, p_test)
    results.append(reg_metrics(name, yte, p_ra))
    return p_ra

results = []
# Baseline: simple linear regression, log price on log size
base = LinearRegression().fit(train[["log_size"]], ytr)
evaluate("Simple regression (size only)", base.predict(train[["log_size"]]), base.predict(test[["log_size"]]))
print(f"Baseline elasticity: a 10% bigger home costs {np.expm1(base.coef_[0]*np.log(1.1)):+.1%}")

# Multiple regression: first WITHOUT re-anchoring (the 2021–25 trend simply extrapolated), then with it
mlr = LinearRegression().fit(Xtr, ytr)
p_mlr_raw = mlr.predict(Xte)
results.append(reg_metrics("Multiple regression, trend extrapolated", yte, p_mlr_raw))
print(f"Trend extrapolated: median error on 2026 = {np.median(yte - p_mlr_raw):+.1%} (log points; negative = over-valued)")
p_mlr = evaluate("Multiple regression", mlr.predict(Xtr), p_mlr_raw)
print(f"Re-anchored monthly: median error on 2026 = {np.median(yte - p_mlr):+.1%}")

# Regression tree (limited depth so it stays readable and does not overfit)
tree = DecisionTreeRegressor(max_depth=10, min_samples_leaf=50, random_state=RNG).fit(design(train, False), ytr)
evaluate("Regression tree (depth 10)", tree.predict(design(train, False)), tree.predict(design(test, False)))

# Benchmark beyond the syllabus: gradient boosting, to see how much accuracy the linear model leaves on the table
hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=RNG).fit(design(train, False), ytr)
evaluate("Benchmark: gradient boosting", hgb.predict(design(train, False)), hgb.predict(design(test, False)))

res = pd.DataFrame(results).set_index("Model")
res.style.format({"RMSE (AED)": "{:,.0f}", "MAE (AED)": "{:,.0f}", "MAPE": "{:.1%}", "Median APE": "{:.1%}",
                  "Within ±10%": "{:.1%}", "R² (log price)": "{:.3f}"})

# %% [markdown]
# ### Inference: which features matter, and by how much? (statsmodels OLS on a 100,000-sale random sample)
# For a dummy, `exp(b) − 1` is the % premium holding everything else fixed. For `log_size`, `b` is an elasticity.

# %%
smp = train.sample(min(100_000, len(train)), random_state=RNG)
ols = sm.OLS(smp["y"], sm.add_constant(smp[NUM].astype(float))).fit(cov_type="HC1")
coef = pd.DataFrame({"coef": ols.params, "p-value": ols.pvalues})
coef["effect"] = np.where(coef.index.isin(["log_size", "loc_level"]), "elasticity",
                          np.where(coef.index == "t", "% per month", "% premium"))
coef["effect size"] = np.where(coef["effect"] == "elasticity", coef["coef"], np.expm1(coef["coef"]))
print(f"Adjusted R² (sample, no area dummies): {ols.rsquared_adj:.3f}")
coef.drop("const").style.format({"coef": "{:.4f}", "p-value": "{:.2g}", "effect size": "{:.3f}"})

# %% [markdown]
# **The fitted equation** (OLS above, coefficients rounded). `Level` is the median de-trended log price per sq m of the same
# building (else project, else area) from *other* sales only; `Month` counts months from January 2021. The prediction model
# used for the 2026 test is the same equation plus an effect for each of the 91 areas with 30+ training sales.

# %%
names = {"const": "", "loc_level": "Level", "log_size": "ln(Size)", "rooms_f": "Bedrooms", "rooms_missing": "NoBedroomInfo",
         "is_villa": "Villa", "off_plan": "OffPlan", "has_metro": "Metro", "has_parking": "Parking", "t": "Month"}
order_ = ["const", "loc_level", "log_size", "is_villa", "rooms_f", "has_parking", "t", "off_plan", "has_metro", "rooms_missing"]
terms = [f"{ols.params['const']:.2f}"] + [f"{'+' if ols.params[k] >= 0 else '−'} {abs(ols.params[k]):.{4 if k == 't' else 3}f}·{names[k]}"
                                           for k in order_[1:]]
print("ln(Price) = " + " ".join(terms))

# %% [markdown]
# ### Why is R² so high? A ladder
# R² on **log** price looks impressive because ln(price) = ln(price per sq m) + ln(size): size alone separates a AED 400k studio
# from a AED 40m villa, and the building's price level supplies most of the rest. The ladder adds feature groups one at a time,
# fits each on 2021–2025 and scores it on 2026 (re-anchored monthly, like every model above). The error columns, in AED, are the
# honest yardstick: a high R² still leaves half of homes more than 10% off.

# %%
Xtr_all, Xte_all = design(train), design(test)
area_cols = [c for c in Xtr_all.columns if c.startswith("area_")]
home_cols = [c for c in NUM if c != "loc_level"]
ladder = []
for name, cols in [("Size only", ["log_size"]), ("+ home features (bedrooms, villa, off-plan, metro, parking, month)", home_cols),
                   ("+ area effects", home_cols + area_cols), ("+ building price level (full model)", list(Xtr_all.columns))]:
    m_ = LinearRegression().fit(Xtr_all[cols], ytr)
    p_tr_, p_te_ = m_.predict(Xtr_all[cols]), m_.predict(Xte_all[cols])
    p_ra_, _ = reanchor(pd.concat([train[["t"]], test[["t"]]]), np.r_[ytr - p_tr_, yte - p_te_], test, p_te_)
    met = reg_metrics(name, yte, p_ra_)
    ladder.append({"Model": name, "R² train (log)": r2_score(ytr, p_tr_), "R² 2026 (log)": met["R² (log price)"],
                   "Median error": met["Median APE"], "Within ±10%": met["Within ±10%"]})
ladder = pd.DataFrame(ladder).set_index("Model")
display(ladder.style.format({"R² train (log)": "{:.3f}", "R² 2026 (log)": "{:.3f}", "Median error": "{:.1%}", "Within ±10%": "{:.0%}"}))
ladder.to_csv(f"{OUT_DIR}/q4_r2_ladder.csv")
print(f"Spread of the target: 2026 prices run from AED {np.quantile(np.exp(yte), 0.01):,.0f} (1st pct) "
      f"to AED {np.quantile(np.exp(yte), 0.99):,.0f} (99th pct)")

# %% [markdown]
# ### The 80% market-value range
# We replay the whole procedure one year earlier: fit on 2021–2024 (comparable-sales levels from 2021–2024 only), value 2025
# with the same monthly re-anchoring, and take the 10th and 90th percentiles of those 2025 errors. Applied around each 2026
# prediction this gives an **80% range**: if it is honest, about 80% of 2026 sales land inside it.

# %%
cal_tr, cal = train[train["year"] < TEST_YEAR - 1].copy(), train[train["year"] == TEST_YEAR - 1].copy()
TABS_CAL = level_tables(cal_tr)
cal["loc_level"] = apply_levels(cal, TABS_CAL, cal_tr["lppsqm"].median())   # out of time, like 2026
mlr_cal = LinearRegression().fit(design(cal_tr), cal_tr["y"])
p_cal_tr, p_cal = mlr_cal.predict(design(cal_tr)), mlr_cal.predict(design(cal))
p_cal, _ = reanchor(pd.concat([cal_tr[["t"]], cal[["t"]]]), np.r_[cal_tr["y"].values - p_cal_tr, cal["y"].values - p_cal], cal, p_cal)
resid_cal = cal["y"].values - p_cal
print(f"Calibration year {TEST_YEAR-1}: median error {np.median(resid_cal):+.1%}, within ±10%: "
      f"{(np.abs(1 - np.exp(-resid_cal)) <= 0.10).mean():.0%}")
def comp_source(d, tables):
    """Where the comparable-sales level came from: the same building, else the same project, else only the area."""
    src = pd.Series("Same area only", index=d.index)
    for name, label in [("prj", "Same project"), ("bld", "Same building")]:
        col, tab = tables[name]; src[d[col].isin(tab.index)] = label
    return src

# The range is wider when the comparables are weaker, so we take the 10th/90th percentiles separately by comparable source
cal["src"] = comp_source(cal, TABS_CAL).values
Q_LO, Q_HI = np.quantile(resid_cal, [0.10, 0.90])                       # fallback, all sales
qs = pd.Series(resid_cal, index=cal.index).groupby(cal["src"]).quantile([0.10, 0.90]).unstack()
RANGE_Q = {g: (r[0.1], r[0.9]) for g, r in qs.iterrows() if (cal["src"] == g).sum() >= 200}
test["src"] = comp_source(test, TABS_FULL).values
q_lo = test["src"].map(lambda g: RANGE_Q.get(g, (Q_LO, Q_HI))[0]).values
q_hi = test["src"].map(lambda g: RANGE_Q.get(g, (Q_LO, Q_HI))[1]).values
lo, hi = p_mlr + q_lo, p_mlr + q_hi
coverage = ((yte >= lo) & (yte <= hi)).mean()
range_tab = pd.DataFrame({
    "share of 2026 sales": test["src"].value_counts(normalize=True),
    "range low": {g: np.exp(v[0]) for g, v in RANGE_Q.items()}, "range high": {g: np.exp(v[1]) for g, v in RANGE_Q.items()},
    "2026 coverage": pd.Series((yte >= lo) & (yte <= hi), index=test.index).groupby(test["src"]).mean()})
display(range_tab.style.format({"share of 2026 sales": "{:.0%}", "range low": "× {:.2f}", "range high": "× {:.2f}", "2026 coverage": "{:.0%}"}))
print(f"Overall coverage on {TEST_YEAR}: {coverage:.1%} (target 80%)")
range_tab.to_csv(f"{OUT_DIR}/q4_range_by_source.csv")
res.loc["Multiple regression", "80% range coverage"] = coverage
res.to_csv(f"{OUT_DIR}/q4_model_comparison.csv")
coef.to_csv(f"{OUT_DIR}/q4_ols_coefficients.csv")
pd.DataFrame({"actual": np.exp(yte), "estimate": np.exp(p_mlr)}).sample(min(8000, len(yte)), random_state=RNG).to_csv(f"{OUT_DIR}/q4_test_predictions_sample.csv", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sm_idx = np.random.RandomState(RNG).choice(len(yte), min(6000, len(yte)), replace=False)
axes[0].scatter(np.exp(p_mlr[sm_idx]) / 1e6, np.exp(yte[sm_idx]) / 1e6, s=4, alpha=0.25, color=BLUE)
lim = np.percentile(np.exp(yte) / 1e6, 99)
axes[0].plot([0, lim], [0, lim], color=NAVY, lw=1.5)
axes[0].set_xlim(0, lim); axes[0].set_ylim(0, lim)
axes[0].set_title(f"Estimated vs actual price, {TEST_YEAR} test sales"); axes[0].set_xlabel("Estimate (AED m)"); axes[0].set_ylabel("Actual (AED m)")
err = (np.exp(yte) - np.exp(p_mlr)) / np.exp(yte)
axes[1].hist(np.clip(err, -0.6, 0.6), bins=60, color=AMBER, edgecolor="white")
axes[1].axvspan(-0.10, 0.10, color=NAVY, alpha=0.08)
axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
axes[1].set_title("Error as % of actual price (shaded: within ±10%)"); axes[1].set_xlabel("(actual − estimate) ÷ actual")
fig.tight_layout(); save(fig, "q4_accuracy"); plt.show()

# %% [markdown]
# ### Is the model worse for some kinds of property? (inference on the errors)

# %%
test["ape"] = np.abs(err)
by_kind = test.groupby(np.where(test.off_plan == 1, "Off-plan", "Ready"))["ape"].agg(["mean", "median", "size"])
t_e, p_e = stats.ttest_ind(test.loc[test.off_plan == 1, "ape"], test.loc[test.off_plan == 0, "ape"], equal_var=False)
display(by_kind.style.format({"mean": "{:.1%}", "median": "{:.1%}", "size": "{:,}"}))
print(f"Welch t-test, absolute % error off-plan vs ready: t = {t_e:.1f}, p = {p_e:.2g}")
by_type = test.groupby(np.where(test.is_villa == 1, "Villa", "Apartment")).apply(
    lambda g: pd.Series({"median APE": g["ape"].median(), "within ±10%": (g["ape"] <= 0.10).mean(), "sales": len(g)}))
display(by_type.style.format({"median APE": "{:.1%}", "within ±10%": "{:.0%}", "sales": "{:,.0f}"}))
by_type.to_csv(f"{OUT_DIR}/q4_error_by_type.csv")
print("Villas are much harder: DLD rarely records a building for a villa, so only the area's price level is available.")

# %% [markdown]
# ## 4. Q4: The above-market flag
# A sale is **above market** when its price is above the top of its 80% range. To flag training sales fairly we use
# **out-of-fold** estimates (each sale is priced by a model that never saw it), with the range top taken from those
# out-of-fold errors; 2026 sales use the calibrated range above.
#
# The flag says *which* deals were over-priced. A logistic regression and a decision tree then tell us *what kind* of deals
# tend to be, using only what is known before the price: no price or price-per-sqm inputs.

# %%
oof = np.zeros(len(train))
for tr_idx, va_idx in KFold(5, shuffle=True, random_state=RNG).split(train):
    m_ = LinearRegression().fit(Xtr.iloc[tr_idx], ytr[tr_idx]); oof[va_idx] = m_.predict(Xtr.iloc[va_idx])
Q_HI_OOF = np.quantile(ytr - oof, 0.90)      # top of the 80% range for out-of-fold estimates
train["above"] = (ytr > oof + Q_HI_OOF).astype(int)
test["above"] = (yte > hi).astype(int)
print(f"Flagged above market: train {train.above.mean():.1%} · test {test.above.mean():.1%} (≈10% if calibrated)")

FLAG_X = ["off_plan", "is_villa", "rooms_f", "log_size", "has_metro", "has_parking", "t", "loc_level"]
sc_f = StandardScaler().fit(train[FLAG_X])
logit_f = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc_f.transform(train[FLAG_X]), train["above"])
tree_f = DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, class_weight="balanced", random_state=RNG).fit(train[FLAG_X], train["above"])

def best_threshold(y, prob):
    """Cut-off that maximises F1 on TRAINING predictions (never tuned on the test year)."""
    grid = np.quantile(prob, np.linspace(0.50, 0.995, 100))
    return grid[int(np.argmax([f1_score(y, (prob >= g).astype(int)) for g in grid]))]

def clf_report(name, y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    order = np.argsort(-prob); top = order[: max(1, len(prob) // 10)]
    return {"Model": name, "ROC-AUC": roc_auc_score(y, prob), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "Lift, top 10%": y[top].mean() / y.mean()}

yf = test["above"].values
pf_log = logit_f.predict_proba(sc_f.transform(test[FLAG_X]))[:, 1]
pf_tree = tree_f.predict_proba(test[FLAG_X])[:, 1]
thr_fl = best_threshold(train["above"].values, logit_f.predict_proba(sc_f.transform(train[FLAG_X]))[:, 1])
thr_ft = best_threshold(train["above"].values, tree_f.predict_proba(train[FLAG_X])[:, 1])
flag_res = pd.DataFrame([clf_report("Logistic regression", yf, pf_log, thr_fl),
                         clf_report("Decision tree", yf, pf_tree, thr_ft)]).set_index("Model")
display(flag_res.style.format("{:.3f}"))
print("Confusion matrix, logistic regression (rows = actual, cols = predicted; 0 = not flagged, 1 = flagged):")
print(confusion_matrix(yf, (pf_log >= thr_fl).astype(int)))
flag_res.to_csv(f"{OUT_DIR}/q4_flag_classifiers.csv")
odds = pd.Series(np.exp(logit_f.coef_[0]), index=FLAG_X).sort_values()
print("\nOdds ratio per 1 standard deviation (above 1 = more likely to be above market):")
print(odds.round(2).to_string())

# %% [markdown]
# **Reading this result.** An ROC-AUC near 0.5 means the property's features cannot tell an over-priced deal from a fair one.
# That is expected, and it is a finding: the valuation model has already used every one of these features, so what is left
# over (the gap between price and market value) is, by construction, almost unrelated to them. Over-pricing is a property of
# the *deal* (negotiation, urgency, view, floor, condition), not of the *kind* of home. So the useful tool is the per-deal
# check (the calculator's verdict), not a classifier that predicts which kinds of homes will be over-priced.

# %% [markdown]
# ## 5. Q5: Mortgage vs cash
# Target: `financed` (a same-day purchase mortgage was matched to the sale). Inputs are what a bank's sales team would know:
# price, size, rooms, type, off-plan or ready, metro, area price level and month.
#
# **Imbalance:** most sales are cash, so a model that always says "cash" has high accuracy and no use. We judge with
# **ROC-AUC, precision, recall and lift**, use balanced class weights, and pick each model's cut-off on the training years
# (the one with the best F1), never on the test year.

# %%
print(f"Financed share: train {train.financed.mean():.1%} · test {test.financed.mean():.1%}")
FIN_X = ["y", "log_size", "rooms_f", "rooms_missing", "is_villa", "off_plan", "has_metro", "has_parking", "t", "loc_level"]
sc_m = StandardScaler().fit(train[FIN_X])
logit_m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc_m.transform(train[FIN_X]), train["financed"])
tree_m = DecisionTreeClassifier(max_depth=5, min_samples_leaf=300, class_weight="balanced", random_state=RNG).fit(train[FIN_X], train["financed"])
nb_m = GaussianNB().fit(sc_m.transform(train[FIN_X]), train["financed"])

yfin = test["financed"].values
p_logit = logit_m.predict_proba(sc_m.transform(test[FIN_X]))[:, 1]
p_tree = tree_m.predict_proba(test[FIN_X])[:, 1]
p_nb = nb_m.predict_proba(sc_m.transform(test[FIN_X]))[:, 1]
ytr_fin = train["financed"].values
thr_l = best_threshold(ytr_fin, logit_m.predict_proba(sc_m.transform(train[FIN_X]))[:, 1])
thr_t = best_threshold(ytr_fin, tree_m.predict_proba(train[FIN_X])[:, 1])
thr_n = best_threshold(ytr_fin, nb_m.predict_proba(sc_m.transform(train[FIN_X]))[:, 1])
fin_res = pd.DataFrame([clf_report("Logistic regression", yfin, p_logit, thr_l), clf_report("Decision tree", yfin, p_tree, thr_t),
                        clf_report("Naive Bayes (baseline)", yfin, p_nb, thr_n)]).set_index("Model")
fin_res["Accuracy if always 'cash'"] = 1 - yfin.mean()
display(fin_res.style.format("{:.3f}"))
print("Confusion matrix, logistic regression (0 = cash, 1 = financed):")
print(confusion_matrix(yfin, (p_logit >= thr_l).astype(int)))

# %%
fin_res.to_csv(f"{OUT_DIR}/q5_classifiers.csv")
odds_m = pd.Series(np.exp(logit_m.coef_[0]), index=FIN_X).rename({"y": "log_price"}).sort_values()
odds_m.to_csv(f"{OUT_DIR}/q5_odds_ratios.csv")
print("Odds ratio per 1 standard deviation (above 1 = more likely mortgage-financed):")
print(odds_m.round(2).to_string())
print("\nDecision-tree rules (top 3 levels):")
print(export_text(tree_m, feature_names=[c if c != "y" else "log_price" for c in FIN_X], max_depth=3, decimals=2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, p, c in [("Logistic regression", p_logit, NAVY), ("Decision tree", p_tree, AMBER_DK), ("Naive Bayes", p_nb, BLUE)]:
    fpr, tpr, _ = roc_curve(yfin, p); axes[0].plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(yfin, p):.2f})")
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--"); axes[0].legend(loc="lower right")
axes[0].set_title(f"Mortgage vs cash, ROC on {TEST_YEAR}"); axes[0].set_xlabel("False-positive rate"); axes[0].set_ylabel("True-positive rate")
dec = pd.qcut(pd.Series(p_logit).rank(method="first"), 10, labels=False)
lift = pd.Series(yfin).groupby(dec).mean()[::-1] / yfin.mean()
axes[1].bar(range(1, 11), lift.values, color=[AMBER if i == 0 else BLUE for i in range(10)])
axes[1].axhline(1, color=NAVY, lw=1); axes[1].set_xticks(range(1, 11))
axes[1].set_title("Lift by score decile (1 = highest scores)"); axes[1].set_xlabel("Decile"); axes[1].set_ylabel("Financed rate ÷ average")
fig.tight_layout(); save(fig, "q5_classifier"); plt.show()
lift.rename("lift").to_csv(f"{OUT_DIR}/q5_lift_deciles.csv")

# %% [markdown]
# ## 6. Q6: Area segments (PCA, then k-means)
# One row per area with 200+ sales since 2021. Features describe how each area's market behaves:
# price level, growth, volatility, volume, off-plan share, mortgage share, typical size and villa share.

# %%
last_full = TEST_YEAR - 1
mort_area = m_all.groupby("area_id").size()
grp = sales.groupby("area_id")
_qm = sales.groupby(["area_id", "qtr"])["ppsqm"].agg(["median", "size"])   # volatility only from quarters with 10+ sales
area = pd.DataFrame({
    "area_name": grp["area_name_en"].agg(lambda s: s.mode().iat[0]),
    "sales": grp.size(),
    "median_ppsqm": sales[sales.year == last_full].groupby("area_id")["ppsqm"].median(),
    "growth_cagr": (sales[sales.year == last_full].groupby("area_id")["ppsqm"].median()
                    / sales[sales.year == 2021].groupby("area_id")["ppsqm"].median()) ** (1 / (last_full - 2021)) - 1,
    "volatility": _qm[_qm["size"] >= 10]["median"].groupby("area_id").apply(lambda s: np.log(s).diff().std()),
    "offplan_share": grp["off_plan"].mean(),
    "median_size": grp["procedure_area"].median(),
    "villa_share": grp["is_villa"].mean(),
})
area["mortgage_share"] = mort_area.reindex(area.index).fillna(0) / (mort_area.reindex(area.index).fillna(0) + area["sales"])
area["log_volume"] = np.log(area["sales"])
area = area[area["sales"] >= 200].dropna()
SEG_X = ["median_ppsqm", "growth_cagr", "volatility", "log_volume", "offplan_share", "mortgage_share", "median_size", "villa_share"]
# log price level and log size; z-scores clipped at ±2.5 so two ultra-prime areas cannot dominate the distances
raw = area[SEG_X].astype(float).copy()
raw["median_ppsqm"], raw["median_size"] = np.log(raw["median_ppsqm"]), np.log(raw["median_size"])
Z = np.clip(StandardScaler().fit_transform(raw), -2.5, 2.5)
pca = PCA().fit(Z)
evr = np.cumsum(pca.explained_variance_ratio_)
n_comp = int(np.searchsorted(evr, 0.80) + 1)
P = PCA(n_comp, random_state=RNG).fit_transform(Z)
print(f"Areas: {len(area)} · components kept: {n_comp} (explain {evr[n_comp-1]:.0%} of the variance)")
load = pd.DataFrame(PCA(n_comp).fit(Z).components_.T, index=SEG_X, columns=[f"PC{i+1}" for i in range(n_comp)])
display(load.round(2))

ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=20, random_state=RNG).fit(P); inertia.append(km.inertia_); sil.append(silhouette_score(P, km.labels_))
# Rule: best silhouette among k = 3–6 where no segment holds more than 80% of all sales (a segment that is
# nearly the whole market is no use for targeting)
def max_share(k):
    lab = KMeans(k, n_init=20, random_state=RNG).fit(P).labels_
    return area.groupby(lab)["sales"].sum().max() / area["sales"].sum()
ok = [k for k in range(3, 7) if max_share(k) <= 0.80]
K = max(ok, key=lambda k: sil[k - 2]) if ok else 3
print("Largest segment's share of sales by k:", {k: f"{max_share(k):.0%}" for k in range(3, 7)})
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(ks), inertia, marker="o", color=NAVY); axes[0].set_title("Elbow: within-cluster sum of squares"); axes[0].set_xlabel("k")
axes[1].plot(list(ks), sil, marker="o", color=AMBER_DK); axes[1].axvline(K, color=GREY, ls="--"); axes[1].set_title("Silhouette score"); axes[1].set_xlabel("k")
fig.tight_layout(); save(fig, "q6_choose_k"); plt.show()
print(f"Chosen k = {K} (silhouette {sil[K-2]:.2f})")
pd.DataFrame({"k": list(ks), "inertia": inertia, "silhouette": sil}).to_csv(f"{OUT_DIR}/q6_k_selection.csv", index=False)

# %%
km = KMeans(K, n_init=50, random_state=RNG).fit(P)
area["segment_id"] = km.labels_
prof = area.groupby("segment_id").agg(areas=("sales", "size"), sales=("sales", "sum"),
                                      median_ppsqm=("median_ppsqm", "median"), growth_cagr=("growth_cagr", "median"),
                                      volatility=("volatility", "median"), offplan_share=("offplan_share", "median"),
                                      mortgage_share=("mortgage_share", "median"), villa_share=("villa_share", "median"),
                                      median_size=("median_size", "median"))
# Plain-English names from each segment's profile (fixed rules, applied in order)
MKT_PPSQM = area["median_ppsqm"].median()
def base_name(r):
    if r.median_ppsqm > 2 * MKT_PPSQM: return "Ultra-prime"
    if r.villa_share > 0.5: return "Villa communities"
    if r.offplan_share < 0.30: return "Established ready areas"
    return "Off-plan apartments"
prof["segment"] = [base_name(prof.loc[i]) for i in prof.index]
op = prof[prof["segment"] == "Off-plan apartments"]
if len(op) > 1:   # split the off-plan apartment segments by growth
    prof.loc[op["growth_cagr"].idxmax(), "segment"] = "Fast-growth off-plan"
    prof.loc[prof["segment"] == "Off-plan apartments", "segment"] = "Core off-plan apartments"
dup = prof["segment"].duplicated(keep=False)
prof.loc[dup, "segment"] = prof.loc[dup, "segment"] + " " + (prof[dup].groupby("segment").cumcount() + 1).astype(str)
area["segment"] = area["segment_id"].map(prof["segment"])
prof = prof.sort_values("median_ppsqm", ascending=False)
display(prof.set_index("segment").style.format({"sales": "{:,}", "median_ppsqm": "{:,.0f}", "growth_cagr": "{:+.1%}",
        "volatility": "{:.3f}", "offplan_share": "{:.0%}", "mortgage_share": "{:.1%}", "villa_share": "{:.0%}", "median_size": "{:.0f}"}))
for s, g in area.sort_values("sales", ascending=False).groupby("segment"):
    print(f"{s}: {', '.join(g['area_name'].head(6))}")

# %%
fig, ax = plt.subplots(figsize=(9, 6))
pal = [NAVY, AMBER, BLUE, AMBER_DK, GREY, "#6B9E78"]
for j, (s, g) in enumerate(area.groupby("segment")):
    idx = area.index.get_indexer(g.index)
    ax.scatter(P[idx, 0], P[idx, 1] if n_comp > 1 else np.zeros(len(idx)), s=np.sqrt(g["sales"]) * 2, alpha=0.75,
               color=pal[j % len(pal)], label=s, edgecolor="white")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Dubai areas in PCA space, coloured by segment (size = sales)")
ax.legend(fontsize=8, loc="best"); fig.tight_layout(); save(fig, "q6_segments"); plt.show()
area.assign(PC1=P[:, 0], PC2=P[:, 1] if n_comp > 1 else 0).to_csv(f"{OUT_DIR}/area_segments.csv")
prof.to_csv(f"{OUT_DIR}/segment_profiles.csv")

# %% [markdown]
# ## 7. Our addition: above-market mortgage deals and the downturn stress test
# **Feature 5:** share of mortgage-financed sales that were above market, by segment.
#
# **Feature 6:** a scenario simulation, not a forecast. For every matched mortgaged purchase we know the price and the loan (LTV).
# 1. **Mark to market:** today's value = purchase price × the change in a **mix-adjusted price index** for the home's
#    segment since the purchase quarter (the median model residual by segment and quarter, so a change in the mix of homes
#    sold does not look like a price change).
# 2. **Shock:** apply −10% (a bad year; Q1 2018 to Q1 2019 was about −9%), −25% (a sharp year; the worst year in 2009 was about −24%) and
#    −40% (a 2009 repeat; −37% nominal 2008–10).
# 3. A loan is **underwater** when the shocked value is below the loan. Loans are held at their original size (no repayment),
#    so this is a worst case.

# %%
both = pd.concat([train, test])
both["segment"] = both["area_id"].map(area["segment"]).fillna("Other areas")
fin = both[both["financed"] == 1]
# Compare mortgage buyers with cash buyers IN THE SAME SEGMENT, so a segment with noisier valuations does not look worse
f5 = both.groupby(["segment", "financed"])["above"].mean().unstack().rename(columns={0: "cash buyers", 1: "mortgage buyers"})
f5["gap (pts)"] = (f5["mortgage buyers"] - f5["cash buyers"]) * 100
f5["mortgaged_sales"] = fin.groupby("segment").size()
f5 = f5[f5["mortgaged_sales"] >= 100].sort_values("mortgage buyers", ascending=False)
print("Feature 5: share of sales priced above market, mortgage vs cash buyers, by segment")
display(f5.style.format({"cash buyers": "{:.1%}", "mortgage buyers": "{:.1%}", "gap (pts)": "{:+.1f}", "mortgaged_sales": "{:,}"}))
ct = pd.crosstab(both["financed"], both["above"])
chi2, p_chi, *_ = stats.chi2_contingency(ct)
print(f"All segments: above market {both.loc[both.financed==1,'above'].mean():.1%} of mortgage buyers vs "
      f"{both.loc[both.financed==0,'above'].mean():.1%} of cash buyers · chi-square = {chi2:,.0f}, p = {p_chi:.2g}")
rd = both[both["off_plan"] == 0]   # mortgages are mostly on ready homes, so compare like with like
print(f"Ready homes only: above market {rd.loc[rd.financed==1,'above'].mean():.1%} of mortgage buyers vs "
      f"{rd.loc[rd.financed==0,'above'].mean():.1%} of cash buyers")
op_ = both[both["off_plan"] == 1]
print(f"Off-plan only:    above market {op_.loc[op_.financed==1,'above'].mean():.1%} of mortgage buyers vs "
      f"{op_.loc[op_.financed==0,'above'].mean():.1%} of cash buyers")

# Mix-adjusted price index by segment and quarter: each sale's log price minus what the model predicts for the same home
# with the time trend switched off. Its median by quarter tracks prices for a constant mix of homes (a hedonic index).
both["base"] = mlr.predict(design(both.assign(t=0)))
both["adj"] = both["y"] - both["base"]
q_counts = both.groupby("qtr").size()
NOW = q_counts.index[-1] if q_counts.iloc[-1] >= 0.6 * q_counts.iloc[-2] else q_counts.index[-2]   # skip a part-quarter
idx_mkt = both.groupby("qtr")["adj"].median()
idx_seg = both.groupby(["segment", "qtr"])["adj"].agg(["median", "size"])
idx_seg = idx_seg[idx_seg["size"] >= 50]["median"]
def idx(seg, q):
    return idx_seg.get((seg, q), idx_mkt.get(q, np.nan))
pairs_s = both[both["ltv"].notna() & both["ltv"].between(0.2, 1.0) & (both["qtr"] <= NOW)].copy()
pairs_s["growth"] = np.exp([idx(sg, NOW) - idx(sg, q) for sg, q in zip(pairs_s["segment"], pairs_s["qtr"])])
pairs_s["loan"] = pairs_s["ltv"] * pairs_s["actual_worth"]
pairs_s["value_now"] = pairs_s["actual_worth"] * pairs_s["growth"]
SHOCKS = [-0.10, -0.25, -0.40]
for s in SHOCKS:
    pairs_s[f"under_{int(-s*100)}"] = (pairs_s["value_now"] * (1 + s) < pairs_s["loan"]).astype(int)
    pairs_s[f"orig_under_{int(-s*100)}"] = (pairs_s["actual_worth"] * (1 + s) < pairs_s["loan"]).astype(int)
cols_now = [f"under_{int(-s*100)}" for s in SHOCKS]
cols_orig = [f"orig_under_{int(-s*100)}" for s in SHOCKS]
print(f"Matched mortgaged purchases in the stress test: {len(pairs_s):,} · prices marked to {NOW}")
print("Share underwater if prices fell from the PURCHASE price (worst case, no gains since):")
print(pairs_s[cols_orig].mean().map("{:.1%}".format).to_string())
print("Share underwater if prices fell from TODAY's marked-to-market value:")
print(pairs_s[cols_now].mean().map("{:.1%}".format).to_string())

# %%
stress_seg = pairs_s.groupby("segment").agg(loans=("loan", "size"), median_ltv=("ltv", "median"),
                                            median_gain=("growth", "median"),
                                            **{c: (c, "mean") for c in cols_now})
stress_seg = stress_seg[stress_seg["loans"] >= 30].sort_values("under_25", ascending=False)
display(stress_seg.style.format({"loans": "{:,}", "median_ltv": "{:.2f}", "median_gain": "{:.2f}×",
                                 **{c: "{:.1%}" for c in cols_now}}))
stress_year = pairs_s.groupby("year").agg(loans=("loan", "size"), median_gain=("growth", "median"), **{c: (c, "mean") for c in cols_now})
display(stress_year.style.format({"loans": "{:,}", "median_gain": "{:.2f}×", **{c: "{:.1%}" for c in cols_now}}))
stress_seg.to_csv(f"{OUT_DIR}/stress_by_segment.csv"); stress_year.to_csv(f"{OUT_DIR}/stress_by_purchase_year.csv")
f5.to_csv(f"{OUT_DIR}/above_market_mortgaged_by_segment.csv")
pd.Series({**{c: pairs_s[c].mean() for c in cols_now + cols_orig}, "loans": len(pairs_s), "now": str(NOW)}).to_csv(f"{OUT_DIR}/stress_overall.csv")

# %% [markdown]
# **Reading Feature 5.** Across all sales, mortgage buyers look more likely to pay above market (13.9% vs 9.2%). But on
# **ready** homes, where most mortgages are, the two groups are the same (14.0% vs 14.1%). The headline gap is a **mix effect**:
# mortgages are concentrated in ready resales, which are harder to value and more often above range. The difference only
# survives for off-plan purchases (13.3% vs 7.7%), where mortgages are rare. So a bank should not assume its borrowers overpay;
# it should check each deal, because when a borrower does overpay, 80% of the price is more than 80% of the market value
# (80% of a price 20% above market is 96% of market value).

# %%
fig, ax = plt.subplots(figsize=(11, 4.8))
sy = stress_year[cols_now] * 100
w = 0.26
for j, (c, col) in enumerate(zip(cols_now, [BLUE, AMBER, NAVY])):
    ax.bar(np.arange(len(sy)) + (j - 1) * w, sy[c], width=w, color=col, label=f"Prices fall {c.split('_')[1]}%")
ax.set_xticks(range(len(sy))); ax.set_xticklabels(sy.index)
ax.set_ylabel("% of mortgaged purchases underwater"); ax.set_xlabel("Year of purchase")
ax.set_title("Who goes underwater if prices fall from today? Recent buyers, because they have the least price gain")
ax.legend(); fig.tight_layout(); save(fig, "stress_by_year"); plt.show()

# %% [markdown]
# ## 8. The calculator
# One function combines every output for a single property.

# %%
seg_exposure = stress_seg[cols_now]
# The calculator values at the latest market level: the re-anchoring offset from the most recent full month of sales
_r_all = pd.Series(np.r_[ytr - mlr.predict(Xtr), yte - p_mlr_raw]).groupby(np.r_[train["t"].values, test["t"].values]).median()
LATEST_OFFSET = _r_all.iloc[-2] if (test["t"] == test["t"].max()).sum() < 0.6 * (test["t"] == test["t"].max() - 1).sum() else _r_all.iloc[-1]
area_lookup = sales.groupby("area_name_en")["area_id"].agg(lambda s: s.mode().iat[0])
area_mort = area["mortgage_share"]

def value_property(area_name, size_sqm, rooms, property_type="Unit", off_plan=False, building=None,
                   has_metro=None, has_parking=True, asking_price=None, when=None):
    a_id = area_lookup.get(area_name)
    if a_id is None:
        raise ValueError(f"Unknown area: {area_name}")
    when = pd.Timestamp(when or sales["instance_date"].max())
    if has_metro is None:
        has_metro = bool(sales.loc[sales.area_id == a_id, "has_metro"].mean() > 0.5)
    row = pd.DataFrame([{
        "log_size": np.log(size_sqm), "rooms_f": rooms if rooms is not None else (4 if property_type == "Villa" else 2),
        "rooms_missing": int(rooms is None), "is_villa": int(property_type == "Villa"), "off_plan": int(off_plan),
        "has_metro": int(has_metro), "has_parking": int(has_parking),
        "t": (when.year - 2021) * 12 + when.month - 1, "area_id": a_id,
        "bld": (building or "").upper().strip(), "prj": np.nan}])
    row["loc_level"] = apply_levels(row, TABS_FULL, train["lppsqm"].median())
    m_t = row["t"].iat[0]
    off = _r_all.get(m_t - 1, LATEST_OFFSET) if m_t <= _r_all.index.max() + 1 else LATEST_OFFSET
    est = mlr.predict(design(row))[0] + off
    ql, qh = RANGE_Q.get(comp_source(row, TABS_FULL).iat[0], (Q_LO, Q_HI))
    out = {"Estimated market value": f"AED {np.exp(est):,.0f}",
           "80% range": f"AED {np.exp(est + ql):,.0f} to {np.exp(est + qh):,.0f}",
           "Comparables used": comp_source(row, TABS_FULL).iat[0]}
    if asking_price:
        lo_, hi_ = np.exp(est + ql), np.exp(est + qh)
        out["Verdict"] = ("Above market" if asking_price > hi_ else "Below market" if asking_price < lo_ else "Within market range")
        out["Asking vs estimate"] = f"{asking_price / np.exp(est) - 1:+.0%}"
    seg = area["segment"].get(a_id, "Other areas")
    out["Area mortgage share"] = f"{area_mort.get(a_id, np.nan):.0%}" if a_id in area_mort.index else "n/a"
    out["Area segment"] = seg
    if seg in seg_exposure.index:
        e = seg_exposure.loc[seg]
        out["Downturn exposure (mortgaged homes underwater at −10/−25/−40%)"] = " / ".join(f"{v:.0%}" for v in e.values)
    return out

# Demo on three real 2026 test sales the model never saw
demo = test.sample(3, random_state=7)
for _, r in demo.iterrows():
    res_ = value_property(r["area_name_en"], r["procedure_area"], None if pd.isna(r["rooms"]) else int(r["rooms"]),
                          r["property_type_en"], bool(r["off_plan"]), r["building_name_en"] if pd.notna(r["building_name_en"]) else None,
                          bool(r["has_metro"]), bool(r["has_parking"]), asking_price=r["actual_worth"], when=r["instance_date"])
    bname = r['building_name_en'] if pd.notna(r['building_name_en']) else "building not recorded"
    print(f"\n{r['area_name_en']} · {bname} · {r['procedure_area']:.0f} sqm · sold {r['instance_date'].date()} "
          f"for AED {r['actual_worth']:,.0f}")
    for k_, v_ in res_.items(): print(f"   {k_}: {v_}")

# %% [markdown]
# ## 9. Summary

# %%
mlr_row = res.loc["Multiple regression"]
summary = pd.DataFrame({"Result": [
    f"{mlr_row['MAPE']:.1%} mean / {mlr_row['Median APE']:.1%} median absolute % error on {TEST_YEAR} (re-anchored monthly)",
    f"{mlr_row['Within ±10%']:.0%} of {TEST_YEAR} sales estimated within ±10%",
    f"{coverage:.0%} of {TEST_YEAR} sales inside the 80% range",
    f"ROC-AUC {flag_res.loc['Logistic regression','ROC-AUC']:.2f} (logistic) for predicting the above-market flag",
    f"ROC-AUC {fin_res.loc['Logistic regression','ROC-AUC']:.2f} (logistic), {fin_res.loc['Decision tree','ROC-AUC']:.2f} (tree), "
    f"{fin_res.loc['Naive Bayes (baseline)','ROC-AUC']:.2f} (Naive Bayes) for mortgage vs cash",
    f"{K} area segments (silhouette {sil[K-2]:.2f})",
    f"{pairs_s['under_25'].mean():.1%} of matched mortgaged purchases underwater at −25% from today; "
    f"{pairs_s['under_40'].mean():.1%} at −40%",
]}, index=["Market value", "Market value", "Market value range", "Above-market flag", "Mortgage vs cash",
           "Segments", "Stress test"])
summary.to_csv(f"{OUT_DIR}/g513_summary.csv")
summary

# %% [markdown]
# ## 10. What we found
# **Q4, market value.** On 119,545 sales in 2026 that no model saw, the multiple regression is within ±10% of the price for
# **47%** of homes (median error 10.7%), against 28% for size alone. A regression tree matches it (47.5%); gradient boosting,
# outside the syllabus, reaches 52%, so the linear model leaves little on the table. Simply extrapolating the 2021–25 boom
# (+11% a year) over-valued 2026 by about 6% because the market went flat; **monthly re-anchoring** with the previous month's
# DLD sales removed that bias (−0.7%). The **80% range** holds 82% of 2026 sales; it is tight when there are sales in the same
# building (× 0.77 to 1.17) and wide when only the area is known.
#
# **What drives price** (OLS): a 10% bigger home costs about 8.6% more; the comparable-sales level of the building carries
# almost one for one (elasticity 1.0). Once that is in, **off-plan is −2.7%** and **metro −0.4%**: the large raw premiums seen
# in the G507 notebook are about location and the kind of project, not the features themselves.
#
# **Above-market flag.** Over-pricing cannot be predicted from the type of home (ROC-AUC 0.56 logistic, 0.60 tree): it is a
# property of the deal, which is why the per-deal check in the calculator is the useful tool.
#
# **Q5, mortgage vs cash.** ROC-AUC 0.94 for all three models. The top 10% of sales by score hold **4.9×** the average share
# of mortgage buyers. Off-plan is the strongest signal (odds × 0.06 per SD: payment plans replace mortgages); villas, bigger
# homes, parking and later dates raise the odds.
#
# **Q6, segments.** Five area segments (silhouette 0.32): core off-plan apartments, fast-growth off-plan, villa communities,
# established ready areas and ultra-prime. Mortgage share is about 13% in the off-plan segments and about 30% in villa and
# ready areas.
#
# **Addition, stress test.** Of 68,888 matched mortgaged purchases, a 25% fall from today's prices would put **one in three**
# underwater, and a 40% fall (a 2008–10 repeat) about two in three, with loans held at full size. Exposure sits with **recent
# buyers** (62% of 2025 buyers underwater at −25%, 0% of 2021 buyers) and with off-plan apartment areas (36–43%), not villa
# communities (7%).
#
# **Limits.** The financed label misses about a third of purchase mortgages (no same-day sale found), so it is a lower bound.
# Loans are held at their original size (no repayment), which overstates exposure for older loans. DLD has no unit ID,
# floor, view or condition, which caps how accurate any valuation from this data can be. Villas are the weak spot
# (27% within ±10% against 50% for apartments): DLD rarely records a building for a villa, so only the area level is known.

# %% [markdown]
# ## 11. Export for the web app
# The web app runs the same multiple regression, comparable-sales tables, 80% ranges, mortgage model and stress results as
# this notebook. This cell writes them to one JSON file. No individual sale leaves the notebook: only coefficients, medians
# and counts.

# %%
import json
r5 = lambda v: None if pd.isna(v) else round(float(v), 5)
r9 = lambda v: round(float(v), 9)          # model coefficients need full precision (t × coef reaches 70×)
bld_tab, area_tab = TABS_FULL["bld"][1], TABS_FULL["area"][1]
bmeta = (train[train["bld"].isin(bld_tab.index)].groupby("bld")
         .agg(name=("building_name_en", lambda s: s.mode().iat[0]), area_id=("area_id", lambda s: s.mode().iat[0]), n=("y", "size")))
buildings = [{"key": k, "name": r["name"], "area": int(r["area_id"]), "n": int(r["n"]), "level": r9(bld_tab[k])}
             for k, r in bmeta.iterrows()]

g_all = sales.groupby("area_id")
last_yr = sales[sales["year"] == TEST_YEAR - 1].groupby("area_id")["ppsqm"].median()
m_cnt = m_all.groupby("area_id").size()
areas = []
for a_id, n in g_all.size().items():
    if n < 20 or a_id not in area_tab.index:
        continue
    mc = m_cnt.get(a_id, 0)
    areas.append({"id": int(a_id), "name": area_lookup.index[area_lookup.values == a_id][0] if (area_lookup.values == a_id).any()
                  else g_all.get_group(a_id)["area_name_en"].mode().iat[0],
                  "sales": int(n), "level": r9(area_tab[a_id]), "dummy": bool(a_id in KEEP_AREAS),
                  "ppsqm_last": r5(last_yr.get(a_id)), "metro": bool(g_all.get_group(a_id)["has_metro"].mean() > 0.5),
                  "mortgage_share": r5(mc / (mc + n)), "growth": r5(area["growth_cagr"].get(a_id)),
                  "segment": area["segment"].get(a_id, "Other areas")})

# Financed rate by score decile on 2026 sales (calibrated reading of the mortgage score)
dec_edges = np.quantile(p_logit, np.linspace(0, 1, 11))
dec_rate = pd.Series(yfin).groupby(np.clip(np.searchsorted(dec_edges, p_logit, side="right") - 1, 0, 9)).mean()

export = {
    "meta": {"title": "Dubai Property Market-Value & Mortgage Targeting Engine", "data_to": str(sales["instance_date"].max().date()),
             "train": f"2021–{TEST_YEAR-1}", "test_year": TEST_YEAR, "n_train": int(len(train)), "n_test": int(len(test)),
             "within10": r5(res.loc["Multiple regression", "Within ±10%"]), "median_ape": r5(res.loc["Multiple regression", "Median APE"]),
             "coverage": r5(coverage),
             "by_type": {k: {"median_ape": r5(r["median APE"]), "within10": r5(r["within ±10%"])} for k, r in by_type.iterrows()}},
    "mlr": {"intercept": r9(mlr.intercept_), "coef": {c: r9(b) for c, b in zip(Xtr.columns, mlr.coef_)}},
    # Valuation months: walk-forward re-anchoring, each month shifted by the previous month's median error (as evaluated)
    "months": [{"label": pd.Timestamp(2021 + t_ // 12, t_ % 12 + 1, 1).strftime("%b %Y"), "t": int(t_),
                "offset": r9(_r_all.get(t_ - 1, LATEST_OFFSET))} for t_ in range(int(test["t"].min()), int(test["t"].max()) + 2)],
    "fallback_level": r9(train["lppsqm"].median()),
    "range": {"fallback": [r9(Q_LO), r9(Q_HI)], **{k: [r9(v[0]), r9(v[1])] for k, v in RANGE_Q.items()}},
    "mortgage_model": {"features": FIN_X, "mean": [r9(v) for v in sc_m.mean_], "scale": [r9(v) for v in sc_m.scale_],
                       "coef": [r9(v) for v in logit_m.coef_[0]], "intercept": r9(logit_m.intercept_[0]),
                       "decile_edges": [r9(v) for v in dec_edges], "decile_rate": [r5(v) for v in dec_rate.reindex(range(10)).values],
                       "base_rate": r5(yfin.mean())},
    "segments": {s: {"areas": int(r["areas"]), "sales": int(r["sales"]), "ppsqm": r5(r["median_ppsqm"]), "growth": r5(r["growth_cagr"]),
                     "offplan": r5(r["offplan_share"]), "mortgage": r5(r["mortgage_share"])} for s, r in prof.set_index("segment").iterrows()},
    "stress_segment": {s: {"loans": int(r["loans"]), **{c: r5(r[c]) for c in cols_now}} for s, r in stress_seg.iterrows()},
    "stress_year": {str(y): {"loans": int(r["loans"]), "gain": r5(r["median_gain"]), **{c: r5(r[c]) for c in cols_now}}
                    for y, r in stress_year.iterrows()},
    "stress_all": {c: r5(pairs_s[c].mean()) for c in cols_now} | {"loans": int(len(pairs_s))},
    "areas": sorted(areas, key=lambda a: a["name"]),
    "buildings": buildings,
}
# Test vectors: what the app must return for five real 2026 sales, each valued in its own month
chk = test.sample(5, random_state=11).copy()
chk["loc_level"] = apply_levels(chk.assign(prj=np.nan), TABS_FULL, train["lppsqm"].median())
est_chk = mlr.predict(design(chk)) + chk["t"].map(lambda t_: _r_all.get(t_ - 1, LATEST_OFFSET)).values
src_chk = comp_source(chk.assign(prj=np.nan), TABS_FULL)
p_chk = logit_m.predict_proba(sc_m.transform(chk.assign(y=chk["y"])[FIN_X]))[:, 1]
export["checks"] = [{"area": int(r["area_id"]), "bld": r["bld"], "t": int(r["t"]), "size": r5(r["procedure_area"]), "rooms_f": r5(r["rooms_f"]),
                     "rooms_missing": int(r["rooms_missing"]), "villa": int(r["is_villa"]), "off_plan": int(r["off_plan"]),
                     "metro": int(r["has_metro"]), "parking": int(r["has_parking"]), "price": r5(r["actual_worth"]),
                     "expect_value": r5(np.exp(e)), "expect_source": s_, "expect_score": r5(pp)}
                    for (_, r), e, s_, pp in zip(chk.iterrows(), est_chk, src_chk, p_chk)]
with open(f"{OUT_DIR}/webapp_model.json", "w") as fh:
    json.dump(export, fh, separators=(",", ":"), ensure_ascii=False)
print(f"Web-app model written: {len(areas)} areas, {len(buildings):,} buildings, "
      f"{os.path.getsize(f'{OUT_DIR}/webapp_model.json') / 1e6:.2f} MB")

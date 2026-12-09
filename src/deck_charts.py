"""Deck-styled charts drawn from the notebook result tables in output/. Run after both notebooks."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

O, F = "output", "deck_figs"
import os; os.makedirs(F, exist_ok=True)
NAVY, IVORY, AMBER, AMBER_DK, BLUE, INK, MUTED, GRID = "#0E1A2B", "#F5F2EA", "#E3A548", "#9A5B12", "#3A6EA5", "#0E1A2B", "#3D4757", "#E2DCCD"
DGRID, DMUTED, DTEXT = "#34465F", "#B9C4D0", "#F5F2EA"
plt.rcParams.update({"font.family": "Inter", "font.size": 26, "axes.spines.top": False, "axes.spines.right": False})

def fig(w, h): return plt.figure(figsize=(w / 72, h / 72), dpi=72)
def style(ax, dark=False):
    g, m = (DGRID, DMUTED) if dark else (GRID, MUTED)
    ax.tick_params(colors=m, labelsize=26, length=0, pad=10)
    for s in ["left", "bottom"]: ax.spines[s].set_color(g); ax.spines[s].set_linewidth(1.5)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=g, linewidth=1.2); ax.set_axisbelow(True)
    ax.yaxis.label.set_color(m); ax.xaxis.label.set_color(m)
def out(f, name): f.savefig(f"{F}/{name}.png", dpi=144, transparent=True); plt.close(f)
k = FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v else "0")
comma = FuncFormatter(lambda v, _: f"{v:,.0f}")

# 1. Monthly price per sqm and volume, 2021+
m = pd.read_csv(f"{O}/monthly_2021.csv", parse_dates=["month"])
if m["sales"].iloc[-1] < 0.5 * m["sales"].iloc[-2]: m = m.iloc[:-1]      # drop a part-month at the end
f = fig(800, 460); ax = f.add_axes([0.14, 0.14, 0.83, 0.8])
ax.plot(m["month"], m["median_ppsqm"], color=NAVY, lw=3.5); style(ax); ax.yaxis.set_major_formatter(comma)
out(f, "price_trend")
f = fig(800, 460); ax = f.add_axes([0.14, 0.14, 0.83, 0.8])
ax.bar(m["month"], m["sales"], width=24, color=BLUE); style(ax); ax.yaxis.set_major_formatter(comma)
out(f, "volume_trend")

# 2. Off-plan premium by area (within area)
p = pd.read_csv(f"{O}/offplan_premium_by_area.csv", index_col=0).iloc[:, 0].sort_values()
p.index = [i.replace("Hadaeq Sheikh Mohammed Bin Rashid", "Hadaeq Sheikh MBR") for i in p.index]
f = fig(635, 540); ax = f.add_axes([0.5, 0.14, 0.47, 0.84])
ax.barh(p.index, p.values * 100, color=[AMBER if v >= 0 else BLUE for v in p.values], height=0.65)
ax.axvline(0, color=NAVY, lw=1.2); style(ax); ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(False)
ax.tick_params(axis="y", labelsize=22); ax.set_xlabel("Off-plan vs ready (%)", fontsize=22); out(f, "offplan_premium")

# 3. Financing mix, all years
y = pd.read_csv(f"{O}/yearly_all_years.csv", index_col=0).loc[2010:]
for col, name, color, fmt in [("offplan_share", "offplan_share", AMBER_DK, lambda v: v * 100),
                              ("mortgages_per_100_sales", "mortgages_per_100", BLUE, lambda v: v)]:
    f = fig(800, 440); ax = f.add_axes([0.11, 0.14, 0.86, 0.8])
    vals = fmt(y[col]); ax.plot(y.index, vals, color=color, lw=3.5, marker="o", ms=9, mec=IVORY, mew=2)
    style(ax); ax.set_ylim(0, max(vals) * 1.18)
    if col == "offplan_share": ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    for xx in [y.index[0], y.index[-1]]:
        ax.annotate(f"{vals.loc[xx]:.0f}{'%' if col == 'offplan_share' else ''}", (xx, vals.loc[xx]), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=26, fontweight="bold", color=INK)
    ax.set_xticks([t for t in y.index if t % 4 == 2 or t == y.index[-1]]); out(f, name)

# 4. LTV histogram (dark slide)
l = pd.read_csv(f"{O}/ltv_pairs.csv")["ltv"].values
f = fig(800, 400); ax = f.add_axes([0.135, 0.22, 0.85, 0.74])
edges = np.arange(0.275, 1.026, 0.05); cnt, _ = np.histogram(l, edges); ctr = (edges[:-1] + edges[1:]) / 2
ax.bar(ctr, cnt, width=0.044, color=AMBER); style(ax, dark=True)
ax.set_xticks(np.arange(0.3, 1.01, 0.1)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
ax.yaxis.set_major_formatter(comma)
ax.set_xlabel("Mortgage ÷ sale price (LTV)", fontsize=26, labelpad=10)
top = cnt.max()
for x in (0.6, 0.8, 0.85): ax.axvline(x, color=DTEXT if x > 0.7 else DMUTED, lw=2, ls=(0, (4, 4)))
ax.text(0.77, top * 0.98, "80%\nexpat cap", ha="right", va="top", color=DTEXT, fontsize=24)
ax.text(0.865, top * 0.78, "85% national\ncap", ha="left", va="bottom", color=DTEXT, fontsize=24)
ax.text(0.585, top * 0.40, "60% investment\ncap", ha="right", va="bottom", color=DMUTED, fontsize=24)
ax.set_ylim(0, top * 1.18); out(f, "ltv_hist")

# 5. Model comparison
r = pd.read_csv(f"{O}/q4_model_comparison.csv", index_col=0)
names = {"Simple regression (size only)": "Size\nonly", "Multiple regression, trend extrapolated": "Multiple reg.\nno re-anchor",
         "Multiple regression": "Multiple reg.\nre-anchored", "Regression tree (depth 10)": "Regression\ntree",
         "Benchmark: gradient boosting": "Gradient\nboosting*"}
f = fig(900, 500); ax = f.add_axes([0.1, 0.24, 0.88, 0.7])
vals = r["Within ±10%"].values * 100
cols = [BLUE if "Multiple regression" != i else NAVY for i in r.index]
cols = ["#8A93A0" if "Benchmark" in i else c for i, c in zip(r.index, cols)]
ax.bar(range(len(vals)), vals, color=cols, width=0.62); style(ax)
ax.set_xticks(range(len(vals))); ax.set_xticklabels([names.get(i, i) for i in r.index], fontsize=20)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%")); ax.set_ylim(0, max(vals) * 1.22)
for i, v in enumerate(vals): ax.text(i, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=26, fontweight="bold", color=INK)
out(f, "model_within10")

# 6. Actual vs estimate
pr = pd.read_csv(f"{O}/q4_test_predictions_sample.csv")
f = fig(560, 448); ax = f.add_axes([0.17, 0.17, 0.79, 0.79])
lim = np.percentile(pr["actual"] / 1e6, 98)
ax.scatter(pr["estimate"] / 1e6, pr["actual"] / 1e6, s=8, alpha=0.22, color=BLUE, linewidths=0)
ax.plot([0, lim], [0, lim], color=NAVY, lw=2); ax.set_xlim(0, lim); ax.set_ylim(0, lim); style(ax)
ax.set_xlabel("Model estimate (AED m)", fontsize=24); ax.set_ylabel("Actual price (AED m)", fontsize=24); out(f, "actual_vs_estimate")

# 7. Lift chart
lf = pd.read_csv(f"{O}/q5_lift_deciles.csv", index_col=0).iloc[:, 0].values
f = fig(700, 402); ax = f.add_axes([0.12, 0.19, 0.85, 0.75])
ax.bar(range(1, 11), lf, color=[AMBER if i == 0 else BLUE for i in range(10)], width=0.65); ax.axhline(1, color=NAVY, lw=1.5)
style(ax); ax.set_xticks(range(1, 11)); ax.set_xlabel("Score decile (1 = most likely financed)", fontsize=22)
ax.set_ylabel("× average", fontsize=24)
ax.text(1, lf[0] + 0.1, f"{lf[0]:.1f}×", ha="center", va="bottom", fontsize=28, fontweight="bold", color=INK)
ax.set_ylim(0, lf[0] * 1.25); out(f, "lift")

# 8. Segments map (PCA space)
a = pd.read_csv(f"{O}/area_segments.csv", index_col=0)
prof = pd.read_csv(f"{O}/segment_profiles.csv", index_col=0).sort_values("median_ppsqm", ascending=False)
pal = [NAVY, AMBER, BLUE, AMBER_DK, "#8A93A0"]
f = fig(900, 560); ax = f.add_axes([0.08, 0.1, 0.9, 0.86])
for j, s in enumerate(prof["segment"]):
    g = a[a["segment"] == s]
    ax.scatter(g["PC1"], g["PC2"], s=np.sqrt(g["sales"]) * 4, color=pal[j % 5], alpha=0.8, edgecolor="white", lw=1.5,
               label=s.split(" · ")[0])
style(ax); ax.set_xlabel("PC1", fontsize=22); ax.set_ylabel("PC2", fontsize=22)
ax.legend(fontsize=20, frameon=False, labelcolor=MUTED, loc="best", markerscale=0.6); out(f, "segments")

# 9. Stress by purchase year
sy = pd.read_csv(f"{O}/stress_by_purchase_year.csv", index_col=0)
f = fig(745, 350); ax = f.add_axes([0.13, 0.2, 0.85, 0.66])
cols3 = ["under_10", "under_25", "under_40"]; w = 0.27
for j, (c, col) in enumerate(zip(cols3, [BLUE, AMBER, NAVY])):
    ax.bar(np.arange(len(sy)) + (j - 1) * w, sy[c] * 100, width=w, color=col, label=f"−{c.split('_')[1]}%")
style(ax); ax.set_xticks(range(len(sy))); ax.set_xticklabels(sy.index.astype(str))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%")); ax.set_ylim(0, 105)
ax.set_xlabel("Year the home was bought", fontsize=22)
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncol=3, frameon=False, fontsize=24, labelcolor=MUTED, title=None)
out(f, "stress_by_year")

# 10. Price history (BIS, nominal UAE index 2010 = 100), quarterly 2003 Q1 to 2024 Q1
q = [58.41,56.89,55.84,57.83,65.26,67.84,69.69,71.20,73.64,74.93,75.87,76.21,81.68,85.04,94.12,91.79,101.34,108.20,118.56,130.78,142.30,151.37,148.58,134.15,122.51,115.29,112.27,110.76,104.36,101.21,98.32,96.11,97.50,97.39,99.37,102.16,104.25,110.17,114.59,120.07,120.97,128.41,139.35,150.24,160.95,172.49,174.56,174.75,170.44,164.75,160.15,157.88,155.86,157.02,156.97,156.63,155.10,154.88,152.95,149.73,148.19,145.90,142.35,138.12,134.97,132.71,131.60,128.68,126.00,124.01,121.98,122.15,123.35,125.48,129.72,133.37,136.15,137.22,139.33,143.50,148.15,155.44,162.66,167.76,175.38]
t = 2003 + np.arange(len(q)) * 0.25
f = fig(1150, 360); ax = f.add_axes([0.09, 0.14, 0.89, 0.83])
for a_, b_ in [(2008.25, 2010.75), (2014.75, 2020.5)]: ax.axvspan(a_, b_, color=AMBER, alpha=0.22, lw=0)
ax.plot(t, q, color=NAVY, lw=3.5); style(ax); ax.set_xlim(2003, 2024.4); ax.set_ylim(40, 200)
ax.set_ylabel("Index, 2010 = 100", fontsize=22, labelpad=8); ax.set_xticks(range(2004, 2025, 4))
ax.text(2009.5, 192, "−37%\n2008 → 2010", ha="center", va="top", color=NAVY, fontsize=26, fontweight="bold")
ax.text(2017.6, 196, "−30%\n2014 → 2020", ha="center", va="top", color=NAVY, fontsize=26, fontweight="bold")
out(f, "price_history")
print("Deck charts written to", F)

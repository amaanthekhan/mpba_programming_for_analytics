# Dubai Property Market-Value & Mortgage Engine

**Live web app: https://amaanthekhan.github.io/mpba_programming_for_analytics/**

What is a Dubai home really worth, and who is lending on it? This project turns Dubai Land Department's public transaction
records (1.83 million transactions to 30 Nov 2026) into an engine that values a home with an honest range, finds the buyers
likely to use a mortgage, groups Dubai's areas into segments, and stress-tests real mortgage loans against price falls taken
from Dubai's own history.

MBA Business Analytics, BITS Pilani Dubai Campus · Instructor: Dr Barsha Saha
Team: Amaan (2026H1540064U) · Alex (2026H1540094U) · Sai Kumar (2026H1540025U)

| Part | Course | Notebook | What it does |
|---|---|---|---|
| 1 | Programming for Analytics (MPBA G507) | `G507_DLD_Data_and_EDA.ipynb` | Loads the 1.2 GB export in chunks, cleans it (every filter logged), builds features, EDA and KPIs, and tests Q1–Q3: the 2021–26 trend, the off-plan premium (Welch t-test) and the metro premium (Welch t-test), plus a bedrooms ANOVA. Saves clean tables for Part 2. |
| 2 | Predictive Analytics (MPBA G513) | `G513_DLD_Models.ipynb` | Q4 market value (simple and multiple regression, regression tree, 80% range, above-market flag), Q5 mortgage vs cash (logistic regression, decision tree, Naive Bayes), Q6 area segments (PCA + k-means), and our addition: sale-to-mortgage matching, above-market borrowers and a downturn stress test. Exports the model for the web app. |

Both notebooks are saved **with their outputs** from the full-data run, so they can be read on GitHub without re-running.

## Headline results (test year 2026, never seen in training)

- **47%** of 2026 sales valued within ±10% (median error 10.7%; apartments 50%, villas 27%). R² on log price 0.92; see the R² ladder in the Part 2 notebook for why R² overstates accuracy.
- **82%** of 2026 sales fell inside their 80% range.
- Mortgage buyers: ROC-AUC **0.94**; the top tenth of scores holds **4.9×** the average share of mortgage buyers.
- At a **−25%** price fall, **one in three** matched mortgages would be underwater; **62%** of 2025 buyers.
- The raw **+34%** off-plan premium becomes **−2.7%** like for like; the metro effect is **−0.4%**.

## The web app (`docs/`)

A static page (`docs/index.html`) that runs the same multiple regression, comparable-sales tables, ranges, mortgage model and
stress results as the Part 2 notebook, read from `docs/model.json` (written by the notebook's last cell; aggregates only, no
individual sales). It was checked against the notebook on five real 2026 sales: values match to the dirham.

To run it locally: `cd docs && python -m http.server 8000`, then open http://localhost:8000.

## Repository layout

```
G507_DLD_Data_and_EDA.ipynb   Part 1 notebook (with outputs)
G513_DLD_Models.ipynb         Part 2 notebook (with outputs)
src/                          the same notebooks as plain Python (jupytext percent format), and deck_charts.py
output/                       result tables from the full run (CSV) and the exported web-app model
figures/                      charts from the full run
docs/                         the web app, served by GitHub Pages
data/                         put the DLD CSV export here (not included: about 1.2 GB)
```

## Re-running

1. Download the **Real Estate Transactions** CSV export from Dubai Land Department open data (data.dubai) and place the CSV
   file(s) in `data/`. Split files are fine: every `data/*.csv` is read (or set `DLD_DATA_GLOB`).
2. `pip install -r requirements.txt`
3. From the repository root, run `G507_DLD_Data_and_EDA.ipynb` (about 1 minute), then `G513_DLD_Models.ipynb` (about 2 minutes).

## Limits

DLD records no unit ID, floor, view or condition, which caps any valuation from this data; villas suffer most because DLD
rarely names a villa's building. About a third of purchase mortgages find no same-day sale, so the mortgage label is a lower
bound. The stress test holds loans at their original size, so it is a worst case. The app gives an estimate from public
records, not a formal valuation or financial advice.

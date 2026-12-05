# Forecasting Fed Rate Expectations with CPI and Jobs Data
 
**Can machine learning use monthly inflation and jobs reports to predict where the bond market thinks the Fed is headed?**
 
> **Our Finding:** Not reliably. Our best model, a random forest, beat a "no change" forecast by about 4% of squared error, but the gain is not statistically significant (p = 0.32), and adding CPI and jobs data did not significantly improve any model. Markets price these reports quickly, so by the end of the month very little is left to forecast.
 
---
 
## 📋 Project Overview
 
This repository contains a forecasting study of the **2-year Treasury yield**, the bond market's running estimate of where the Federal Reserve will set interest rates. We test whether monthly **CPI (inflation)** and **jobs data** help machine learning models forecast next month's change in the yield better than a random walk and classical time-series models, and whether that changes across Fed policy regimes.
 
Every forecast uses only information that was **actually published** by the forecast date, including CPI and payroll numbers exactly as they were first released.
 
**Course:** DTSC 2302 (Modeling and Society)
**Date:** December 2026
**Team:** Joseph Nounagnon, Luxor Bourommavong, Ryan Port, Yovany Romero Gomez
 
---
 
## 🏛️ Context: Why the 2-Year Yield?
 
The Fed meets only **8 times a year**, most meetings end in "hold," and the outcome is usually priced in before the meeting, so predicting decisions directly doesn't work well.
 
The **2-year Treasury yield** moves every trading day and roughly tracks the average Fed rate markets expect over the next two years:
 
- 🔥 **Hotter inflation** → markets expect a more **hawkish** Fed → the yield tends to **rise**
- 🧊 **Weaker jobs data** → markets expect a more **dovish** Fed → the yield tends to **fall**
 
**The catch:** markets react to these reports within minutes. The real question is whether **anything useful is left** by the time a monthly forecast is made.
 
---
 
## 🔍 Research Question
 
> Can machine learning models use monthly inflation (CPI) and jobs (NFP) data to forecast next month's change in the 2-year Treasury yield better than a random walk and classical time-series models? Does that forecasting value change across Fed policy regimes?
 
---
 
## 📊 Hypotheses
 
**Main:** Averaged over the test period, CPI and jobs data add **little** forecasting value, because markets price new information quickly.
 
**H1:** The reports improve forecasts during **active hiking or cutting cycles**, but not at **near-zero rates**.
 
**H2:** **CPI** becomes the stronger predictor **after 2021**, when inflation became the Fed's main concern, while **jobs data** matter more before.
 
---
 
## 🔬 Methodology
 
### Data & Key Variables
 
All data is free from the Federal Reserve Bank of St. Louis (**FRED** and its archive **ALFRED**). No API key is needed.
 
| Variable | FRED Series | Used As |
|---|---|---|
| 2-year Treasury yield | `DGS2` | **Target:** monthly change (basis points), plus 2 lags |
| Headline CPI | `CPIAUCSL` *(as first published)* | Latest month-over-month % change |
| Core CPI | `CPILFESL` *(as first published)* | Latest month-over-month % change |
| Nonfarm payrolls | `PAYEMS` *(as first published)* | Latest monthly job change |
| Initial jobless claims | `ICSA` | 1-month % change in the 4-week average of published weeks |
| Fed target rate | `DFEDTAR` → `DFEDTARU` | Level, 3-month change, zero-rate flag |
 
**Sample:** January 2000 – December 2025 (**312 months**)
 
### Preventing Look-Ahead Bias
 
This was the biggest focus of the project. A model that "reads tomorrow's newspaper" looks great in a backtest and fails in real life.
 
- 📅 **Real-time snapshots:** CPI and payrolls come from ALFRED **exactly as they looked on each forecast date**. First-published payroll numbers missed the revised figure by **73,000 jobs on average** and flipped direction in **18 months**.
- 🗓️ **Release timing:** jobless claims only count weeks **already published** (a simple monthly average would have leaked on **71%** of forecast dates).
- 🏛️ **Shutdown-proof:** the fall 2025 government shutdown delayed reports, and the snapshots handle this automatically.
- 🔒 **No shuffling, ever:** all tuning uses training data only.
 
### Train / Test Strategy
 
- **Training:** 2000 – 2014 (180 months)
- **Test:** 2015 – 2025 (132 months), covering the 2015–18 hikes, 2019 cuts, COVID and zero rates, the 2022–23 hiking cycle, and the 2024–25 cuts
- **Walk-forward:** each test month, every model is refit on all earlier months and forecasts one month ahead
 
### The Model Ladder
 
Each rung adds one thing, so any gain can be traced to it:
 
| Step | Model | What It Adds |
|---|---|---|
| 0️⃣ | Random walk ("no change") | The main baseline |
| 0️⃣ | Historical mean | Second baseline |
| 1️⃣ | ARIMA(1,0,0) | The yield's own momentum |
| 2️⃣ | ARIMAX | CPI, jobs, claims & Fed features as straight-line effects |
| 3️⃣ | Random Forest, XGBoost | Nonlinear effects and interactions |
 
🧪 **The direct test:** ARIMAX, Random Forest and XGBoost are each also run **without** the CPI and jobs features. The gap between the two versions shows what the reports actually add.
 
### Validation Steps
 
✅ **Leakage audit:** every feature verified as published before its forecast date
✅ **Stationarity check:** ADF test confirms the monthly change is stationary
✅ **Order selection:** ARIMA order chosen once on training data (AIC/BIC)
✅ **Time-series tuning:** `TimeSeriesSplit` with 5 expanding folds, training years only
✅ **Outlier handling:** ARIMAX inputs capped at their 2000–2014 range (COVID values never seen in training)
✅ **Significance testing:** Diebold-Mariano tests with the Harvey-Leybourne-Newbold small-sample correction
✅ **Robustness:** Random Forest rerun with 5 random seeds
 
---
 
## 📈 What the Data Shows
 
### Core Results (132 test months)
 
| Model | RMSE (bp) | vs. Random Walk | Direction Accuracy | DM p-value |
|---|---|---|---|---|
| Random walk | 24.04 | 1.000 | — | — |
| Historical mean | 24.32 | 1.012 | 43.7% | **0.03 (worse)** |
| ARIMA(1,0,0) | 23.99 | 0.998 | 45.2% | 0.94 |
| ARIMAX | 23.64 | 0.983 | 54.0% | 0.52 |
| **Random Forest** | **23.54** | **0.979** | 53.2% | 0.32 |
| XGBoost | 24.02 | 0.999 | 55.6% | 0.49 |
 
*An "always predict a rise" rule gets the direction right 56.3% of the time, which beats every model.*
 
### Do the CPI & Jobs Reports Help?
 
| Model | With vs. Without Reports | Verdict |
|---|---|---|
| ARIMAX | Reports alone made it **significantly worse** (p = 0.03) | ❌ Gain came from the Fed features |
| Random Forest | Slightly better with reports (p = 0.50) | ➖ Not significant |
| XGBoost | Slightly better **without** reports (p = 0.43) | ➖ Not significant |
 
### Hypothesis Verdicts
 
| Hypothesis | Verdict | Evidence |
|---|---|---|
| **Main:** little value on average | ✅ **Supported** | No model beats the random walk significantly |
| **H1:** reports help in active cycles, not at zero | 🟡 **Partly consistent, not confirmed** | Reports cut error ~2% in active months and hurt ARIMAX at zero rates (p = 0.03), but the active-month gains aren't significant |
| **H2:** CPI leads after 2021 | 🟡 **Partly supported** | CPI led during the **2021–23 inflation fight**, then jobs data led again in 2024–25 |
 
### Evidence Quality
 
✅ **Honest timing:** forecasts use only what was published by the forecast date
✅ **Strong baseline:** every model is judged against "no change," which is famously hard to beat
✅ **Stable:** Random Forest's result barely moves across 5 random seeds (p = 0.26–0.40)
⚠️ **Concentrated gains:** nearly all of the edge comes from **March 2020** and the **2022 hikes**
⚠️ **Flat forecasts:** models stay within about ±20 bp while actual moves reach ±84 bp
 
---
 
## 💡 Why the Reports Add So Little
 
1. **Markets are fast:** CPI and jobs reports are priced in within minutes of release.
2. **Big moves come from surprise news:** the largest moves (2022 hikes, March 2023 bank failures) were driven by news *during* the month, which no month-start forecast can see.
3. **Levels, not surprises:** our features measure the reported numbers, not the gap from what economists expected (consensus forecasts are paywalled).
 
### Questions This Data Cannot Answer
 
⚠️ **Causation:** patterns in forecasts don't show that the reports *cause* yield moves
⚠️ **Release-day effects:** the reports' real impact happens in minutes, which monthly data can't capture
⚠️ **Surprises:** without consensus forecasts, we can't measure what markets didn't already expect
 
---
 
## 🔗 Key Takeaways
 
| What We Found | Why It Matters |
|---|---|
| No model significantly beats "no change" | Public monthly data won't time rate-sensitive decisions (CDs, mortgages) |
| Adding CPI & jobs data doesn't measurably help | The information is already in the yield by month-end |
| Complex ML didn't beat a straight-line model | A strong simple baseline mattered more than model complexity |
| The historical mean was significantly *worse* than doing nothing | A reasonable-looking baseline can still mislead |
| Using as-first-published data changed the results | Revised data can make a backtest look better than reality |
 
---
 
## ⚠️ Limitations & Honest Assessment
 
🔍 **Small test sample.** 132 months gives little power to detect a small edge, so "not significant" does not prove the reports add nothing. Only 17 test months fall in cutting cycles.
 
🔍 **Many comparisons.** With several models, regimes and periods tested, an occasional p < 0.05 is expected by chance.
 
🔍 **Noisy target.** The 2-year yield also moves with term premium and flight-to-safety demand, not only Fed expectations.
 
🔍 **Out-of-range test values.** COVID and the 2021–22 inflation surge produced values never seen in training. Tree models can't extrapolate past them.
 
🔍 **Fixed structure.** The ARIMA order, caps and hyperparameters were set on 2000–2014 and never updated.
 
🔍 **Claims revisions.** Jobless claims use today's revised values (revisions of about 1.6–1.9%), because ALFRED only keeps claims history from 2009.
 
---
 
## 🚀 How to Run
 
```bash
git clone https://github.com/lbouromm-sketch/DTSC2302_Final_Project_Group1.git
cd DTSC2302_Final_Project_Group1
pip install -r requirements.txt
jupyter notebook Studio_2_Final_Project_WB.ipynb
```
 
Run the notebook **top to bottom**.
 
- ⏱️ **First run:** about 10 minutes (downloads ~3 minutes of data from FRED/ALFRED)
- 💾 **Later runs:** about 7 minutes, loading the saved files in `data/raw/`
- 🔄 **Fresh data:** set `REFRESH = True` in Part 1 (results may shift slightly as FRED revises its data)
 
### Notebook Structure
 
1. 📥 **Data Collection:** FRED and ALFRED real-time snapshots
2. 🧹 **Cleaning & Monthly Alignment:** one row per month, published data only
3. 🛠️ **Feature Engineering:** 9 features, leakage audit, range checks
4. 🔎 **Exploratory Data Analysis:** training data only
5. 📏 **Baselines:** random walk, historical mean
6. 📐 **Classical Models:** ARIMA, ARIMAX
7. 🌲 **Machine Learning Models:** Random Forest, XGBoost (with & without reports)
8. 🎯 **Evaluation, Regime Breakdown & Conclusions:** H1, H2, SHAP, robustness
 
### Repository Contents
 
```
├── Studio_2_Final_Project_WB.ipynb   # Full analysis notebook
├── DTSC2302_Group1_Final_Report.docx # Final report
├── requirements.txt                  # Package versions (written by the notebook)
├── README.md
└── data/
    ├── raw/                          # Cached FRED/ALFRED downloads
    ├── monthly_aligned.csv           # One row per month (Part 2)
    ├── features.csv                  # Final features + regime labels (Parts 3–4)
    └── forecasts.csv                 # Every model's walk-forward forecasts
```
 
---
 
## 🎯 Next Steps
 
1. **Measure surprises:** use actual minus consensus forecasts instead of reported levels
2. **Go daily:** an event study around release days, where the reports' effect should be largest
3. **More test windows:** rolling-origin evaluation for more statistical power
4. **A more direct target:** fed funds futures measure expected Fed decisions with less noise
 
---
 
## ✅ The Bottom Line
 
**Monthly CPI and jobs data, used the way a real forecaster could have used them, don't reliably predict where the 2-year Treasury yield goes next.**
 
The evidence shows:
- The bond market absorbs these reports quickly
- Any forecasting edge is small, concentrated in a few volatile months, and indistinguishable from luck
- Careful data timing matters: using revised or misaligned data would have made the results look better than reality
 
---
 
## 📚 Key References
 
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Federal Reserve Bank of St. Louis. *FRED* and *ALFRED* [Data sets]. https://fred.stlouisfed.org/
 
*See the final report for the full literature review and reference list.*
 
---
 
## 👥 Team Members
 
- Joseph Nounagnon
- Luxor Bourommavong
- Ryan Port
- Yovany Romero Gomez
 
---
 
*This README was created with assistance from Claude AI*
 

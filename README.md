# Ontario Electricity Market Monitor

### Weather-Aware Electricity Demand Forecasting and Operational Monitoring for Ontario

An end-to-end data science project that combines Ontario electricity demand forecasting with market-condition monitoring.

The project starts with a day-ahead demand forecast, then asks a more operational question:

> **When the forecast is wrong, what kind of system conditions are occurring at the same time — and how can those insights support monitoring?**

The pipeline integrates Ontario demand, observed weather, generation by fuel, intertie flows, and Load Forecast Deviation Adjustment (LFDA) data into a reproducible analytical workflow.

---

## Project Overview

The project addresses four questions:

1. **Can Ontario hourly electricity demand be forecast accurately one day ahead?**
2. **Under what conditions does the forecast become less reliable?**
3. **Does forecast error itself explain market outcomes?**
4. **How can those insights be turned into an operational monitoring framework?**

The final workflow is:

```text
IESO Demand + ECCC Weather
          ↓
Feature Engineering
          ↓
Day-Ahead Demand Forecast
          ↓
Forecast Deviation
          ↓
Market Context
Generation + LFDA + Intertie Flows
          ↓
Conditioned Market Analysis
          ↓
Transparent Operational Monitor
```

---
---

# What This Project Demonstrates

This project is designed to demonstrate more than model fitting.

It combines:

- time-series-aware data engineering,
- leakage-safe forecasting,
- weather-sensitive feature engineering,
- model benchmarking,
- held-out error diagnostics,
- market-data integration,
- careful interpretation of observational relationships,
- and translation of analytical results into an operational monitoring framework.

The central takeaway is:

> **Forecasting tells us what demand is expected to look like.  
> Diagnostics tell us when that expectation becomes unreliable.  
> Monitoring brings those forecast risks together with the operating conditions that deserve attention.**

---
# Key Findings

## 1. Weather-aware XGBoost produced the strongest held-out forecast

The final models were evaluated on a held-out 2025 test set that was not used for model specification or tuning.

| Model | 2025 MAE | 2025 RMSE | 2025 MAPE |
|---|---:|---:|---:|
| Naive-24h | 759 MW | 1,032 MW | 4.58% |
| SARIMAX | 683 MW | 882 MW | 4.02% |
| **XGBoost** | **551 MW** | **713 MW** | **3.23%** |

XGBoost reduced RMSE by **30.9% relative to the previous-day persistence baseline**.

![Final model comparison](reports/figures/portfolio/01_final_model_comparison.png)

Weather also added substantial incremental value during validation. Relative to an otherwise identical calendar-and-demand-history XGBoost model, adding regional weather features reduced validation RMSE by approximately **32.8%**.

---

## 2. Forecast performance deteriorated under hot, high-demand conditions

Overall error hides important operating-state differences.

XGBoost RMSE by regional temperature band:

| Mean temperature | Test RMSE |
|---|---:|
| ≤ 0°C | 704 MW |
| 0–8°C | 530 MW |
| 8–14°C | **512 MW** |
| 14–22°C | 763 MW |
| ≥ 22°C | **1,116 MW** |

The hottest hours had more than twice the RMSE of mild-temperature hours.

![RMSE by temperature band](reports/figures/portfolio/02_rmse_by_temperature_band.png)

A similar pattern appeared for demand level. During the **top 10% of demand hours**:

- RMSE increased to approximately **1.17 GW**
- MAE increased to approximately **1.00 GW**
- **96.8%** of forecasts were below realized demand

This suggests that the model's largest errors are concentrated in periods that are also operationally important.

---

# Does Forecast Error Explain Market Outcomes?

At first glance, larger demand underforecasts appeared to coincide with:

- higher gas generation,
- higher gas share,
- a more import-oriented system position,
- and larger absolute LFDA adjustments.

For example, the raw Spearman correlations were:

| Relationship | Raw correlation |
|---|---:|
| Forecast deviation → Gas generation | 0.296 |
| Forecast deviation → Gas share | 0.230 |
| Forecast deviation → Actual net imports | 0.189 |
| \|Forecast deviation\| → \|LFDA\| | 0.153 |

However, these relationships changed substantially after accounting for:

- realized electricity demand,
- regional temperature,
- hour of day,
- day of week,
- and month.

| Relationship | Raw | Conditioned |
|---|---:|---:|
| Forecast deviation → Gas generation | 0.296 | **0.026** |
| Forecast deviation → Gas share | 0.230 | **0.018** |
| Forecast deviation → Actual net imports | 0.189 | **−0.038** |
| Forecast deviation → Actual vs scheduled net imports | −0.089 | **−0.053** |
| Forecast deviation → Signed LFDA | −0.012 | **−0.059** |
| \|Forecast deviation\| → \|LFDA\| | 0.153 | **0.008** |

![Raw vs conditioned market associations](reports/figures/portfolio/03_raw_vs_conditioned_market_associations.png)

### Interpretation

Large forecast errors tend to occur during the same difficult operating conditions in which gas output, intertie position, and LFDA may also become more extreme.

Once those underlying conditions are accounted for, forecast deviation provides little additional explanatory signal.

Therefore:

> **Forecast error is better interpreted as a marker of challenging operating conditions than as an independent driver of market outcomes.**

The conditioned analysis is descriptive rather than causal.

---

# From Forecast Diagnostics to an Operational Monitor

Because forecast error alone is not an adequate stress measure, the project combines several transparent operational indicators instead of constructing a black-box risk score.

Each hour is evaluated using five signals:

| Signal | Rule |
|---|---|
| High demand | Demand ≥ analysis-period 90th percentile |
| Large forecast miss | \|Forecast deviation\| > 1,000 MW |
| Extreme temperature | Mean temperature ≤ 0°C or ≥ 22°C |
| High gas reliance | Gas share ≥ analysis-period 90th percentile |
| Large LFDA adjustment | \|LFDA\| ≥ analysis-period 90th percentile |

The monitor counts how many signals are active during each hour.

This is a **screening framework**, not a calibrated probability of system stress.

Across 5,829 monitored hours:

| Active signals | Hours |
|---:|---:|
| 0 | 3,202 |
| 1 | 1,504 |
| 2 | 647 |
| 3 | 306 |
| 4 | 139 |
| 5 | 31 |

Only about **0.5% of monitored hours** activated all five signals simultaneously.

![Market stress monitor](reports/figures/portfolio/04_market_stress_monitor_top_dates.png)

The highest-signal dates were concentrated mainly in summer, but the monitor also surfaced winter periods, suggesting it is not simply acting as a temperature detector.

---

# Case Study: June 24, 2025

One of the clearest high-signal operating periods occurred on **June 24, 2025**.

During the afternoon:

- realized Ontario demand exceeded **24 GW**,
- demand was underforecast by more than **1 GW for several consecutive hours**,
- the largest underforecast reached approximately **2.63 GW**,
- gas share rose to approximately **32%** of reported core generation,
- Ontario shifted from its earlier net-export position into several net-import hours,
- and LFDA reached **$105.65/MWh** at Hour Ending 16.

![June 24 operational case study](reports/figures/portfolio/05_operational_case_study_2025_06_24.png)

This episode illustrates the purpose of the monitor: bringing forecast diagnostics and market conditions into a single operational view.

The co-occurrence of these conditions is descriptive and does **not** imply that the forecast error caused the observed generation, intertie, or LFDA outcomes.

---

# Forecasting Methodology

## Forecast objective

The demand model predicts Ontario hourly demand **24 hours ahead**.

The forecasting contract is:

```text
Target:
Ontario demand at hour t

Known at forecast origin:
- calendar information
- demand history through t − 24h
- target-hour weather

Unknown:
- demand after t − 24h
- target demand
```

Observed weather is used as a proxy for a **perfectly accurate day-ahead weather forecast**.

Therefore, reported model performance is conditional on accurate weather information and does not include weather-forecast uncertainty.

---

## Data split

The project uses chronological splits only.

```text
2018–2023   Training
2024        Validation
2025        Held-out test
2026        Live / demonstration period
```

No random train-test split is used.

Model specifications and XGBoost tuning were selected using the training and validation periods. The frozen specification was then refit on 2018–2024 and evaluated on 2025.

---

# Demand Features

The final XGBoost model uses a compact set of 17 predictors.

### Calendar features

- hour-of-day sine / cosine
- day-of-week sine / cosine
- weekend indicator
- day-of-year sine / cosine

### Demand-history features

- 24-hour lag
- 48-hour lag
- 72-hour lag
- 168-hour lag
- 24-hour rolling mean
- 24-hour rolling standard deviation

All lag features are constructed using exact hourly timestamps to prevent leakage.

### Weather features

Weather is summarized as an unweighted mean across four representative Ontario regional stations:

- Toronto
- London
- Sudbury
- Thunder Bay

Final weather predictors:

- mean temperature
- squared temperature
- mean dewpoint
- mean relative humidity

The squared temperature term allows the model to represent the nonlinear relationship between temperature and electricity demand.

---

# Models

Three forecasting approaches are compared.

## Naive-24h

Uses demand from the same hour on the previous day.

This serves as the primary operational baseline.

---

## SARIMAX

A fixed:

```text
SARIMAX(1,0,1) × (1,0,0,24)
```

model is used with calendar and weather exogenous variables.

For validation and test evaluation:

- forecasts are produced in rolling 24-hour blocks,
- model parameters are not refit every day,
- realized demand updates the state after each forecast window.

---

## XGBoost

The final frozen specification is:

```python
{
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_weight": 10,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 42
}
```

A small predefined validation search was used instead of an extensive hyperparameter grid.

The improvement from tuning was modest; most of the performance gain came from feature design and weather information rather than aggressive hyperparameter optimization.

---

# Market Monitoring Data

The market-monitoring layer joins the held-out XGBoost forecast results to three additional hourly datasets.

## LFDA

Load Forecast Deviation Adjustment is retained in:

```text
lfda_cad_per_mwh
```

The analysis window begins on **2025-05-03**, when LFDA observations become available in the source data.

LFDA is unavailable for 24 hours on:

```text
2025-05-22
```

Those values remain missing and are never replaced with zero.

---

## Generation by fuel

Core reported generation categories include:

```text
NUCLEAR
GAS
HYDRO
WIND
SOLAR
BIOFUEL
```

`OTHER` is excluded from the primary generation denominator because its availability is inconsistent across the year.

The derived metric:

```text
gas_share_core_pct
```

represents gas output as a percentage of the six retained generation categories.

These values represent reported generation in the source dataset and should not be interpreted as total Ontario generation.

---

## Intertie flows

The project retains:

```text
scheduled_import_mw
scheduled_export_mw
scheduled_net_import_mw
actual_net_import_mw
```

For derived variables:

```text
actual_net_import_mw > 0
```

means Ontario is a net importer, while negative values indicate net exports.

---

# Data Engineering

## IESO market time

IESO Hour Ending data are normalized using a fixed UTC−5 market clock.

For example:

```text
Hour Ending 1
00:00–01:00 EST
→ interval ends at 06:00 UTC
```

Demand, weather, generation, LFDA, intertie, and forecast records are joined using exact UTC timestamps.

---

## Weather preprocessing

Hourly weather data are downloaded from Environment and Climate Change Canada.

Only internal gaps of three hours or less are linearly interpolated.

Longer gaps remain missing.

Imputation indicators are retained in the upstream weather dataset for auditability.

Precipitation is excluded because it is unavailable in the selected hourly station feeds.

---

## Known demand gap

The historical IESO demand source contains one missing hourly observation:

```text
2025-05-01 Hour Ending 1
```

The missing timestamp is retained explicitly rather than silently imputed.

Timestamp-based lag engineering propagates the resulting missing history correctly into affected model rows.

---

# Repository Structure

```text
ontario-electricity-market-monitor/
│
├── config/
│   ├── data_sources.yaml
│   └── project_config.yaml
│
├── data/
│   ├── raw/
│   │   ├── ieso/
│   │   │   ├── demand/
│   │   │   └── market/
│   │   │       ├── lfda/
│   │   │       ├── generation/
│   │   │       └── intertie/
│   │   └── weather/
│   │       └── observed/
│   │
│   ├── interim/
│   │   ├── demand_hourly.parquet
│   │   ├── weather_hourly.parquet
│   │   ├── lfda_hourly.parquet
│   │   ├── generation_by_fuel_hourly.parquet
│   │   └── intertie_hourly.parquet
│   │
│   └── processed/
│       ├── demand_weather_hourly.parquet
│       ├── demand_model_dataset.parquet
│       ├── demand_model_ready.parquet
│       ├── market_monitor_hourly.parquet
│       └── market_stress_monitor_hourly.parquet
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_weather_audit.ipynb
│   └── 03_market_source_audit.ipynb
│
├── reports/
│   ├── figures/
│   │   └── portfolio/
│   ├── market_analysis/
│   └── model_results/
│
├── src/
│   └── ontario_market/
│       ├── ingestion/
│       ├── preprocessing/
│       ├── features/
│       ├── modeling/
│       ├── evaluation/
│       ├── analysis/
│       └── reporting/
│
├── tests/
├── pyproject.toml
└── README.md
```

---

# Reproducing the Project

## 1. Create the environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell prevents environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

---

## 2. Run tests

```powershell
pytest
```

---

## 3. Generate portfolio figures

```powershell
python -m ontario_market.reporting.portfolio_figures
```

Outputs are written to:

```text
reports/figures/portfolio/
```

---

# Technical Stack

```text
Python
pandas
NumPy
scikit-learn
XGBoost
statsmodels
Matplotlib
PyArrow
pytest
```

---

# Analytical Boundaries

This project intentionally avoids several common forms of over-interpretation.

### Forecast deviation is not the IESO official load-forecast error

The forecast deviation used here is:

```text
actual Ontario demand
−
this project's XGBoost prediction
```

It should not be interpreted as an IESO operational forecasting error.

### Market associations are not causal effects

The relationships between forecast deviations, generation, LFDA, and intertie flows are descriptive.

The conditioned analysis is used to distinguish simple co-movement from relationships that remain after accounting for major operating-state variables. It is not a causal identification strategy.

### Weather performance is conditional on a simplifying assumption

Observed weather is used as a proxy for a perfectly accurate day-ahead weather forecast.

A production forecasting system would need archived or live weather forecasts and would therefore include additional weather-forecast uncertainty.

### The operational monitor is not an official stress index

The five-signal monitor is a transparent rule-based screening framework designed to surface periods for further investigation.

It is not calibrated to represent probability of reliability events, scarcity, or system emergency.


---

## Disclaimer

This is an independent portfolio project built from publicly available data.

It is not an official IESO product, forecast, market monitor, settlement tool, or reliability assessment.

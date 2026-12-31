# 🌫️  Air-Quality-_Time-Series_MachineLearning-Forecasting
Predicting time-series hourly **Carbon Monoxide (`CO(GT)`)** concentrations from sensors &amp; weather condition data and engineered time features—comparing **Random Forest**, **XGBoost**, and **SARIMA** on the real-world [UCI Air Quality Dataset (#360)](https://archive.ics.uci.edu/dataset/360/air+quality).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Plotting-11557C?logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-4C72B0?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-006600)
![Statsmodels](https://img.shields.io/badge/Statsmodels-SARIMA-150458)
![License](https://img.shields.io/badge/License-MIT-green)


---
## 📌 Project Overview

Certified air quality reference analyzers are expensive to deploy and maintain. This project explores **virtual sensing & forecasting**:

> *Can we accurately predict true hourly `CO(GT)` levels (mg/m³) using only cheaper metal oxide sensors, temperature/humidity readings, and time features—and how do ML models compare against a classical time-series model (SARIMA)?*

---

## 📋 Dataset Features & Column Descriptions

| Column | Type | Unit / Format | Role in Project | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Date` | Raw | `DD/MM/YYYY` | Converted to Index | Date of measurement (combined with `Time` into `DatetimeIndex`) |
| `Time` | Raw | `HH.MM.SS` | Converted to Index | Hour of measurement (combined with `Date` into `DatetimeIndex`) |
| `CO(GT)` | Numeric | `mg/m³` | **Target (`y`)** | True hourly averaged Carbon Monoxide concentration from reference analyzer |
| `PT08.S1(CO)` | Numeric | Sensor response | **Feature (`X`)** | Tin oxide sensor reading nominally targeted at CO |
| `NMHC(GT)` | Numeric | `µg/m³` | Dropped | True non-methane hydrocarbon concentration (~90% missing values) |
| `C6H6(GT)` | Numeric | `µg/m³` | Dropped (Leakage) | True hourly averaged Benzene concentration (ground-truth target) |
| `PT08.S2(NMHC)` | Numeric | Sensor response | **Feature (`X`)** | Titania sensor reading nominally targeted at NMHC |
| `NOx(GT)` | Numeric | `ppb` | Dropped (Leakage) | True hourly averaged NOx concentration (ground-truth target) |
| `PT08.S3(NOx)` | Numeric | Sensor response | **Feature (`X`)** | Tungsten oxide sensor reading nominally targeted at NOx |
| `NO2(GT)` | Numeric | `µg/m³` | Dropped (Leakage) | True hourly averaged NO2 concentration (ground-truth target) |
| `PT08.S4(NO2)` | Numeric | Sensor response | **Feature (`X`)** | Tungsten oxide sensor reading nominally targeted at NO2 |
| `PT08.S5(O3)` | Numeric | Sensor response | **Feature (`X`)** | Indium oxide sensor reading nominally targeted at O3 |
| `T` | Numeric | `°C` | **Feature (`X`)** | Ambient air temperature |
| `RH` | Numeric | `%` | **Feature (`X`)** | Relative humidity |
| `AH` | Numeric | Absolute | **Feature (`X`)** | Absolute humidity |
| `hour` | Engineered | `0–23` | **Feature (`X`)** | Hour of the day (captures morning/evening rush-hour spikes) |
| `day_of_week` | Engineered | `0–6` | **Feature (`X`)** | Day of the week (`0` = Monday, `6` = Sunday) |
| `month` | Engineered | `1–12` | **Feature (`X`)** | Month of the year (captures seasonal pollution shifts) |
| `is_weekend` | Engineered | `0 / 1` | **Feature (`X`)** | Binary flag (`1` for Saturday/Sunday, `0` for weekdays) |

# Data Correlation Heatmap 
 <img width="757" height="590" alt="image" src="https://github.com/user-attachments/assets/8d295bb8-138a-4ff6-bcf5-4071b2cfc325" />

## ⚙️ End-to-End Pipeline

```text
Raw UCI Data (9,358 hourly rows, Mar 2004 – Feb 2005)
   │
   ├── 1. Cleaning              → Replace -200 sentinel values with NaN; drop NMHC(GT) (~90% missing)
   ├── 2. Imputation            → Fill missing numeric values with column means
   ├── 3. Feature Engineering   → Combine Date & Time into DatetimeIndex; extract hour, day_of_week, month, is_weekend
   ├── 4. Outlier Analysis      → Boxplot & IQR inspection (retained real rush-hour CO spikes up to ~12 mg/m³)
   ├── 5. Feature Selection     → Drop other ground-truth targets (C6H6, NOx, NO2) to prevent data leakage
   └── 6. Chronological Split   → 80% Train (past) / 20% Test (future) — no random shuffling
```
## Machine Learning model performance

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Visual R² Performance |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest** | **0.740** | 0.524 | **0.695** | 🟩🟩🟩🟩🟩🟩🟩⬜⬜⬜ **69.5%** |
| **XGBoost** | 0.741 | **0.508** | 0.694 | 🟩🟩🟩🟩🟩🟩🟩⬜⬜⬜ **69.4%** |
| **SARIMA** | 1.300 | 1.090 | 0.060 | 🟩⬜⬜⬜⬜⬜⬜⬜⬜⬜ **6.0%** |


## Machine Learning model performance

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Visual R² Performance |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest** | **0.740** | 0.524 | **0.695** | `███████░░░` 69.5% |
| **XGBoost** | 0.741 | **0.508** | 0.694 | `███████░░░` 69.4% |
| **SARIMA** | 1.300 | 1.090 | 0.060 | `█░░░░░░░░░` 6.0% |


## 🏆 Key Takeaway
**Random Forest** (best RMSE 0.740, R² 0.695) and XGBoost (best MAE 0.508) vastly outperformed SARIMA (RMSE: 1.300, R²: 0.060) because they leverage live gas sensor and weather readings instead of relying solely on historical CO(GT) values.

<img width="1182" height="390" alt="image" src="https://github.com/user-attachments/assets/e9a3ac3d-4bd1-4c9f-8a0a-4b9646cb1ffb" />


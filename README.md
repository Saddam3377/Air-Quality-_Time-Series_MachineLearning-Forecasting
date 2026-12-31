# Air-Quality-_Time-Series_MachineLearning-Forecasting
Predicting time-series hourly CO(Carbon monoxide) concentrations from sensors &amp; weather data using Random Forest, XGBoost, and SARIMA  forecasting Machine Learning Model

# Data Info-     
<img width="655" height="552" alt="image" src="https://github.com/user-attachments/assets/060c1f18-abc0-4ba4-9d7e-7b450b65b8b9" />

# Data Correlation Heatmap 
 <img width="757" height="590" alt="image" src="https://github.com/user-attachments/assets/8d295bb8-138a-4ff6-bcf5-4071b2cfc325" />


# 🌫️ Air Quality Time-Series & ML Forecasting (`CO(GT)`)

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-006600)
![Statsmodels](https://img.shields.io/badge/Statsmodels-SARIMA-150458)
![License](https://img.shields.io/badge/License-MIT-green)

Predicting true hourly **Carbon Monoxide (`CO(GT)`)** concentrations using low-cost metal oxide gas sensors (`PT08.*`), weather conditions, and engineered time features—comparing **Random Forest**, **XGBoost**, and **SARIMA** on the real-world [UCI Air Quality Dataset (#360)](https://archive.ics.uci.edu/dataset/360/air+quality).

---

## 📌 Project Overview

Certified air quality reference analyzers are expensive to deploy and maintain. This project explores **virtual sensing & forecasting**:

> *Can we accurately predict true hourly `CO(GT)` levels (mg/m³) using only cheaper metal oxide sensors, temperature/humidity readings, and time features—and how do ML models compare against a classical time-series model (SARIMA)?*

---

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


## 🏆 Key Takeaway
Random Forest (best RMSE 0.740, R² 0.695) and XGBoost (best MAE 0.508) vastly outperformed SARIMA (RMSE: 1.300, R²: 0.060) because they leverage live gas sensor and weather readings instead of relying solely on historical CO(GT) values.

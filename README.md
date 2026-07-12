# Engine-Failure-IoT-Predictive-Maintenance-Model

## Overview
Built a predictive maintenance model for an IIoT (Industrial IoT) use case, using engine sensor data to classify whether an engine is operating normally or requires maintenance. Analyzed **19,535 sensor records** across 6 parameters (Engine RPM, Lub Oil Pressure, Fuel Pressure, Coolant Pressure, Lub Oil Temp, Coolant Temp) and benchmarked 5 classification algorithms with different sampling strategies.

**Best model: Random Forest (base/original)** — achieved **94.4% recall** and **89.5% accuracy** on the test set, successfully catching the vast majority of engine failures before they occur.

## Business Problem
Unexpected engine failures cause costly repairs, downtime, and safety risks for vehicle owners and fleet operators. The goal was to build a model that predicts engine failure risk from real-time sensor data, enabling proactive maintenance instead of reactive repairs.

## Dataset
- **19,535 records**, 7 columns, no missing values
- Target: `Engine Condition` (0 = Normal, 1 = Faulty) — **62% faulty / 38% normal**
- Features: Engine RPM, Lub Oil Pressure, Fuel Pressure, Coolant Pressure, Lub Oil Temp, Coolant Temp

## Methodology
1. **EDA & Outlier Treatment** — Engine RPM, Fuel Pressure, Coolant Pressure, and Lub Oil Temp were right-skewed with outliers, capped using the IQR method
2. **Multicollinearity Check** — Identified severe hidden multicollinearity between Lub Oil Temp and Coolant Temp via VIF analysis; dropped Coolant Temp to stabilize the baseline logistic regression model
3. **Model Benchmarking** — Compared Logistic Regression, Decision Tree, Bagging, Random Forest, AdaBoost, and Gradient Boosting classifiers
4. **Sampling Strategy Testing** — Evaluated original, oversampled, and undersampled data; found that **artificial balancing degraded performance** — the base (unsampled) Random Forest performed best
5. **Hyperparameter Tuning** — Tuned Random Forest, Gradient Boosting, and AdaBoost via grid search; tuned models did not outperform the base Random Forest

## Key Results

| Model | Test Accuracy | Test Recall | Test Precision |
|---|---|---|---|
| **Random Forest (Original)** | **0.895** | **0.944** | **0.895** |
| Bagging (Original) | 0.874 | 0.896 | 0.903 |
| Gradient Boosting (Original) | 0.681 | 0.856 | 0.703 |
| AdaBoost (Original) | 0.676 | 0.843 | 0.703 |
| Decision Tree (Original) | 0.657 | 0.896 | 0.671 |

*(Full comparison of 18 model/sampling combinations available in the notebook)*

## Key Insights
- **Engine RPM is the strongest predictor of failure** — faulty engines consistently run at noticeably lower RPM; below ~1000 RPM, engines are overwhelmingly faulty
- **Fuel Pressure is the second strongest signal** — faulty engines show a higher median and wider spread
- **Temperature and oil pressure are poor predictors** — healthy and faulty engines show nearly identical distributions for these metrics, with Lub Oil Temp and Coolant Temp carrying almost entirely overlapping (multicollinear) information
- **Artificial data balancing hurt performance** — oversampling and undersampling both reduced test accuracy and recall compared to the original, imbalanced data
- **Feature importance (Random Forest):** Engine RPM (~72–79%) and Fuel Pressure (~16–18%) drove nearly all predictive power; Coolant Pressure and Coolant Temp contributed ~0%

## Recommendations
1. **Deploy the base Random Forest model** — catches 94.4% of engine failures before they occur, directly reducing unplanned breakdowns and repair costs
2. **Prioritize investment in RPM and Fuel Pressure sensors** — these are the two metrics that actually drive prediction accuracy
3. **Reduce temperature sensor monitoring frequency** — oil and coolant temperature are redundant; less frequent tracking can cut storage/cloud costs without hurting model accuracy
4. **Avoid artificial data balancing** in future iterations — the raw, natural class distribution produced the best-performing model

## Tools Used
Python (Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn) — Logistic Regression, Decision Tree, Random Forest, Bagging, AdaBoost, Gradient Boosting, IQR outlier treatment, VIF multicollinearity analysis, SMOTE/undersampling, GridSearchCV

## Files
- 📓 [`AdityaShinde_EngineFailurePrediction_FinalReport.ipynb`](AdityaShinde_EngineFailurePrediction_FinalReport.ipynb) — full notebook with code, EDA, and model training
- 📄 [`AdityaShinde_EngineFailurePrediction_FinalReport.pdf`](AdityaShinde_EngineFailurePrediction_FinalReport.pdf) — formatted report with all charts and results
- 📊 `engine_data.csv` — dataset

# Trained-models
Using NASA's turbojet engine dataset and dataset for the Airport traffic monitoring, we have created an AI model that can manage an Airport system. The model returns the remaining useful life of an aircrafts engine based on the 21 different sensor values that we use and it also returns the estimated traffic.


# Airport Management & Engineering Analytics ✈️

This repository contains a suite of Artificial Intelligence and Machine Learning solutions developed to optimize airport operations and aviation safety. The project focuses on two primary domains: Predictive Maintenance for engine health and Predictive Analytics for passenger traffic management.

## 🚀 Key Sub-Projects

### 1. Aircraft Engine Remaining Useful Life (RUL) Prediction
Developed a model using the **NASA C-MAPSS dataset** to forecast the number of operational cycles remaining before an engine requires maintenance.
* **Domain:** Industrial IoT & Predictive Maintenance.
* **Dataset:** High-dimensional sensor telemetry (temperatures, pressures, fan speeds).
* **Goal:** Shifting from reactive to proactive maintenance to prevent in-flight engine failures.

### 2. Air Traffic & Passenger Volume Forecasting
A regression-based analytics pipeline designed to predict passenger counts to optimize airport staffing and resource allocation.
* **Models Benchmarked:** Linear Regression, Random Forest, Gradient Boosting.
* **Top Performance:** Achieved an **R² Score of 0.992** using Random Forest Regressor.
* **Metrics:** Evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) to ensure high reliability.
* **Key Features:** Automated data alignment, One-Hot Encoding for categorical airline data, and robust feature scaling.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Science:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Model Persistence:** Joblib (used for exporting trained models and feature lists for UI integration)
* **Environment:** Linux (Bash), Jupyter Notebook, Windows CMD

## 📂 Project Structure
```text
├── notebooks/
│   ├── AI_PROJECT_v1.ipynb       # Aircraft Engine RUL logic
│   └── Air_Traffic_Analytics.ipynb # Passenger count prediction pipeline
├── models/
│   ├── passenger_rf_model.pkl    # Serialized Random Forest model
│   └── passenger_feature_list.pkl # Exported features for data alignment
├── data/
│   ├── processed_csv_data/       # Preprocessed engine telemetry
│   └── air_traffic_preprocessed.csv
└── README.md

⚙️ Setup & Installation
1. Clone the repository
git clone [https://github.com/Airport-Management-System-Project/Trained-models.git](https://github.com/Airport-Management-System-Project/Trained-models.git)
cd Trained-models
2. install requirements
pip install pandas numpy scikit-learn matplotlib seaborn joblib
3. Usage:
To explore the air traffic analytics and regression benchmarks, open the Jupyter notebook:
jupyter notebook notebooks/Air_Traffic_Analytics.ipynb


📊 Methodology Highlights
Feature Engineering: Implemented strict column alignment between training and testing sets to ensure model stability.

Robust Preprocessing: Handled high-cardinality categorical variables (Operating Airlines, Regions) using optimized dummy variable encoding.

Model Selection: Utilized a comparison-based approach to determine the most effective regressor for complex, non-linear traffic patterns.

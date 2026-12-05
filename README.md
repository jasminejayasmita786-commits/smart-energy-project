<p align="center">
  <img src="docs/assets/banner.png" alt="Home Energy Atelier: Smart Home Energy Consumption Prediction using Machine Learning" width="100%">
</p>

<h1 align="center">
  <img src="docs/assets/logo.svg" alt="Home Energy Atelier logo" width="44" valign="middle">
  &nbsp;Smart Home Energy Consumption Prediction
</h1>

<p align="center">
  <b>Machine Learning regression project that predicts appliance energy use (kWh) and electricity cost (₹) for smart homes</b><br>
  5th Semester · Machine Learning (MLC) · Team Project
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.15-5a1626?style=flat-square&logo=python&logoColor=ecd8c3">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.9-7a2638?style=flat-square&logo=scikitlearn&logoColor=ecd8c3">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-3.1-9c4a55?style=flat-square&logo=pandas&logoColor=ecd8c3">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.165-5a1626?style=flat-square&logo=fastapi&logoColor=ecd8c3">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.67-7a2638?style=flat-square&logo=streamlit&logoColor=ecd8c3">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-Notebook-9c4a55?style=flat-square&logo=jupyter&logoColor=ecd8c3">
</p>

---

## Project Submission

| # | Deliverable | Location |
|---|---|---|
| 1 | Project Report (PDF) | [`1_Project_Report/Home_Energy_Atelier_Project_Report.pdf`](1_Project_Report/Home_Energy_Atelier_Project_Report.pdf) |
| 2 | Project Presentation (PPTX) | [`2_Project_Presentation/Home_Energy_Atelier_Presentation.pptx`](2_Project_Presentation/Home_Energy_Atelier_Presentation.pptx) (speaker notes and viva questions: [`Speaker_Notes_and_Viva_Questions.docx`](2_Project_Presentation/Speaker_Notes_and_Viva_Questions.docx)) |
| 3 | Project Dataset | [`3_Project_Dataset/smart_home_energy_consumption_large.csv`](3_Project_Dataset/smart_home_energy_consumption_large.csv) (complete, 100,000 rows) |
| 4 | Project Source Code (Jupyter Notebook) | [`4_Project_Source_Code/energy_model.ipynb`](4_Project_Source_Code/energy_model.ipynb) |

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Team Members](#2-team-members)
3. [Why This Idea](#3-why-this-idea)
4. [Problem Statement and Objectives](#4-problem-statement-and-objectives)
5. [Dataset](#5-dataset)
6. [Methodology: How It Was Implemented](#6-methodology-how-it-was-implemented)
7. [Results](#7-results)
8. [Key Findings](#8-key-findings)
9. [Web Application](#9-web-application)
10. [Tech Stack](#10-tech-stack)
11. [System Architecture](#11-system-architecture)
12. [Project Structure](#12-project-structure)
13. [How to Run](#13-how-to-run)
14. [API Reference](#14-api-reference)
15. [Future Scope](#15-future-scope)
16. [Learning Outcomes](#16-learning-outcomes)
17. [Acknowledgements](#17-acknowledgements)

---

## 1. Project Overview

**Home Energy Atelier** is an end-to-end **machine learning** project that predicts how much electricity a household appliance uses in a single reading (in **kWh**) and converts it into an estimated **cost in Indian Rupees** (₹8 per kWh by default).

The project covers the full ML lifecycle:

- **Data analysis** of 100,000 smart-home appliance readings
- **Feature engineering** and **one-hot encoding**
- **Training and comparing four regression models**: Linear Regression, Polynomial Regression (degree 2), Decision Tree and Random Forest
- **Hyperparameter tuning** with `GridSearchCV` and **cross-validation**
- **Evaluation** with MAE, MSE, RMSE and R²
- **Model deployment** through a **FastAPI** REST API and an interactive **web dashboard**, plus a **Streamlit** app

| At a glance | |
|---|---|
| Problem type | Supervised learning, regression |
| Target | `Energy Consumption (kWh)` |
| Dataset size | 100,000 rows × 8 columns |
| Models | Linear, Polynomial (deg 2), Decision Tree, Random Forest |
| Best test R² | **0.7576** (Polynomial Regression) |
| Practical ceiling | R² ≈ 0.7575 (appliance-average benchmark) |
| Deployment | FastAPI + HTML/CSS/JS frontend, Streamlit app |

---

## 2. Team Members

| # | Name |
|---|---|
| 1 | **Sabina Khan** |
| 2 | **Ayush Kumar** |
| 3 | **Anshuman Barik** |
| 4 | **Jasmine Jayasmita** |

Course: **Machine Learning (MLC)**, 5th Semester

---

## 3. Why This Idea

- **Electricity bills are a monthly concern for every household.** Most people know their total bill but not which appliance is responsible for it.
- **Smart homes generate data but rarely explain it.** Smart plugs and meters record usage, yet that data is seldom turned into simple, actionable predictions.
- **Energy efficiency is a sustainability goal.** Knowing which appliances drive consumption helps families cut waste and lower their carbon footprint.
- **It is a clean, realistic regression problem.** It mixes categorical data (appliance, season), time data (date, hour) and numeric data (temperature, household size), so it exercises every core ML skill in the syllabus: preprocessing, encoding, model selection, tuning and evaluation.
- **The result is useful to a non-technical user.** The final app answers a plain question: *"How much will running this appliance cost me?"*

---

## 4. Problem Statement and Objectives

**Problem statement:** Given an appliance type, the date and time of use, the outdoor temperature, the season and the household size, predict the energy consumed in that reading (kWh) and estimate its cost.

**Objectives**

1. Explore and understand the dataset, and identify which features actually drive energy use.
2. Engineer time-based features (`hour`, `month`, `day_of_week`) and encode categorical features.
3. Train and compare **four regression algorithms** on the same 80/20 train-test split.
4. Tune tree-based models with **GridSearchCV** to prevent overfitting.
5. Evaluate every model with **MAE, MSE, RMSE and R²** and report the results in one table.
6. Deploy the trained models in an interactive application with cost estimation.

---

## 5. Dataset

- **Source:** [Smart Home Energy Consumption, Kaggle](https://www.kaggle.com/datasets/mexwell/smart-home-energy-consumption)
- **File:** [`3_Project_Dataset/smart_home_energy_consumption_large.csv`](3_Project_Dataset/smart_home_energy_consumption_large.csv)
- **Size:** 100,000 rows × 8 columns, **0 missing values**, **0 duplicate rows**
- **Period:** 1 Jan 2023 to 31 Dec 2023, 500 homes

| Column | Type | Description | Used as |
|---|---|---|---|
| `Home ID` | Integer | Home identifier (1–500) | **Dropped** (identifier, not a feature) |
| `Appliance Type` | Categorical (10) | Fridge, Oven, Dishwasher, Heater, Microwave, Air Conditioning, Computer, TV, Washing Machine, Lights | One-hot encoded |
| `Energy Consumption (kWh)` | Float | Energy used in the reading (0.10–5.00) | **Target** |
| `Time` | `HH:MM` | Time of the reading | → `hour` |
| `Date` | `YYYY-MM-DD` | Date of the reading | → `month`, `day_of_week` |
| `Outdoor Temperature (°C)` | Float | −10 to 40 °C | Numeric feature |
| `Season` | Categorical (4) | Winter, Spring, Summer, Fall | One-hot encoded |
| `Household Size` | Integer | 1–5 people | Numeric feature |

The full data dictionary is in [`3_Project_Dataset/data_dictionary.md`](3_Project_Dataset/data_dictionary.md).

---

## 6. Methodology: How It Was Implemented

```mermaid
flowchart TB
    subgraph P1 ["1 · Data preparation"]
        direction LR
        A[Raw CSV<br/>100,000 rows] --> B[Drop Home ID]
        B --> C[Feature engineering<br/>hour · month · day_of_week]
        C --> D[One-hot encoding<br/>Appliance · Season]
        D --> E[80/20 split<br/>random_state = 42]
    end
    subgraph P2 ["2 · Modelling and deployment"]
        direction LR
        F[Train 4 regressors] --> G[GridSearchCV<br/>tree models]
        G --> H[Evaluate<br/>MAE · MSE · RMSE · R²]
        H --> I[Save models<br/>joblib]
        I --> J[FastAPI web app<br/>+ Streamlit]
    end
    P1 --> P2
```

### Step 1: Exploratory Data Analysis (EDA)
Checked distributions, missing values, duplicates and correlations. Energy use differs sharply by appliance, while temperature, season and household size show correlations of ≈ 0 with the target.

### Step 2: Feature Engineering
- Dropped `Home ID`, an identifier with no predictive meaning.
- Extracted `hour` from `Time`, and `month` and `day_of_week` from `Date`.

### Step 3: Encoding and Scaling
- **One-hot encoded** `Appliance Type` and `Season` with `drop_first=True` to avoid the dummy-variable trap.
- Applied **`StandardScaler`** inside a scikit-learn **`Pipeline`** for the linear and polynomial models, so scaling is learned from training data only (no data leakage).

### Step 4: Train-Test Split
80% training (80,000 rows) and 20% testing (20,000 rows), `random_state=42` for reproducibility.

### Step 5: Model Training

| Model | Description | Configuration |
|---|---|---|
| **Linear Regression** | Fits a straight-line relationship | `StandardScaler` → `LinearRegression` |
| **Polynomial Regression** | Adds squared and interaction terms (170 features) | `StandardScaler` → `PolynomialFeatures(degree=2)` → `LinearRegression` |
| **Decision Tree Regressor** | Splits data with if/else rules | Tuned: `max_depth=12`, `min_samples_leaf=200` |
| **Random Forest Regressor** | Averages many bootstrapped trees | Tuned: `n_estimators=200`, `max_depth=12`, `min_samples_leaf=20` |

### Step 6: Hyperparameter Tuning
- **Decision Tree:** `GridSearchCV` with 5-fold cross-validation over `max_depth` ∈ {3, 5, 8, 12, 16, None} and `min_samples_leaf` ∈ {1, 10, 50, 200}.
- **Random Forest:** `GridSearchCV` with 3-fold cross-validation over `n_estimators` ∈ {100, 200}, `max_depth` ∈ {8, 12, None} and `min_samples_leaf` ∈ {5, 20}.
- Scoring metric: negative RMSE.

### Step 7: Evaluation and Deployment
- All models were scored on the held-out test set with **MAE, MSE, RMSE and R²**.
- The final models and the preprocessing pipeline are saved with **joblib** by a reproducible training script ([`src/train.py`](src/train.py)).
- The saved models are served through a **FastAPI** backend to the web app.

---

## 7. Results

Test-set performance on 20,000 held-out readings:

| Model | MAE | MSE | RMSE | R² | Train R² |
|---|---|---|---|---|---|
| Linear Regression | **0.4760** | 0.3411 | 0.5840 | 0.7575 | 0.7553 |
| Polynomial Regression (deg 2) | **0.4760** | **0.3410** | **0.5839** | **0.7576** | 0.7556 |
| Decision Tree (tuned) | 0.4769 | 0.3434 | 0.5860 | 0.7559 | 0.7572 |
| Random Forest (tuned) | 0.4764 | 0.3419 | 0.5847 | 0.7569 | 0.7659 |
| *Appliance-average benchmark* | – | – | 0.5840 | 0.7575 | – |

- **Best model:** Polynomial Regression (R² = 0.7576), but all four models are within **0.0017 R²** of each other. In practice they tie.
- **No overfitting:** train and test R² are almost equal for every model.

<p align="center">
  <img src="outputs/05_model_comparison.png" alt="Bar charts comparing MAE, MSE, RMSE and R² of the four regression models" width="100%">
</p>

<details>
<summary><b>More plots from the notebook</b> (click to expand)</summary>

| | |
|---|---|
| <img src="outputs/02_energy_by_appliance.png" alt="Energy consumption by appliance type"> | <img src="outputs/06_actual_vs_predicted.png" alt="Actual vs predicted energy for each model"> |
| <img src="outputs/09_feature_importance.png" alt="Feature importance of tree models"> | <img src="outputs/04_decision_tree_tuning.png" alt="Decision tree GridSearchCV tuning curve"> |
| <img src="outputs/03_correlation_heatmap.png" alt="Correlation heatmap of numeric features"> | <img src="outputs/08_residual_distribution.png" alt="Residual distribution of each model"> |

</details>

---

## 8. Key Findings

1. **Appliance type explains about 75% of the variation in energy use.** Simply predicting each appliance's average consumption already gives R² ≈ 0.7575.
2. **Heaters and air conditioners** use 2–5 kWh per reading, **fridges** only 0.1–0.5 kWh, and every other appliance 0.2–2 kWh.
3. **Temperature, season, household size and time of day have almost no effect.** Their correlations with energy use are ≈ 0, and the models give them near-zero importance.
4. **All four models perform the same.** Once appliance type is one-hot encoded, even linear regression can learn one average per appliance, so the extra flexibility of trees and forests does not help.
5. **The remaining ~25% of variation is noise.** Within each appliance, consumption is spread almost uniformly at random, which suggests the dataset is synthetic. Better accuracy needs richer data, not a more complex model.

---

## 9. Web Application

A custom web app, **Home Energy Atelier**, built with a burgundy **liquid-glass** design. It runs on FastAPI and plain HTML, CSS and JavaScript (no frameworks, hand-drawn SVG charts).

### Predict
Choose the appliance, date, time, temperature, household size and model. The season fills in automatically from the date. The app shows the predicted kWh, the cost in ₹, where the prediction falls among real readings, and all four models side by side. The **What if…** chart shows how the prediction changes as one input varies.

<p align="center"><img src="docs/assets/predict.png" alt="Predict tab: appliance selector, sliders, predicted kWh and cost" width="100%"></p>

### Compare
Metrics table, a switchable metric chart, a train-vs-test overfitting check, actual-vs-predicted scatter and residual distribution.

<p align="center"><img src="docs/assets/compare.png" alt="Compare tab: model metrics table and comparison charts" width="100%"></p>

### Insights
The key finding, feature importance (Random Forest, Decision Tree or linear coefficients), consumption ranges per appliance and correlations.

<p align="center"><img src="docs/assets/insights.png" alt="Insights tab: 75.6% explained by appliance type, feature importance and appliance ranges" width="100%"></p>

### Planner
Add predictions with "uses per day" to get the **daily and monthly kWh and bill**, each appliance's share, an adjustable tariff and **CSV export**.

<p align="center"><img src="docs/assets/planner.png" alt="Planner tab: daily and monthly energy and cost totals" width="100%"></p>

A simpler **Streamlit** version of the app (`app.py`) is also included, with Predict, Model Comparison and Insights tabs.

---

## 10. Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.15, JavaScript (ES2020), HTML5, CSS3 |
| **Data analysis** | pandas, NumPy |
| **Machine learning** | scikit-learn (LinearRegression, PolynomialFeatures, DecisionTreeRegressor, RandomForestRegressor, GridSearchCV, Pipeline, ColumnTransformer, OneHotEncoder, StandardScaler) |
| **Visualisation** | Matplotlib (notebook plots), custom SVG charts (web app) |
| **Model persistence** | joblib |
| **Backend / API** | FastAPI, Uvicorn, Pydantic |
| **Frontend** | Vanilla HTML/CSS/JS, CSS `backdrop-filter` + SVG filters for the liquid-glass effect |
| **Alternate UI** | Streamlit |
| **Development** | Jupyter Notebook, Git, GitHub, VS Code |

**Keywords:** Machine Learning, Supervised Learning, Regression Analysis, Feature Engineering, One-Hot Encoding, Hyperparameter Tuning, Cross-Validation, Random Forest, Decision Tree, Polynomial Regression, Model Evaluation, REST API, Data Visualisation, Energy Analytics, Smart Home, Python.

---

## 11. System Architecture

```mermaid
flowchart TB
    subgraph Training ["Offline: training (src/train.py)"]
        CSV[(Dataset CSV)] --> PRE[Preprocessing pipeline<br/>src/features.py]
        PRE --> M1[Linear] & M2[Polynomial] & M3[Decision Tree] & M4[Random Forest]
        M1 & M2 & M3 & M4 --> JOB[(models/*.joblib)]
    end
    subgraph Serving ["Online: serving"]
        JOB --> API[FastAPI server<br/>server.py]
        API -->|JSON| UI[Web app<br/>frontend/]
        JOB --> ST[Streamlit app<br/>app.py]
    end
    USER((User)) --> UI
    USER --> ST
```

---

## 12. Project Structure

```
smart-energy-project/
├── 1_Project_Report/
│   └── Home_Energy_Atelier_Project_Report.pdf         # Project report (PDF)
├── 2_Project_Presentation/
│   ├── Home_Energy_Atelier_Presentation.pptx          # 10-slide presentation
│   └── Speaker_Notes_and_Viva_Questions.docx          # Speaker notes + predicted viva Q&A
├── 3_Project_Dataset/
│   ├── smart_home_energy_consumption_large.csv        # Complete Kaggle dataset (100,000 rows)
│   └── data_dictionary.md                             # Column descriptions
├── 4_Project_Source_Code/
│   └── energy_model.ipynb      # EDA, training, tuning, evaluation (explained step by step)
├── src/
│   ├── features.py             # Shared preprocessing pipeline
│   └── train.py                # Reproducible training script → models/
├── models/                     # Saved preprocessor + 4 models (joblib) + metadata.json
├── outputs/                    # Plots and metrics tables
├── frontend/                   # Liquid-glass web app (index.html, styles.css, app.js)
├── docs/                       # README assets; report source (docs/report/report.html)
├── server.py                   # FastAPI backend + static file server
├── app.py                      # Streamlit app
└── requirements.txt            # Pinned dependencies
```

---

## 13. How to Run

**Prerequisites:** Python 3 (developed and tested on Python 3.15) and Git.

**1. Clone the repository**

```bash
git clone https://github.com/jasminejayasmita786-commits/smart-energy-project.git
```

```bash
cd smart-energy-project
```

**2. Create a virtual environment and install dependencies**

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of `.venv/bin/...`.

**3. (Optional) Retrain the models.** The trained models are already in `models/`.

```bash
.venv/bin/python -m src.train
```

**4. Start the web app** and open <http://localhost:8000>

```bash
.venv/bin/uvicorn server:app --port 8000
```

**Or start the Streamlit app** and open <http://localhost:8501>

```bash
.venv/bin/streamlit run app.py
```

**Or open the notebook**

```bash
.venv/bin/jupyter notebook 4_Project_Source_Code/energy_model.ipynb
```

---

## 14. API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/meta` | Appliances, seasons, models, per-model RMSE/R² and appliance statistics |
| `POST` | `/api/predict` | Predicted kWh from all four models for one set of inputs |
| `POST` | `/api/sweep` | "What if" predictions while varying temperature, hour, household size or month |
| `GET` | `/api/evaluation` | Test-set metrics, sampled predictions, residuals, feature importance, correlations |

Example request:

```bash
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d '{"appliance":"Heater","date":"2023-07-15","time":"18:00","temperature":25,"household":3}'
```

Interactive API docs are available at <http://localhost:8000/docs> while the server is running.

---

## 15. Future Scope

- **Richer, real-world data:** add appliance power rating (watts), usage duration, appliance age and star rating, and real smart-meter readings. This is the biggest opportunity, since current features cap accuracy at R² ≈ 0.76.
- **Time-series forecasting:** predict a household's next-day or next-month consumption with models such as ARIMA, Prophet or LSTM.
- **Gradient boosting models:** try XGBoost, LightGBM or CatBoost once richer features are available.
- **Live IoT integration:** stream readings from smart plugs or MQTT sensors for real-time predictions and alerts.
- **Anomaly detection:** flag unusual spikes that may indicate a faulty appliance or energy waste.
- **Personalised recommendations:** suggest cheaper times of day to run heavy appliances, especially under time-of-day tariffs.
- **Slab-based tariff calculator:** apply real Indian state electricity tariff slabs instead of a flat ₹/kWh rate.
- **Carbon footprint estimate:** convert kWh into CO₂ emissions to support sustainability goals.
- **Cloud deployment and mobile app:** host the API (Render, Railway or AWS) and build a mobile companion app.
- **Explainable AI:** add SHAP values to explain each individual prediction.

---

## 16. Learning Outcomes

- Framing a real problem as a **supervised regression** task.
- **Data preprocessing**: feature extraction from dates and times, one-hot encoding, and scaling without data leakage.
- Comparing **linear, polynomial and tree-based** models, and understanding the bias-variance trade-off.
- **Hyperparameter tuning** with `GridSearchCV` and k-fold **cross-validation**.
- Interpreting **MAE, MSE, RMSE and R²**, and recognising a **data-driven performance ceiling**.
- **Deploying ML models** with joblib, a REST API and an interactive user interface.

---

## 17. Acknowledgements

- Dataset: [Smart Home Energy Consumption](https://www.kaggle.com/datasets/mexwell/smart-home-energy-consumption) on Kaggle.
- Libraries: scikit-learn, pandas, NumPy, Matplotlib, FastAPI and Streamlit.
- Developed as an academic project for the **Machine Learning (MLC)** course, 5th Semester.

<p align="center">
  <img src="docs/assets/logo.svg" alt="" width="56"><br>
  <sub>Made by Sabina Khan · Ayush Kumar · Anshuman Barik · Jasmine Jayasmita</sub>
</p>

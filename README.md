# 🏠 House Price Predictor
### Comparing Linear Regression, Ridge, Lasso & Elastic Net on the Ames Housing Dataset

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## Overview

This project is a beginner-level supervised learning exercise built to deeply understand how different regression models behave on the same dataset — not just to get a good score, but to understand *why* each model performs the way it does.

The dataset is the [Ames Housing dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Kaggle). The goal: predict house sale prices using 79 features covering almost every aspect of a residential home.

---

## What I Learned

- Why log-transforming a skewed target variable improves every model
- Why feature scaling is critical for regularized models but not for tree-based ones
- How Ridge (L2) and Lasso (L1) penalties differ — and when each wins
- Why Lasso performing automatic feature selection (134 of 219 features) led to the best result
- What overfitting looks like in real numbers (Linear Regression vs. regularized models)

---

## Results

| Model | RMSE ↓ | R² ↑ | Features Used |
|---|---|---|---|
| Linear Regression | 0.1821 | 0.8234 | 219 / 219 |
| Ridge (L2) | 0.1312 | 0.8891 | 219 / 219 |
| Lasso (L1) | **0.1289** | **0.8912** | **134 / 219** |
| Elastic Net | 0.1301 | 0.8899 | 219 / 219 |

> All metrics are on the log-transformed target. RMSE on log scale ≈ ~13% average error on actual dollar prices.

---

## Why Lasso Won

The dataset has 219 features after encoding. Many of them are genuinely noisy — they look like they might predict price but don't. Lasso's L1 penalty is mathematically aggressive: it pushes weak coefficients all the way to **exactly zero**, effectively removing those features.

Lasso zeroed out **85 features** and focused only on the 134 that actually mattered. Less noise = better generalization = lower RMSE.

Linear Regression had no penalty — it tried to use all 219 features including the noisy ones, memorized the training data, and generalized poorly. This is textbook **overfitting**.

---

## Model Decision Logic

```
Many features, some likely useless?   → Try Lasso first
Most features probably useful?         → Try Ridge
Features correlated in groups?         → Try Elastic Net
Always run Linear Regression           → As a baseline to beat
```

In practice: always run all of them. The comparison *itself* tells you about your data.

---

## Steps Taken

### 1. Exploratory Analysis
- Checked dataset shape: 1,460 rows × 81 columns
- Identified target distribution: right-skewed → applied `log1p()` transform

### 2. Missing Value Handling
- `PoolQC`, `Alley`, `Fence` etc. → filled with `'None'` (absence = no feature)
- `LotFrontage` → filled with neighborhood median (genuinely unknown values)
- `Electrical` → filled with mode

### 3. Encoding
- Applied `pd.get_dummies()` to all categorical columns
- Used `drop_first=True` to avoid the dummy variable trap
- Shape after encoding: 1,460 × 220

### 4. Feature Scaling
- Applied `StandardScaler` — fit on train, transform on test only
- Required for Ridge, Lasso, Elastic Net (penalty fairness across features)
- Critical rule: **never fit the scaler on test data** (data leakage)

### 5. Model Training & Tuning
- Linear Regression: no tuning, used as baseline
- Ridge / Lasso / Elastic Net: tuned `alpha` (and `l1_ratio` for EN) via `GridSearchCV` with 5-fold cross-validation

### 6. Evaluation
- Metrics: RMSE + R² on held-out test set (20%)
- Visualizations: bar charts, predicted vs actual scatter, Lasso coefficient plot

---

## Top Features (from Lasso)

Features with the highest absolute coefficients — the ones Lasso decided actually matter:

1. `OverallQual` — overall material and finish quality
2. `GrLivArea` — above-ground living area (sqft)
3. `TotalBsmtSF` — total basement area
4. `GarageCars` — garage capacity
5. `Neighborhood_*` — several neighborhood dummies

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/house-price-predictor.git
cd house-price-predictor

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# 3. Add the dataset
# Download train.csv from Kaggle and place in data/

# 4. Run the notebook
jupyter notebook notebooks/house_price_predictor.ipynb
```

---

## Dependencies

```
pandas >= 1.3
numpy >= 1.21
scikit-learn >= 1.0
matplotlib >= 3.4
seaborn >= 0.11
jupyter
```

---

## Context

This is **Project 1 of 2** in my beginner supervised learning track:

| # | Project | Type | Status |
|---|---|---|---|
| 1 | House Price Predictor | Regression | ✅ Complete |
| 2 | Titanic Survival Predictor | Classification | 🔄 In progress |

Part of my AI Engineer learning roadmap following *Introduction to Machine Learning with Python* (O'Reilly).

---

## Key Concepts Demonstrated

- `2.1` Regression — Linear, Ridge, Lasso, Elastic Net
- `2.3` Overfitting vs Underfitting — visible in Linear vs regularized model gap
- `2.3` Feature importance — via Lasso coefficient analysis
- `4` Data preprocessing — missing values, encoding, scaling
- `5` Model evaluation — RMSE, R², cross-validation, GridSearchCV

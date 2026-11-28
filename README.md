# 🛒 Retail Demand Forecasting

Predicting how many units of a product a store will sell in a week, from its **product type**, **season**, **price**,
**promotion** and **holiday** status, using supervised regression with scikit-learn. Includes an interactive Streamlit
app for what-if analysis and pricing decisions.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-red)](https://streamlit.io/)

---

## Table of contents
- [Why demand forecasting?](#why-demand-forecasting)
- [What the model does](#what-the-model-does)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Key finding: feature engineering beats model complexity](#key-finding-feature-engineering-beats-model-complexity)
- [Time and space complexity](#time-and-space-complexity)
- [Interactive app](#interactive-app)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Limitations and future work](#limitations-and-future-work)

---

## Why demand forecasting?

Every retailer has to answer the same question every week: **how many units of each product will customers buy?**

- **Order too much** → cash is tied up in stock, shelf and warehouse space fill up, perishable goods are wasted.
- **Order too little** → stock-outs, lost sales and unhappy customers.

A good forecast supports **inventory planning**, **pricing** (what happens to sales if the price changes?),
**promotion planning** (how much uplift does a campaign bring?) and **seasonal planning** (staff, warehouse, supplier orders).

## What the model does

| Input | Example |
|---|---|
| Product type | Toys |
| Season | Winter |
| Price | $30 |
| On promotion? | Yes |
| Holiday week? | Yes |
| **→ Forecast weekly demand** | **≈ 1 181 units** |

The same toy in a normal summer week without promotion: **≈ 237 units**, about five times less.
Because the target is a continuous number, this is a **supervised regression** problem.

## Dataset

`data/retail_demand_dataset.xlsx`: **1 500 weekly records**, 7 columns. The data is synthetic but generated from
realistic retail mechanics (see `src/data_generator.py`, fixed seed for reproducibility):

| Column | Type | Description |
|---|---|---|
| `Product_Type` | categorical (6) | Electronics, Clothing, Groceries, Home_Kitchen, Toys, Sports |
| `Season` | categorical (4) | Winter, Spring, Summer, Autumn |
| `Price` | numeric (USD) | realistic range per product type (e.g. Groceries $1–25, Electronics $50–800) |
| `Promotion` | binary | product on promotion that week (≈ 26 % of records) |
| `Holiday_Week` | binary | week contains a public holiday (≈ 17 %, more often in winter) |
| `Demand` | numeric | **target**: units sold in the week (12 … 6 177, right-skewed) |

Demand follows a multiplicative model:

```
Demand = base(type) × season(type, season) × (Price / ref_price(type)) ^ (−elasticity(type))
         × promotion × holiday × noise
```

- **Price elasticity** differs per product: groceries are necessities (0.6), clothing is very price-sensitive (1.6).
- **Seasonality** depends on the product: toys and electronics peak in winter, sports goods in summer.
- **≈ 3 % missing values** (price, season) are included to make the cleaning step realistic.

![Exploratory data analysis](figures/eda.png)
![Mean demand by product type and season](figures/season_heatmap.png)

## Approach

1. **Cleaning:** duplicate check; missing `Price` → median, missing `Season` → most frequent value.
2. **Encoding and scaling:** one-hot encoding for `Product_Type` and `Season`, z-score scaling for `Price`.
3. **Leak-free pipeline:** all preprocessing lives in a scikit-learn `Pipeline` / `ColumnTransformer`, fitted on the
   training data only.
4. **Split:** 70 % training / 30 % test (`random_state=42`); the test set is used once, at the end.
5. **Models**, tuned with 5-fold cross-validated grid search:
   - **Linear Regression**: parametric baseline
   - **K-Nearest Neighbors Regressor**: instance-based (best: k = 15, distance weighting)
   - **Random Forest Regressor**: tree ensemble (best: 100 trees, unlimited depth)
6. **Feature engineering:** `log(Price)`, `log(1 + Demand)` and pairwise interaction terms (13 → 91 features).
7. **Evaluation:** MAE, MSE, RMSE, R² on the test set, plus 5-fold cross-validated R².

## Results

| Model | MAE | RMSE | R² (test) | CV R² (5-fold) |
|---|---:|---:|---:|---:|
| **Linear Regression + log + interactions** | **115.1** | **296.0** | **0.893** | **0.879 ± 0.081** |
| Random Forest | 145.9 | 318.1 | 0.877 | 0.846 ± 0.069 |
| KNN Regressor | 224.3 | 450.9 | 0.753 | 0.736 ± 0.081 |
| Linear Regression (plain) | 437.1 | 704.9 | 0.395 | 0.381 ± 0.054 |

![Predicted vs actual](figures/pred_vs_actual.png)

With the original features, **Random Forest** is the clear winner: its trees learn the non-linear price effect and the
product type × season interactions automatically. Price is by far the most important feature, followed by product type
and season:

![Random Forest feature importance](figures/feature_importance.png)

## Key finding: feature engineering beats model complexity

Plain Linear Regression fails (R² = 0.395) because demand reacts to price **multiplicatively** (a power law) and each
product type has its **own** price sensitivity and seasonal pattern.

Taking logarithms turns the power law into a straight line: `log(Demand) = c − ε · log(Price) + …`.
Adding **interaction terms** (e.g. `log(Price) × Toys`, `Toys × Winter`) gives every product its own slope.
With these two changes the **simplest model becomes the most accurate one** (R² 0.395 → **0.893**), better than
Random Forest, while staying tiny (≈ 5 KB) and fully interpretable.

![Linear Regression before and after feature engineering](figures/lr_before_after.png)

## Time and space complexity

n = training samples, d = features, k = neighbours, T = trees.

| Model | Training | Prediction (per query) | Model size | Measured (n = 1 050) |
|---|---|---|---|---|
| Linear Regression | O(n·d² + d³) | O(d) | O(d) | ~14 ms · 3 KB |
| KNN (KD-tree) | O(d·n·log n) | ≈ O(k·log n) | O(n·d) | ~15 ms · 141 KB |
| Random Forest | O(T·d′·n·log n) | O(T·log n) | O(T·n) | ~219 ms · 9 MB |

The theory was checked empirically by training on 500 → 8 000 records: KNN and Random Forest memory grow linearly with n,
Random Forest has the fastest-growing training time, Linear Regression stays constant in size.

![Scalability](figures/scalability.png)

## Interactive app

`app.py` is a Streamlit app built on the two best models:

- forecast weekly demand and expected revenue for any product, season, price, promotion and holiday combination
- **demand curve** across the price range, with the **revenue-maximising price**
- the same product across all four seasons
- switch between Linear Regression (engineered) and Random Forest
- model performance table and dataset preview

![Predicted demand curve](figures/demand_curve.png)

## Getting started

```bash
git clone https://github.com/<your-username>/retail-demand-forecasting.git
cd retail-demand-forecasting

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/train.py        # train and print test-set metrics
streamlit run app.py       # open the app at http://localhost:8501
```

**Notebook:** `notebooks/retail_demand_forecasting.ipynb` contains every experiment with its outputs: EDA,
hyperparameter tuning, evaluation, feature engineering, timing and memory measurements and sample tests.
It runs locally or in Google Colab (upload `data/retail_demand_dataset.xlsx` when asked; if you skip the upload, the
dataset is regenerated with the same seed).

## Project structure

```
retail-demand-forecasting/
├── app.py                      Streamlit app
├── requirements.txt
├── data/
│   └── retail_demand_dataset.xlsx
├── notebooks/
│   └── retail_demand_forecasting.ipynb   full analysis with outputs
├── src/
│   ├── data_generator.py       reproducible dataset generator
│   ├── model.py                preprocessing, models, validated prediction
│   └── train.py                command-line training and evaluation
└── figures/                    plots used in this README
```

## Limitations and future work

- The data is **synthetic**: it follows realistic retail mechanics but is not real point-of-sale data.
- Each record is an independent week; there are no **time-series** features yet (last weeks' sales, trend).
- Next steps: real sales data, lag features, weather and competitor prices, gradient boosting models
  (XGBoost / LightGBM), prediction intervals instead of point forecasts.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit

---

**Author:** Bora Yıldız

"""Shared data loading, preprocessing and model definitions for the app and train script."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "retail_demand_dataset.xlsx"

FEATURES = ["Product_Type", "Season", "Price", "Promotion", "Holiday_Week"]
NUM, BIN, CAT = ["Price"], ["Promotion", "Holiday_Week"], ["Product_Type", "Season"]
PRODUCT_TYPES = ["Clothing", "Electronics", "Groceries", "Home_Kitchen", "Sports", "Toys"]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
RANDOM_STATE = 42


def load_data(path=DATA_FILE):
    """Load the Excel dataset; regenerate it with the same seed if the file is missing."""
    try:
        df = pd.read_excel(path)
    except FileNotFoundError:
        from data_generator import generate_retail_demand_data
        df = generate_retail_demand_data()
    missing = [c for c in FEATURES + ["Demand"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df.drop(columns=["Record_ID"], errors="ignore").drop_duplicates().dropna(subset=["Demand"])


def _preprocessor(log_price=False):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if log_price:
        num_steps.append(("log", FunctionTransformer(np.log)))
    num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ], sparse_threshold=0)


def build_models():
    """The two best models of the project."""
    lr_eng = Pipeline([
        ("pre", _preprocessor(log_price=True)),
        ("inter", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("reg", TransformedTargetRegressor(regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1)),
    ])
    rf = Pipeline([
        ("pre", _preprocessor()),
        ("reg", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    return {"Linear Regression + log + interactions": lr_eng, "Random Forest": rf}


def train_and_evaluate(df):
    X, y = df[FEATURES], df["Demand"].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
    models, rows = build_models(), []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        rows.append({"Model": name, "MAE": mean_absolute_error(y_te, p),
                     "RMSE": float(np.sqrt(mean_squared_error(y_te, p))), "R²": r2_score(y_te, p)})
    return models, pd.DataFrame(rows).set_index("Model")


def predict_demand(model, product_type, season, price, promotion=0, holiday_week=0):
    """Validated single forecast (units per week)."""
    if product_type not in PRODUCT_TYPES:
        raise ValueError(f"Unknown product type '{product_type}'")
    if season not in SEASONS:
        raise ValueError(f"Unknown season '{season}'")
    if price is None or price <= 0:
        raise ValueError("Price must be a positive number")
    row = pd.DataFrame([{"Product_Type": product_type, "Season": season, "Price": float(price),
                         "Promotion": int(promotion), "Holiday_Week": int(holiday_week)}])
    return max(0.0, float(model.predict(row)[0]))

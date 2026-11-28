"""Synthetic dataset generator for the Retail Demand Forecasting project.

The same function is embedded in the Colab notebook so the dataset can be
regenerated reproducibly if the Excel file is not available.
"""
import numpy as np
import pandas as pd

PRODUCT_TYPES = ["Electronics", "Clothing", "Groceries", "Home_Kitchen", "Toys", "Sports"]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]


def generate_retail_demand_data(n_samples=1500, missing_rate=0.03, random_state=42):
    """Create a realistic weekly retail demand dataset.

    Demand (units sold per week) is generated with a multiplicative model:
        demand = base(type) * season_effect(type, season) * (price / ref_price) ** (-elasticity)
                 * promotion_effect * holiday_effect * noise
    """
    rng = np.random.default_rng(random_state)

    # Typical price range (USD), reference price, base weekly demand and price elasticity per type
    profile = {
        #               min    max   ref   base  elasticity
        "Electronics":  (50,   800,  300,   60,  1.3),
        "Clothing":     (10,   150,   50,  220,  1.6),
        "Groceries":    (1,     25,    8,  900,  0.6),
        "Home_Kitchen": (15,   300,   80,  140,  1.1),
        "Toys":         (8,    120,   40,  180,  1.4),
        "Sports":       (15,   250,   90,  110,  1.2),
    }
    # Seasonal multipliers: product type x season interaction
    season_effect = {
        "Electronics":  {"Winter": 1.45, "Spring": 0.85, "Summer": 0.80, "Autumn": 1.10},
        "Clothing":     {"Winter": 1.30, "Spring": 1.05, "Summer": 0.75, "Autumn": 1.20},
        "Groceries":    {"Winter": 1.10, "Spring": 0.95, "Summer": 1.00, "Autumn": 0.95},
        "Home_Kitchen": {"Winter": 1.15, "Spring": 1.20, "Summer": 0.85, "Autumn": 0.90},
        "Toys":         {"Winter": 1.80, "Spring": 0.75, "Summer": 0.85, "Autumn": 0.90},
        "Sports":       {"Winter": 0.70, "Spring": 1.20, "Summer": 1.55, "Autumn": 0.85},
    }

    product = rng.choice(PRODUCT_TYPES, size=n_samples)
    season = rng.choice(SEASONS, size=n_samples)

    lo = np.array([profile[p][0] for p in product])
    hi = np.array([profile[p][1] for p in product])
    # log-uniform prices: many cheap items, fewer expensive ones (like real catalogues)
    price = np.exp(rng.uniform(np.log(lo), np.log(hi))).round(2)

    promotion = (rng.random(n_samples) < 0.25).astype(int)
    holiday_prob = np.where(season == "Winter", 0.35, 0.10)
    holiday = (rng.random(n_samples) < holiday_prob).astype(int)

    ref = np.array([profile[p][2] for p in product])
    base = np.array([profile[p][3] for p in product])
    elast = np.array([profile[p][4] for p in product])
    s_eff = np.array([season_effect[p][s] for p, s in zip(product, season)])
    promo_eff = np.where(promotion == 1, 1.35, 1.0)
    holiday_gain = np.where(product == "Toys", 0.60, np.where(product == "Groceries", 0.15, 0.25))
    hol_eff = 1.0 + holiday * holiday_gain
    noise = rng.lognormal(mean=0.0, sigma=0.15, size=n_samples)

    demand = base * s_eff * (price / ref) ** (-elast) * promo_eff * hol_eff * noise
    demand = np.clip(np.round(demand), 1, None).astype(int)

    df = pd.DataFrame({
        "Record_ID": np.arange(1, n_samples + 1),
        "Product_Type": product,
        "Season": season,
        "Price": price,
        "Promotion": promotion,
        "Holiday_Week": holiday,
        "Demand": demand,
    })

    # Inject missing values (real data is never complete) - only into feature columns
    if missing_rate > 0:
        for col, rate in [("Price", missing_rate), ("Season", missing_rate * 0.7)]:
            mask = rng.random(n_samples) < rate
            df.loc[mask, col] = np.nan
    return df


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "retail_demand_dataset.xlsx"
    data = generate_retail_demand_data()
    data.to_excel(out, index=False, sheet_name="Dataset")
    print(data.head(10))
    print(data.describe(include="all"))
    print(data.isna().sum())

# 🛒 Retail Demand Forecasting

by **Bora Yıldız**

Predicts the **weekly demand (units sold)** of a retail product from its *product type*, *season* and *price*
(plus *promotion* and *holiday week*) using supervised regression with scikit-learn.

![Predicted vs actual](figures/pred_vs_actual.png)

## Results (30 % test set)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression + log + interactions** | **115.1** | **296.0** | **0.893** |
| Random Forest | 145.9 | 318.1 | 0.877 |
| KNN Regressor | 224.3 | 450.9 | 0.753 |
| Linear Regression (plain) | 437.1 | 704.9 | 0.395 |

Key finding: with the original features Random Forest is best, but domain-based feature engineering
(log price, log demand and interaction terms) makes the simplest model the most accurate – and the cheapest.
The time/space complexity of all models is analysed theoretically and verified empirically in the notebook.

## Project structure

```
app.py                     Streamlit demo app
src/model.py               data loading, preprocessing, models, validated prediction
src/train.py               train + evaluate from the command line
src/data_generator.py      reproducible dataset generator (seed 42)
data/                      retail_demand_dataset.xlsx (1 500 records)
notebooks/                 full notebook with all experiments and outputs
figures/                   plots used in the report
```

## Run it locally

```bash
git clone https://github.com/<your-username>/retail-demand-forecasting.git
cd retail-demand-forecasting
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/train.py        # prints test-set metrics
streamlit run app.py       # opens http://localhost:8501
```

## Open the notebook in Google Colab

Open `notebooks/retail_demand_forecasting.ipynb` in Colab (File → Open notebook → GitHub)
and upload `data/retail_demand_dataset.xlsx` when asked (if you skip the upload, the dataset is regenerated with the same seed).

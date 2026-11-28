"""Train the two best models and print their test-set performance (run: python src/train.py)."""
from model import load_data, predict_demand, train_and_evaluate

if __name__ == "__main__":
    df = load_data()
    models, metrics = train_and_evaluate(df)
    print(metrics.round(3))
    best = models[metrics["R²"].idxmax()]
    print("\nExample forecast – Toys, Winter, $30, promotion, holiday week:",
          round(predict_demand(best, "Toys", "Winter", 30, 1, 1)), "units")

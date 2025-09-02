import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from clustering import perform_clustering
from prepare_data import clean_and_prepare_data
from load_data import load_and_merge_csvs
from modeling import train_model  # optional fallback

def evaluate_model(y_test, y_pred, X_test=None, model_name="model", output_dir="reports_and_visualizations/"):
    os.makedirs(output_dir, exist_ok=True)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "model": model_name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 2)
    }

    with open(os.path.join(output_dir, f"{model_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics saved for {model_name}:")
    print(metrics)

    # Scatterplot
    plt.figure()
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--", color="gray")
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.xlabel("Actual Rides")
    plt.ylabel("Predicted Rides")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"{model_name}_scatter.png"))
    plt.close()

    # Residuals
    residuals = y_test - y_pred
    plt.figure()
    sns.histplot(residuals, bins=30, kde=True)
    plt.title(f"{model_name}: Residuals Distribution")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"{model_name}_residuals.png"))
    plt.close()

    # Error by cluster
    if X_test is not None and "cluster_id" in X_test.columns:
        X_test = X_test.copy()
        X_test["error"] = residuals
        means = X_test.groupby("cluster_id")["error"].mean()
        means.plot(kind="bar", color="skyblue", title=f"{model_name}: Mean Error per Cluster")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{model_name}_cluster_errors.png"))
        plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pkl)")
    args = parser.parse_args()

    model_path = args.model
    model_name = os.path.splitext(os.path.basename(model_path))[0]  # e.g. random_forest_model

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load model
    model = joblib.load(model_path)

    # Load and prepare data
    df_raw = load_and_merge_csvs("data/raw")
    df_clean = clean_and_prepare_data(df_raw)
    df_clustered = perform_clustering(df_clean)

    # Prepare features
    grouped = df_clustered.groupby(["cluster_id", "hour", "weekday", "month"]).size().reset_index(name="rides")
    X = grouped[["cluster_id", "hour", "weekday", "month"]]
    y = grouped["rides"]

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    # Run evaluation
    evaluate_model(y_test, y_pred, X_test, model_name=model_name)



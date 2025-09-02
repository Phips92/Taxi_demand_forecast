import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
import pandas as pd
import json


def train_random_forest(X_train, y_train):
    return RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

def train_linear_regression(X_train, y_train):
    return LinearRegression().fit(X_train, y_train)

def train_gradient_boosting(X_train, y_train):
    return GradientBoostingRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

def train_knn(X_train, y_train):
    return KNeighborsRegressor(n_neighbors=5).fit(X_train, y_train)




def train_and_evaluate_all(df, output_dir="models", threshold_r2=0.80):
    os.makedirs(output_dir, exist_ok=True)

    # Aggregiere Zielgröße
    grouped = df.groupby(["cluster_id", "hour", "weekday", "month"]).size().reset_index(name="rides")
    X = grouped[["cluster_id", "hour", "weekday", "month"]]
    y = grouped["rides"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Modellfunktionen
    model_funcs = {
        "random_forest": train_random_forest,
        "linear_regression": train_linear_regression,
        "gradient_boosting": train_gradient_boosting,
        "knn": train_knn
    }

    results = {}

    for name, train_func in model_funcs.items():
        print(f"\nTraining: {name}")
        try:
            model = train_func(X_train, y_train)
            y_pred = model.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            results[name] = {"r2": r2, "mae": mae}

            print(f"R²: {r2:.3f} | MAE: {mae:.2f}")

            if r2 >= threshold_r2:
                path = os.path.join(output_dir, f"{name}_model.pkl")
                joblib.dump(model, path)
                print(f"Saved model: {path}")
            else:
                print("Not saved - performance below threshold.")
        except Exception as e:
            print(f"Failed to train {name}: {e}")


    # Save results to file
    report_path = os.path.join("reports_and_visualizations", "model_comparison.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved model comparison report to: {report_path}")

    return results

if __name__ == "__main__":
    from load_data import load_and_merge_csvs
    from prepare_data import clean_and_prepare_data
    from clustering import perform_clustering

    df_raw = load_and_merge_csvs("data/raw")
    df_clean = clean_and_prepare_data(df_raw)
    df_clustered = perform_clustering(df_clean)

    metrics = train_and_evaluate_all(df_clustered, output_dir="models", threshold_r2=0.85)
    print("\nZusammenfassung:")
    for model_name, scores in metrics.items():
        print(f"{model_name}: R² = {scores['r2']:.3f}, MAE = {scores['mae']:.2f}")








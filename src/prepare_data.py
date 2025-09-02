import pandas as pd
import os

def clean_and_prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich the input DataFrame:
    - Parse datetime
    - Drop invalid rows
    - Extract hour, weekday, month
    - Filter by NYC bounds

    Returns:
        Cleaned DataFrame
    """
    df["Date/Time"] = pd.to_datetime(df["Date/Time"], errors="coerce")
    df.dropna(subset=["Date/Time", "Lat", "Lon"], inplace=True)

    df["hour"] = df["Date/Time"].dt.hour
    df["weekday"] = df["Date/Time"].dt.dayofweek  # 0 = Monday
    df["month"] = df["Date/Time"].dt.month
    df["date"] = df["Date/Time"].dt.date

    nyc_bounds = {
        "lat_min": 40.5,
        "lat_max": 41.0,
        "lon_min": -74.3,
        "lon_max": -73.6
    }

    df_clean = df[
        (df["Lat"] >= nyc_bounds["lat_min"]) & (df["Lat"] <= nyc_bounds["lat_max"]) &
        (df["Lon"] >= nyc_bounds["lon_min"]) & (df["Lon"] <= nyc_bounds["lon_max"])
    ].copy()

    return df_clean


def save_prepared_data(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    from load_data import load_and_merge_csvs

    raw_df = load_and_merge_csvs("../data/raw")
    clean_df = clean_and_prepare_data(raw_df)
    save_prepared_data(clean_df, "../data/processed/cleaned_data_sample.csv")

    print(clean_df.shape)
    print(clean_df.head())


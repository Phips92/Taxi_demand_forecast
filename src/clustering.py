import pandas as pd
from sklearn.cluster import KMeans
import os

def perform_clustering(df: pd.DataFrame, n_clusters: int = 10) -> pd.DataFrame:
    """
    Add a cluster_id column to the DataFrame based on GPS coordinates.

    Parameters:
        df (pd.DataFrame): Cleaned input data with Lat and Lon columns
        n_clusters (int): Number of clusters to create

    Returns:
        pd.DataFrame: DataFrame with additional 'cluster_id' column
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    df["cluster_id"] = kmeans.fit_predict(df[["Lat", "Lon"]])
    return df

def save_clustered_data(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

if __name__ == "__main__":
    from prepare_data import clean_and_prepare_data
    from load_data import load_and_merge_csvs

    raw_df = load_and_merge_csvs("../data/raw")
    clean_df = clean_and_prepare_data(raw_df)
    clustered_df = perform_clustering(clean_df, n_clusters=10)
    save_clustered_data(clustered_df, "../data/processed/clustered_data.csv")

    print(clustered_df[["Lat", "Lon", "cluster_id"]].head())


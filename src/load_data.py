import pandas as pd
import glob
import os

def load_and_merge_csvs(data_dir: str, max_rows: int = 100_000) -> pd.DataFrame:
    """
    Load and merge CSV files from a directory, limiting total number of rows.
    
    Parameters:
        data_dir (str): Path to folder with data-*.csv files.
        max_rows (int): Max number of total rows to load across all files.

    Returns:
        pd.DataFrame: Combined DataFrame of all loaded rows.
    """
    csv_files = sorted(glob.glob(os.path.join(data_dir, "data-*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    rows_per_file = max_rows // len(csv_files)
    df_list = []
    for file in csv_files:
        df_part = pd.read_csv(file, nrows=rows_per_file)
        df_list.append(df_part)

    df = pd.concat(df_list, ignore_index=True)
    return df


if __name__ == "__main__":
    DATA_DIR = "../data/raw"
    df = load_and_merge_csvs(DATA_DIR)
    print(df.shape)
    print(df.head())


import pandas as pd
import numpy as np

def basic_info(df: pd.DataFrame):
    """Print basic info and return summary dict."""
    info = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isna().sum().to_dict()
    }
    print("Shape:", info["shape"])
    print("\nDtypes:\n", pd.Series(info["dtypes"]))
    print("\nNull counts:\n", pd.Series(info["null_counts"]))
    return info

def iqr_outlier_bounds(series: pd.Series, k: float = 1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return lower, upper

def count_outliers(series: pd.Series, k: float = 1.5):
    lower, upper = iqr_outlier_bounds(series, k=k)
    return int(((series < lower) | (series > upper)).sum())

def drop_strict_duplicates(df: pd.DataFrame):
    before = len(df)
    df2 = df.drop_duplicates()
    removed = before - len(df2)
    return df2, removed
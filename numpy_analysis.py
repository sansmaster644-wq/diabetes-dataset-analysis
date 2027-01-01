"""Reusable NumPy calculations for the diabetes dataset project."""
import numpy as np
import pandas as pd


def summarize_target(data: pd.DataFrame) -> dict:
    """Return descriptive NumPy statistics for the numeric target column."""
    values = data["target"].to_numpy(dtype=float)
    return {
        "mean": float(np.mean(values)),
        "population_std": float(np.std(values, ddof=0)),
        "maximum": float(np.max(values)),
        "maximum_position": int(np.argmax(values)),
    }


def label_upper_quartile(data: pd.DataFrame) -> np.ndarray:
    """Label target values at or above the 75th percentile."""
    values = data["target"].to_numpy(dtype=float)
    cutoff = np.percentile(values, 75)
    return np.where(values >= cutoff, "Above/Equal Q3", "Below Q3")


def normalize_target(data: pd.DataFrame) -> np.ndarray:
    """Normalize target values using NumPy broadcasting (z-score)."""
    values = data["target"].to_numpy(dtype=float)
    return (values - values.mean()) / values.std()


if __name__ == "__main__":
    from pathlib import Path

    csv_path = Path(__file__).parent / "data" / "diabetes.csv"
    if not csv_path.exists():
        print("Run analysis.py first to generate data/diabetes.csv.")
    else:
        frame = pd.read_csv(csv_path)
        for name, value in summarize_target(frame).items():
            print(f"{name}: {value}")
        print("Upper-quartile count:", int((label_upper_quartile(frame) == "Above/Equal Q3").sum()))
        print("Normalized mean:", float(normalize_target(frame).mean()))

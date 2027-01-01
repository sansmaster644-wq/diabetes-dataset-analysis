"""
Diabetes Dataset Analysis
Pandas: cleaning and tabular analysis.
NumPy: numerical calculations.
Matplotlib: visualizations.

The source dataset has no missing values. This script creates a reproducible
project copy with 30 intentionally inserted missing values to demonstrate
the assignment's data-cleaning requirements.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_PATH = DATA_DIR / "diabetes.csv"

# Create a reproducible CSV copy if it is not already present.
if not DATA_PATH.exists():
    source = load_diabetes(as_frame=True)
    data = source.frame.copy()
    data.columns = [c.strip().lower().replace(" ", "_") for c in data.columns]
    rng = np.random.default_rng(42)
    for column, count in {"bmi": 12, "bp": 10, "s5": 8}.items():
        indices = rng.choice(data.index.to_numpy(), size=count, replace=False)
        data.loc[indices, column] = np.nan
    data.to_csv(DATA_PATH, index=False)

# 1. Load and inspect.
df = pd.read_csv(DATA_PATH)
print("\n=== FIRST FIVE ROWS ===")
print(df.head())
print("\n=== DATASET SHAPE ===")
print(df.shape)
print("\n=== DATA TYPES ===")
print(df.dtypes)
print("\n=== MISSING VALUES BEFORE CLEANING ===")
print(df.isna().sum())

# 2. Clean missing values with median imputation.
for column in ["bmi", "bp", "s5"]:
    df[column] = df[column].fillna(df[column].median())
print("\n=== MISSING VALUES AFTER CLEANING ===")
print(df.isna().sum())

# 3. Select data with loc and iloc.
print("\n=== LOC: AGE AND BMI ===")
print(df.loc[0:4, ["age", "bmi"]])
print("\n=== ILOC: FIRST FIVE ROWS, FIRST FOUR COLUMNS ===")
print(df.iloc[:5, :4])

# 4. Filter using conditions on two columns.
filtered = df[(df["bmi"] > df["bmi"].median()) & (df["bp"] > df["bp"].median())]
print("\n=== ABOVE-MEDIAN BMI AND BP ===")
print(filtered.head())
print("Filtered rows:", len(filtered))

# 5. Create a calculated column and groups.
df["bmi_bp_product"] = df["bmi"] * df["bp"]
df["progression_group"] = pd.qcut(
    df["target"], q=3, labels=["Low", "Medium", "High"]
)

# 6. Sort and display the top five.
top_five = df.sort_values("target", ascending=False).head(5)
print("\n=== TOP FIVE TARGET VALUES ===")
print(top_five[["target", "bmi", "bp", "progression_group"]])

# 7. GroupBy with multiple statistics.
group_summary = df.groupby("progression_group", observed=False).agg(
    mean_target=("target", "mean"),
    mean_bmi=("bmi", "mean"),
    patient_count=("target", "count"),
)
print("\n=== GROUP SUMMARY ===")
print(group_summary)

# NumPy calculations.
values = df["target"].to_numpy(dtype=float)
print("\n=== NUMPY STATISTICS ===")
print("Mean:", round(values.mean(), 3))
print("Population standard deviation:", round(values.std(), 3))
print("Maximum:", round(values.max(), 3))
print("Position of maximum:", int(values.argmax()))

threshold = np.percentile(values, 75)
labels = np.where(values >= threshold, "Above/Equal Q3", "Below Q3")
print("75th percentile:", round(threshold, 3))
print("Values at/above Q3:", int((labels == "Above/Equal Q3").sum()))

normalized = (values - values.mean()) / values.std()
df["target_z_score"] = normalized
print("Normalized mean:", round(float(normalized.mean()), 6))
print("Normalized standard deviation:", round(float(normalized.std()), 6))

# Matplotlib charts.
plt.figure(figsize=(8, 5))
plt.hist(df["target"], bins=20, edgecolor="black")
plt.title("Distribution of Diabetes Disease Progression")
plt.xlabel("Target value")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(df["bmi"], df["target"], alpha=0.65)
plt.title("BMI vs. Diabetes Disease Progression")
plt.xlabel("BMI (standardized feature)")
plt.ylabel("Target value")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "bmi_vs_target.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
group_summary["mean_target"].plot(kind="bar", edgecolor="black")
plt.title("Mean Target by Progression Group")
plt.xlabel("Progression group")
plt.ylabel("Mean target value")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "group_mean_target.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.boxplot(
    [df.loc[df["progression_group"] == g, "target"] for g in ["Low", "Medium", "High"]],
    labels=["Low", "Medium", "High"],
)
plt.title("Target Distribution by Progression Group")
plt.xlabel("Progression group")
plt.ylabel("Target value")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_boxplot.png", dpi=180)
plt.close()

print("\nFour charts saved in the outputs/ folder.")

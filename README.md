# Diabetes Dataset Analysis with NumPy, Pandas, and Matplotlib

This project analyzes the diabetes regression dataset provided by scikit-learn. It demonstrates data inspection and cleaning with Pandas, numerical calculations with NumPy, and visualizations with Matplotlib.

## Dataset
- 442 observations, 10 numeric input features, and one continuous target.
- Source: [scikit-learn diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset).
- The original dataset has no missing values. To demonstrate the assignment's missing-value cleaning requirement, this project creates a reproducible project copy with 30 missing values in `bmi`, `bp`, and `s5`, then fills them using each column's median.

## Project files
- `analysis.py` — complete analysis and chart generation.
- `requirements.txt` — required Python libraries.
- `data/diabetes.csv` — generated dataset copy (created automatically on first run).
- `outputs/` — generated charts.

## Run the project
Install dependencies:
```bash
python -m pip install -r requirements.txt
```

Run:
```bash
python analysis.py
```

The script creates `data/diabetes.csv` if it does not exist, performs the analysis, prints results, and saves four charts in `outputs/`.

## Techniques demonstrated
### Pandas
- CSV loading, data inspection, and missing-value checks.
- Median imputation.
- `loc` and `iloc` selection.
- Filtering using two columns.
- Calculated columns, sorting, and `groupby` summaries.

### NumPy
- Array conversion, mean, standard deviation, maximum, and `argmax`.
- `np.where` threshold labels.
- Z-score normalization.

### Matplotlib
- Histogram, scatter plot, bar chart, and boxplot.

## Limitation
This is a small educational dataset. The deliberately inserted missing values are for demonstrating data cleaning and are not naturally occurring missingness. The results are not for medical diagnosis and do not establish causation.

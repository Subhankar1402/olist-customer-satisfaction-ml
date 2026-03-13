# Olist Customer Satisfaction ML

End-to-end customer satisfaction analysis and modeling project built on the Olist e-commerce dataset.

The project covers:

- SQL-based dataset assembly
- data cleaning
- exploratory analysis
- feature engineering
- baseline and advanced ML models
- model comparison
- interactive Dash dashboard

## Project Structure

```text
data/
  raw/                Raw Olist CSV files
  processed/          Generated datasets
dashboard/            Dash app
docs/                 Problem statement and notes
notebooks/            Analysis notebooks
reports/              Model outputs and saved figures
sql/                  SQL feature scripts
src/
  data/               SQL pipeline runner
  models/             Model training scripts
```

## Environment Setup

Two setup options are available.

Using Conda directly:

```powershell
conda create -n olist-cs-ml python=3.11
conda activate olist-cs-ml
pip install -r requirements.txt
```

Using the Conda environment file:

```powershell
conda env create -f environment.yml
conda activate olist-cs-ml
```

## Required Raw Data

Place the Olist CSV files in [data/raw]
Expected files include:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_products_dataset.csv`
- `olist_geolocation_dataset.csv`

## Execution Order

### 1. Build the SQL dataset

Run:

```powershell
python src/data/sql_pipeline.py --export-csv data\processed\master_dataset.csv
```

This creates:

- `olist.duckdb`
- `data/processed/master_dataset.csv`

### 2. Run the notebooks

Recommended order:

1. [01_data_overview.ipynb]
2. [02_data_cleaning.ipynb]
3. [03_exploratory_analysis.ipynb]
4. [04_feature_engineering.ipynb]
5. [05_model_baseline.ipynb]
6. [07_model_comparision.ipynb]

Key notebook outputs:

- `data/processed/clean_master_dataset.csv`
- `data/processed/eda_ready_dataset.csv`
- `data/processed/feature_dataset.csv`
- `reports/model_performance_summary.csv`

### 3. Train advanced models

Run:

```powershell
python src/models/01_random_forest.py
python src/models/02_XGboost.py
python src/models/03_light_bgm.py
```

Generated outputs include:

- `reports/random_forest_metrics.csv`
- `reports/xgboost_metrics.csv`
- `reports/lightgbm_metrics.csv`
- `reports/*feature_importance.csv`
- `reports/figures/*.png`

### 4. Launch the dashboard

Run:

```powershell
python dashboard/app.py
```

Dashboard data sources:

- `data/processed/eda_ready_dataset.csv`
- `reports/model_comparison_metrics.csv`
- `reports/lightgbm_feature_importance.csv`

## Main Components

### SQL pipeline

[sql_pipeline.py] loads the raw CSV files into DuckDB, executes the SQL scripts in dependency order, and builds `master_dataset`.

### Feature engineering

[04_feature_engineering.ipynb] creates:

- time features
- delivery features
- order value features
- grouped product categories
- customer behavior aggregates
- payment categories
- order complexity features
- geographic region features
- binary satisfaction target

### Models

- [01_random_forest.py]
- [02_XGboost.py]
- [03_light_bgm.py]

### Dashboard

- [app.py]
- [layout.py]
- [callbacks.py]

The dashboard shows:

- KPI cards
- sales trend
- review distribution
- delivery vs satisfaction
- top categories
- customer order frequency
- LightGBM feature importance
- model comparison

## Notes

- `delivery_time` is normalized to numeric minutes in the cleaning and analysis flow.
- Some notebook and file names keep the original naming from the workspace, including `07_model_comparision.ipynb`.
- Raw data files are excluded in [.gitignore]

## Outputs Summary

Processed datasets:

- `master_dataset.csv`
- `clean_master_dataset.csv`
- `eda_ready_dataset.csv`
- `feature_dataset.csv`

Reports:

- model metric CSVs
- feature importance CSVs
- model comparison summary
- saved PNG visualizations

## Next Steps

Possible extensions:

- hyperparameter tuning
- model serialization
- SHAP-based interpretability
- dashboard filters by state, category, and time

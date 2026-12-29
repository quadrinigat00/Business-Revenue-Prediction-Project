# Business Revenue Prediction

A Streamlit machine learning application that estimates annual business revenue from operational performance indicators.

## Project Overview

The application uses a trained regression pipeline to estimate `Annual_Revenue_USD` from marketing spend, employee count, active customers, average order value, website traffic, customer retention, years in business, and conversion rate.

## Problem Statement

Businesses need a reliable, interpretable estimate of annual revenue based on available operational indicators. This project compares regression algorithms and exposes the best-performing model through an interactive dashboard.

## Dataset

- Source file: `data/business_revenue_regression_10000-1.csv`
- Records: 10,000
- Features: 8 numerical predictors
- Target: `Annual_Revenue_USD`
- Missing values: 0
- Duplicate rows: 0
- The original dataset is not modified by the application or training script.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
data/
  business_revenue_regression_10000-1.csv
eda/
  boxplots.png
  correlation_heatmap.png
  distributions.png
  target_relationships.png
models/
  best_revenue_model.joblib
outputs/
  model_evaluation_results.csv
  *_actual_vs_predicted.png
  *_residuals.png
app.py
train_models.py
requirements.txt
README.md
.gitignore
```

## Methodology

1. Loaded and inspected the original CSV.
2. Confirmed all features and the target are numerical.
3. Reviewed distributions, outliers, correlations, and data quality.
4. Separated `Annual_Revenue_USD` as the target.
5. Split the dataset into 80% training and 20% testing data.
6. Used `random_state=42` for reproducible splits and model initialization.
7. Compared Linear Regression, Decision Tree Regressor, and Random Forest Regressor.
8. Evaluated models with R-squared, MAE, MSE, and RMSE.
9. Saved the best-performing model and evaluation artifacts.

The Linear Regression pipeline includes standard scaling. The trained preprocessing and model pipeline is preserved inside `models/best_revenue_model.joblib`.

## Model Evaluation Results

| Model | Train R-squared | Test R-squared | Test MAE (USD) | Test MSE | Test RMSE (USD) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.867238 | 0.867835 | 139,114.06 | 30,747,624,809.36 | 175,350.01 |
| Random Forest | 0.980413 | 0.858026 | 143,922.18 | 33,029,514,269.17 | 181,740.24 |
| Decision Tree | 1.000000 | 0.700410 | 208,871.53 | 69,698,287,871.62 | 264,004.33 |

Linear Regression was selected because it achieved the highest test R-squared and lowest test RMSE. It also showed little evidence of overfitting. Random Forest and Decision Tree showed larger training/testing performance gaps.

## Run Locally

Use an existing Python environment or create a virtual environment. From the project directory:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed by Streamlit, typically `http://localhost:8501`.

## Retrain Models

Model retraining is optional and not required to use the existing application:

```powershell
python train_models.py
```

This writes updated evaluation results to `outputs/model_evaluation_results.csv` and overwrites `models/best_revenue_model.joblib`.

## Streamlit Community Cloud Deployment

1. Push the project to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Create a new app.
4. Select the repository and branch.
5. Set the main file path to `app.py`.
6. Use `requirements.txt` for dependencies.
7. Deploy the app.

The repository must include `data/`, `models/`, `outputs/`, `app.py`, `train_models.py`, and `requirements.txt`.

## Responsible Use

Predictions are decision-support estimates and may not reflect real-world factors not represented in the dataset.

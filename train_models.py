import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "business_revenue_regression_10000-1.csv",
)
TARGET = "Annual_Revenue_USD"
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
RANDOM_STATE = 42


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' was not found")
    if data.isna().sum().sum():
        raise ValueError("Dataset contains missing values")
    if data.duplicated().sum():
        raise ValueError("Unexpected duplicate rows found")

    x = data.drop(columns=[TARGET])
    y = data[TARGET]
    if not all(dtype.kind in "ifu" for dtype in x.dtypes):
        raise TypeError("All input features must be numeric")
    return x, y


def build_models():
    linear_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )

    return {
        "Linear Regression": linear_pipeline,
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": mse**0.5,
    }


def save_actual_vs_predicted(model_name, y_true, y_pred):
    filename = model_name.lower().replace(" ", "_") + "_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.25, s=18, ax=ax)
    minimum = min(y_true.min(), y_pred.min())
    maximum = max(y_true.max(), y_pred.max())
    ax.plot([minimum, maximum], [minimum, maximum], "r--", linewidth=2)
    ax.set_title(f"{model_name}: Actual vs Predicted Revenue")
    ax.set_xlabel("Actual Annual Revenue (USD)")
    ax.set_ylabel("Predicted Annual Revenue (USD)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_residual_plot(model_name, y_true, y_pred):
    residuals = y_true - y_pred
    filename = model_name.lower().replace(" ", "_") + "_residuals.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.25, s=18, ax=ax)
    ax.axhline(0, color="red", linestyle="--", linewidth=2)
    ax.set_title(f"{model_name}: Residual Analysis")
    ax.set_xlabel("Predicted Annual Revenue (USD)")
    ax.set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    x, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    results = []
    trained_models = {}

    for model_name, model in build_models().items():
        model.fit(x_train, y_train)
        trained_models[model_name] = model

        train_pred = model.predict(x_train)
        test_pred = model.predict(x_test)
        train_metrics = evaluate(y_train, train_pred)
        test_metrics = evaluate(y_test, test_pred)

        results.append(
            {
                "Model": model_name,
                "Train_R2": train_metrics["R2"],
                "Test_R2": test_metrics["R2"],
                "Train_MAE": train_metrics["MAE"],
                "Test_MAE": test_metrics["MAE"],
                "Train_MSE": train_metrics["MSE"],
                "Test_MSE": test_metrics["MSE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Test_RMSE": test_metrics["RMSE"],
            }
        )

        save_actual_vs_predicted(model_name, y_test, test_pred)
        save_residual_plot(model_name, y_test, test_pred)

    results_frame = pd.DataFrame(results)
    results_frame = results_frame.sort_values("Test_RMSE", ascending=True)
    results_path = os.path.join(OUTPUTS_DIR, "model_evaluation_results.csv")
    results_frame.to_csv(results_path, index=False)

    best_name = results_frame.iloc[0]["Model"]
    best_model = trained_models[best_name]
    model_path = os.path.join(MODELS_DIR, "best_revenue_model.joblib")
    joblib.dump(
        {
            "model": best_model,
            "target": TARGET,
            "features": x.columns.tolist(),
            "random_state": RANDOM_STATE,
        },
        model_path,
    )

    print(results_frame.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model: {model_path}")
    print(f"Saved evaluation: {results_path}")


if __name__ == "__main__":
    main()

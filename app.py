import math
import os

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "business_revenue_regression_10000-1.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_revenue_model.joblib")
METRICS_PATH = os.path.join(PROJECT_ROOT, "outputs", "model_evaluation_results.csv")
EDA_DIR = os.path.join(PROJECT_ROOT, "eda")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
TARGET = "Annual_Revenue_USD"


st.set_page_config(
    page_title="Revenue Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    if not os.path.isfile(METRICS_PATH):
        raise FileNotFoundError(f"Evaluation results not found: {METRICS_PATH}")
    return pd.read_csv(METRICS_PATH)


def format_currency(value):
    return f"${value:,.2f}"


def validate_prediction_input(input_data, data):
    integer_features = {
        "Employees",
        "Active_Customers",
        "Monthly_Website_Traffic",
        "Years_in_Business",
    }

    for feature, value in input_data.iloc[0].items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{feature} must be a finite number")

        minimum = 1 if feature in integer_features else 0
        maximum = (
            100
            if feature in {"Customer_Retention_Percent", "Conversion_Rate_Percent"}
            else float(data[feature].max())
        )
        if value < minimum or value > maximum:
            raise ValueError(
                f"{feature} must be between {minimum:g} and {maximum:g}"
            )
        if feature in integer_features and not float(value).is_integer():
            raise ValueError(f"{feature} must be a whole number")


def add_global_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
        [data-testid="stSidebar"] { background: #0f172a; }
        [data-testid="stSidebar"] * { color: #e5edf7; }
        [data-testid="stSidebar"] hr { border-color: #334155; }
        .hero {
            background: linear-gradient(135deg, #0f3d5c 0%, #1d6fa5 100%);
            border-radius: 18px;
            padding: 2rem 2.25rem;
            color: white;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(15, 61, 92, 0.14);
        }
        .hero h1 { color: white; font-size: 2.15rem; margin-bottom: 0.35rem; }
        .hero p { color: #dbeafe; margin: 0; font-size: 1rem; }
        [data-testid="stMetric"] {
            background: white;
            color: #0f172a;
            border: 1px solid #e5eaf1;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 14px rgba(30, 64, 175, 0.05);
        }
        [data-testid="stMetric"] [data-testid="stMetricLabel"],
        [data-testid="stMetric"] [data-testid="stMetricValue"],
        [data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: #0f172a !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"] > div {
            font-size: 1.4rem !important;
            line-height: 1.2;
        }
        .prediction-card {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-left: 5px solid #2563eb;
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            margin: 0.75rem 0;
        }
        .prediction-card h3 { margin: 0 0 0.25rem 0; color: #1e3a8a; }
        .prediction-card p { margin: 0; color: #475569; }
        .section-label {
            color: inherit;
            opacity: 0.8;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        [data-testid="stForm"] [data-testid="stWidgetLabel"] {
            color: #1e293b !important;
        }
        [data-testid="stForm"] [data-testid="stNumberInput"] input {
            font-size: 0.8rem;
        }
        div[data-testid="stForm"] {
            border: 1px solid #e5eaf1;
            border-radius: 16px;
            padding: 1.25rem;
            background: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_navigation():
    with st.sidebar:
        st.markdown("## Revenue Intelligence")
        st.caption("Business revenue prediction workspace")
        st.divider()
        page = st.radio(
            "Navigation",
            ["Prediction", "Analytics", "Model Performance", "Methodology"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Active model")
        st.markdown("**Linear Regression**")
        st.caption("Trained on 10,000 business records")
    return page


def hero(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prediction_page(data, model_bundle):
    hero(
        "Business Revenue Prediction",
        "Enter business performance indicators to estimate annual revenue.",
    )

    features = model_bundle["features"]
    medians = data[features].median(numeric_only=True)

    left, right = st.columns([1.25, 0.75], gap="large")

    with left:
        st.markdown('<span class="section-label">Business inputs</span>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            row1_col1, row1_col2 = st.columns(2)
            row2_col1, row2_col2 = st.columns(2)
            row3_col1, row3_col2 = st.columns(2)
            row4_col1, row4_col2 = st.columns(2)

            marketing_spend = row1_col1.number_input(
                "Marketing spend (USD)",
                min_value=0.0,
                max_value=float(data["Marketing_Spend_USD"].max()),
                value=float(medians["Marketing_Spend_USD"]),
                step=1000.0,
            )
            employees = row1_col2.number_input(
                "Employees",
                min_value=1,
                max_value=int(data["Employees"].max()),
                value=int(medians["Employees"]),
                step=1,
            )
            active_customers = row2_col1.number_input(
                "Active customers",
                min_value=1,
                max_value=int(data["Active_Customers"].max()),
                value=int(medians["Active_Customers"]),
                step=1,
            )
            average_order = row2_col2.number_input(
                "Average order value (USD)",
                min_value=0.0,
                max_value=float(data["Average_Order_Value_USD"].max()),
                value=float(medians["Average_Order_Value_USD"]),
                step=1.0,
            )
            website_traffic = row3_col1.number_input(
                "Monthly website traffic",
                min_value=1,
                max_value=int(data["Monthly_Website_Traffic"].max()),
                value=int(medians["Monthly_Website_Traffic"]),
                step=100,
            )
            retention = row3_col2.number_input(
                "Customer retention (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(medians["Customer_Retention_Percent"]),
                step=0.1,
            )
            years = row4_col1.number_input(
                "Years in business",
                min_value=1,
                max_value=int(data["Years_in_Business"].max()),
                value=int(medians["Years_in_Business"]),
                step=1,
            )
            conversion = row4_col2.number_input(
                "Conversion rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(medians["Conversion_Rate_Percent"]),
                step=0.01,
            )

            submitted = st.form_submit_button("Predict annual revenue", use_container_width=True)

    with right:
        st.markdown('<span class="section-label">Prediction</span>', unsafe_allow_html=True)
        if submitted:
            try:
                input_data = pd.DataFrame(
                    [[
                        marketing_spend,
                        employees,
                        active_customers,
                        average_order,
                        website_traffic,
                        retention,
                        years,
                        conversion,
                    ]],
                    columns=features,
                )
                validate_prediction_input(input_data, data)
                prediction = float(model_bundle["model"].predict(input_data)[0])
                if prediction < 0:
                    raise ValueError("The model produced a negative revenue estimate")

                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <h3>{format_currency(prediction)}</h3>
                        <p>Estimated annual revenue</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "This estimate is generated by the saved Linear Regression pipeline "
                    "and should be used as a decision-support metric."
                )
            except (KeyError, TypeError, ValueError) as exc:
                st.error(f"Prediction could not be completed: {exc}")
        else:
            st.info("Complete the form and select **Predict annual revenue**.")

        st.markdown('<span class="section-label">Typical business profile</span>', unsafe_allow_html=True)
        st.metric("Median active customers", f"{int(medians['Active_Customers']):,}")
        st.metric("Median employees", f"{int(medians['Employees']):,}")
        st.metric("Median annual revenue", format_currency(data[TARGET].median()))


def analytics_page(data):
    hero(
        "Business Analytics",
        "Explore observed distributions and relationships in the training dataset.",
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Businesses analyzed", f"{len(data):,}")
    col2.metric("Average annual revenue", format_currency(data[TARGET].mean()))
    col3.metric("Median annual revenue", format_currency(data[TARGET].median()))

    tab1, tab2, tab3 = st.tabs(["Revenue Distribution", "Feature Relationships", "Correlations"])

    with tab1:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(data[TARGET], kde=True, ax=ax, color="#2878B5")
        ax.set_xlabel("Annual Revenue (USD)")
        ax.set_ylabel("Business count")
        st.pyplot(fig, clear_figure=True)

    with tab2:
        feature = st.selectbox(
            "Select predictor",
            [column for column in data.columns if column != TARGET],
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(data=data, x=feature, y=TARGET, alpha=0.25, s=18, ax=ax)
        ax.set_xlabel(feature)
        ax.set_ylabel("Annual Revenue (USD)")
        st.pyplot(fig, clear_figure=True)

    with tab3:
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            data.corr(numeric_only=True),
            annot=True,
            fmt=".2f",
            cmap="vlag",
            center=0,
            linewidths=0.5,
            ax=ax,
        )
        st.pyplot(fig, clear_figure=True)


def model_performance_page(metrics):
    hero(
        "Model Performance",
        "Compare training and testing results from Phase 03.",
    )

    display_metrics = metrics.copy()
    display_metrics["Train_R2"] = display_metrics["Train_R2"].round(4)
    display_metrics["Test_R2"] = display_metrics["Test_R2"].round(4)
    display_metrics["Test_MAE"] = display_metrics["Test_MAE"].round(2)
    display_metrics["Test_RMSE"] = display_metrics["Test_RMSE"].round(2)

    best = display_metrics.loc[display_metrics["Test_RMSE"].idxmin()]
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected model", best["Model"])
    col2.metric("Test R-squared", f"{best['Test_R2']:.4f}")
    col3.metric("Test RMSE", format_currency(best["Test_RMSE"]))

    st.markdown("### Model comparison")
    st.dataframe(
        display_metrics[
            ["Model", "Train_R2", "Test_R2", "Test_MAE", "Test_MSE", "Test_RMSE"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Diagnostics")
    plot_col1, plot_col2 = st.columns(2)
    linear_actual = os.path.join(
        OUTPUTS_DIR, "linear_regression_actual_vs_predicted.png"
    )
    linear_residual = os.path.join(
        OUTPUTS_DIR, "linear_regression_residuals.png"
    )
    with plot_col1:
        if os.path.isfile(linear_actual):
            st.image(linear_actual, caption="Linear Regression: Actual vs Predicted")
    with plot_col2:
        if os.path.isfile(linear_residual):
            st.image(linear_residual, caption="Linear Regression: Residual Analysis")


def methodology_page():
    hero(
        "Project Overview & Methodology",
        "How the business revenue prediction application was built and evaluated.",
    )

    tab1, tab2, tab3 = st.tabs(["Overview", "Preprocessing", "Usage"])

    with tab1:
        st.markdown(
            """
            **Objective:** Predict `Annual_Revenue_USD` from business operational indicators.

            The application loads the best model selected in Phase 03 and does not retrain
            or recompute a model during normal use.
            """
        )

    with tab2:
        st.markdown(
            """
            - All columns in the source dataset are numerical.
            - The target is `Annual_Revenue_USD`.
            - The data was divided into 80% training and 20% testing records.
            - `random_state=42` was used for reproducibility.
            - Linear Regression uses a Scikit-learn pipeline with standard scaling.
            - Tree-based models were also compared without retraining in this application.
            - IQR outliers were investigated but not removed because no evidence established
              that they are invalid.
            """
        )

    with tab3:
        st.markdown(
            """
            1. Open the **Prediction** page.
            2. Enter each business indicator.
            3. Select **Predict annual revenue**.
            4. Review the estimate as decision-support information.

            Input ranges and default values are derived from the observed dataset.
            """
        )


def main():
    add_global_styles()
    try:
        data = load_data()
        model_bundle = load_model()
        metrics = load_metrics()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Application resources could not be loaded: {exc}")
        st.stop()

    page = sidebar_navigation()
    if page == "Prediction":
        prediction_page(data, model_bundle)
    elif page == "Analytics":
        analytics_page(data)
    elif page == "Model Performance":
        model_performance_page(metrics)
    else:
        methodology_page()


if __name__ == "__main__":
    main()

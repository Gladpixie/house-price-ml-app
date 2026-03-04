import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from model import (
    get_metrics,
    get_predictions,
    get_feature_importance,
    predict_price
)

st.set_page_config(page_title="Advanced House Price ML System", layout="wide")

st.title("🏠 Comparative Analysis of Regression Models for House Price Prediction")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["Model Evaluation", "Make Prediction"])

# ============================================================
# MODEL EVALUATION PAGE
# ============================================================

if page == "Model Evaluation":

    st.header("Model Performance Metrics")

    linear_metrics, rf_metrics = get_metrics()

    comparison_df = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R2"],
        "Linear Regression": list(linear_metrics.values()),
        "Random Forest": list(rf_metrics.values())
    })

    st.dataframe(comparison_df)

    # R² Comparison
    st.subheader("R² Score Comparison")
    fig, ax = plt.subplots()
    ax.bar(["Linear Regression", "Random Forest"],
           [linear_metrics["R2"], rf_metrics["R2"]])
    st.pyplot(fig)

    # Predicted vs Actual
    st.subheader("Predicted vs Actual Prices (Random Forest)")
    y_test, rf_pred = get_predictions()
    fig2, ax2 = plt.subplots()
    ax2.scatter(y_test, rf_pred)
    ax2.set_xlabel("Actual Prices")
    ax2.set_ylabel("Predicted Prices")
    st.pyplot(fig2)

    # Residual Plot
    st.subheader("Residual Plot (Random Forest)")
    residuals = y_test - rf_pred
    fig3, ax3 = plt.subplots()
    ax3.scatter(rf_pred, residuals)
    ax3.axhline(y=0)
    ax3.set_xlabel("Predicted Prices")
    ax3.set_ylabel("Residuals")
    st.pyplot(fig3)

    # Feature Importance
    st.subheader("Feature Importance (Random Forest)")
    importance = get_feature_importance()
    feature_names = [
        "Median Income",
        "House Age",
        "Avg Rooms",
        "Avg Bedrooms",
        "Population",
        "Avg Occupancy"
    ]

    fig4, ax4 = plt.subplots()
    ax4.bar(feature_names, importance)
    plt.xticks(rotation=45)
    st.pyplot(fig4)

# ============================================================
# PREDICTION PAGE
# ============================================================

elif page == "Make Prediction":

    st.header("Enter Property Details")

    location = st.selectbox(
        "Location Type",
        ["Urban", "Suburban", "Rural"]
    )

    size_sqft = st.number_input("House Size (Square Feet)", 300, 10000, 1500, step=100)
    bedrooms = st.number_input("Number of Bedrooms", 1, 10, 3)
    house_age = st.number_input("House Age (Years)", 0, 100, 10)
    population = st.number_input("Nearby Population", 100, 50000, 5000, step=100)
    occupancy = st.number_input("Average Occupancy", 1, 10, 3)

    features = {
        "MedInc": size_sqft / 1000,
        "HouseAge": house_age,
        "AveRooms": bedrooms + 2,
        "AveBedrms": bedrooms,
        "Population": population,
        "AveOccup": occupancy
    }

    if st.button("Predict House Price"):

        prediction = predict_price(features)

        # Location multiplier
        if location == "Urban":
            multiplier = 1.15
        elif location == "Suburban":
            multiplier = 1.05
        else:
            multiplier = 0.90

        prediction *= multiplier

        st.success(f"Estimated House Price: ${prediction * 100000:,.0f}")

        # Market comparison
        st.subheader("Market Comparison")
        avg_price = 2.07

        fig, ax = plt.subplots()
        ax.bar(["Average Market Price", "Predicted Price"],
               [avg_price, prediction])
        ax.set_ylabel("Price (in $100,000 units)")
        st.pyplot(fig)

        # Price category
        st.subheader("Price Category")

        if prediction < 1.5:
            category = "Affordable"
        elif prediction < 3:
            category = "Mid-Range"
        else:
            category = "Premium"

        st.info(f"This property falls under the **{category}** category in {location} areas.")

        # Feature importance
        st.subheader("Feature Importance Impact")

        importance = get_feature_importance()
        feature_names = [
            "Income(Size)",
            "Age",
            "Rooms",
            "Bedrooms",
            "Population",
            "Occupancy"
        ]

        fig2, ax2 = plt.subplots()
        ax2.bar(feature_names, importance)
        plt.xticks(rotation=45)
        st.pyplot(fig2)

        # Model reliability
        st.subheader("Model Reliability")

        linear_metrics, rf_metrics = get_metrics()

        col1, col2, col3 = st.columns(3)
        col1.metric("R² Score", f"{rf_metrics['R2']:.3f}")
        col2.metric("MAE", f"{rf_metrics['MAE']:.3f}")
        col3.metric("RMSE", f"{rf_metrics['RMSE']:.3f}")

        st.caption(
            "R² close to 1 indicates strong predictive performance. "
            "Lower MAE and RMSE indicate better accuracy."
        )
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# LOAD DATASET
# ============================================================

data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Remove Latitude & Longitude (as requested)
X = X.drop(columns=["Latitude", "Longitude"])

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# SCALING (For Linear Regression)
# ============================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# MODELS
# ============================================================

linear_model = LinearRegression()
rf_model = RandomForestRegressor(random_state=42)

# Train models (FIXED)
linear_model.fit(X_train_scaled, y_train)
rf_model.fit(X_train, y_train)

# Predictions
linear_pred = linear_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test)

# ============================================================
# EVALUATION
# ============================================================

def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }

linear_metrics = evaluate(y_test, linear_pred)
rf_metrics = evaluate(y_test, rf_pred)

def get_metrics():
    return linear_metrics, rf_metrics

def get_predictions():
    return y_test, rf_pred

def get_feature_importance():
    return rf_model.feature_importances_

def predict_price(features):
    features_df = pd.DataFrame([features])
    return rf_model.predict(features_df)[0]
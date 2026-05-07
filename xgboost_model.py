import pandas as pd
import numpy as np

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

import matplotlib.pyplot as plt

import warnings

warnings.filterwarnings("ignore")

# ==========================================
# LOAD DATA
# ==========================================

file_path = r"C:\projects\forecasting\Forecasting Case- Study.xlsx"

df = pd.read_excel(file_path)

# ==========================================
# BASIC CLEANING
# ==========================================

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

df = df.drop(columns=["Category"])

print(df.head())

# ==========================================
# CREATE WEEKLY DATA FOR EACH STATE
# ==========================================

all_states_data = []

states = df["State"].unique()

for state in states:

    state_df = df[df["State"] == state].copy()

    state_df = state_df.set_index("Date")

    # Weekly aggregation
    weekly_df = state_df.resample("W")["Total"].sum()

    weekly_df = weekly_df.reset_index()

    weekly_df["State"] = state

    all_states_data.append(weekly_df)

final_df = pd.concat(all_states_data)

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

final_df["Total"] = final_df["Total"].interpolate()

# ==========================================
# FEATURE ENGINEERING
# ==========================================

# Lag Features
final_df["lag_1"] = (
    final_df.groupby("State")["Total"]
    .shift(1)
)

final_df["lag_2"] = (
    final_df.groupby("State")["Total"]
    .shift(2)
)

final_df["lag_4"] = (
    final_df.groupby("State")["Total"]
    .shift(4)
)

final_df["lag_8"] = (
    final_df.groupby("State")["Total"]
    .shift(8)
)

# Rolling Features
final_df["rolling_mean_4"] = (
    final_df.groupby("State")["Total"]
    .transform(
        lambda x: x.rolling(4).mean()
    )
)

final_df["rolling_std_4"] = (
    final_df.groupby("State")["Total"]
    .transform(
        lambda x: x.rolling(4).std()
    )
)

# Date Features
final_df["month"] = (
    final_df["Date"].dt.month
)

final_df["quarter"] = (
    final_df["Date"].dt.quarter
)

final_df["weekofyear"] = (
    final_df["Date"]
    .dt.isocalendar()
    .week.astype(int)
)

final_df["year"] = (
    final_df["Date"].dt.year
)

# ==========================================
# DROP NULLS CREATED BY FEATURES
# ==========================================

final_df = final_df.dropna()

# ==========================================
# STORE RESULTS
# ==========================================

results = []

forecast_outputs = []

# ==========================================
# TRAIN XGBOOST STATE-WISE
# ==========================================

for state in states:

    print(f"\nTraining XGBoost for: {state}")

    # --------------------------------------
    # FILTER STATE DATA
    # --------------------------------------

    state_data = final_df[
        final_df["State"] == state
    ].copy()

    state_data = state_data.sort_values("Date")

    # --------------------------------------
    # TRAIN / VALID SPLIT
    # LAST 8 WEEKS
    # --------------------------------------

    train = state_data[:-8]

    valid = state_data[-8:]

    # --------------------------------------
    # FEATURES
    # --------------------------------------

    feature_cols = [

        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",

        "rolling_mean_4",
        "rolling_std_4",

        "month",
        "quarter",
        "weekofyear",
        "year"
    ]

    X_train = train[feature_cols]

    y_train = train["Total"]

    X_valid = valid[feature_cols]

    y_valid = valid["Total"]

    # ======================================
    # BUILD MODEL
    # ======================================

    model = XGBRegressor(

        n_estimators=200,

        learning_rate=0.05,

        max_depth=5,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42
    )

    # ======================================
    # TRAIN MODEL
    # ======================================

    model.fit(X_train, y_train)


    preds = model.predict(X_valid)

    # ======================================
    # EVALUATION
    # ======================================

    mae = mean_absolute_error(
        y_valid,
        preds
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_valid,
            preds
        )
    )

    epsilon = 1e-10

    mape = np.mean(
        np.abs(
            (y_valid - preds)
            / (y_valid + epsilon)
        )
    ) * 100

    results.append({

        "State": state,

        "Model": "XGBoost",

        "MAE": mae,

        "RMSE": rmse,

        "MAPE": mape
    })

    print(f"MAE  : {mae:.2f}")

    print(f"RMSE : {rmse:.2f}")

    print(f"MAPE : {mape:.2f}")

    # ======================================
    # RETRAIN ON FULL DATA
    # ======================================

    final_X = state_data[feature_cols]

    final_y = state_data["Total"]

    final_model = XGBRegressor(

        n_estimators=200,

        learning_rate=0.05,

        max_depth=5,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42
    )

    final_model.fit(final_X, final_y)

    import joblib

    joblib.dump(
        final_model,
        f"{state}_xgboost.pkl"
    )

    # ======================================
    # FUTURE FORECASTING
    # ======================================

    future_data = state_data.copy()

    future_predictions = []

    for i in range(8):

        last_row = future_data.iloc[-1:].copy()

        next_date = (
            last_row["Date"].values[0]
            + np.timedelta64(7, 'D')
        )

        # Update lag features
        last_row["lag_1"] = future_data.iloc[-1]["Total"]

        last_row["lag_2"] = future_data.iloc[-2]["Total"]

        last_row["lag_4"] = future_data.iloc[-4]["Total"]

        last_row["lag_8"] = future_data.iloc[-8]["Total"]

        # Rolling Features
        last_row["rolling_mean_4"] = (
            future_data["Total"]
            .tail(4)
            .mean()
        )

        last_row["rolling_std_4"] = (
            future_data["Total"]
            .tail(4)
            .std()
        )

        # Date Features
        next_date_pd = pd.to_datetime(str(next_date))

        last_row["month"] = (
            next_date_pd.month
        )

        last_row["quarter"] = (
            next_date_pd.quarter
        )

        last_row["weekofyear"] = (
            next_date_pd.isocalendar().week
        )

        last_row["year"] = (
            next_date_pd.year
        )

        # Predict
        pred = final_model.predict(
            last_row[feature_cols]
        )[0]

        future_predictions.append({
            "Date": next_date_pd,
            "Predicted_Sales": pred,
            "State": state
        })

        # Append prediction back
        new_row = last_row.copy()

        new_row["Date"] = next_date_pd

        new_row["Total"] = pred

        future_data = pd.concat(
            [future_data, new_row],
            ignore_index=True
        )

    # ======================================
    # SAVE FORECASTS
    # ======================================

    forecast_df = pd.DataFrame(
        future_predictions
    )

    forecast_outputs.append(
        forecast_df
    )

    # ======================================
    # PLOT
    # ======================================

    plt.figure(figsize=(12, 5))

    plt.plot(
        state_data["Date"],
        state_data["Total"],
        label="Actual"
    )

    plt.plot(
        forecast_df["Date"],
        forecast_df["Predicted_Sales"],
        label="Forecast"
    )

    plt.title(
        f"XGBoost Forecast - {state}"
    )

    plt.xlabel("Date")

    plt.ylabel("Sales")

    plt.legend()

    plt.show()

# ==========================================
# RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n==============================")

print("XGBOOST MODEL PERFORMANCE")

print("==============================")

print(results_df)

# ==========================================
# FORECASTS
# ==========================================

forecast_final_df = pd.concat(
    forecast_outputs
)

import os

os.makedirs("forecasts", exist_ok=True)

forecast_final_df.to_csv(
    "forecasts/final_forecasts.csv",
    index=False
)

print("\nForecast CSV Saved Successfully")

print("\n==============================")

print("NEXT 8 WEEK FORECASTS")

print("==============================")

print(forecast_final_df.head())
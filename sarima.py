import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX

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
# STORE RESULTS
# ==========================================

results = []

forecast_outputs = []

# ==========================================
# TRAIN SARIMA MODEL STATE-WISE
# ==========================================

for state in states:

    print(f"\nTraining SARIMA for: {state}")

    # --------------------------------------
    # FILTER STATE DATA
    # --------------------------------------

    state_data = final_df[
        final_df["State"] == state
    ].copy()

    state_data = state_data.sort_values("Date")

    # --------------------------------------
    # TRAIN / VALID SPLIT
    # LAST 8 WEEKS FOR VALIDATION
    # --------------------------------------

    train = state_data[:-8]

    valid = state_data[-8:]

    train_series = train["Total"]

    valid_series = valid["Total"]

    # ======================================
    # BUILD SARIMA MODEL
    # ======================================

    try:

        model = SARIMAX(
            train_series,

            order=(1, 1, 1),

            seasonal_order=(1, 1, 1, 52),

            enforce_stationarity=False,

            enforce_invertibility=False
        )

        model_fit = model.fit(disp=False)

        # ==================================
        # VALIDATION FORECAST
        # ==================================

        forecast = model_fit.forecast(steps=8)

        # ==================================
        # EVALUATION
        # ==================================

        mae = mean_absolute_error(
            valid_series,
            forecast
        )

        rmse = np.sqrt(
            mean_squared_error(
                valid_series,
                forecast
            )
        )

        mape = mean_absolute_percentage_error(
            valid_series,
            forecast
        )

        results.append({
            "State": state,
            "Model": "SARIMA",
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })

        print(f"MAE  : {mae:.2f}")

        print(f"RMSE : {rmse:.2f}")

        print(f"MAPE : {mape:.4f}")

        # ==================================
        # RETRAIN ON FULL DATA
        # ==================================

        final_model = SARIMAX(
            state_data["Total"],

            order=(1, 1, 1),

            seasonal_order=(1, 1, 1, 52),

            enforce_stationarity=False,

            enforce_invertibility=False
        )

        final_model_fit = final_model.fit(disp=False)

        # ==================================
        # FORECAST NEXT 8 WEEKS
        # ==================================

        future_forecast = final_model_fit.forecast(
            steps=8
        )

        # Future dates
        last_date = state_data["Date"].max()

        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),

            periods=8,

            freq="W"
        )

        forecast_df = pd.DataFrame({
            "Date": future_dates,

            "Predicted_Sales": future_forecast.values,

            "State": state
        })

        forecast_outputs.append(forecast_df)

        # ==================================
        # PLOT
        # ==================================

        plt.figure(figsize=(12, 5))

        plt.plot(
            state_data["Date"],
            state_data["Total"],
            label="Actual"
        )

        plt.plot(
            future_dates,
            future_forecast,
            label="Forecast"
        )

        plt.title(f"SARIMA Forecast - {state}")

        plt.xlabel("Date")

        plt.ylabel("Sales")

        plt.legend()

        plt.show()

    except Exception as e:

        print(f"Error for {state}: {e}")

# ==========================================
# RESULTS DATAFRAME
# ==========================================

results_df = pd.DataFrame(results)

print("\n==============================")

print("SARIMA MODEL PERFORMANCE")

print("==============================")

print(results_df)

# ==========================================
# FORECAST OUTPUTS
# ==========================================

forecast_final_df = pd.concat(forecast_outputs)

print("\n==============================")

print("NEXT 8 WEEK FORECASTS")

print("==============================")

print(forecast_final_df.head())
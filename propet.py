import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# LOAD DATA


file_path = r"C:\projects\forecasting\Forecasting Case- Study.xlsx"

df = pd.read_excel(file_path)

# ==========================================
# BASIC CLEANING
# ==========================================

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

# Remove useless column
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
# TRAIN PROPHET MODEL STATE-WISE
# ==========================================

for state in states:

    print(f"\nTraining Prophet for: {state}")

    # --------------------------------------
    # FILTER STATE DATA
    # --------------------------------------

    state_data = final_df[
        final_df["State"] == state
    ].copy()

    state_data = state_data.sort_values("Date")

    # Prophet format
    prophet_df = state_data.rename(
        columns={
            "Date": "ds",
            "Total": "y"
        }
    )

    # --------------------------------------
    # TRAIN / VALID SPLIT
    # LAST 8 WEEKS FOR VALIDATION
    # --------------------------------------

    train = prophet_df[:-8]

    valid = prophet_df[-8:]

    # --------------------------------------
    # BUILD MODEL
    # --------------------------------------

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    # --------------------------------------
    # TRAIN MODEL
    # --------------------------------------

    model.fit(train)

    # --------------------------------------
    # VALIDATION FORECAST
    # --------------------------------------

    future_valid = model.make_future_dataframe(
        periods=8,
        freq="W"
    )

    forecast_valid = model.predict(future_valid)

    valid_preds = forecast_valid.tail(8)["yhat"].values

    actuals = valid["y"].values

    # --------------------------------------
    # EVALUATION
    # --------------------------------------

    mae = mean_absolute_error(actuals, valid_preds)

    rmse = np.sqrt(
        mean_squared_error(actuals, valid_preds)
    )

    mape = mean_absolute_percentage_error(
        actuals,
        valid_preds
    )

    results.append({
        "State": state,
        "Model": "Prophet",
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"MAPE : {mape:.4f}")

    # --------------------------------------
    # RETRAIN USING FULL DATA
    # --------------------------------------

    final_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    final_model.fit(prophet_df)

    # --------------------------------------
    # FORECAST NEXT 8 WEEKS
    # --------------------------------------

    future = final_model.make_future_dataframe(
        periods=8,
        freq="W"
    )

    forecast = final_model.predict(future)

    next_8_weeks = forecast.tail(8)[
        ["ds", "yhat"]
    ]

    next_8_weeks["State"] = state

    forecast_outputs.append(next_8_weeks)

    # --------------------------------------
    # OPTIONAL PLOT
    # --------------------------------------

    plt.figure(figsize=(12, 5))

    plt.plot(
        prophet_df["ds"],
        prophet_df["y"],
        label="Actual"
    )

    plt.plot(
        forecast["ds"],
        forecast["yhat"],
        label="Forecast"
    )

    plt.title(f"Prophet Forecast - {state}")

    plt.xlabel("Date")

    plt.ylabel("Sales")

    plt.legend()

    plt.show()

# ==========================================
# RESULTS DATAFRAME
# ==========================================

results_df = pd.DataFrame(results)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(results_df)

# ==========================================
# SAVE RESULTS
# ==========================================

results_df.to_csv(
    "prophet_model_results.csv",
    index=False
)

# ==========================================
# SAVE FORECASTS
# ==========================================

forecast_df = pd.concat(forecast_outputs)

forecast_df = forecast_df.rename(
    columns={
        "ds": "Date",
        "yhat": "Predicted_Sales"
    }
)

forecast_df.to_csv(
    "prophet_forecasts.csv",
    index=False
)

print("\nForecasts saved successfully.")
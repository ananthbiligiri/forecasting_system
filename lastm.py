import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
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

# ==========================================
# CREATE WEEKLY DATA
# ==========================================

all_states_data = []

states = df["State"].unique()

for state in states:

    state_df = df[df["State"] == state].copy()

    state_df = state_df.set_index("Date")

    weekly_df = state_df.resample("W")["Total"].sum()

    weekly_df = weekly_df.reset_index()

    weekly_df["State"] = state

    all_states_data.append(weekly_df)

final_df = pd.concat(all_states_data)

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

final_df["Total"] = (
    final_df["Total"]
    .interpolate()
)

# ==========================================
# STORE RESULTS
# ==========================================

results = []

forecast_outputs = []

# ==========================================
# SEQUENCE FUNCTION
# ==========================================

def create_sequences(data, seq_length):

    X = []

    y = []

    for i in range(seq_length, len(data)):

        X.append(
            data[i-seq_length:i]
        )

        y.append(data[i])

    return np.array(X), np.array(y)

# ==========================================
# TRAIN LSTM STATE-WISE
# ==========================================

for state in states:

    print(f"\nTraining LSTM for: {state}")

    # --------------------------------------
    # FILTER STATE DATA
    # --------------------------------------

    state_data = final_df[
        final_df["State"] == state
    ].copy()

    state_data = state_data.sort_values("Date")

    # --------------------------------------
    # LOG TRANSFORM
    # IMPORTANT FOR STABILITY
    # --------------------------------------

    state_data["Total"] = np.log1p(
        state_data["Total"]
    )

    values = state_data["Total"].values

    values = values.reshape(-1, 1)

    # --------------------------------------
    # SCALING
    # --------------------------------------

    scaler = MinMaxScaler()

    scaled_values = scaler.fit_transform(
        values
    )

    # --------------------------------------
    # TRAIN / VALID SPLIT
    # --------------------------------------

    train_data = scaled_values[:-8]

    valid_data = scaled_values[-8:]

    # ======================================
    # CREATE SEQUENCES
    # ======================================

    SEQ_LENGTH = 8

    X_train, y_train = create_sequences(
        train_data,
        SEQ_LENGTH
    )

    # --------------------------------------
    # VALIDATION SEQUENCES
    # --------------------------------------

    combined = np.concatenate([
        train_data[-SEQ_LENGTH:],
        valid_data
    ])

    X_valid, y_valid = create_sequences(
        combined,
        SEQ_LENGTH
    )

    # --------------------------------------
    # RESHAPE FOR LSTM
    # --------------------------------------

    X_train = X_train.reshape(
        (
            X_train.shape[0],
            X_train.shape[1],
            1
        )
    )

    X_valid = X_valid.reshape(
        (
            X_valid.shape[0],
            X_valid.shape[1],
            1
        )
    )

    # ======================================
    # BUILD MODEL
    # ======================================

    model = Sequential()

    model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(
                X_train.shape[1],
                1
            )
        )
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        LSTM(32)
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        Dense(1)
    )

    # ======================================
    # COMPILE MODEL
    # ======================================

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # ======================================
    # TRAIN MODEL
    # ======================================

    model.fit(

        X_train,

        y_train,

        epochs=20,

        batch_size=8,

        verbose=0
    )

    # ======================================
    # VALIDATION PREDICTIONS
    # ======================================

    preds = model.predict(
        X_valid,
        verbose=0
    )

    # --------------------------------------
    # INVERSE SCALING
    # --------------------------------------

    preds = scaler.inverse_transform(
        preds
    )

    y_valid_actual = scaler.inverse_transform(
        y_valid.reshape(-1, 1)
    )

    # --------------------------------------
    # REVERSE LOG
    # --------------------------------------

    preds = np.expm1(preds)

    y_valid_actual = np.expm1(
        y_valid_actual
    )

    # ======================================
    # EVALUATION
    # ======================================

    mae = mean_absolute_error(
        y_valid_actual,
        preds
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_valid_actual,
            preds
        )
    )

    epsilon = 1

    mape = np.mean(
        np.abs(
            (
                y_valid_actual.flatten()
                - preds.flatten()
            )
            /
            (
                y_valid_actual.flatten()
                + epsilon
            )
        )
    ) * 100

    results.append({

        "State": state,

        "Model": "LSTM",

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

    full_X, full_y = create_sequences(
        scaled_values,
        SEQ_LENGTH
    )

    full_X = full_X.reshape(
        (
            full_X.shape[0],
            full_X.shape[1],
            1
        )
    )

    final_model = Sequential()

    final_model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(
                full_X.shape[1],
                1
            )
        )
    )

    final_model.add(
        Dropout(0.2)
    )

    final_model.add(
        LSTM(32)
    )

    final_model.add(
        Dropout(0.2)
    )

    final_model.add(
        Dense(1)
    )

    final_model.compile(
        optimizer="adam",
        loss="mse"
    )

    final_model.fit(

        full_X,

        full_y,

        epochs=20,

        batch_size=8,

        verbose=0
    )

    # ======================================
    # FUTURE FORECASTING
    # ======================================

    last_sequence = scaled_values[
        -SEQ_LENGTH:
    ]

    future_predictions = []

    current_sequence = last_sequence.copy()

    for i in range(8):

        current_input = current_sequence.reshape(
            (
                1,
                SEQ_LENGTH,
                1
            )
        )

        pred = final_model.predict(
            current_input,
            verbose=0
        )

        future_predictions.append(
            pred[0][0]
        )

        current_sequence = np.append(
            current_sequence[1:],
            pred
        )

    # --------------------------------------
    # INVERSE SCALE
    # --------------------------------------

    future_predictions = np.array(
        future_predictions
    ).reshape(-1, 1)

    future_predictions = (
        scaler.inverse_transform(
            future_predictions
        )
    )

    # --------------------------------------
    # REVERSE LOG
    # --------------------------------------

    future_predictions = np.expm1(
        future_predictions
    )

    # --------------------------------------
    # FUTURE DATES
    # --------------------------------------

    last_date = state_data["Date"].max()

    future_dates = pd.date_range(

        start=last_date
        + pd.Timedelta(weeks=1),

        periods=8,

        freq="W"
    )

    # ======================================
    # STORE FORECASTS
    # ======================================

    forecast_df = pd.DataFrame({

        "Date": future_dates,

        "Predicted_Sales":
            future_predictions.flatten(),

        "State": state
    })

    forecast_outputs.append(
        forecast_df
    )

    # ======================================
    # PLOT
    # ======================================

    plt.figure(figsize=(12, 5))

    actual_values = np.expm1(
        state_data["Total"]
    )

    plt.plot(

        state_data["Date"],

        actual_values,

        label="Actual"
    )

    plt.plot(

        future_dates,

        future_predictions,

        label="Forecast"
    )

    plt.title(
        f"LSTM Forecast - {state}"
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

print("LSTM MODEL PERFORMANCE")

print("==============================")

print(results_df)

# ==========================================
# FORECAST OUTPUTS
# ==========================================

forecast_final_df = pd.concat(
    forecast_outputs
)

print("\n==============================")

print("NEXT 8 WEEK FORECASTS")

print("==============================")

print(forecast_final_df.head())
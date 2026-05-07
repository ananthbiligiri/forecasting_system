from fastapi import FastAPI
import pandas as pd

# ==========================================
# CREATE FASTAPI APP
# ==========================================

app = FastAPI(
    title="Sales Forecast API",
    description="8 Week State Sales Forecasting API",
    version="1.0"
)

# ==========================================
# LOAD FORECAST DATA
# ==========================================

forecast_df = pd.read_csv(
    "forecasts/final_forecasts.csv"
)

forecast_df["Date"] = pd.to_datetime(
    forecast_df["Date"]
)

# ==========================================
# HOME ROUTE
# ==========================================

@app.get("/")

def home():

    return {
        "message":
        "Sales Forecast API Running"
    }

# ==========================================
# GET ALL STATES
# ==========================================

@app.get("/states")

def get_states():

    states = sorted(
        forecast_df["State"].unique().tolist()
    )

    return {
        "total_states": len(states),
        "states": states
    }

# ==========================================
# FORECAST BY STATE
# ==========================================

@app.get("/forecast/{state}")

def forecast_state(state: str):

    state_data = forecast_df[
        forecast_df["State"].str.lower()
        ==
        state.lower()
    ]

    if len(state_data) == 0:

        return {
            "error":
            f"No forecast found for {state}"
        }

    results = []

    for _, row in state_data.iterrows():

        results.append({

            "date":
                str(row["Date"].date()),

            "predicted_sales":
                round(
                    float(
                        row["Predicted_Sales"]
                    ),
                    2
                )
        })

    return {

        "state": state,

        "model": "XGBoost",

        "forecast_horizon": "8 Weeks",

        "forecast": results
    }

# ==========================================
# TOP FORECASTS
# ==========================================

@app.get("/top_forecasts")

def top_forecasts():

    top_data = forecast_df.sort_values(
        "Predicted_Sales",
        ascending=False
    ).head(10)

    output = []

    for _, row in top_data.iterrows():

        output.append({

            "state": row["State"],

            "date":
                str(row["Date"].date()),

            "predicted_sales":
                round(
                    float(
                        row["Predicted_Sales"]
                    ),
                    2
                )
        })

    return {
        "top_forecasts": output
    }
# ==========================================================
# DYNAMIC PRICING & DEMAND FORECASTING - CLEAN VERSION
# ==========================================================

import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from xgboost import XGBRegressor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

import random


# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():
    base_dir = Path(__file__).resolve().parent
    required_columns = {
        "Store",
        "Date",
        "Weekly_Sales",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
    }

    csv_files = sorted(base_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {base_dir}.")

    preferred_file = base_dir / "Walmart.csv"
    if preferred_file.exists():
        csv_files.remove(preferred_file)
        csv_files.insert(0, preferred_file)

    csv_path = None
    for candidate in csv_files:
        try:
            sample = pd.read_csv(candidate, nrows=5)
        except Exception:
            continue

        if required_columns.issubset(set(sample.columns)):
            csv_path = candidate
            break

    if csv_path is None:
        found_files = ", ".join(file.name for file in csv_files)
        raise FileNotFoundError(
            "No valid dataset CSV found. Required columns are: "
            f"{sorted(required_columns)}. Files checked: {found_files}"
        )

    print(f"Detected dataset file: {csv_path.name}")
    data = pd.read_csv(csv_path)
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    data = data.dropna(subset=["Date"]) 
    data = data.sort_values("Date")
    return data


# ==========================================================
# PREPROCESSING
# ==========================================================

def preprocess(data):

    # Create date features
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Week"] = data["Date"].dt.isocalendar().week.astype(int)

    # Lag features
    data["Lag1"] = data["Weekly_Sales"].shift(1)
    data["Lag2"] = data["Weekly_Sales"].shift(2)

    data = data.dropna()

    return data


def build_weekly_sales_series(data):
    weekly_sales = (
        data.groupby("Date", as_index=True)["Weekly_Sales"]
        .sum()
        .sort_index()
    )
    weekly_sales.index = pd.to_datetime(weekly_sales.index)
    weekly_sales = weekly_sales.asfreq("W-FRI")
    weekly_sales = weekly_sales.interpolate(method="time")
    return weekly_sales


# ==========================================================
# ARIMA MODEL
# ==========================================================

def run_arima(data):

    sales = build_weekly_sales_series(data)

    train_size = int(len(sales) * 0.8)
    train, test = sales[:train_size], sales[train_size:]

    model = ARIMA(train, order=(5,1,0))
    result = model.fit()

    forecast = result.forecast(steps=len(test))

    mae = mean_absolute_error(test, forecast)
    print("ARIMA MAE:", mae)

    return mae


# ==========================================================
# SARIMA MODEL
# ==========================================================

def run_sarima(data):

    sales = build_weekly_sales_series(data)

    train_size = int(len(sales) * 0.8)
    train, test = sales[:train_size], sales[train_size:]

    model = SARIMAX(
        train,
        order=(1,1,1),
        seasonal_order=(1,1,1,12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    result = model.fit(disp=False, low_memory=True)

    forecast = result.forecast(steps=len(test))

    mae = mean_absolute_error(test, forecast)
    print("SARIMA MAE:", mae)

    return mae


# ==========================================================
# XGBOOST MODEL
# ==========================================================

def run_xgboost(data):

    features = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
    X = data[features]
    y = data["Weekly_Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBRegressor(objective="reg:squarederror")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    print("XGBoost MAE:", mae)

    return mae


# ==========================================================
# LSTM MODEL
# ==========================================================

def run_lstm(data):

    df = data[["Weekly_Sales"]]

    scaler = MinMaxScaler()
    df_scaled = scaler.fit_transform(df)

    def create_sequences(data, seq_len):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i:i+seq_len])
            y.append(data[i+seq_len])
        return np.array(X), np.array(y)

    seq_len = 10
    X, y = create_sequences(df_scaled, seq_len)

    train_size = int(len(X) * 0.8)

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model = Sequential()
    model.add(LSTM(50, activation="relu", input_shape=(seq_len, 1)))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=10, verbose=0)

    y_pred = model.predict(X_test)

    y_pred = scaler.inverse_transform(y_pred)
    y_test = scaler.inverse_transform(y_test)

    mae = mean_absolute_error(y_test, y_pred)
    print("LSTM MAE:", mae)

    return mae


# ==========================================================
# PRICE ELASTICITY
# ==========================================================

def calculate_elasticity(data):

    price_pct = data["Fuel_Price"].pct_change()
    demand_pct = data["Weekly_Sales"].pct_change()

    valid = pd.DataFrame({"price_pct": price_pct, "demand_pct": demand_pct})
    valid = valid.replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[valid["price_pct"].abs() > 1e-9]

    if valid.empty:
        elasticity = np.nan
        print("Average Price Elasticity: nan (insufficient valid price changes)")
        return elasticity

    elasticity = (valid["demand_pct"] / valid["price_pct"]).mean()

    print("Average Price Elasticity:", elasticity)

    return elasticity


def save_results(metrics):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = Path(__file__).resolve().parent / f"results_{timestamp}.csv"
    pd.DataFrame([metrics]).to_csv(output_file, index=False)
    print(f"Results saved to: {output_file.name}")
    return output_file


# ==========================================================
# SIMPLE REINFORCEMENT LEARNING
# ==========================================================

class PricingEnv:
    def __init__(self):
        self.price = 100

    def step(self, action):
        self.price += action
        demand = 1000 - 2 * self.price
        reward = self.price * demand
        return reward


def run_reinforcement_learning():

    env = PricingEnv()
    actions = [-5, 5]

    best_reward = 0

    for _ in range(100):
        action = random.choice(actions)
        reward = env.step(action)
        best_reward = max(best_reward, reward)

    print("Best RL Revenue:", best_reward)


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    print("Loading data...")
    data = load_data()

    print("Preprocessing...")
    data = preprocess(data)

    metrics = {}

    print("\nRunning ARIMA...")
    metrics["ARIMA_MAE"] = run_arima(data)

    print("\nRunning SARIMA...")
    metrics["SARIMA_MAE"] = run_sarima(data)

    print("\nRunning XGBoost...")
    metrics["XGBoost_MAE"] = run_xgboost(data)

    print("\nRunning LSTM...")
    metrics["LSTM_MAE"] = run_lstm(data)

    print("\nCalculating Elasticity...")
    metrics["Average_Price_Elasticity"] = calculate_elasticity(data)

    print("\nRunning Reinforcement Learning...")
    run_reinforcement_learning()

    save_results(metrics)

    print("\nProject Execution Completed Successfully!")

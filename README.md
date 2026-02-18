# Dynamic Pricing & Demand Forecasting (Walmart)

This project runs a simple end-to-end dynamic pricing and forecasting pipeline on Walmart historical data.

## What it does

- Auto-detects and loads the dataset from any CSV filename in the project folder (as long as required Walmart columns exist)
- Runs forecasting models:
  - ARIMA
  - SARIMA (memory-safe configuration)
  - XGBoost
  - LSTM
- Calculates average price elasticity
- Runs a simple reinforcement-learning style pricing simulation

## Project structure

- `dynamic_pricing_model.py` — main script
- `Walmart.csv` (or renamed CSV with same required columns) — dataset
- `requirements.txt` — Python dependencies

## Setup (Windows PowerShell)

1. Create virtual environment:

```powershell
python -m venv .venv
```

2. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python .\dynamic_pricing_model.py
```

## Expected output

You should see each stage run in order and finish with:

- `Project Execution Completed Successfully!`

## Notes

- TensorFlow may print oneDNN/CPU optimization informational logs; these are normal.
- SARIMA can be expensive on large time series; this script aggregates weekly sales by date and uses lighter SARIMA settings to avoid memory issues.
- If elasticity ever shows `nan`, ensure there are enough non-zero `Fuel_Price` percentage changes in the data.

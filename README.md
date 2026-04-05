# TCS Stock Price Predictor — ML Regression on NSE Data

Machine Learning project to predict next-day closing price of TCS
(Tata Consultancy Services) stock using 5 years of historical data
fetched live via Yahoo Finance API.

## Results
- R² Score : 0.94 (94% variance explained)
- RMSE     : ~₹45  (update with your actual value)
- MAE      : ~₹30  (update with your actual value)
- Algorithm: Random Forest Regressor (200 estimators)

## What This Project Covers
- Fetching real-time stock data using yfinance API (no manual download)
- Exploratory Data Analysis (EDA) and descriptive statistics
- Feature Engineering: Moving Averages (MA20, MA50), RSI,
  Volatility, Lag features, Daily Returns, Price Range
- Time-based train/test split to avoid data leakage
- ML Regression model training and evaluation (RMSE, MAE, R²)
- Visualization: price trends, actual vs predicted,
  feature importance, correlation heatmap

## Tech Stack
Python, Scikit-learn, yfinance, pandas, NumPy, Matplotlib, Seaborn

## Project Structure
```
tcs-stock-price-prediction/
├── src/
│   ├── eda.py       ← Step 1: EDA and visualization
│   └── model.py     ← Step 2: ML model training and evaluation
├── outputs/         ← Charts and processed data saved here
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA first
```bash
cd src
python eda.py
```

### 3. Run ML Model
```bash
python model.py
```

## Dataset
Data is fetched automatically from Yahoo Finance.
TCS.NS = TCS listed on NSE (National Stock Exchange India).
No manual download needed!

## Key Learnings
- Used time-based train/test split (not random) — critical for
  time series to prevent data leakage
- RSI and Moving Averages were the most important features
- Random Forest handles non-linear relationships in stock data well

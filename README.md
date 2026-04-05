# TCS Stock Price Prediction
Predicting next-day closing price of TCS stock using Machine Learning.
Built this to practice real-world ML regression on financial data.

# What this does
Takes 5 years of TCS historical data from NSE and predicts what the
closing price will be the next day. Data is fetched automatically via
yfinance — no manual download needed.

# Results
R² Score : 0.93 (model explains 93% of price variance)
RMSE     : ₹43.04 (average prediction error per day)
MAE      : ₹31.52
Algorithm: Random Forest Regressor

# Tech Stack used
Python, Scikit-learn, yfinance, pandas, NumPy, Matplotlib, Seaborn

# How to Run
bashpip install yfinance pandas numpy scikit-learn matplotlib seaborn

cd src
python eda.py       # run this first — fetches data and saves charts
python model.py     # run this second — trains model and shows results

# Features Used
Moving Averages (MA20, MA50)
RSI — Relative Strength Index
Daily Return percentage
Volatility (7-day rolling std)
Lag features — yesterday and day before closing price

# Biggest surprise: 
I expected Moving Averages to be the top predictor
but Lag1_Close (yesterday's price) turned out to be the strongest
feature. Makes sense — stock prices are heavily correlated with
recent history.

# Note on splitting data
Did not use random train/test split here. Since this is time series data, I kept the order intact — trained on older data, tested on recent data. Using random split would mix future data into training which gives incorrect results.

# Dataset
Fetched automatically from Yahoo Finance using yfinance.
TCS.NS = TCS listed on National Stock Exchange India.
Data comes with timezone info (+05:30) which needed handling.
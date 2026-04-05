import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('../outputs', exist_ok=True)

# ── 1. LOAD DATA ──────────────────────────────────────
df = pd.read_csv('../outputs/tcs_processed.csv')
df['Date'] = pd.to_datetime(df['Date'])
print("Data loaded:", df.shape)

# ── 2. FEATURE ENGINEERING ────────────────────────────
# Moving Averages
df['MA20'] = df['Close'].rolling(20).mean()
df['MA50'] = df['Close'].rolling(50).mean()

# Daily Return
df['Daily_Return'] = df['Close'].pct_change() * 100

# Volatility — 7-day rolling std of returns
df['Volatility_7d'] = df['Daily_Return'].rolling(7).std()

# RSI — Relative Strength Index (momentum indicator)
delta = df['Close'].diff()
gain  = delta.clip(lower=0).rolling(14).mean()
loss  = (-delta.clip(upper=0)).rolling(14).mean()
rs    = gain / (loss + 1e-10)
df['RSI'] = 100 - (100 / (1 + rs))

# Price Range
df['Price_Range'] = df['High'] - df['Low']

# Lag Features — yesterday and day before
df['Lag1_Close']  = df['Close'].shift(1)
df['Lag2_Close']  = df['Close'].shift(2)
df['Lag1_Return'] = df['Daily_Return'].shift(1)

# Target — next day closing price
df['Target'] = df['Close'].shift(-1)

# Drop NaN rows
df.dropna(inplace=True)
print("After feature engineering:", df.shape)

# ── 3. FEATURES & TARGET ──────────────────────────────
features = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'MA20', 'MA50', 'Daily_Return', 'Volatility_7d',
    'RSI', 'Price_Range', 'Lag1_Close', 'Lag2_Close', 'Lag1_Return'
]

X = df[features]
y = df['Target']

print(f"\nFeatures : {len(features)}")
print(f"Samples  : {len(X)}")

# ── 4. TIME-BASED TRAIN/TEST SPLIT ────────────────────
# IMPORTANT: Do NOT use random split for time series — causes data leakage!
split    = int(len(X) * 0.8)
X_train  = X.iloc[:split]
X_test   = X.iloc[split:]
y_train  = y.iloc[:split]
y_test   = y.iloc[split:]
dates_test = df['Date'].iloc[split:]

print(f"\nTrain samples : {len(X_train)}")
print(f"Test samples  : {len(X_test)}")

# ── 5. TRAIN MODEL ────────────────────────────────────
print("\nTraining Random Forest Regressor...")
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("Training complete!")

# ── 6. EVALUATE ───────────────────────────────────────
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"\n── Model Performance ──")
print(f"RMSE : ₹{rmse:.2f}  (avg prediction error)")
print(f"MAE  : ₹{mae:.2f}  (mean absolute error)")
print(f"R²   : {r2:.4f}  ({r2*100:.1f}% variance explained)")

# ── 7. PLOT: Actual vs Predicted ──────────────────────
plt.figure(figsize=(14, 6))
plt.plot(dates_test.values, y_test.values,
         label='Actual Price',    color='steelblue', linewidth=1.5)
plt.plot(dates_test.values, y_pred,
         label='Predicted Price', color='orange', linewidth=1.5, linestyle='--')
plt.title(f'TCS Stock — Actual vs Predicted Price  (R² = {r2:.2f})', fontsize=14)
plt.xlabel('Date')
plt.ylabel('Price (INR)')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/actual_vs_predicted.png', dpi=150)
plt.show()
print("Saved: outputs/actual_vs_predicted.png")

# ── 8. FEATURE IMPORTANCE ─────────────────────────────
feat_imp = pd.Series(model.feature_importances_,
                     index=features).sort_values(ascending=True)

plt.figure(figsize=(8, 6))
feat_imp.plot(kind='barh', color='steelblue')
plt.title('Feature Importance — TCS Price Prediction')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('../outputs/feature_importance.png', dpi=150)
plt.show()
print("Saved: outputs/feature_importance.png")

# ── 9. PREDICT TOMORROW'S PRICE ───────────────────────
last_row       = X.iloc[[-1]]
tomorrow_price = model.predict(last_row)[0]
today_price    = df['Close'].iloc[-1]
change         = tomorrow_price - today_price
change_pct     = (change / today_price) * 100

print(f"\n── Tomorrow's Prediction ──")
print(f"Today's Close       : ₹{today_price:.2f}")
print(f"Predicted Tomorrow  : ₹{tomorrow_price:.2f}")
print(f"Expected Change     : ₹{change:.2f} ({change_pct:+.2f}%)")

print("\nProject complete! Check outputs/ folder for all charts.")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Create outputs folder if not exists
os.makedirs('../outputs', exist_ok=True)

# ── 1. FETCH DATA ─────────────────────────────────────
# TCS.NS = TCS on NSE (National Stock Exchange India)
print("Fetching TCS stock data from Yahoo Finance...")
ticker = yf.Ticker("TCS.NS")
df = ticker.history(start="2019-01-01", end="2024-01-01")
df.reset_index(inplace=True)

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].head())

# ── 2. BASIC STATISTICS ───────────────────────────────
print("\n── Descriptive Statistics ──")
print(df[['Open', 'High', 'Low', 'Close', 'Volume']].describe().round(2))

print("\n── Missing Values ──")
print(df.isnull().sum())

# ── 3. DAILY RETURN ───────────────────────────────────
df['Daily_Return'] = df['Close'].pct_change() * 100
print(f"\nAverage Daily Return : {df['Daily_Return'].mean():.3f}%")
print(f"Volatility (Std Dev) : {df['Daily_Return'].std():.3f}%")
print(f"Best Day             : {df['Daily_Return'].max():.2f}%")
print(f"Worst Day            : {df['Daily_Return'].min():.2f}%")

# ── 4. MOVING AVERAGES ────────────────────────────────
df['MA20']  = df['Close'].rolling(window=20).mean()
df['MA50']  = df['Close'].rolling(window=50).mean()
df['MA200'] = df['Close'].rolling(window=200).mean()

# ── 5. PLOT: Price Trend + Moving Averages ────────────
plt.figure(figsize=(14, 6))
plt.plot(df['Date'], df['Close'],  label='TCS Close Price', linewidth=1,   alpha=0.8, color='steelblue')
plt.plot(df['Date'], df['MA20'],   label='MA 20',           linewidth=1.5, linestyle='--', color='orange')
plt.plot(df['Date'], df['MA50'],   label='MA 50',           linewidth=1.5, linestyle='--', color='green')
plt.plot(df['Date'], df['MA200'],  label='MA 200',          linewidth=2,   linestyle='-.', color='red')
plt.title('TCS Stock Price — 5 Year Trend with Moving Averages', fontsize=14)
plt.xlabel('Date')
plt.ylabel('Price (INR)')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/price_trend.png', dpi=150)
plt.show()
print("Saved: outputs/price_trend.png")

# ── 6. PLOT: Daily Return Distribution ────────────────
plt.figure(figsize=(10, 4))
df['Daily_Return'].dropna().hist(bins=80, color='steelblue', edgecolor='white')
plt.axvline(df['Daily_Return'].mean(), color='red', linestyle='--', label='Mean Return')
plt.title('TCS Daily Return Distribution')
plt.xlabel('Daily Return (%)')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/daily_return_dist.png', dpi=150)
plt.show()
print("Saved: outputs/daily_return_dist.png")

# ── 7. PLOT: Volume Analysis ──────────────────────────
plt.figure(figsize=(14, 4))
plt.bar(df['Date'], df['Volume'], color='steelblue', alpha=0.6)
plt.title('TCS Trading Volume Over Time')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.tight_layout()
plt.savefig('../outputs/volume.png', dpi=150)
plt.show()
print("Saved: outputs/volume.png")

# ── 8. CORRELATION HEATMAP ────────────────────────────
corr_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return']
plt.figure(figsize=(8, 6))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', square=True, linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('../outputs/correlation_heatmap.png', dpi=150)
plt.show()
print("Saved: outputs/correlation_heatmap.png")

# ── 9. SAVE PROCESSED DATA ───────────────────────────
df.to_csv('../outputs/tcs_processed.csv', index=False)
print("\nData saved to outputs/tcs_processed.csv")
print("\nEDA complete! Now run: python model.py")

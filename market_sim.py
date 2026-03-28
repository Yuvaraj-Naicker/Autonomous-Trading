import yfinance as yf
import pandas as pd

def get_price_data(symbol="BTC-USD", period="60d", interval="1h"):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True)
    df.dropna(inplace=True)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    return df

def get_market_context(df):
    if df.empty or len(df) < 50:
        raise ValueError("Insufficient data for market context")

    close = df['Close']
    if len(close) == 0:
        raise ValueError("No Close prices available")

    close = close.squeeze()  # flatten to Series

    latest_price = float(close.iloc[-1])
    returns = close.pct_change().dropna()
    volatility_pct = round(float(returns.std() * 100), 4)

    sma20 = float(close.rolling(20).mean().iloc[-1])
    avg_volume = float(df['Volume'].tail(5).mean().iloc[0]) \
        if hasattr(df['Volume'].tail(5).mean(), 'iloc') \
        else float(df['Volume'].tail(5).mean())

    trend = 'uptrend' if latest_price > sma20 else 'downtrend'

    # ── NEW: Regime Detection ──────────────────────────
    sma50  = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])

    if latest_price > sma50 > sma200:
        regime = "bull"
    elif latest_price < sma50 < sma200:
        regime = "bear"
    else:
        regime = "ranging"
    # ───────────────────────────────────────────────────

    return {
        'volatility_pct': volatility_pct,
        'trend': trend,
        'regime': regime,       # ← NEW
        'avg_volume': avg_volume,
        'latest_price': latest_price
    }
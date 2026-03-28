import pandas as pd


class ta:
    @staticmethod
    def RSI(close, timeperiod=14):
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(timeperiod).mean()
        loss = -delta.clip(upper=0).rolling(timeperiod).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

def strategy_MA(df):
    """Moving Average crossover strategy"""
    df = df.copy()

    # Calculate MAs safely
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA30'] = df['Close'].rolling(window=30).mean()

    # Initialize signal column
    df['signal'] = 0

    # Generate signals — use .iloc for alignment
    for i in range(30, len(df)):
        if df['Close'].iloc[i] > df['MA10'].iloc[i] * 1.0005:
            df.loc[df.index[i], 'signal'] = 1  # BUY
        elif df['Close'].iloc[i] < df['MA30'].iloc[i] * 0.9995:
            df.loc[df.index[i], 'signal'] = -1 # SELL
        else:
            df.loc[df.index[i], 'signal'] = 0   # HOLD

    df['signal'] = df['signal'].fillna(0).astype(int)
    return df

def strategy_RSI(df):
    df = df.copy()
    df['RSI'] = ta.RSI(df['Close'], timeperiod=14)
    df['signal'] = 0

    for i in range(14, len(df)):
        rsi = df['RSI'].iloc[i]
        if rsi > 65:  # looser threshold
            df.loc[df.index[i], 'signal'] = -1
        elif rsi < 35:  # looser threshold
            df.loc[df.index[i], 'signal'] = 1
        else:
            df.loc[df.index[i], 'signal'] = 0

    df['signal'] = df['signal'].fillna(0).astype(int)
    return df

def strategy_MACD(df):
    df = df.copy()
    df['EMA12'] = df['Close'].ewm(span=12).mean()
    df['EMA26'] = df['Close'].ewm(span=26).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['Signal_line'] = df['MACD'].ewm(span=9).mean()
    df['signal'] = 0
    df.loc[df['MACD'] > df['Signal_line'], 'signal'] = 1
    df.loc[df['MACD'] < df['Signal_line'], 'signal'] = -1
    return df

def get_signals(df, strategy_name):
    if strategy_name == "MA":
        return strategy_MA(df)
    elif strategy_name == "RSI":
        return strategy_RSI(df)
    elif strategy_name == "MACD":
        return strategy_MACD(df)
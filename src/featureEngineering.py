import pandas as pd
import numpy as np

df = pd.read_csv('../data/data_sample.csv')
#checking the datatype for date
print("Datatype for date: ")
print(df['Date'].dtype)
print("After data sampling:")
print(df.shape)

grouped = df.groupby("Ticker", group_keys=False)

#creating new features
#1. daily return
df['Daily_Return'] = (
    grouped['Close']
    .pct_change() * 100
)

#2. 5Days return
df['5Day_Return'] = (
    grouped['Close']
    .pct_change(5) * 100
)

#3. 10Days return
df['10Day_Return'] = (
    grouped['Close']
    .pct_change(10) * 100
)

#4. 30Days return
df['30Day_Return'] = (
    grouped['Close']
    .pct_change(30) * 100
)

#5. 100Days return
df['100Day_Return'] = (
    grouped['Close']
    .pct_change(100) * 100
)

#6.5Day SMA
df['5Days_SMA'] = (
    grouped['Close']
    .transform(lambda x:x.rolling(5).mean())
)

#7. 10day SMA(Simple Moving Average)
df['10Days_SMA'] = (
    grouped['Close']
    .transform(lambda x: x.rolling(10).mean())
)

#8. 30Day SMA
df['30Days_SMA'] = (
    grouped['Close']
    .transform(lambda x:x.rolling(30).mean())
)

#9. 100Day SMA
df['100Days_SMA'] = (
    grouped['Close']
    .transform(lambda x: x.rolling(100).mean())
)

#10. 5Day EMA(exponential moving average)
df['5Day_EMA'] = (
    grouped['Close']
    .transform(lambda x: x.ewm(span=5, adjust = False).mean())
)

#11. 10Day EMA
df['10Day_EMA'] = (
    grouped['Close']
    .transform(lambda x: x.ewm(span =10, adjust = False).mean() )
)

#12. 30Day EMA
df['30Day_EMA'] = (
    grouped['Close']
    .transform(lambda x: x.ewm(span =30, adjust = False).mean() )
)

#11. 100Day EMA
df['100Day_EMA'] = (
    grouped['Close']
    .transform(lambda x: x.ewm(span =100, adjust = False).mean() )
)

#12. 10Day Volatility
df['10Days_Volatility'] =(
    grouped['Close']
    .transform(lambda x: x.rolling(10).std())
)

#13. 20Day Volatility
df['20Days_Volatility'] =(
    grouped['Close']
    .transform(lambda x: x.rolling(20).std())
)

#14. ranges
df['High_Low_Range'] = (
    (df['High']- df['Low'])
    / df['Close']
) * 100

df['Open_Close_Range'] = (
    (df['Close'] - df['Open'])
    / df['Close']
) * 100


#calculate distance from 20 day moving average
df["Price_SMA30_Ratio"] = (
    df["Close"] / df["30Days_SMA"]
)


#calculate volume percentage change
df["Volume_Change"] = (
    grouped["Volume"]
    .pct_change() * 100
)

#calculate 30 day average volume
df["Volume_SMA_30"] = (
    grouped["Volume"]
    .transform(lambda x: x.rolling(30).mean())
)

#calculate volume ratio
df["Volume_Ratio"] = (
    df["Volume"] / df["Volume_SMA_30"]
)

#calculate price change
df["Price_Change"] = (
    grouped["Close"]
    .diff()
)

#calculate positive price changes
df["Gain"] = (
    df["Price_Change"]
    .clip(lower=0)
)

#calculate negative price changes
df["Loss"] = (
    -df["Price_Change"]
    .clip(upper=0)
)

#calculate average gain
df["Average_Gain_14"] = (
    df.groupby("Ticker")["Gain"]
    .transform(lambda x: x.rolling(14).mean())
)

#calculate average loss
df["Average_Loss_14"] = (
    df.groupby("Ticker")["Loss"]
    .transform(lambda x: x.rolling(14).mean())
)

#calculate relative strength
df["RS_14"] = (
    df["Average_Gain_14"]
    / df["Average_Loss_14"]
)

#calculate rsi
df["RSI_14"] = (
    100 - (100 / (1 + df["RS_14"]))
)

#calculate 12 day ema
df["EMA_12"] = (
    grouped["Close"]
    .transform(lambda x: x.ewm(span=12, adjust=False).mean())
)

#calculate 26 day ema
df["EMA_26"] = (
    grouped["Close"]
    .transform(lambda x: x.ewm(span=26, adjust=False).mean())
)

#calculate macd
df["MACD"] = (
    df["EMA_12"] - df["EMA_26"]
)

#calculate macd signal line
df["MACD_Signal"] = (
    df.groupby("Ticker")["MACD"]
    .transform(lambda x: x.ewm(span=9, adjust=False).mean())
)

#calculate macd histogram
df["MACD_Histogram"] = (
    df["MACD"] - df["MACD_Signal"]
)

#calculate 20 day rolling standard deviation
df["BB_Std"] = (
    grouped["Close"]
    .transform(lambda x: x.rolling(20).std())
)

#calculate upper bollinger band
df["BB_Upper"] = (
    df["30Days_SMA"] + (2 * df["BB_Std"])
)

#calculate lower bollinger band
df["BB_Lower"] = (
    df["30Days_SMA"] - (2 * df["BB_Std"])
)

#calculate bollinger band width
df["BB_Width"] = (
    (df["BB_Upper"] - df["BB_Lower"])
    / df["30Days_SMA"]
)

#calculate price position inside bollinger bands
df["BB_Position"] = (
    (df["Close"] - df["BB_Lower"])
    / (df["BB_Upper"] - df["BB_Lower"])
)

#calculate previous closing price
df["Previous_Close"] = (
    grouped["Close"]
    .shift(1)
)

#calculate true range components
df["TR_1"] = (
    df["High"] - df["Low"]
)

df["TR_2"] = (
    (df["High"] - df["Previous_Close"])
    .abs()
)

df["TR_3"] = (
    (df["Low"] - df["Previous_Close"])
    .abs()
)

#calculate true range
df["True_Range"] = (
    df[["TR_1", "TR_2", "TR_3"]]
    .max(axis=1)
)

#calculate 14 day atr
df["ATR_14"] = (
    df.groupby("Ticker")["True_Range"]
    .transform(lambda x: x.rolling(14).mean())
)

#calculate 252 trading day rolling high
df["52W_High"] = (
    grouped["Close"]
    .transform(lambda x: x.rolling(252).max())
)

#calculate 252 trading day rolling low
df["52W_Low"] = (
    grouped["Close"]
    .transform(lambda x: x.rolling(252).min())
)

#calculate distance from 52 week high
df["Distance_From_52W_High"] = (
    (df["Close"] - df["52W_High"])
    / df["52W_High"]
) * 100

#calculate distance from 52 week low
df["Distance_From_52W_Low"] = (
    (df["Close"] - df["52W_Low"])
    / df["52W_Low"]
) * 100

#shift closing price 30 trading days into the future
df["Future_Close_30D"] = (
    grouped["Close"]
    .shift(-30)
)

#calculate future 30 day percentage return
df["Future_Return_30D"] = (
    (df["Future_Close_30D"] - df["Close"])
    / df["Close"]
) * 100

def create_target(return_value):

    if return_value > 5:
        return "BUY"

    elif return_value < -5:
        return "SELL"

    else:
        return "HOLD"


#assign target labels
df["Target"] = (
    df["Future_Return_30D"]
    .apply(create_target)
)


#remove temporary calculation columns
temporary_columns = [
    "Price_Change",
    "Gain",
    "Loss",
    "Average_Gain_14",
    "Average_Loss_14",
    "RS_14",
    "EMA_12",
    "EMA_26",
    "BB_Std",
    "Previous_Close",
    "TR_1",
    "TR_2",
    "TR_3",
    "True_Range"
]

df = df.drop(
    columns=temporary_columns,
    errors="ignore"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna().reset_index(drop=True)

print("\nfinal dataset shape:")
print(df.shape)

print("\nfinal columns:")
print(df.columns.tolist())

print("\nmissing values:")
print(df.isnull().sum())

print("\ntarget distribution:")
print(df["Target"].value_counts())

print("\ntarget percentage:")
print(
    (
        df["Target"]
        .value_counts(normalize=True)
        * 100
    ).round(2)
)

print("\nsample engineered data:")

print(
    df[
        [
            "Ticker",
            "Date",
            "Close",
            "Daily_Return",
            "30Days_SMA",
            "100Days_SMA",
            "30Day_EMA",
            "20Days_Volatility",
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "BB_Position",
            "ATR_14",
            "Volume_Ratio",
            "Future_Return_30D",
            "Target"
        ]
    ].head(10)
)


output_path = "../data/feature_engineered_data.csv"

df.to_csv(
    output_path,
    index=False
)

print("Dataset saved successfully")
#checking for any missing values
print("Missing Values:")
print(df.isnull().sum())
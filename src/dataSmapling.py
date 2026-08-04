import pandas as pd
import os

INPUT = "../data/train.csv"
OUTPUT = "../data/data_sample.csv"

START_DATE = "1970-01-01"
END_DATE = "1984-09-23"

STOCKS = 100

df = pd.read_csv(INPUT)

print("\noriginal dataset shape")
print(df.shape)

df["Date"] = pd.to_datetime(df["Date"])

df = df[
    (df["Date"] >= START_DATE) &
    (df["Date"] <= END_DATE)
].copy()

#we need to calculate the top stocks by volume to figure out the
#top stocks
stock_volume = (
     df.groupby("Ticker")["Volume"]
     .mean()
     .sort_values(ascending=False)
)

top_stocks = (
    stock_volume
    .head(STOCKS)
    .index
)

print("\nTop 100 stocks")
print(top_stocks.to_list())

df_sample = df[
    df["Ticker"].isin(top_stocks)
].copy()

df_sample = (
    df_sample
    .sort_values(
        ["Ticker", "Date"]
    )
    .reset_index(drop=True)
)

print("\nAfter data sampling")
print(df_sample.shape)
print("\nNumber of stocls")
print(df_sample["Ticker"].nunique())
print("\ndate range")
print(df_sample["Date"].min(),"to",df_sample["Date"].max())
print("\nrecords per stock")
print(df_sample.groupby("Ticker").size().describe())

df_sample.to_csv(
    OUTPUT,
    index= False
)

print("\n smaller dataset saved successfully")
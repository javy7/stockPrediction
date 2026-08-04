import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
df = pd.read_csv("../data/data_sample.csv")

#converting date from string to datetime
#grouping the data for same ticker together and with date sorted from oldest to newset
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Ticker", "Date"])

print("Dataset Shape:")
print(df.shape)

print("\nStatistical Summary:")
print(df[["Open", "High", "Low", "Close", "Volume"]].describe())

print("\nNumber of Unique Stocks:")
print(df["Ticker"].nunique())

print("\nMissing Values:")
print(df.isnull().sum())
print("\nZero Values:")
print((df[["Open", "High", "Low", "Close"]] == 0).sum())
plt.figure(figsize=(10, 6))

sns.histplot(
    df["Close"].sample(50000, random_state=42)
)

plt.title("Distribution of Closing Prices")
plt.xlabel("Closing Price")
plt.ylabel("Frequency")

plt.show()

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Volume"].sample(50000, random_state=42),
    bins=100,
    kde=True
)

plt.title("Distribution of Trading Volume")
plt.xlabel("Volume")
plt.ylabel("Frequency")

plt.show()

plt.figure(figsize=(10, 8))

correlation = df[
    ["Open", "High", "Low", "Close", "Volume"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()
#to check how my dataset is showing open price as zero
#whereas the high and close for the day are recorded as positive
zero_open = df[df["Open"] == 0]

print("\nNumber of Rows with Open = 0:")
print(len(zero_open))

print("\nSample Rows with Open = 0:")
print(zero_open.head())

print("\nZero Open Values by Ticker:")
print(
    zero_open["Ticker"]
    .value_counts()
    .head(20)
)

print("\nZero Open Values by Year:")
print(
    zero_open["Date"]
    .dt.year
    .value_counts()
    .sort_index()
)

#check the percentage of zero open values in my dataset

print("\nZero Open Percentage:")
print((df["Open"] == 0).mean() * 100)

# calculating average closing Price by Year
df["Year"] = df["Date"].dt.year

yearly_close = (
    df.groupby("Year")["Close"]
    .mean()
)

plt.figure(figsize=(12, 6))

yearly_close.plot()

plt.title("Average Stock Closing Price Over the Years")
plt.xlabel("Year")
plt.ylabel("Average Closing Price")

plt.tight_layout()
plt.show()


#calculating average Trading Volume by Year
yearly_volume = (
    df.groupby("Year")["Volume"]
    .mean()
)
plt.figure(figsize=(12, 6))

yearly_volume.plot()

plt.title("Average Trading Volume Over the Years")
plt.xlabel("Year")
plt.ylabel("Average Volume")

plt.tight_layout()
plt.show()

#calculating sample Stock Price Trend

#select one stock for detailed visualization
selected_ticker = df["Ticker"].iloc[0]

stock_df = df[
    df["Ticker"] == selected_ticker
].copy()

plt.figure(figsize=(14, 6))

plt.plot(
    stock_df["Date"],
    stock_df["Close"]
)

plt.title(
    f"Closing Price Trend of {selected_ticker}"
)

plt.xlabel("Date")
plt.ylabel("Closing Price")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

#select OHLC Price Comparison for Sample Stock
plt.figure(figsize=(14, 6))

plt.plot(
    stock_df["Date"],
    stock_df["Open"],
    label="Open"
)

plt.plot(
    stock_df["Date"],
    stock_df["High"],
    label="High"
)

plt.plot(
    stock_df["Date"],
    stock_df["Low"],
    label="Low"
)

plt.plot(
    stock_df["Date"],
    stock_df["Close"],
    label="Close"
)

plt.title(
    f"OHLC Price Movement of {selected_ticker}"
)

plt.xlabel("Date")
plt.ylabel("Price")

plt.legend()

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

#calculate first and last closing price for each stock
stock_performance = (
    df.sort_values(["Ticker", "Date"])
      .groupby("Ticker")
      .agg(
          Start_Price=("Close", "first"),
          End_Price=("Close", "last")
      )
)

#calculate overall percentage for both prices (first & last closing prices)
stock_performance["Return_Percentage"] = (
    (stock_performance["End_Price"] -
     stock_performance["Start_Price"])
    / stock_performance["Start_Price"]
) * 100

print("\nStock Performance Summary:")
print(stock_performance["Return_Percentage"].describe())

#top 10 best performing stocks
best_stocks = (
    stock_performance
    .sort_values("Return_Percentage", ascending=False)
    .head(10)
)

print("\nTop 10 Best Performing Stocks:")
print(best_stocks)

plt.figure(figsize=(10, 6))

best_stocks["Return_Percentage"].sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Best Performing Stocks")
plt.xlabel("Overall Return (%)")
plt.ylabel("Ticker")

plt.tight_layout()
plt.show()

#top 10 worst stocks by performance
worst_stocks = (
    stock_performance
    .sort_values("Return_Percentage", ascending=True)
    .head(10)
)

print("\nTop 10 Worst Performing Stocks:")
print(worst_stocks)

plt.figure(figsize=(10, 6))

worst_stocks["Return_Percentage"].sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Worst Performing Stocks")
plt.xlabel("Overall Return (%)")
plt.ylabel("Ticker")

plt.tight_layout()
plt.show()

#distribution of stock features
plt.figure(figsize=(10, 6))

sns.histplot(
    stock_performance["Return_Percentage"],
    bins=50,
    kde=True
)

plt.title("Distribution of Stock Returns")
plt.xlabel("Overall Return (%)")
plt.ylabel("Number of Stocks")

plt.tight_layout()
plt.show()

#outliers detection
plt.figure(figsize=(10, 5))

sns.boxplot(
    x=stock_performance["Return_Percentage"]
)

plt.title("Boxplot of Stock Returns")
plt.xlabel("Overall Return (%)")

plt.tight_layout()
plt.show()

#distribution for each stock
stock_counts = (
    df["Ticker"]
    .value_counts()
)

plt.figure(figsize=(12, 6))

stock_counts.plot(
    kind="hist",
    bins=50
)

plt.title("Distribution of Historical Records per Stock")
plt.xlabel("Number of Records")
plt.ylabel("Number of Stocks")

plt.tight_layout()
plt.show()

#top 10 actively traded eda
top_volume_stocks = (
    df.groupby("Ticker")["Volume"]
      .mean()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(10, 6))

top_volume_stocks.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Stocks by Average Trading Volume")
plt.xlabel("Average Trading Volume")
plt.ylabel("Ticker")

plt.tight_layout()
plt.show()

#market Condition & stock performance analysis
print("MARKET CONDITION & STOCK PERFORMANCE ANALYSIS")


# Percentage change in closing price
df["Daily_Return"] = (
    df.groupby("Ticker")["Close"]
      .pct_change()
) * 100


# Rolling 20-day standard deviation of returns
df["Volatility_20D"] = (
    df.groupby("Ticker")["Daily_Return"]
      .transform(
          lambda x: x.rolling(20).std()
      )
)

# Calculate average volume for each stock
df["Average_Volume"] = (
    df.groupby("Ticker")["Volume"]
      .transform("mean")
)

df["Volume_Condition"] = np.where(
    df["Volume"] >= df["Average_Volume"],
    "High Volume",
    "Low Volume"
)


# 20-day price return
df["Momentum_20D"] = (
    df.groupby("Ticker")["Close"]
      .pct_change(periods=20)
) * 100


df["Momentum_Condition"] = np.where(
    df["Momentum_20D"] > 0,
    "Positive Momentum",
    "Negative Momentum"
)

# Calculate median volatility
volatility_median = df["Volatility_20D"].median()

df["Volatility_Condition"] = np.where(
    df["Volatility_20D"] >= volatility_median,
    "High Volatility",
    "Low Volatility"
)

condition_analysis = (
    df.groupby(
        [
            "Volume_Condition",
            "Volatility_Condition",
            "Momentum_Condition"
        ],
        observed=True
    )["Daily_Return"]
    .mean()
    .reset_index()
)

print("\nAverage Daily Return by Market Conditions:")
print(condition_analysis.sort_values(
    "Daily_Return",
    ascending=False
)
)
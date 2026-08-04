import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


df = pd.read_csv("../data/scaled_data.csv")

feature_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Daily_Return",
    "10Days_SMA",
    "30Days_SMA",
    "30Day_EMA",
    "10Days_Volatility",
    "10Day_Return",
    "30Day_Return"
]
target_column = "Target"

#train-test split ratio:80-20


split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

print("Train Shape:", train_df.shape)
print("Test Shape :", test_df.shape)

#sequence creation function

def create_sequences_by_ticker(
    dataframe,
    feature_columns,
    target_column,
    sequence_length=30
):

    X = []
    y = []

    for ticker, group in dataframe.groupby("Ticker"):

        group = group.sort_values("Date")

        features = group[feature_columns].values
        targets = group[target_column].values

        for i in range(len(group) - sequence_length):

            X.append(
                features[i:i + sequence_length]
            )

            y.append(
                targets[i + sequence_length]
            )

    return np.array(X), np.array(y)

#creating train sequences
X_train, y_train = create_sequences_by_ticker(
    train_df,
    feature_columns,
    target_column,
    sequence_length=30
)

#creating test sequences

X_test, y_test = create_sequences_by_ticker(
    test_df,
    feature_columns,
    target_column,
    sequence_length=30
)

print("\ntraining data")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("\ntesting data")
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

print(np.unique(y_train))
print(np.unique(y_test))
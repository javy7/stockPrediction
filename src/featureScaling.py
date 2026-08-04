import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder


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
print("Starting feature scaling")

scaler = MinMaxScaler()
df = pd.read_csv('../data/feature_engineered_data.csv')
df[feature_columns] = scaler.fit_transform(df[feature_columns])

print("feature scaling complete")
df.to_csv("../data/scaled_data.csv", index=False)
print("Dataset saved successfully")

print("datatype for target variable before encoding")
print(df['Target'].dtype)
#encoding the categorical variables

target_encoder = LabelEncoder()

df["Target"] = target_encoder.fit_transform(df["Target"])
#checking the datatype for target variable after encoding
print(df.columns.to_list())

print("datatype for target variable after encoding")
print(df['Target'].dtype)
df.to_csv("../data/scaled_data.csv", index=False)

#checking if the dataset is imbalanced
print(df["Target"].value_counts())
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "train.csv"
df = pd.read_csv(DATA_PATH)

print("DATASET SUMMARY")
print("\nfirst 5 rows:")
print(df.head())
print("\nlast 5 rows")
print(df.tail())
print("\ndataset shape")
print(df.shape)
print("\n column names")
print(df.columns.tolist())
print("\n datatypes")
print(df.dtypes)
print("\n missing values")
print(df.isnull().sum())
print("\n duplicates")
print(df.duplicated().sum())

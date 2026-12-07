import pandas as pd
import os

base_path = "archive"

files = [
    "traindata.csv",
    "testdata.csv",
    "trainCharBound.csv",
    "testCharBound.csv"
]

for filename in files:

    path = os.path.join(base_path, filename)

    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string())

    print("\nData types:")
    print(df.dtypes)
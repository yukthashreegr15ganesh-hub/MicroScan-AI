import pandas as pd
import json

csv_path = "ml/dataset/raw/DATA_ImaMPs.csv"
df = pd.read_csv(csv_path)

print("="*60)
print("METADATA SHAPE AND COLUMNS")
print("="*60)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head(5))

print("\nData info:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nValue counts for categorical columns:")
for col in df.columns:
    if df[col].nunique() < 20:
        print(f"\nColumn '{col}' value counts:")
        print(df[col].value_counts(dropna=False))

print("\nUnique image names count:", df['Image_Name'].nunique() if 'Image_Name' in df.columns else "N/A")

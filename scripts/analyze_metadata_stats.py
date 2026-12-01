import pandas as pd
import json

df = pd.read_csv("ml/dataset/raw/DATA_ImaMPs.csv", skiprows=2)
print("DataFrame columns:", df.columns.tolist())
print(f"Total rows: {len(df)}")

print("\n--- Distribution of IDE / Class ---")
print(df["IDE"].value_counts())

print("\n--- Distribution of Label_Class ---")
print(df["Label_Class"].value_counts())

print("\n--- Distribution of Sites ---")
print(df["Site"].value_counts())

print("\n--- Cross-tabulation: Site vs Label_Class ---")
print(pd.crosstab(df["Site"], df["Label_Class"]))

print("\n--- Cross-tabulation: Size vs Label_Class ---")
print(pd.crosstab(df["Size"], df["Label_Class"]))

print("\n--- Cross-tabulation: Site vs Size ---")
print(pd.crosstab(df["Site"], df["Size"]))

# Check duplicates and nulls
print("\n--- Data Integrity ---")
print(f"Null values in any column:\n{df.isnull().sum()}")
print(f"Duplicate Image Names: {df['Name'].duplicated().sum()}")
print(f"Number of unique Names: {df['Name'].nunique()}")

# Save statistical summary to JSON
summary = {
    "total_records": len(df),
    "classes": df["Label_Class"].value_counts().to_dict(),
    "sites": df["Site"].value_counts().to_dict(),
    "sizes": df["Size"].value_counts().to_dict(),
    "site_by_class": pd.crosstab(df["Site"], df["Label_Class"]).to_dict(),
    "size_by_class": pd.crosstab(df["Size"], df["Label_Class"]).to_dict()
}
with open("reports/dataset_metadata_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSummary saved to reports/dataset_metadata_summary.json")

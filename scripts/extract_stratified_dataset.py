import os
import sys
import pandas as pd
import zipfile

# Add project root to sys.path
sys.path.append(os.path.abspath("."))
from ml.preprocessing.remote_zip import RemoteZipFile

def extract_samples(n_per_class=30):
    df = pd.read_csv("ml/dataset/raw/DATA_ImaMPs.csv", skiprows=2)
    print(f"Total metadata records: {len(df)}")
    
    # Stratified sampling
    c0 = df[df["IDE"] == "Class_0"].sample(n=n_per_class, random_state=42)
    c1 = df[df["IDE"] == "Class_1"].sample(n=n_per_class, random_state=42)
    sampled = pd.concat([c0, c1])
    
    print(f"Sampled {len(sampled)} records:")
    print("Class distribution:\n", sampled["Label_Class"].value_counts())
    print("Site distribution:\n", sampled["Site"].value_counts())
    print("Size distribution:\n", sampled["Size"].value_counts())
    
    sampled.to_csv("ml/dataset/raw/sampled_dataset.csv", index=False)
    
    os.makedirs("ml/dataset/raw/CLASE_0", exist_ok=True)
    os.makedirs("ml/dataset/raw/CLASE_1", exist_ok=True)
    
    # Extract Class 0
    url_0 = "https://zenodo.org/records/18027599/files/CLASE_0.zip?download=1"
    print("\nConnecting to CLASE_0.zip...")
    rem_0 = RemoteZipFile(url_0)
    with zipfile.ZipFile(rem_0) as zf0:
        for idx, row in c0.iterrows():
            fname = row["Name"] + ".tif"
            zpath = f"CLASE_0/{fname}"
            outpath = os.path.join("ml/dataset/raw/CLASE_0", fname)
            if not os.path.exists(outpath):
                data = zf0.read(zpath)
                with open(outpath, "wb") as f:
                    f.write(data)
                print(f"[Class 0] {fname} ({len(data)} bytes)")
            else:
                print(f"[Class 0] {fname} already exists.")
                
    # Extract Class 1
    url_1 = "https://zenodo.org/records/18027599/files/CLASE_1.zip?download=1"
    print("\nConnecting to CLASE_1.zip...")
    rem_1 = RemoteZipFile(url_1)
    with zipfile.ZipFile(rem_1) as zf1:
        for idx, row in c1.iterrows():
            fname = row["Name"] + ".tif"
            zpath = f"CLASE_1/{fname}"
            outpath = os.path.join("ml/dataset/raw/CLASE_1", fname)
            if not os.path.exists(outpath):
                data = zf1.read(zpath)
                with open(outpath, "wb") as f:
                    f.write(data)
                print(f"[Class 1] {fname} ({len(data)} bytes)")
            else:
                print(f"[Class 1] {fname} already exists.")
                
    print("\nDone! Verified local raw images:")
    print(f"CLASE_0 count: {len(os.listdir('ml/dataset/raw/CLASE_0'))}")
    print(f"CLASE_1 count: {len(os.listdir('ml/dataset/raw/CLASE_1'))}")

if __name__ == "__main__":
    extract_samples(n_per_class=30)

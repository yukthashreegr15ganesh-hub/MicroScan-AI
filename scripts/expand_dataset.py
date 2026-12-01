import os
import sys
import zipfile
import pandas as pd

sys.path.append(os.path.abspath("."))
from ml.preprocessing.remote_zip import RemoteZipFile

def expand_dataset(target_per_site_per_class=20):
    """
    Expands the raw dataset to exactly 120 balanced images:
    - 60 Class 0 (No Microplastic)
    - 60 Class 1 (Microplastic Present)
    - 40 Chalma, 40 Lerma_Cienega, 40 Valle_Bravo
    Avoids duplicate downloads.
    """
    meta_path = "ml/dataset/raw/DATA_ImaMPs.csv"
    df = pd.read_csv(meta_path, skiprows=2)
    
    raw_c0_dir = "ml/dataset/raw/CLASE_0"
    raw_c1_dir = "ml/dataset/raw/CLASE_1"
    os.makedirs(raw_c0_dir, exist_ok=True)
    os.makedirs(raw_c1_dir, exist_ok=True)
    
    existing_c0 = set(os.path.splitext(f)[0] for f in os.listdir(raw_c0_dir) if f.endswith((".tif", ".png")))
    existing_c1 = set(os.path.splitext(f)[0] for f in os.listdir(raw_c1_dir) if f.endswith((".tif", ".png")))
    
    print(f"Existing C0: {len(existing_c0)}, Existing C1: {len(existing_c1)}")
    
    # Target selection per site
    sites = ["Chalma", "Lerma_Cienega", "Valle_Bravo"]
    selected_c0 = []
    selected_c1 = []
    
    for s in sites:
        # Class 0 for site s
        s_c0 = df[(df["IDE"] == "Class_0") & (df["Site"] == s)]
        # keep existing first
        exist_in_site_c0 = s_c0[s_c0["Name"].isin(existing_c0)]
        need_c0 = target_per_site_per_class - len(exist_in_site_c0)
        if need_c0 > 0:
            new_c0 = s_c0[~s_c0["Name"].isin(existing_c0)].sample(n=need_c0, random_state=42)
            chosen_c0 = pd.concat([exist_in_site_c0, new_c0])
        else:
            chosen_c0 = exist_in_site_c0.iloc[:target_per_site_per_class]
        selected_c0.append(chosen_c0)
        
        # Class 1 for site s
        s_c1 = df[(df["IDE"] == "Class_1") & (df["Site"] == s)]
        exist_in_site_c1 = s_c1[s_c1["Name"].isin(existing_c1)]
        need_c1 = target_per_site_per_class - len(exist_in_site_c1)
        if need_c1 > 0:
            new_c1 = s_c1[~s_c1["Name"].isin(existing_c1)].sample(n=need_c1, random_state=42)
            chosen_c1 = pd.concat([exist_in_site_c1, new_c1])
        else:
            chosen_c1 = exist_in_site_c1.iloc[:target_per_site_per_class]
        selected_c1.append(chosen_c1)
        
    df_target_c0 = pd.concat(selected_c0)
    df_target_c1 = pd.concat(selected_c1)
    
    print(f"\nTarget C0: {len(df_target_c0)} across sites:\n{df_target_c0['Site'].value_counts()}")
    print(f"\nTarget C1: {len(df_target_c1)} across sites:\n{df_target_c1['Site'].value_counts()}")
    
    # Download missing files for C0
    missing_c0 = df_target_c0[~df_target_c0["Name"].isin(existing_c0)]
    print(f"\nNeed to download {len(missing_c0)} new Class 0 images from Zenodo...")
    if len(missing_c0) > 0:
        url_0 = "https://zenodo.org/records/18027599/files/CLASE_0.zip?download=1"
        remote_0 = RemoteZipFile(url_0)
        with zipfile.ZipFile(remote_0) as zf0:
            for _, row in missing_c0.iterrows():
                fname = row["Name"] + ".tif"
                zpath = f"CLASE_0/{fname}"
                dest = os.path.join(raw_c0_dir, fname)
                data = zf0.read(zpath)
                with open(dest, "wb") as f:
                    f.write(data)
                print(f"[Downloaded C0] {fname} ({len(data)} bytes, Site: {row['Site']})")
                
    # Download missing files for C1
    missing_c1 = df_target_c1[~df_target_c1["Name"].isin(existing_c1)]
    print(f"\nNeed to download {len(missing_c1)} new Class 1 images from Zenodo...")
    if len(missing_c1) > 0:
        url_1 = "https://zenodo.org/records/18027599/files/CLASE_1.zip?download=1"
        remote_1 = RemoteZipFile(url_1)
        with zipfile.ZipFile(remote_1) as zf1:
            for _, row in missing_c1.iterrows():
                fname = row["Name"] + ".tif"
                zpath = f"CLASE_1/{fname}"
                dest = os.path.join(raw_c1_dir, fname)
                data = zf1.read(zpath)
                with open(dest, "wb") as f:
                    f.write(data)
                print(f"[Downloaded C1] {fname} ({len(data)} bytes, Site: {row['Site']})")
                
    # Save combined manifest of expanded dataset
    expanded_meta = pd.concat([df_target_c0, df_target_c1])
    expanded_meta.to_csv("ml/dataset/raw/expanded_manifest.csv", index=False)
    print("\nDataset expansion complete!")
    print(f"Total raw C0 images: {len(os.listdir(raw_c0_dir))}")
    print(f"Total raw C1 images: {len(os.listdir(raw_c1_dir))}")

if __name__ == "__main__":
    expand_dataset(target_per_site_per_class=20)

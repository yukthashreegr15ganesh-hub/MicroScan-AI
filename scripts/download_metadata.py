import os
import requests

files_to_download = [
    {
        "url": "https://zenodo.org/records/18027599/files/DATA_ImaMPs.csv?download=1",
        "path": "ml/dataset/raw/DATA_ImaMPs.csv"
    },
    {
        "url": "https://zenodo.org/records/18027599/files/Technical_Specifications_VE-S5C_ENG.pdf?download=1",
        "path": "ml/dataset/raw/Technical_Specifications_VE-S5C_ENG.pdf"
    }
]

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

for item in files_to_download:
    url = item["url"]
    path = item["path"]
    print(f"Downloading {url} to {path}...")
    resp = requests.get(url, headers=headers, stream=True, timeout=60)
    if resp.status_code == 200:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Successfully downloaded {path} (size: {os.path.getsize(path)} bytes)")
    else:
        print(f"Failed to download {url}: HTTP {resp.status_code}")

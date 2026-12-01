import os
from PIL import Image
import tifffile
import numpy as np

sample_dir = "ml/dataset/raw/sample_test"
files = [f for f in os.listdir(sample_dir) if f.endswith(".tif")]

print(f"Found {len(files)} test files:")
for f in files:
    fpath = os.path.join(sample_dir, f)
    # PIL inspection
    with Image.open(fpath) as img:
        print(f"\n--- File: {f} ---")
        print(f"PIL Format: {img.format}, Mode: {img.mode}, Size (W x H): {img.size}")
    
    # tifffile / numpy inspection
    arr = tifffile.imread(fpath)
    print(f"Numpy shape: {arr.shape}, Dtype: {arr.dtype}, Min: {arr.min()}, Max: {arr.max()}, Mean: {arr.mean():.2f}")

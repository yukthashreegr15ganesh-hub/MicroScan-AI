import os
import sys
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath("."))
from backend.app.main import app

client = TestClient(app)

print("1. Testing GET /")
r = client.get("/")
print("Status:", r.status_code, "Body:", r.json())
assert r.status_code == 200

print("\n2. Testing GET /api/health")
r = client.get("/api/health")
print("Status:", r.status_code, "Body:", r.json())
assert r.status_code == 200
assert r.json()["status"] == "healthy"

print("\n3. Testing GET /api/model-info")
r = client.get("/api/model-info")
print("Status:", r.status_code, "Body:", r.json())
assert r.status_code == 200

print("\n4. Testing GET /api/statistics")
r = client.get("/api/statistics")
print("Status:", r.status_code, "Body:", r.json())
assert r.status_code == 200

print("\n5. Testing POST /api/analyze with real sample image")
sample_img = "ml/dataset/raw/sample_test/MP2235.tif"
with open(sample_img, "rb") as f:
    files = {"file": ("MP2235.tif", f, "image/tiff")}
    r = client.post("/api/analyze", files=files)
print("Status:", r.status_code, "Body:", r.json())
assert r.status_code == 200
assert "prediction" in r.json()
assert "confidence" in r.json()

print("\n6. Testing GET /api/history")
r = client.get("/api/history")
print("Status:", r.status_code, "History count:", len(r.json()))
assert r.status_code == 200
assert len(r.json()) >= 1

print("\n7. Testing POST /api/analyze with invalid file")
files = {"file": ("bad.txt", b"not an image", "text/plain")}
r = client.post("/api/analyze", files=files)
print("Status:", r.status_code, "Detail:", r.json())
assert r.status_code == 400

print("\nALL BACKEND API TESTS PASSED SUCCESSFULLY!")

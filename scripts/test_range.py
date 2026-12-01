import requests

url = "https://zenodo.org/records/18027599/files/CLASE_1.zip"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Range": "bytes=0-1023"
}

try:
    resp = requests.get(url, headers=headers, stream=True, timeout=30)
    print("Status code:", resp.status_code)
    print("Headers:", {k: v for k, v in resp.headers.items() if k.lower() in ['content-range', 'content-length', 'accept-ranges', 'content-type']})
    print("Bytes received:", len(resp.content))
except Exception as e:
    print("Error:", e)

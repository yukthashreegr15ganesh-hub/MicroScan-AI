import requests
import json
import os
import re

doi_url = "https://doi.org/10.5281/zenodo.18027599"
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
print(f"Resolving DOI: {doi_url}")
try:
    resp = requests.get(doi_url, headers=headers, allow_redirects=True, timeout=30)
    print(f"Final URL: {resp.url}")
    print(f"Status Code: {resp.status_code}")
    print(f"Content length: {len(resp.text)}")
    
    # Check if html contains files or record information
    matches = re.findall(r'href="([^"]*/files/[^"]*)"', resp.text)
    print("File links matched:", set(matches))
    
    # Save a snippet or html
    with open("reports/zenodo_page.html", "w", encoding="utf-8") as f:
        f.write(resp.text)
    print("Saved page to reports/zenodo_page.html")
except Exception as e:
    print(f"Error: {e}")

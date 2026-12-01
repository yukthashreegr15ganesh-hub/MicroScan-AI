import io
import requests
import zipfile

class RemoteZipFile(io.BufferedIOBase):
    def __init__(self, url, session=None):
        self.url = url
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        
        # Test range 0-0 to get the exact file size and resolve any redirects
        resp = self.session.get(self.url, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True)
        # Use final URL after redirects for future range requests to avoid redirect overhead
        self.final_url = resp.url
        cr = resp.headers.get("content-range")
        if cr:
            self._size = int(cr.split("/")[-1])
        else:
            self._size = int(resp.headers.get("content-length", 0))
        self._pos = 0
        self._block_cache = {}
        self._block_size = 64 * 1024 # 64 KB cache blocks

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self._pos

    def tell(self):
        return self._pos

    def _fetch_range(self, start, end):
        req_headers = {"Range": f"bytes={start}-{end}"}
        resp = self.session.get(self.final_url, headers=req_headers, timeout=30)
        if resp.status_code not in (200, 206):
            raise IOError(f"HTTP {resp.status_code} fetching range {start}-{end}")
        return resp.content

    def read(self, size=-1):
        if size == 0:
            return b""
        if self._pos >= self._size:
            return b""
        if size < 0 or self._pos + size > self._size:
            read_size = self._size - self._pos
        else:
            read_size = size
        
        # Simple direct fetch for larger reads, or block fetch
        data = self._fetch_range(self._pos, self._pos + read_size - 1)
        self._pos += len(data)
        return data

print("Testing robust RemoteZipFile on CLASE_1.zip...")
url = "https://zenodo.org/records/18027599/files/CLASE_1.zip?download=1"
remote_f = RemoteZipFile(url)
print(f"Final URL: {remote_f.final_url}")
print(f"Remote file size: {remote_f._size} bytes ({remote_f._size / (1024*1024*1024):.2f} GB)")

with zipfile.ZipFile(remote_f) as zf:
    namelist = zf.namelist()
    print(f"Total files in CLASE_1.zip: {len(namelist)}")
    print(f"First 10 files in CLASE_1.zip: {namelist[:10]}")
    print(f"Last 5 files: {namelist[-5:]}")
    
    # Test reading the first real file
    for name in namelist[:3]:
        info = zf.getinfo(name)
        if not info.is_dir():
            data = zf.read(name)
            print(f"Read file: {name}, compressed={info.compress_size}, uncompressed={info.file_size}, read={len(data)} bytes")
            # Save sample to ml/dataset/raw/CLASE_1/
            import os
            os.makedirs("ml/dataset/raw/sample_test", exist_ok=True)
            sample_path = os.path.join("ml/dataset/raw/sample_test", os.path.basename(name))
            with open(sample_path, "wb") as sf:
                sf.write(data)
            print(f"Saved test sample to {sample_path}")
            break

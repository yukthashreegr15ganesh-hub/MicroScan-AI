import io
import requests

class RemoteZipFile(io.BufferedIOBase):
    def __init__(self, url, session=None):
        self.url = url
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        
        # Test range 0-0 to get the exact file size and resolve any redirects
        resp = self.session.get(self.url, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True)
        self.final_url = resp.url
        cr = resp.headers.get("content-range")
        if cr:
            self._size = int(cr.split("/")[-1])
        else:
            self._size = int(resp.headers.get("content-length", 0))
        self._pos = 0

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
        resp = self.session.get(self.final_url, headers=req_headers, timeout=60)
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
        
        data = self._fetch_range(self._pos, self._pos + read_size - 1)
        self._pos += len(data)
        return data

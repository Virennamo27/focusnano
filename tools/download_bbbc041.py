"""Download, verify (SHA-256) and unpack BBBC041 (2.26 GB) into data/raw/BBBC041. Resumable.

    python tools/download_bbbc041.py

Images: CC BY-NC-SA 3.0 (non-commercial), Jane Hung / Broad Institute.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip"
SIZE = 2259224287
# computed from the archive downloaded from Broad on 2026-11-30 (Broad publishes no checksum)
SHA256 = "46e47b02284fcab4d3f8cff291f08f0dbc1e9296c4ec974f3f4d989652446e81"
PARTS = 6
OUT = Path(__file__).resolve().parents[1] / "data/raw/BBBC041"


def fetch(i: int) -> Path:
    """Download byte range i, resuming a partial file."""
    step = -(-SIZE // PARTS)
    start, end = i * step, min((i + 1) * step, SIZE)
    path = OUT / f"malaria.zip.part{i}"
    for attempt in range(200):
        have = path.stat().st_size if path.exists() else 0
        if have == end - start:
            return path
        if have > end - start:
            path.unlink()
            continue
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise OSError(f"server ignored the range request (status {r.status})")
                with open(path, "ab") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
        except OSError as e:
            print(f"part {i}: {e}; retrying", flush=True)
            time.sleep(min(30, 2 + attempt))
    raise RuntimeError(f"part {i} failed")


def main() -> None:
    if (OUT / "malaria/training.json").is_file() and (OUT / "malaria/images").is_dir():
        print(f"already unpacked: {OUT / 'malaria'}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    z = OUT / "malaria.zip"
    if not z.exists() or z.stat().st_size != SIZE:
        print(f"downloading {URL} ({SIZE / 1e9:.2f} GB)", flush=True)
        with ThreadPoolExecutor(PARTS) as ex:
            parts = list(ex.map(fetch, range(PARTS)))
        with open(z, "wb") as f:
            for p in parts:
                with open(p, "rb") as g:
                    shutil.copyfileobj(g, f, 1 << 20)
        for p in parts:
            p.unlink()
    h = hashlib.sha256()
    with open(z, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    if h.hexdigest() != SHA256:
        sys.exit(f"SHA-256 mismatch: {h.hexdigest()}. Delete {z} and retry.")
    tmp = OUT / "unpack.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.startswith("malaria/") and ".." not in n]
        f.extractall(tmp, names)
    (tmp / "malaria").rename(OUT / "malaria")                         # only a complete unpack gets this name
    tmp.rmdir()
    print(f"unpacked to {OUT / 'malaria'} (malaria.zip can be deleted)")


if __name__ == "__main__":
    main()

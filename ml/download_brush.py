#!/usr/bin/env python3
"""
Download and extract the open Brown University BRUSH dataset (27,649 real human
handwritten English samples from 170 writers, 100 Hz timing) into ./ml/data/brush_raw/
"""
import os
import re
import ssl
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BRUSH_FILE_ID = "1NIIXDfmpUhI6i80Dg2363PIdllY7FRVQ"
ZIP_PATH = DATA_DIR / "BRUSH.zip"
EXTRACT_DIR = DATA_DIR / "brush_raw"


def download_gdrive(file_id: str, dest: Path):
    ctx = ssl.create_default_context()
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"Downloading BRUSH from Google Drive ({file_id}) ...")
    with urllib.request.urlopen(req, timeout=300, context=ctx) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" in ctype.lower():
            html = resp.read().decode("utf-8", errors="ignore")
            # Parse form action + hidden inputs if Google returned a virus-scan confirm form
            m_action = re.search(r'action="([^"]+)"', html)
            inputs = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html))
            if m_action and inputs:
                action = m_action.group(1).replace("&amp;", "&")
                qs = urllib.parse.urlencode(inputs)
                url2 = f"{action}?{qs}"
                req2 = urllib.request.Request(url2, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req2, timeout=300, context=ctx) as resp2, open(dest, "wb") as f:
                    stream_copy(resp2, f)
                return
            raise RuntimeError(f"Unexpected HTML response from Google Drive: {html[:300]}")
        with open(dest, "wb") as f:
            stream_copy(resp, f)


def stream_copy(resp, fout):
    total = 0
    next_report = 50 * 1024 * 1024
    while True:
        chunk = resp.read(1 << 18)
        if not chunk:
            break
        fout.write(chunk)
        total += len(chunk)
        if total >= next_report:
            print(f"  {total / (1024 * 1024):.1f} MB downloaded...", flush=True)
            next_report += 50 * 1024 * 1024
    print(f"  Download complete: {total / (1024 * 1024):.2f} MB")


def main():
    if EXTRACT_DIR.exists() and any(EXTRACT_DIR.rglob("*")):
        print("BRUSH already extracted.")
        return

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 100_000_000:
        download_gdrive(BRUSH_FILE_ID, ZIP_PATH)

    if not zipfile.is_zipfile(ZIP_PATH):
        raise RuntimeError(f"{ZIP_PATH} is not a valid zip file (size={ZIP_PATH.stat().st_size})")

    print("Extracting only original 100Hz drawings (skipping redundant _resample20/_resample25 to save disk) ...")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir():
                continue
            if name.endswith("_resample20") or name.endswith("_resample25") or "__MACOSX" in name:
                skipped += 1
                continue
            zf.extract(info, EXTRACT_DIR)
            kept += 1
    print(f"Extracted {kept} original 100Hz BRUSH files (skipped {skipped} resampled duplicates).")
    # Remove giant zip to save ~566 MB of user disk space!
    ZIP_PATH.unlink(missing_ok=True)
    print("Removed BRUSH.zip archive to keep disk clean.")


if __name__ == "__main__":
    main()

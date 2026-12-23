#!/usr/bin/env python3
"""
Download free, public, no-login online handwriting datasets and English word
frequency list into ./ml/data/ (all contained inside the PenTop project folder).
"""
import gzip
import json
import re
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch(url: str, dest: Path, timeout: int = 120):
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "PenTop-ML/1.0"})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f"  Saved {dest.name} ({total / (1024 * 1024):.2f} MB)")


def main():
    import torch
    print(f"PyTorch {torch.__version__} | MPS available: {torch.backends.mps.is_available()}")

    # 1. UJIpenchars2 (11,640 human multi-stroke characters, 60 writers)
    uji_dir = DATA_DIR / "ujipenchars2"
    uji_txt = uji_dir / "ujipenchars2.txt"
    uji_dir.mkdir(exist_ok=True)
    if not uji_txt.exists():
        uji_urls = [
            ("gz", "https://archive.ics.uci.edu/ml/machine-learning-databases/uji-pen-chars/version2/ujipenchars2.txt.gz"),
            ("zip", "https://archive.ics.uci.edu/static/public/196/uji+pen+characters+version+2.zip"),
            ("txt", "https://archive.ics.uci.edu/ml/machine-learning-databases/uji-pen-chars/version2/ujipenchars2.txt"),
        ]
        for kind, url in uji_urls:
            try:
                tmp = DATA_DIR / f"ujipenchars2.{kind}"
                fetch(url, tmp)
                if kind == "gz":
                    with gzip.open(tmp, "rb") as fin, open(uji_txt, "wb") as fout:
                        shutil.copyfileobj(fin, fout)
                elif kind == "zip":
                    with zipfile.ZipFile(tmp, "r") as zf:
                        zf.extractall(uji_dir)
                else:
                    shutil.copy(tmp, uji_txt)
                print("  UJIpenchars2 ready:", [p.name for p in uji_dir.rglob("*") if p.is_file()])
                break
            except Exception as e:
                print(f"  Skipped {url}: {e}")
    else:
        print("UJIpenchars2 already present.")

    # 2. 50k English word frequency list (FrequencyWords)
    freq_path = DATA_DIR / "en_50k.txt"
    if not freq_path.exists():
        try:
            fetch(
                "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt",
                freq_path,
            )
        except Exception as e:
            print("  en_50k.txt failed:", e)
    else:
        print("en_50k.txt already present.")

    # 3. Check Brown University BRUSH repo README for direct dataset URL
    brush_readme = DATA_DIR / "brush_readme.md"
    for branch in ("master", "main"):
        if brush_readme.exists():
            break
        try:
            fetch(
                f"https://raw.githubusercontent.com/brownvc/decoupled-style-descriptors/{branch}/README.md",
                brush_readme,
            )
        except Exception as e:
            print(f"  BRUSH README ({branch}) failed: {e}")

    if brush_readme.exists():
        txt = brush_readme.read_text(errors="ignore")
        urls = re.findall(r"https?://[^\s\)\"'>]+", txt)
        print("  URLs in BRUSH README:")
        for u in urls[:25]:
            print("   ", u)

    # 4. Also check UCI API for UJIpenchars2 if still missing
    if not list(uji_dir.rglob("*.txt")):
        try:
            req = urllib.request.Request(
                "https://archive.ics.uci.edu/api/dataset?name=UJI%20Pen%20Characters%20(Version%202)",
                headers={"User-Agent": "PenTop-ML/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            print("  UCI API info:", json.dumps(info.get("data", {}).get("data_url")))
        except Exception as e:
            print("  UCI API lookup failed:", e)


if __name__ == "__main__":
    main()

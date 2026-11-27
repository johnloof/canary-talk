"""Download and extract the Zenodo canary song dataset (M1-2016-spring).

Dataset: "Labeled songs of domestic canary M1-2016-spring (Serinus canaria)"
Giraudon, Trouvain, Cazala, Del Negro, Hinaut. Zenodo record 4736597, CC-BY-4.0.
https://zenodo.org/record/4736597

Usage:
    python scripts/fetch_zenodo.py                 # audio + annotations
    python scripts/fetch_zenodo.py --annotations-only

Files land in data/raw/zenodo_m1_2016/. Downloads resume if interrupted and are
verified against Zenodo's MD5 checksums before extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD_ID = "4736597"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEST = PROJECT_ROOT / "data" / "raw" / "zenodo_m1_2016"
CHUNK = 1 << 20  # 1 MiB


def fetch_file_list() -> list[dict]:
    with urllib.request.urlopen(API_URL, timeout=30) as resp:
        record = json.load(resp)
    return [
        {
            "name": f["key"],
            "size": f["size"],
            "md5": f["checksum"].removeprefix("md5:"),
            "url": f["links"]["self"],
        }
        for f in record["files"]
    ]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, size: int) -> None:
    """Download url to target, resuming a partial file if present."""
    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        part.rename(target)
        return

    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored Range; start over
            have = 0
        mode = "ab" if have else "wb"
        with part.open(mode) as out:
            done = have
            last_pct = -1
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                pct = done * 100 // size
                if pct != last_pct and pct % 5 == 0:
                    print(f"  {target.name}: {pct}% ({done / 1e6:.0f}/{size / 1e6:.0f} MB)", flush=True)
                    last_pct = pct
    part.rename(target)


def extract(zip_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            # Guard against path traversal in archive member names.
            if not (dest / member).resolve().is_relative_to(dest_resolved):
                raise RuntimeError(f"Unsafe path in archive: {member}")
        zf.extractall(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations-only", action="store_true", help="skip the ~856 MB audio archive")
    parser.add_argument("--keep-zips", action="store_true", help="keep zip files after extraction")
    args = parser.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    files = fetch_file_list()
    if args.annotations_only:
        files = [f for f in files if "annotation" in f["name"]]

    for f in files:
        zip_path = DEST / f["name"]
        marker = DEST / f".{f['name']}.extracted"
        if marker.exists():
            print(f"{f['name']}: already extracted, skipping")
            continue

        if not zip_path.exists():
            print(f"Downloading {f['name']} ({f['size'] / 1e6:.1f} MB)")
            download(f["url"], zip_path, f["size"])

        print(f"Verifying {f['name']}")
        actual = md5sum(zip_path)
        if actual != f["md5"]:
            zip_path.unlink()
            print(f"Checksum mismatch for {f['name']} (got {actual}, expected {f['md5']}); deleted, re-run to retry")
            return 1

        print(f"Extracting {f['name']}")
        extract(zip_path, DEST)
        marker.touch()
        if not args.keep_zips:
            zip_path.unlink()

    print(f"Done. Data in {DEST.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

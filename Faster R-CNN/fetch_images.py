"""Fetch only the shared-list validation images, without the 5.3 GB zip.

Reads bdd100k_images_100k.zip on the BDD100K mirror with HTTP range requests
and extracts just the images named in Dataset/subsets/shared_val.csv into
Dataset/raw/images/100k/val/ (gitignored, about 0.1 MB per image).

    python "Faster R-CNN/fetch_images.py"

If Dataset/raw/bdd100k_images_100k.zip already exists locally, infer.py reads
from it directly and this script is not needed.
"""

from __future__ import annotations

import argparse
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URL = "http://dl.yf.io/bdd100k/bdd100k_images_100k.zip"
MANIFEST = REPO / "Dataset/subsets/shared_val.csv"
OUT = REPO / "Dataset/raw/images/100k/val"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.position = offset
        elif whence == 1:
            self.position += offset
        else:
            self.position = self.size + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        end = self.size - 1 if size is None or size < 0 else min(self.size, self.position + size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        self.position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    with args.manifest.open(newline="") as handle:
        wanted = [row["image_id"] for row in csv.DictReader(handle)]
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [image_id for image_id in wanted if not (OUT / image_id).exists()]
    print(f"{len(wanted)} in manifest, {len(missing)} to fetch", flush=True)
    if not missing:
        return
    remote = io.BufferedReader(HTTPRangeFile(URL), buffer_size=1 << 20)
    with zipfile.ZipFile(remote) as archive:
        # Entry prefix differs between releases ("100k/val/" or "bdd100k/images/100k/val/").
        names = {
            name.rsplit("/", 1)[-1]: name
            for name in archive.namelist()
            if "100k/val/" in name and name.endswith(".jpg")
        }
        for index, image_id in enumerate(missing, start=1):
            (OUT / image_id).write_bytes(archive.read(names[image_id]))
            if index % 100 == 0:
                print(f"{index}/{len(missing)}", flush=True)
    print(f"Done: {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()

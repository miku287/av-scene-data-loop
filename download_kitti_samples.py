from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR / "data" / "raw" / "kitti_base"
CDN = "https://cdn.jsdelivr.net/gh/kuixu/kitti_object_vis@master/data/object/training"
RAW = "https://raw.githubusercontent.com/kuixu/kitti_object_vis/master/data/object/training"
FILES = {
    "image_2/000000.png": "bf103e7a67c33549053fd3faa22b4c079434acc967b24995da3bdc7f8ece8c65",
    "image_2/000001.png": "40acaf855260376103a5e0d97e9dce15d51811c0f419ff308e948fefdd880bf6",
    "image_2/000002.png": "5c23307c68d2372fdd34c8a9f71e49ba41c8a998adf784f6d0892f414bc7fbef",
    "label_2/000000.txt": "6627ff300809ccdb8f0402c1003b7c691a64e3027ceaf0ce7cabfeef9809d0c3",
    "label_2/000001.txt": "36eef20c544fb5cd648ea3144683a6f0e7a6869c94c1347cb7e6997e0253aefd",
    "label_2/000002.txt": "6c9295ac0a8dbf9d018db0a5e47a217d21d77b764819fda8c91052a3ae414c11",
    "calib/000000.txt": "29b89ca9fa49b2cad778bf73910ff7210c7998badae39796cf29666081992d7f",
    "calib/000001.txt": "5813c05a89e33e67244891c62e153e0a572692d42365b8665e38cc242c7d4918",
    "calib/000002.txt": "5813c05a89e33e67244891c62e153e0a572692d42365b8665e38cc242c7d4918",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "llm-dataops-demo/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def download_samples(force: bool = False) -> None:
    missing = 0
    for relative, expected in FILES.items():
        destination = BASE_DIR / relative
        if destination.exists() and _sha256(destination) == expected and not force:
            continue
        destination.unlink(missing_ok=True)
        last_error: Exception | None = None
        for base in (CDN, RAW):
            try:
                print(f"downloading {relative} from {base} ...")
                _download(f"{base}/{relative}", destination)
                actual = _sha256(destination)
                if actual != expected:
                    raise RuntimeError(f"checksum mismatch: {relative} got {actual}")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                destination.unlink(missing_ok=True)
        else:
            missing += 1
            print(f"[warn] failed to download {relative}: {last_error}")
    if missing:
        raise RuntimeError(f"{missing} KITTI sample files could not be downloaded")
    print(f"KITTI sample base ready at {BASE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the 3 public KITTI sample images/labels/calib files.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_samples(force=args.force)


if __name__ == "__main__":
    main()

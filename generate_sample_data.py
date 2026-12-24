from __future__ import annotations

import argparse
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
BASE_DIR = RAW_DIR / "kitti_base"
IMAGE_DIR = RAW_DIR / "images"
ANNOTATION_DIR = RAW_DIR / "annotations"

BASE_SCENES = {
    "000000": {"scene": "urban", "name": "城市行人场景"},
    "000001": {"scene": "highway", "name": "高速路段"},
    "000002": {"scene": "rural", "name": "郊区道路"},
}
CLASS_MAP = {
    "Car": "car",
    "Van": "car",
    "Truck": "car",
    "Tram": "car",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "cyclist",
    "Misc": "other",
}


def _camera_intrinsics(calib_path: Path) -> list[float] | None:
    if not calib_path.exists():
        return None
    for line in calib_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("P2:"):
            values = [float(v) for v in line.split()[1:13]]
            if len(values) == 12:
                return [values[0], values[5], values[2], values[6]]
    return None


def _load_kitti_base() -> list[dict]:
    samples = []
    for image_path in sorted((BASE_DIR / "image_2").glob("*.png")):
        base_id = image_path.stem
        label_path = BASE_DIR / "label_2" / f"{base_id}.txt"
        calib_path = BASE_DIR / "calib" / f"{base_id}.txt"
        if not label_path.exists():
            continue
        objects = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 14:
                continue
            source_label = fields[0]
            if source_label == "DontCare" or source_label not in CLASS_MAP:
                continue
            bbox = [float(v) for v in fields[4:8]]
            objects.append(
                {
                    "label": CLASS_MAP[source_label],
                    "source_label": source_label,
                    "bbox": bbox,
                    "confidence": 0.95,
                    "occluded": int(float(fields[2])) > 0,
                    "distance_m": round(float(fields[13]), 2),
                }
            )
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        samples.append(
            {
                "id": base_id,
                "image": image,
                "objects": objects,
                "intrinsics": _camera_intrinsics(calib_path),
                **BASE_SCENES.get(base_id, {"scene": "urban", "name": "KITTI 样本"}),
            }
        )
    return samples


def _resize_and_transform(base: dict, width: int = 768, flip: bool = False) -> tuple[np.ndarray, list[dict], list[float] | None]:
    image = base["image"]
    h, w = image.shape[:2]
    scale = width / w
    new_height = int(round(h * scale))
    resized = cv2.resize(image, (width, new_height), interpolation=cv2.INTER_AREA)
    objects = []
    for obj in base["objects"]:
        x1, y1, x2, y2 = [v * scale for v in obj["bbox"]]
        if flip:
            x1, x2 = width - x2, width - x1
        objects.append(
            {
                **obj,
                "bbox": [
                    int(max(0, min(width - 1, x1))),
                    int(max(0, min(new_height - 1, y1))),
                    int(max(0, min(width - 1, x2))),
                    int(max(0, min(new_height - 1, y2))),
                ],
            }
        )
    if flip:
        resized = cv2.flip(resized, 1)
    intrinsics = base.get("intrinsics")
    if intrinsics:
        fx, fy, cx, cy = intrinsics
        intrinsics = [
            round(fx * scale, 2),
            round(fy * scale, 2),
            round((width - cx * scale) if flip else cx * scale, 2),
            round(cy * scale, 2),
        ]
    return resized, objects, intrinsics


def _apply_lighting(image: np.ndarray, lighting: str, rng: random.Random) -> np.ndarray:
    h, w = image.shape[:2]
    img = image.astype(np.float32)
    if lighting == "night":
        img *= 0.48
        img[:, :, 0] *= 1.16
        img[:, :, 2] *= 0.92
        yy, xx = np.mgrid[0:h, 0:w]
        vignette = 1 - 0.30 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        img *= vignette[..., None]
    elif lighting == "dusk":
        img *= 0.90
        img[:, :, 2] *= 1.18
        img[:, :, 1] *= 1.02
        img[:, :, 0] *= 0.88
    else:
        img *= 1.02
    return np.clip(img, 0, 255).astype(np.uint8)


def _apply_weather(image: np.ndarray, weather: str, rng: random.Random) -> np.ndarray:
    h, w = image.shape[:2]
    img = image.copy()
    if weather == "cloudy":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = (hsv[:, :, 1].astype(np.float32) * 0.75).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        img = (img.astype(np.float32) * 0.90).astype(np.uint8)
    elif weather == "rain":
        overlay = img.copy()
        for _ in range(190):
            x = rng.randint(0, w - 1)
            y = rng.randint(0, h - 10)
            cv2.line(overlay, (x, y), (x - 5, y + rng.randint(8, 16)), (190, 208, 224), 1)
        img = cv2.addWeighted(overlay, 0.32, img, 0.68, 0)
        img = (img.astype(np.float32) * 0.92).astype(np.uint8)
    elif weather == "fog":
        img = cv2.addWeighted(img, 0.58, np.full_like(img, 190), 0.42, 0)
    elif weather == "snow":
        for _ in range(185):
            cv2.circle(img, (rng.randint(0, w), rng.randint(0, h)), rng.randint(1, 2), (238, 242, 247), -1)
        img = (img.astype(np.float32) * 1.04).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def _maybe_degrade(image: np.ndarray, rng: random.Random, probability: float = 0.08) -> np.ndarray:
    if rng.random() >= probability:
        return image
    mode = rng.choice(["blur", "noise"])
    if mode == "blur":
        k = rng.choice([3, 5])
        return cv2.GaussianBlur(image, (k, k), rng.uniform(0.7, 1.5))
    noise = np.random.default_rng(rng.randint(0, 10_000)).normal(0, 12, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def build_dataset(count: int = 72, force: bool = False) -> None:
    if not (BASE_DIR / "image_2").exists():
        from download_kitti_samples import download_samples

        download_samples()
    bases = _load_kitti_base()
    if not bases:
        raise RuntimeError("no KITTI base samples found")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    if not force and (RAW_DIR / "manifest.json").exists():
        existing = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
        if len(existing.get("samples", [])) == count:
            print(f"dataset already exists: {count} samples")
            return

    rng = random.Random(202609)
    start = date(2025, 9, 1)
    weathers = ["sunny", "cloudy", "rain", "fog", "snow"]
    lightings = ["day", "day", "dusk", "night"]
    samples = []
    for i in range(count):
        base = bases[i % len(bases)]
        sample_id = f"{i + 1:04d}"
        weather = rng.choices(weathers, weights=[45, 25, 15, 10, 5], k=1)[0]
        lighting = rng.choices(lightings, weights=[40, 20, 20, 20], k=1)[0]
        flip = rng.random() < 0.5
        image, objects, intrinsics = _resize_and_transform(base, width=768, flip=flip)
        image = _apply_lighting(image, lighting, rng)
        image = _apply_weather(image, weather, rng)
        image = _maybe_degrade(image, rng)

        day = start + timedelta(days=i % 12)
        hour, minute = {"day": (10, 20), "dusk": (18, 5), "night": (21, 20)}[lighting]
        name = f"{sample_id}.jpg"
        cv2.imwrite(str(IMAGE_DIR / name), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        meta = {
            "id": sample_id,
            "image": name,
            "base_sample": base["id"],
            "base_scene": base["name"],
            "date": day.isoformat(),
            "scene": base["scene"],
            "weather": weather,
            "lighting": lighting,
            "captured_at": f"{day.isoformat()}T{hour:02d}:{minute + rng.randint(0, 15):02d}:00",
            "sensor": {
                "camera": "P2",
                "intrinsics_fx_fy_cx_cy": intrinsics,
                "source_speed_available": False,
            },
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "objects": objects,
            "object_count": len(objects),
            "occluded_count": sum(1 for o in objects if o["occluded"]),
            "source": "kitti-3-sample-augmented",
            "schema_version": "1.0",
            "augmentations": ["resize", "horizontal_flip" if flip else "no_flip", f"lighting:{lighting}", f"weather:{weather}", "optional_quality_degrade"],
        }
        (ANNOTATION_DIR / f"{sample_id}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        samples.append({"id": sample_id, "image": name, "annotation": f"{sample_id}.json", "base_sample": base["id"]})

    manifest = {
        "dataset": "kitti-sample-augmented",
        "description": "Three public KITTI object-detection samples, expanded into a small KITTI-derived dashboard dataset with local augmentation for the data-loop demo.",
        "source": "KITTI sample subset via kuixu/kitti_object_vis; augmented locally",
        "version": "1.1",
        "created_at": "2026-01-01",
        "base_samples": [b["id"] for b in bases],
        "samples": samples,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated {count} augmented KITTI samples at {IMAGE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=72)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_dataset(max(6, args.count), force=args.force)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss
except Exception:  # pragma: no cover - optional fallback for machines without faiss
    faiss = None

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
INDEX_DIR = PROJECT_DIR / "data" / "index"
SCENES_DIR = PROCESSED_DIR / "scenes"
REPORT_PATH = PROCESSED_DIR / "daily_report.md"
STATS_PATH = PROCESSED_DIR / "stats.json"
HISTORY_PATH = PROCESSED_DIR / "run_history.jsonl"
PIPELINE_VERSION = "1.0.0"

WEATHER_CN = {"sunny": "晴天", "cloudy": "多云", "rain": "雨天", "fog": "雾天", "snow": "雪天"}
LIGHTING_CN = {"day": "白天", "dusk": "黄昏", "night": "夜间"}
SCENE_CN = {"urban": "城市道路", "highway": "高速路段", "rural": "乡村道路", "parking": "停车区域"}


def _ensure_sample_data(force: bool = False) -> None:
    manifest = RAW_DIR / "manifest.json"
    if force or not manifest.exists():
        from generate_sample_data import build_dataset

        build_dataset(72, force=force)


def _image_quality(path: Path) -> tuple[float, float]:
    image = cv2.imread(str(path))
    if image is None:
        return 0.0, 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return brightness, blur


def build_records() -> pd.DataFrame:
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for sample in manifest["samples"]:
        annotation = json.loads((RAW_DIR / "annotations" / sample["annotation"]).read_text(encoding="utf-8"))
        image_path = RAW_DIR / "images" / annotation["image"]
        brightness, blur = _image_quality(image_path)
        objects = annotation.get("objects", [])
        car_count = sum(1 for obj in objects if obj["label"] == "car")
        pedestrian_count = sum(1 for obj in objects if obj["label"] == "pedestrian")
        cyclist_count = sum(1 for obj in objects if obj["label"] == "cyclist")
        traffic_light_count = sum(1 for obj in objects if obj["label"] == "traffic_light")
        occluded_count = sum(1 for obj in objects if obj.get("occluded"))
        intrinsics = annotation.get("sensor", {}).get("intrinsics_fx_fy_cx_cy") or [None, None, None, None]
        low_quality = brightness < 32 or blur < 120
        severe_weather = annotation["weather"] in {"rain", "fog", "snow"}
        hard_case = low_quality or annotation["lighting"] == "night" or severe_weather or len(objects) >= 4 or occluded_count >= 2
        weather_cn = WEATHER_CN.get(annotation["weather"], annotation["weather"])
        lighting_cn = LIGHTING_CN.get(annotation["lighting"], annotation["lighting"])
        scene_cn = SCENE_CN.get(annotation["scene"], annotation["scene"])
        scene_text = (
            f"{lighting_cn}{weather_cn}的{scene_cn}，车辆{car_count}辆，行人{pedestrian_count}人，"
            f"骑行者{cyclist_count}人，目标总数{len(objects)}个，"
            f"遮挡目标{occluded_count}个" + ("，图像质量偏低" if low_quality else "")
        )
        rows.append(
            {
                "id": annotation["id"],
                "image": annotation["image"],
                "image_path": str(image_path),
                "base_sample": annotation.get("base_sample"),
                "camera_fx": intrinsics[0],
                "camera_fy": intrinsics[1],
                "camera_cx": intrinsics[2],
                "camera_cy": intrinsics[3],
                "date": annotation["date"],
                "scene": annotation["scene"],
                "weather": annotation["weather"],
                "lighting": annotation["lighting"],
                "captured_at": annotation["captured_at"],
                "scene_text": scene_text,
                "object_count": len(objects),
                "car_count": car_count,
                "pedestrian_count": pedestrian_count,
                "cyclist_count": cyclist_count,
                "traffic_light_count": traffic_light_count,
                "occluded_count": occluded_count,
                "brightness": round(brightness, 2),
                "blur_score": round(blur, 2),
                "low_quality": bool(low_quality),
                "hard_case": bool(hard_case),
                "source": annotation.get("source", "unknown"),
                "schema_version": annotation.get("schema_version", "1.0"),
                "pipeline_version": PIPELINE_VERSION,
                "objects_json": json.dumps(objects, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def write_parquet(df: pd.DataFrame, incremental: bool = False, run_id: str = "") -> int:
    partition_schema = pa.schema([("date", pa.string()), ("scene", pa.string())])
    if incremental and (INDEX_DIR / "records.parquet").exists():
        existing = pd.read_parquet(INDEX_DIR / "records.parquet")
        new_df = df[~df["id"].isin(set(existing["id"]))].reset_index(drop=True)
        if new_df.empty:
            return 0
        table = pa.Table.from_pandas(new_df, preserve_index=False)
        ds.write_dataset(
            table,
            base_dir=str(SCENES_DIR),
            format="parquet",
            partitioning=ds.partitioning(partition_schema, flavor="hive"),
            existing_data_behavior="overwrite_or_ignore",
            basename_template=f"part-{run_id}-{{i}}.parquet",
        )
        return len(new_df)

    if SCENES_DIR.exists():
        shutil.rmtree(SCENES_DIR)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    ds.write_dataset(
        table,
        base_dir=str(SCENES_DIR),
        format="parquet",
        partitioning=ds.partitioning(partition_schema, flavor="hive"),
        existing_data_behavior="overwrite_or_ignore",
        basename_template="part-{i}.parquet",
    )
    return len(df)


def build_index(df: pd.DataFrame) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=1, max_features=3000)
    matrix = vectorizer.fit_transform(df["scene_text"]).astype(np.float32)
    # TfidfVectorizer is L2-normalised by default; keep a normalised matrix for cosine top-k.
    matrix = np.asarray(matrix.toarray(), dtype=np.float32)
    if faiss is not None:
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    else:
        np.save(INDEX_DIR / "matrix.npy", matrix)
    with (INDEX_DIR / "vectorizer.pkl").open("wb") as fh:
        pickle.dump(vectorizer, fh)
    df.reset_index(drop=True).to_parquet(INDEX_DIR / "records.parquet", index=False)


def duckdb_stats() -> dict[str, Any]:
    glob = str(SCENES_DIR / "**" / "*.parquet")
    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW scenes AS SELECT * FROM read_parquet('{glob.replace(chr(92), '/')}', hive_partitioning=true)"
    )
    total = con.execute("SELECT COUNT(*) FROM scenes").fetchone()[0]
    hard = con.execute("SELECT COUNT(*) FROM scenes WHERE hard_case").fetchone()[0]
    low_quality = con.execute("SELECT COUNT(*) FROM scenes WHERE low_quality").fetchone()[0]
    weather = con.execute("SELECT weather, COUNT(*) AS count FROM scenes GROUP BY weather ORDER BY count DESC").fetchdf()
    lighting = con.execute("SELECT lighting, COUNT(*) AS count FROM scenes GROUP BY lighting ORDER BY count DESC").fetchdf()
    scene = con.execute("SELECT scene, COUNT(*) AS count FROM scenes GROUP BY scene ORDER BY count DESC").fetchdf()
    mean_objects = con.execute("SELECT AVG(object_count) FROM scenes").fetchone()[0]
    con.close()
    weather_rows = []
    for _, row in weather.iterrows():
        weather_rows.append({"weather": WEATHER_CN.get(row["weather"], row["weather"]), "count": int(row["count"])})
    return {
        "total_scenes": int(total),
        "hard_cases": int(hard),
        "low_quality": int(low_quality),
        "mean_objects": round(float(mean_objects or 0), 2),
        "weather_plot": [{"weather": WEATHER_CN.get(r["weather"], r["weather"]), "count": int(r["count"])} for _, r in weather.iterrows()],
        "lighting": [{"lighting": LIGHTING_CN.get(r["lighting"], r["lighting"]), "count": int(r["count"])} for _, r in lighting.iterrows()],
        "scene": [{"scene": SCENE_CN.get(r["scene"], r["scene"]), "count": int(r["count"])} for _, r in scene.iterrows()],
    }


def hard_case_sample(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["id", "image", "date", "weather", "lighting", "scene", "scene_text", "object_count", "occluded_count", "brightness", "blur_score", "hard_case"]
    return df[df["hard_case"]][columns].head(10)


def load_processed() -> pd.DataFrame:
    return pd.read_parquet(INDEX_DIR / "records.parquet")


def run(force: bool = False, incremental: bool = False) -> dict[str, Any]:
    _ensure_sample_data(force=force)
    df = build_records()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    appended = write_parquet(df, incremental=incremental and not force, run_id=run_id)
    build_index(df)
    stats = duckdb_stats()
    stats["index_backend"] = "faiss" if faiss is not None else "numpy"
    stats["run_id"] = run_id
    stats["incremental"] = bool(incremental and not force)
    stats["appended_records"] = int(appended)
    stats["pipeline_version"] = PIPELINE_VERSION
    stats["source_dataset"] = "KITTI 3-sample subset + local augmentation"
    stats["generated_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    from llm import build_daily_report

    report = build_daily_report(stats, hard_case_sample(df))
    REPORT_PATH.write_text(report, encoding="utf-8")
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "run_id": run_id,
                    "pipeline_version": PIPELINE_VERSION,
                    "generated_at": stats["generated_at"],
                    "records": len(df),
                    "hard_cases": stats["hard_cases"],
                    "low_quality": stats["low_quality"],
                    "index_backend": stats["index_backend"],
                    "source_dataset": stats["source_dataset"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return {"stats": stats, "report": report, "records": len(df)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the autonomous-driving scene data loop demo.")
    parser.add_argument("--force", action="store_true", help="regenerate augmented KITTI sample data and rebuild everything")
    parser.add_argument("--incremental", action="store_true", help="append only new raw sample IDs to existing Parquet partitions")
    args = parser.parse_args()
    result = run(force=args.force, incremental=args.incremental)
    stats = result["stats"]
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\nprocessed {result['records']} scenes")
    print(f"report -> {REPORT_PATH}")
    print(f"index  -> {INDEX_DIR}")


if __name__ == "__main__":
    main()

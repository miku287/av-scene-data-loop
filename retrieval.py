from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import faiss
except Exception:  # pragma: no cover
    faiss = None

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_DIR / "data" / "index"


class SceneRetriever:
    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir or INDEX_DIR
        vectorizer_path = self.index_dir / "vectorizer.pkl"
        records_path = self.index_dir / "records.parquet"
        if not vectorizer_path.exists() or not records_path.exists():
            raise FileNotFoundError(
                f"index not found in {self.index_dir}; run `python run_pipeline.py` first."
            )
        with vectorizer_path.open("rb") as fh:
            self.vectorizer = pickle.load(fh)
        self.records = pd.read_parquet(records_path).reset_index(drop=True)
        if faiss is not None and (self.index_dir / "faiss.index").exists():
            self.index = faiss.read_index(str(self.index_dir / "faiss.index"))
            self.backend = "faiss"
        elif (self.index_dir / "matrix.npy").exists():
            self.matrix = np.load(self.index_dir / "matrix.npy")
            self.backend = "numpy"
        else:
            raise FileNotFoundError("no faiss.index or matrix.npy found")

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        vector = self.vectorizer.transform([query]).toarray().astype(np.float32)
        if self.backend == "faiss":
            faiss.normalize_L2(vector)
            scores, indices = self.index.search(vector, min(k, len(self.records)))
            pairs = zip(indices[0].tolist(), scores[0].tolist())
        else:
            scores = (self.matrix @ vector[0]).reshape(-1)
            order = np.argsort(-scores)[: min(k, len(self.records))]
            pairs = ((int(i), float(scores[i])) for i in order)
        results: list[dict[str, Any]] = []
        for idx, score in pairs:
            if idx < 0 or idx >= len(self.records):
                continue
            record = self.records.iloc[int(idx)].to_dict()
            record["score"] = round(float(score), 4)
            results.append(record)
        return results

from __future__ import annotations

import argparse
import json

from llm import summarize_retrieval
from retrieval import SceneRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local scene index.")
    parser.add_argument("query", nargs="?", default="夜间雨天，车辆和行人较多")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    retriever = SceneRetriever()
    results = retriever.search(args.query, k=args.k)
    print(summarize_retrieval(args.query, results))
    print()
    print(json.dumps([{k: row[k] for k in ("id", "score", "scene", "weather", "lighting", "scene_text")} for row in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

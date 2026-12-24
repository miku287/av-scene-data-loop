from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR.parent / ".env")
load_dotenv(PROJECT_DIR / ".env", override=False)


def llm_config() -> tuple[str, str, str] | None:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    model = os.getenv("LLM_MODEL") or "gpt-4o-mini"
    return api_key, base_url.rstrip("/"), model


def _chat(prompt: str, max_tokens: int = 700) -> str | None:
    cfg = llm_config()
    if cfg is None:
        return None
    try:
        from openai import OpenAI

        api_key, base_url, model = cfg
        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是自动驾驶数据平台工程师，回答简洁、务实，不要编造指标。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip() or None
    except Exception as exc:  # noqa: BLE001
        print(f"[llm] call failed, fallback to deterministic summary: {exc}")
        return None


def _fmt_counts(rows: list[dict], key: str) -> str:
    return "、".join(f"{row[key]} {row['count']}" for row in rows)


def build_daily_report(stats: dict, hard_cases: pd.DataFrame) -> str:
    fallback = (
        "# 自动驾驶场景数据闭环日报\n\n"
        f"- 场景总数：{stats['total_scenes']}\n"
        f"- 难例场景：{stats['hard_cases']}\n"
        f"- 低质量图像：{stats['low_quality']}\n"
        f"- 平均目标数：{stats['mean_objects']}\n"
        f"- 向量索引：{stats['index_backend']}\n\n"
        f"## 天气分布\n{_fmt_counts(stats['weather_plot'], 'weather')}\n\n"
        f"## 光照分布\n{_fmt_counts(stats['lighting'], 'lighting')}\n\n"
        f"## 场景分布\n{_fmt_counts(stats['scene'], 'scene')}\n\n"
        "## 难例示例\n"
        + (
            "\n".join(
                f"- {row['id']}：{row['scene_text']}；亮度 {row['brightness']}，清晰度 {row['blur_score']}"
                for _, row in hard_cases.iterrows()
            )
            if not hard_cases.empty
            else "- 当前没有命中的难例"
        )
        + "\n\n## 建议动作\n"
        "- 优先复核夜间、雨雾雪、目标密集与遮挡样本。\n"
        "- 对低亮度/低清晰度图像做重采集或增强，再回流评测集。\n"
        "- 将人工复核结果回写数据版本，持续跟踪长尾场景覆盖率。\n"
    )
    if llm_config() is None:
        return fallback
    prompt = (
        "请基于以下自动驾驶场景数据统计，写一份 250 字以内的中文日报，包含数据概况、风险场景、"
        "3 条可执行建议。不要编造数字。\n\n"
        + json.dumps(stats, ensure_ascii=False, indent=2)
        + "\n\n难例样例：\n"
        + hard_cases.to_json(orient="records", force_ascii=False)
    )
    result = _chat(prompt)
    return "# 自动驾驶场景数据闭环日报\n\n" + result if result else fallback


def summarize_retrieval(query: str, records: list[dict]) -> str:
    if not records:
        return "没有检索到匹配场景。可以换一个更宽泛的描述，例如“夜间”“车辆密集”或“雨天”。"
    summary = (
        f"检索到 {len(records)} 个与“{query}”相近的场景；"
        f"其中难例 {sum(1 for r in records if r.get('hard_case'))} 个，"
        f"低质量图像 {sum(1 for r in records if r.get('low_quality'))} 个。"
    )
    if llm_config() is None:
        top = records[0]
        return summary + f" 最相近的样本是 {top['id']}，场景描述：{top['scene_text']}。"
    prompt = (
        "请用 100 字以内中文总结检索结果，指出最值得人工复核的 1-2 个场景，不要编造。\n"
        f"用户查询：{query}\n"
        f"候选场景：{json.dumps(records[:5], ensure_ascii=False)}"
    )
    result = _chat(prompt, max_tokens=260)
    return result or summary

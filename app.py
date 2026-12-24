from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from llm import build_daily_report, llm_config, summarize_retrieval
from pipeline import INDEX_DIR, PROCESSED_DIR, REPORT_PATH, STATS_PATH, load_processed
from retrieval import SceneRetriever

st.set_page_config(page_title="自动驾驶场景数据闭环", page_icon="🚗", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
REVIEW_PATH = PROCESSED_DIR / "reviews.csv"


@st.cache_data(ttl=10)
def load_all():
    if not STATS_PATH.exists() or not (INDEX_DIR / "records.parquet").exists():
        return None, None
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    df = load_processed()
    return stats, df


@st.cache_resource
def get_retriever() -> SceneRetriever:
    return SceneRetriever()


stats, df = load_all()
if stats is None or df is None:
    st.error("数据索引还没有生成。")
    st.code("cd C:\\Users\\tipu5\\Desktop\\projects\\av_data_loop\n"
            "C:\\Users\\tipu5\\Desktop\\projects\\.venv\\Scripts\\python.exe pipeline.py")
    st.stop()

st.title("🚗 自动驾驶场景数据闭环分析平台")
st.caption("Personal project demo · KITTI 公开样本 3 图 + 本地增强 72 条 · Parquet + DuckDB + FAISS + Streamlit")

with st.sidebar:
    st.header("数据快照")
    st.write(f"场景总数：**{stats['total_scenes']}**")
    st.write(f"难例：**{stats['hard_cases']}**")
    st.write(f"低质量：**{stats['low_quality']}**")
    st.write(f"索引：**{stats['index_backend']}**")
    st.caption(f"版本 {stats.get('pipeline_version')} · run {stats.get('run_id')}")
    st.caption("当前使用 KITTI 公开样本 3 张基础图的本地增强子集，不代表完整 KITTI 数据分布。")
    st.divider()
    st.markdown("**链路**\n\nRaw 图像+标注 → Parquet 分区 → DuckDB 统计 → TF-IDF/FAISS → RAG 摘要")
    st.caption("LLM API：" + ("已配置" if llm_config() else "未配置，使用确定性摘要"))

c1, c2, c3, c4 = st.columns(4)
c1.metric("场景总数", stats["total_scenes"])
c2.metric("难例场景", stats["hard_cases"])
c3.metric("低质量图像", stats["low_quality"])
c4.metric("平均目标数", stats["mean_objects"])

tab_overview, tab_search, tab_hard, tab_report = st.tabs(["数据总览", "场景检索 / RAG", "难例回流", "每日报告"])

with tab_overview:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("天气分布")
        weather = pd.DataFrame(stats["weather_plot"]).set_index("weather")
        st.bar_chart(weather)
    with right:
        st.subheader("光照分布")
        lighting = pd.DataFrame(stats["lighting"]).set_index("lighting")
        st.bar_chart(lighting)
    st.subheader("场景类型分布")
    scene = pd.DataFrame(stats["scene"]).set_index("scene")
    st.bar_chart(scene)
    st.subheader("样例记录")
    st.dataframe(
        df[["id", "date", "scene", "weather", "lighting", "object_count", "hard_case", "scene_text"]].head(20),
        width="stretch",
        hide_index=True,
    )

with tab_search:
    st.subheader("自然语言检索相似场景")
    query = st.text_input("查询", value="夜间雨天，车辆和行人较多的场景")
    if st.button("检索", type="primary") or query:
        retriever = get_retriever()
        results = retriever.search(query, k=6)
        st.markdown(summarize_retrieval(query, results))
        cols = st.columns(3)
        for index, record in enumerate(results):
            with cols[index % 3]:
                st.image(
                    record["image_path"],
                    caption=f"{record['id']} · 相似度 {record['score']:.3f}",
                    width="stretch",
                )
                tags = f"{record['weather']} / {record['lighting']} / {record['scene']}"
                st.caption(tags + (" · 难例" if record["hard_case"] else ""))
                st.write(record["scene_text"])
    st.caption("检索使用字符 n-gram TF-IDF 向量 + FAISS 内积；语义效果可替换为 BGE/OpenAI embedding。")

with tab_hard:
    st.subheader("难例挖掘与人工复核")
    hard = df[df["hard_case"]].copy()
    st.write(f"命中 {len(hard)} 个难例。筛选规则：夜间、雨雾雪、目标密集、遮挡、低亮度/低清晰度。")
    st.dataframe(
        hard[["id", "date", "scene", "weather", "lighting", "object_count", "occluded_count", "brightness", "blur_score"]],
        width="stretch",
        hide_index=True,
    )
    if not hard.empty:
        selected = st.selectbox("选择难例", hard["id"].tolist())
        row = hard[hard["id"] == selected].iloc[0]
        left, right = st.columns([1, 2])
        with left:
            st.image(row["image_path"], caption=selected, width="stretch")
        with right:
            st.write(f"**场景**：{row['scene_text']}")
            st.write(f"**亮度**：{row['brightness']} ｜ **清晰度**：{row['blur_score']}")
            action = st.radio("复核结论", ["加入难例集", "需要重新采集", "暂不处理"], horizontal=True)
            note = st.text_input("备注", placeholder="例如：夜间遮挡严重，加入回归集")
            if st.button("保存复核结果"):
                record = {
                    "id": selected,
                    "action": action,
                    "note": note,
                    "reviewed_at": datetime.now().isoformat(timespec="seconds"),
                }
                if REVIEW_PATH.exists():
                    reviews = pd.read_csv(REVIEW_PATH)
                    reviews = pd.concat([reviews, pd.DataFrame([record])], ignore_index=True)
                else:
                    reviews = pd.DataFrame([record])
                REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
                reviews.to_csv(REVIEW_PATH, index=False, encoding="utf-8-sig")
                st.success("复核结果已写入 data/processed/reviews.csv")
    if REVIEW_PATH.exists():
        st.subheader("复核记录")
        st.dataframe(pd.read_csv(REVIEW_PATH), width="stretch", hide_index=True)

with tab_report:
    st.subheader("每日数据闭环报告")
    report_path = REPORT_PATH
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.info("还没有日报，先运行 pipeline.py。")
    if st.button("重新生成日报"):
        hard_sample = df[df["hard_case"]][["id", "image", "date", "weather", "lighting", "scene", "scene_text", "object_count", "occluded_count", "brightness", "blur_score", "hard_case"]].head(10)
        report = build_daily_report(stats, hard_sample)
        report_path.write_text(report, encoding="utf-8")
        st.rerun()
    if report_path.exists():
        st.download_button(
            "下载 Markdown 日报",
            data=report_path.read_bytes(),
            file_name="daily_scene_closed_loop_report.md",
            mime="text/markdown",
        )

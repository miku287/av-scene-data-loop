# 自动驾驶场景数据闭环分析平台

一个面向自动驾驶数据闭环的迷你数据平台：**KITTI 样本接入 → 数据清洗与增强 → Parquet 分区 → DuckDB 统计 → TF-IDF/FAISS 检索 → LLM 摘要 → 难例复核 → 日报**。

> 这是一个单人可复现的工程 Demo，不是完整的 KITTI/nuScenes 数据集，也不是生产级数据平台。

## 数据说明

仓库**不包含** KITTI 原始图片、标注和标定文件；首次运行会自动从公开仓库下载 3 张 KITTI 样例，并保存到 `data/raw/kitti_base/`。`generate_sample_data.py` 在这 3 张基础图上做水平翻转、光照/天气增强和质量退化，生成 72 条仪表盘演示记录。

- 上游样本：`kuixu/kitti_object_vis`
- KITTI 原始项目：<https://www.cvlibs.net/datasets/kitti/>
- 来源与限制见 [ATTRIBUTION.md](ATTRIBUTION.md)

## 快速开始

Windows 可直接双击：

1. `setup.bat`：创建 `.venv` 并安装依赖
2. `run_av_pipeline.bat`：自动下载 KITTI 样本、增强、分区、建索引、生成日报
3. `run_av_dashboard.bat`：打开面板 http://127.0.0.1:8502

命令行方式：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 首次运行会自动下载 3 张 KITTI 样例
.venv\Scripts\python.exe pipeline.py --force

# 命令行检索验证
.venv\Scripts\python.exe query.py "夜间雨天，车辆和行人较多" --k 3

# 启动 Streamlit 面板
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8502
```

如果想先单独下载样本：

```powershell
.venv\Scripts\python.exe download_kitti_samples.py
```

## 已实现功能

- KITTI `label_2` 解析：类别、2D bbox、遮挡、距离
- KITTI `calib` 的 P2 相机内参解析
- 水平翻转、光照/天气增强、可选质量退化
- OpenCV 亮度、Laplacian 清晰度评估
- 按 `date`/`scene` 分区写入 Parquet，DuckDB 统计
- 增量追加：`python pipeline.py --incremental`
- TF-IDF + FAISS 向量检索，自然语言查询
- LLM 摘要（可配 OpenAI-compatible API，没有 Key 时回退确定性摘要）
- 31 个难例场景、13 张低质量图像；3 类道路各 24 条
- Streamlit 面板：数据概览、场景检索、难例复核、日报
- 运行历史：`data/processed/run_history.jsonl`，记录 `pipeline_version` / `run_id`

## 目录

```text
av-scene-data-loop/
├── download_kitti_samples.py  # 下载 3 张 KITTI 样例
├── generate_sample_data.py    # 增强为 72 条演示记录
├── pipeline.py                # 清洗、Parquet、DuckDB、索引入库
├── retrieval.py               # FAISS 检索
├── llm.py                     # 可选 LLM/RAG 摘要
├── query.py                   # 命令行检索
├── app.py                     # Streamlit 面板
├── requirements.txt
├── Dockerfile
├── ATTRIBUTION.md
└── *.bat                      # Windows 一键脚本
```

## Docker

```bash
docker build -t av-scene-data-loop .
docker run --rm -p 8502:8502 av-scene-data-loop
```

Dockerfile 提供容器化示例；本机开发环境未安装 Docker，因此该路径未在本地实测。

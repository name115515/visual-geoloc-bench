# visual-geoloc-bench & `geoloc_tool`

开源视觉地理定位工具（`geoloc_tool` v0.3.0）与最小可复现评测基准（`visual-geoloc-bench`）。

目标是在**不依赖 EXIF 元数据**（或仅在显式允许时作为 L0 短路）的前提下，输出**带校准置信度与不确定度半径的地理位置分布**，并清楚揭示现有模型“什么时候准、什么时候崩溃、置信度靠不靠谱”。

## 架构：四级漏斗 + 4 个正交定位模式

```text
输入图片
  ├─ L0 EXIF 检查（可选短路；盲测时强制剥离全部元数据）
  ├─ [mode=vlm] 跳过本地 GeoCLIP/OCR ──┐
  ├─ L1 本地 GeoCLIP 检索               │
  │    └─ 25km 区域聚合 + 温度缩放       │
  │       (T=1.4293, ≥0.80 快路径返回)  │
  ├─ L1.5 本地 RapidOCR（无长度截断）    │
  ├─ L2 多模态推理（VLM 或本地降级）◄───┘
  │    ├─ 有 VLM Key：输出 Top-3 假说
  │    └─ 无 Key / local：清洗 OCR + 偏置地理编码 + POI 餐馆过滤
  └─ L3 低置信（<0.65）卫星/街景核验重排（Esri 免 Key 拼图 + 可选 Mapillary）
```

| 模式 (`--mode`) | 路径行为 | 是否加载本地 GeoCLIP / RapidOCR | 无 `VLM_API_KEY` 行为 |
| --- | --- | --- | --- |
| `auto`（默认） | L0 → L1 快路径 → L1.5 OCR → L2 VLM 或本地降级 → L3 | 按需加载 | 自动降级为本地 OCR + 地理编码 |
| `local` | L0 → L1 快路径 → L1.5 OCR → L2 本地 OCR + 地理编码 | 是 | 正常运行（绝不调 VLM） |
| `vlm` | L0 → **纯图像 L2 VLM** → 低置信 L3 | **否（0 次调用）** | 直接报错，绝不静默回退本地模型 |
| `hybrid` | L0 → L1（**不短路**）→ L1.5 OCR → L2 融合 VLM → L3 | 是 | 降级为本地 OCR + 地理编码并记录 note |

## 40 图零 EXIF 基准核心结果

数据集为 `2 地域（Global_Hot / CN_NonHot）× 4 难度（T1..T4）× 5 张` Wikimedia Commons CC 照片（仅提交 `dataset/manifest.csv`，不含原始图片）：

- **GeoCLIP 概率校准**：原始单点 `top1_prob` `ECE = 0.2689` → 25 km 区域聚合 `ECE = 0.0985` → 25 km + 5 折交叉验证温度缩放（`T=1.4293`）`ECE = 0.0612`（`NLL: 1.2677 → 0.1556`）。
- **地域分布偏差**：`Global_Hot` 中位误差 `2.3 km`（`Acc@25 = 60%`，库缺失 `0/20`）vs `CN_NonHot` 中位误差 `761.9 km`（`Acc@25 = 0%`，库缺失 `14/20`）。
- **纯本地流水线演化（零硬编码城市）**：
  - 原始 GeoCLIP 基线：ALL 中位 `179.8 km`、`Acc@25/200/750 = 30.0% / 57.5% / 72.5%`、`Top10@25 = 40.0%`、`ECE = 0.0985`（`CN_NonHot` 中位 `761.9 km`、`Acc@25 = 0%`）。
  - M2 本地工具流水线（无截断 OCR + POI 餐馆过滤 + 空间去重）：ALL 中位 `88.2 km`、`Acc@25/200/750 = 37.5% / 65.0% / 77.5%`、`Top10@25 = 55.0%`（`CN_NonHot Acc@25 = 15%`）。
  - **M4 迭代版（非贪婪长横幅切词 + 路牌方位括号归一化去重 + 多路牌 15 km 空间共现）**：ALL 中位 **`75.0 km`**、`Acc@25/200/750 = 42.5% / 70.0% / 82.5%`、`Top10@25 = 60.0%`、`ECE = 0.0650`（`CN_NonHot` 中位降至 **`206.8 km`**、`Acc@25 = 25%`、`CN_NonHot × T2` 中位从 `794.9 km` 降至 **`2.1 km`**，5 次 OCR 救援 **5/5 全命中 25 km 内**）。
- **盲测 VLM 与快路径**：纯盲测 Gemini 达 `Acc@25 = 77.5%`（中位 `0.7 km`）；用 GeoCLIP `reg25 >= 0.80` 快路径可在保持精度不变的前提下省去 `25%`（`10/40`，10/10 命中）的 VLM 调用。

## 目录结构

- `geoloc_tool/` — 工具内核（`coords.py`, `exif_tools.py`, `geoclip_engine.py`, `ocr_engine.py`, `vlm_client.py`, `map_tools.py`, `pipeline.py`, `cli.py`, `bench.py`, `mcp_server.py`, `web_app.py`, `static/index.html`）
- `plugins/antigravity/geoloc-tool/` — Antigravity 插件（7 个 MCP 工具 + `visual-geoloc` Skill）
- `plugins/dsh-geoloc/` — DeepSeek Harness (DSH) 原生 Cordis 插件
- `tests/` — M1–M4 单元测试与端到端 MCP / Web 测试（零 GPU、零外网）
- `evaluate.py` / `run_*.py` / `strip_exif.py` — 原始基准复现脚本

## 快速安装

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --no-cache-dir -r requirements.txt
# 或者可编辑安装（提供 geoloc / geoloc-mcp / geoloc-web 命令）
.venv/Scripts/python -m pip install --no-cache-dir -e ".[all,dev]"
```

> 若本地系统存在损坏的 pip 缓存，请始终附加 `--no-cache-dir --disable-pip-version-check`。

## 4 种使用形态

### 1. 命令行 CLI

```bash
python -m geoloc_tool dataset/images/img_030.jpg
python -m geoloc_tool dataset/images/img_011.jpg --mode local --satellite
python -m geoloc_tool my_photo.jpg --ignore-exif --mode vlm --json
```

### 2. 本地交互式地图工作台（FastAPI + Leaflet）

```bash
python -m geoloc_tool.web_app
# 浏览器打开 http://127.0.0.1:8765（默认仅监听本机回环地址）
```

支持拖拽上传、4 模式切换、OSM 街道图 / Esri 卫星图双底图、不确定度圆圈、按需拉取卫星俯视图与原图对比。

### 3. Antigravity 独立插件（零硬编码路径，自动自举 venv）

将 `plugins/antigravity/geoloc-tool/` **单独**复制到 `%USERPROFILE%\.gemini\config\plugins\geoloc-tool\`（无需修改任何路径，也无需克隆整仓库）。首次启动时 `scripts/launcher.mjs` 会自动在 `${PLUGIN_DATA}/venv` 下创建轻量虚拟环境并安装核心依赖（`Pillow`、`numpy`、`requests`）。

### 4. DeepSeek Harness (DSH) 独立插件（支持在线一键安装）

插件包 `plugins/dsh-geoloc/` v0.4.0 自带 Python 内核、本地化标题/描述与图标，不需要克隆仓库或复用仓库 `.venv`。要求 DSH `^0.3.0-rc.3`、Node.js 22+，首次调用需要系统 Python 3.10+ 与 PyPI 网络以在 `~/.dsh-geoloc/venv` 自举轻量环境。

**在线安装（v0.4.0 Release 发布后可用，无需克隆仓库）：**

```powershell
dsh plugin --profile desktop add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz
dsh plugin --profile headless add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz
```

> 现有 `v0.3.0` Release 是早期构建，仍包含仓库本地 `.venv` 回退和依赖 `dataset/images` 的冒烟测试。在 `v0.4.0` Release 创建前，请使用下面的本地 tarball 安装。

**本地 tarball 安装（推荐，真正单文件独立部署）：**

```powershell
cd plugins/dsh-geoloc
npm pack --pack-destination ../../dist
dsh plugin --profile desktop add file:<绝对路径>/dist/dsh-geoloc-0.4.0.tgz
dsh plugin --profile headless add file:<绝对路径>/dist/dsh-geoloc-0.4.0.tgz
```

**本地目录安装（开发调试用）：**

```powershell
dsh plugin --profile desktop add file:<repo_path>/plugins/dsh-geoloc
dsh plugin --profile headless add file:<repo_path>/plugins/dsh-geoloc
```

插件内置 `python/geoloc_tool/` 内核，默认零配置自动解析或自举 `~/.dsh-geoloc/venv`，并严格校验显式 `pythonPath` / `locatorRoot`，不再回退到父目录或仓库 `.venv`。修改 `geoloc_tool/` 源码后运行 `python scripts/sync_plugins.py` 即可同步到两个独立插件包。完整配置、独立运行行为与排障见 [`plugins/dsh-geoloc/README.md`](plugins/dsh-geoloc/README.md)。

## 可选环境变量

| 变量名 | 用途 | 备注 |
| --- | --- | --- |
| `VLM_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL` | 解锁 L2/L3 多模态推理（OpenAI 兼容接口） | 严禁硬编码到源码 |
| `AMAP_API_KEY` | 中文地名高德地理编码（自动 `GCJ-02 → WGS-84`） | 未配置时用免费 OSM Photon |
| `MAPILLARY_ACCESS_TOKEN` | 解锁 Mapillary 街景参考图拉取 | 未配置时优雅降级返回 `available=false` |
| `HF_HOME` | 指定 HuggingFace / CLIP 模型缓存目录 | 避免系统盘权限问题 |

## 测试与基准复现

```bash
# 运行全部单元测试（无需 GPU、无需联网）
python -m unittest tests/test_m1_core.py tests/test_m2_pipeline.py tests/test_m3_mcp_server.py tests/test_m4_web.py -v

# DSH 插件测试（runtime.test 无需网络；smoke 自生成测试图并隔离自举 venv）
node --check plugins/dsh-geoloc/lib/runtime.js
node --check plugins/dsh-geoloc/lib/bridge.js
node --check plugins/dsh-geoloc/lib/index.js
node plugins/dsh-geoloc/test/runtime.test.mjs
node plugins/dsh-geoloc/test/smoke.mjs
npm pack ./plugins/dsh-geoloc --dry-run

# 基准评测（需先按 dataset/manifest.csv 准备零 EXIF 图片到 dataset/images/）
python strip_exif.py <raw_images_dir> dataset/images
python run_geoclip.py
python evaluate.py results/geoclip_raw.jsonl
python -m geoloc_tool.bench --mode local --out results/tool_m2_local_raw.jsonl
python evaluate.py results/tool_m2_local_raw.jsonl
```

## 隐私、数据来源与伦理声明

- 本项目源代码与插件基于 [MIT License](./LICENSE) 开源（外部 Wikimedia Commons 图片遵循各自 Creative Commons 许可协议）。
- `dataset/manifest.csv` 引用的图片来自 Wikimedia Commons，遵循各自 Creative Commons 许可协议；仓库不分发原始图片。
- 本工具**默认仅绑定本机 `127.0.0.1`**，严格用于科研评测、公开数据集、地标建筑与用户已授权图片分析。
- **严禁**将本工具用于追踪个人行踪、曝光私人住宅或定位非公开/受保护设施。

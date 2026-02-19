# free-svc 项目执行计划

> 目标：构建一个 SVC（歌声转换）服务，用户上传自己的声音样本，系统学习其音色，并将任意歌曲转换为该用户的声音演唱版本。
> 最后更新：2026-02-19（Step 1.6 完成，M2 脚本工具化完成）

---

## 里程碑总览

```
M1 本地 Pipeline 跑通
    └─ M2 脚本工具化
           └─ M3 后端 API 服务
                  └─ M4 前端页面
                         └─ M5 工程化上线
```

---

## Milestone 1：本地 Pipeline 跑通（核心链路验证）

> **目标：** 不做任何服务化，只在本地/远程 GPU 机器上，从原始音频到最终翻唱成品跑通一次完整流程。
> **交付物：** 能产出一首完整翻唱 mp3 的本地脚本集合。

### Step 1.1 — 环境搭建

**远程 GPU 环境（仅用于训练，Step 1.3）：**

> 使用 AutoDL 平台（国内算力平台，支持支付宝/微信支付）
> 实例规格：RTX 4090 · 24GB 显存 · CUDA 12.1 · PyTorch 2.10.0+cu128
> 实例路径：`/root/autodl-tmp/Applio`

- [x] 在 AutoDL 上创建实例（RTX 4090，24GB 显存）
- [x] 安装 Python 3.12.3、CUDA 12.1、PyTorch 2.10.0+cu128
- [x] 克隆 Applio（RVC v2 fork）仓库并安装依赖（跳过 torch 相关包，使用实例预装版本）
- [x] 下载预训练底模：RVC v2 40k 采样率版本（`pretrained_v2/D40k.pth` / `G40k.pth` / `f0D40k.pth` / `f0G40k.pth`）
- [x] 下载 RMVPE 音高提取模型权重（`rmvpe.pt`，173 MB）
- [x] 下载 HuBERT 特征提取模型权重（`hubert_base.pt`，181 MB）
- [ ] 验证：运行 Applio 自带的 WebUI，确认环境无误

**本地环境（用于推理，Step 1.4 ~ 1.6，MacBook Pro M4 Pro）：**

- [x] 使用 pyenv 创建 Python 3.10.14 虚拟环境（`.venv/`，系统 Python 为 3.14，不兼容）
- [x] 安装 PyTorch 2.10.0（macOS arm64，MPS 后端已内置）
- [x] 克隆 Applio 仓库（`vendor/Applio/`）并安装推理侧依赖（跳过 torch 相关包，版本约束适配 Python 3.10）
- [x] 安装 Demucs v4.0.1：`pip install demucs`
- [x] 安装 ffmpeg 8.0.1：`brew install ffmpeg`
- [x] 安装 pydub（随 Applio 依赖一并安装）
- [x] 下载 RMVPE 模型权重（`vendor/Applio/rvc/models/predictors/rmvpe.pt`，173MB）
- [x] 下载 HuBERT/contentvec 模型权重（`vendor/Applio/rvc/models/embedders/contentvec/pytorch_model.bin`，361MB）
- [x] 验证：`MPS available: True`，`MPS built: True`

### Step 1.2 — 用户音频预处理脚本（`scripts/preprocess.py`）

- [x] 输入：用户原始录音目录（支持 mp3/wav/m4a）
- [x] 转换为单声道 WAV，采样率 40000 Hz
- [x] 去除首尾静音（使用 pydub 的 `detect_nonsilent`）
- [x] 丢弃时长 < 2s 的片段
- [x] 切分为 3~10 秒短片段
- [x] 输出：`data/users/{user_id}/slices/` 目录下的 WAV 片段
- [x] 验证：检查切片数量（建议 ≥ 30 片段，总时长 ≥ 5 分钟）

### Step 1.3 — RVC v2 训练脚本（`scripts/train.py`）

- [x] 输入：预处理后的音频切片目录 + user_id
- [x] 调用 Applio 训练流程：
  - 特征提取（HuBERT → `.npy` 特征文件）
  - 音高提取（RMVPE → F0 文件）
  - 训练（基于 RVC v2 40k 底模微调，epochs=200）
  - 构建 FAISS 索引（`.index` 文件）
- [x] 输出：`models/{user_id}/model.pth` + `models/{user_id}/model.index`
- [ ] 验证：用训练好的模型对一段测试音频做推理，听音色是否接近

### Step 1.4 — 歌曲人声分离脚本（`scripts/separate.py`）

- [x] 输入：歌曲文件路径（mp3/wav/flac/m4a/ogg）
- [x] 调用 Demucs v4（`htdemucs_ft` 模型）进行分离
- [x] 输出：
  - `vocal.wav`（原唱人声）
  - `inst.wav`（鼓 + 贝斯 + 其他乐器合并）
- [x] 验证：试听分离效果，确认人声与伴奏分离干净

### Step 1.5 — RVC v2 推理脚本（`scripts/infer.py`）

- [x] 输入：`vocal.wav` + 用户模型路径（`.pth` + `.index`）
- [x] 调用 Applio 推理接口，参数：
  - `f0_method = rmvpe`
  - `pitch = 0`（默认不移调，支持 `--key` 参数调整）
  - `index_rate = 0.75`
  - `volume_envelope = 1.0`
  - `protect = 0.5`
- [x] 输出：`user_vocal.wav`
- [ ] 验证：试听转换后的人声，确认音色已替换且旋律保持

### Step 1.6 — 混音脚本（`scripts/mix.py`）

- [x] 输入：`user_vocal.wav` + `inst.wav`
- [x] 音量归一化（RMS 对齐至 -20 dBFS，支持 `--vocal-gain` / `--inst-gain` 微调）
- [x] 时间对齐检查（gap > 500ms 时警告，自动补静音对齐）
- [x] 合并为立体声输出（inst 为底，vocal overlay）
- [x] 导出为 MP3（默认 320kbps，支持 128k/192k/256k/320k）
- [ ] 验证：完整试听最终成品

---

## Milestone 2：脚本工具化（CLI 封装）

> **目标：** 将 M1 的各个脚本封装为统一的命令行工具，便于后续服务化调用。
> **交付物：** `svc` CLI 工具，支持 `train` 和 `cover` 两个子命令。

### Step 2.1 — 项目结构整理

```
free-svc/
├── svc/                    # 核心库
│   ├── __init__.py
│   ├── preprocess.py       # 音频预处理
│   ├── train.py            # 训练封装
│   ├── separate.py         # 人声分离
│   ├── infer.py            # RVC 推理
│   └── mix.py              # 混音
├── cli.py                  # CLI 入口
├── scripts/                # 原始调试脚本（保留）
├── models/                 # 用户模型存储
├── data/                   # 临时数据
├── docs/
│   ├── decisions.md
│   └── plan.md
├── requirements.txt
└── README.md
```

### Step 2.2 — 封装核心库（`svc/` 模块）

- [x] 将 M1 各脚本重构为可导入的 Python 模块（`svc/preprocess.py` / `separate.py` / `train.py` / `infer.py` / `mix.py`）
- [x] 统一错误处理和日志输出（module-level logger，无 basicConfig 副作用）
- [x] 每个函数有明确的输入/输出类型签名（返回 Path 或 tuple[Path, Path]）

### Step 2.3 — CLI 入口（`cli.py`）

- [x] 使用 `argparse` 实现：
  - `python cli.py train --user-id <id> --audio-dir <dir>` → 训练用户模型
  - `python cli.py cover --user-id <id> --song <path> [--key 0]` → 生成翻唱
- [x] train 支持 `--skip-preprocess/extract/train/index` 断点续跑
- [x] cover 支持 `--key / --f0-method / --index-rate / --protect / --split-audio / --vocal-gain / --inst-gain / --bitrate / --device`
- [ ] 验证：端到端跑一次 CLI 命令，产出成品

---

## Milestone 3：后端 API 服务（异步任务）

> **目标：** 将 CLI 工具封装为可被前端调用的 HTTP API，支持异步长任务。
> **交付物：** 可运行的 FastAPI 服务 + 任务队列。

### Step 3.1 — 技术选型确认

- FastAPI（HTTP 框架）
- Celery + Redis（异步任务队列）
- 本地文件系统 / MinIO（文件存储，MVP 阶段用本地即可）

### Step 3.2 — API 接口设计

| 接口                          | 方法 | 说明                                  |
| ----------------------------- | ---- | ------------------------------------- |
| `/api/users/{user_id}/train`  | POST | 上传音频，触发训练任务                |
| `/api/cover`                  | POST | 上传歌曲 + 指定 user_id，触发翻唱任务 |
| `/api/tasks/{task_id}`        | GET  | 查询任务状态（排队/处理中/完成/失败） |
| `/api/tasks/{task_id}/result` | GET  | 下载翻唱结果文件                      |

### Step 3.3 — 实现步骤

- [ ] 搭建 FastAPI 项目骨架
- [ ] 集成 Celery + Redis
- [ ] 实现文件上传接口（multipart/form-data）
- [ ] 将 `svc.train` 和 `svc.cover` 封装为 Celery Task
- [ ] 实现任务状态查询接口
- [ ] 实现结果文件下载接口
- [ ] 验证：用 curl / Postman 完整测试一次训练 + 翻唱流程

---

## Milestone 4：前端页面

> **目标：** 提供可操作的 Web UI，让用户完整体验上传 → 训练 → 翻唱 → 下载。
> **交付物：** 可用的前端页面（React 或纯 HTML 均可，MVP 阶段不追求美观）。

### Step 4.1 — 页面功能清单

- [ ] **声音注册页**：上传多段录音 → 触发训练 → 显示训练进度
- [ ] **翻唱页**：选择已注册的声音 + 上传歌曲 → 触发翻唱 → 显示进度
- [ ] **结果页**：在线试听 + 下载按钮

### Step 4.2 — 实现步骤

- [ ] 搭建前端项目（React + Vite 或直接用 HTML/JS）
- [ ] 实现文件上传组件（支持拖拽）
- [ ] 实现任务进度轮询（每 3 秒查询一次任务状态）
- [ ] 实现音频播放器（试听结果）
- [ ] 联调前后端接口

---

## Milestone 5：工程化上线

> **目标：** 让服务真正可用、可扩展、可监控。
> **交付物：** Docker 化部署方案 + 基础监控。

### Step 5.1 — 容器化

- [ ] 编写 `Dockerfile`（CPU 版本用于 API 服务，GPU 版本用于 Worker）
- [ ] 编写 `docker-compose.yml`（API + Worker + Redis + Nginx）
- [ ] 验证：docker-compose up 后完整流程可用

### Step 5.2 — GPU 资源控制

- [ ] Worker 并发数限制为 1（避免多任务同时占用 GPU 爆显存）
- [ ] 任务队列优先级：推理任务 > 训练任务（推理更快，用户等待更短）

### Step 5.3 — 基础工程保障

- [ ] 结构化日志（JSON 格式，便于后续接入日志平台）
- [ ] 任务超时机制（训练 > 30min 自动失败，推理 > 10min 自动失败）
- [ ] 文件清理策略（临时文件 24h 后自动删除）
- [ ] 限流（同一用户同时只能有 1 个训练任务在队列中）

---

## 当前状态

| 里程碑                | 状态                                           |
| --------------------- | ---------------------------------------------- |
| M1 本地 Pipeline 跑通 | 🔄 进行中（Step 1.6 脚本完成 ✅，待验证）      |
| M2 脚本工具化         | � 进行中（Step 2.1-2.3 完成 ✅，待端到端验证） |
| M3 后端 API 服务      | 🔲 未开始                                      |
| M4 前端页面           | 🔲 未开始                                      |
| M5 工程化上线         | 🔲 未开始                                      |

---

## 下一步行动

**当前进度 → M1 Step 1.6 + M2 脚本工具化（脚本已完成，待端到端验证）**

已完成：

- ✅ AutoDL RTX 4090 实例创建并配置完毕
- ✅ Applio 克隆 + 依赖安装（`/root/autodl-tmp/Applio`）
- ✅ 预训练模型权重全部下载完成
- ✅ 本地 Python 3.10.14 venv（`.venv/`）+ PyTorch 2.10.0 + MPS 验证通过
- ✅ `scripts/preprocess.py` — mono 40kHz、去静音、3~10s 切片
- ✅ `scripts/train.py` — preprocess → extract → train → index 四步流水线
- ✅ `scripts/separate.py` — Demucs htdemucs_ft，vocal.wav + inst.wav 输出（已验证）
- ✅ `scripts/infer.py` — Applio VoiceConverter，rmvpe F0，支持 --key / --index-rate / --split-audio
- ✅ `scripts/mix.py` — RMS 归一化、时间对齐、立体声合并、320kbps MP3 导出
- ✅ `svc/` 核心库 — 五个模块全部重构为可导入 Python 模块，带类型签名
- ✅ `cli.py` — `train` / `cover` 两个子命令，argparse 实现，支持完整参数配置

**下一步 → 端到端验证：用 CLI 跑一次完整翻唱流程**

```bash
# Step 1: 训练（如已有模型可跳过）
python cli.py train --user-id <id> --audio-dir raw/<id>

# Step 2: 生成翻唱
python cli.py cover --user-id <id> --song songs/my_song.mp3

# 或分步验证
python scripts/infer.py \
    --vocal  data/separated/<song>/vocal.wav \
    --model  models/<user_id>/model.pth \
    --index  models/<user_id>/model.index \
    --out    data/separated/<song>/user_vocal.wav

python scripts/mix.py \
    --vocal  data/separated/<song>/user_vocal.wav \
    --inst   data/separated/<song>/inst.wav \
    --out    data/output/<song>_cover.mp3
```

验证要点：完整试听最终 MP3，确认音色替换正确、旋律保持、音量平衡。

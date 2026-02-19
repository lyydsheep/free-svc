# free-svc

> **Singing Voice Conversion** — 上传你的声音样本，系统学习你的音色，将任意歌曲转换为你的声音演唱版本。

基于 [Applio (RVC v2)](https://github.com/IAHispano/Applio) + [Demucs v4](https://github.com/facebookresearch/demucs) 构建的本地 SVC Pipeline。

---

## 功能概览

```
原始录音 (mp3/wav/m4a)
    │
    ▼ scripts/preprocess.py  ← 切片、去静音、40kHz 单声道
    │
    ▼ scripts/train.py       ← RVC v2 微调（GPU，AutoDL RTX 4090）
    │                           输出：model.pth + model.index
    │
歌曲文件 (mp3/wav/ogg/flac)
    │
    ▼ scripts/separate.py   ← Demucs htdemucs_ft 人声分离
    │                           输出：vocal.wav + inst.wav
    │
    ▼ scripts/infer.py      ← RVC v2 音色转换（本地 MPS / CUDA）
    │                           输出：user_vocal.wav
    │
    ▼ scripts/mix.py        ← RMS 归一化 + 立体声合并
                                输出：cover.mp3 (320kbps)
```

---

## 环境要求

| 环节 | 硬件                                     | Python | 关键依赖                |
| ---- | ---------------------------------------- | ------ | ----------------------- |
| 训练 | NVIDIA GPU（≥ 16GB 显存，推荐 RTX 4090） | 3.10   | PyTorch 2.x + CUDA 12.1 |
| 推理 | Apple Silicon MPS 或 CUDA GPU            | 3.10   | PyTorch 2.x + MPS/CUDA  |
| 分离 | CPU 可用（GPU 更快）                     | 3.10   | demucs 4.0.1            |

> 本项目在 **MacBook Pro M4 Pro（MPS）** 做推理、**AutoDL RTX 4090** 做训练的组合下验证通过。

---

## 快速开始

### 1. 克隆并安装依赖

```bash
git clone <repo-url> free-svc
cd free-svc

# 创建 Python 3.10 虚拟环境（推荐 pyenv）
pyenv local 3.10.14
python -m venv .venv
source .venv/bin/activate

# 安装 Applio 推理侧依赖
pip install -r vendor/Applio/requirements.txt

# 安装其他依赖
pip install demucs pydub
# macOS: brew install ffmpeg
# Linux: apt install ffmpeg
```

### 2. 下载模型权重

```bash
# RMVPE 音高提取模型（173 MB）
# 放置路径：vendor/Applio/rvc/models/predictors/rmvpe.pt

# HuBERT/contentvec 特征提取模型（361 MB）
# 放置路径：vendor/Applio/rvc/models/embedders/contentvec/pytorch_model.bin
```

> 权重文件可从 [Applio Releases](https://github.com/IAHispano/Applio/releases) 或 HuggingFace 下载。

---

## 训练数据要求

### 音频格式

| 项目         | 要求                           | 说明                                         |
| ------------ | ------------------------------ | -------------------------------------------- |
| **格式**     | WAV / FLAC（推荐）、MP3 可用   | 低码率 MP3 会损失高频细节，转 WAV 也无法恢复 |
| **采样率**   | 原始任意，推荐 44.1kHz / 48kHz | `preprocess.py` 会自动重采样至 40kHz         |
| **声道**     | 原始任意                       | `preprocess.py` 会自动转为单声道             |
| **文件路径** | 全英文，无空格/特殊字符        | 中文路径会导致处理报错                       |

### 时长建议

| 数据量          | 效果                             |
| --------------- | -------------------------------- |
| 5 分钟          | 最低可用，音色还原度较低         |
| **10～30 分钟** | **推荐，音色学习充分，效果稳定** |
| 30～60 分钟     | 接近专业水准                     |
| > 1 小时        | 收益递减                         |

### 内容质量要求

- ✅ **纯人声**，无背景音乐、无伴奏
- ✅ **单一说话人**，不能混入其他人的声音
- ✅ 背景噪声低（安静环境录制，无明显混响）
- ✅ 覆盖**不同音域**（高、中、低音区都有），避免模型只学到部分音域
- ✅ 包含不同语速和情感，提升泛化能力
- ⚠️ 如从歌曲中提取，需先用 `scripts/separate.py`（Demucs）做人声分离，并检查残留噪声

### 训练参数参考

| 数据量      | 推荐 Epochs |
| ----------- | ----------- |
| 5 分钟      | 300～500    |
| 10～30 分钟 | 200（默认） |
| 30 分钟以上 | 100～200    |

---

## CLI 使用

### 训练用户模型

```bash
python cli.py train \
    --user-id alice \
    --audio-dir raw/alice          # 原始录音目录（mp3/wav/m4a）

# 断点续跑（跳过已完成的步骤）
python cli.py train \
    --user-id alice \
    --audio-dir raw/alice \
    --skip-preprocess \            # 跳过音频预处理
    --skip-extract                 # 跳过特征提取
```

训练完成后，模型保存至 `models/alice/model.pth` 和 `models/alice/model.index`。

### 生成翻唱

```bash
python cli.py cover \
    --user-id alice \
    --song songs/my_song.mp3

# 常用参数
python cli.py cover \
    --user-id alice \
    --song songs/my_song.mp3 \
    --key -2 \                     # 降调 2 个半音
    --f0-method rmvpe \            # 音高提取算法（rmvpe / crepe / harvest）
    --index-rate 0.75 \            # 音色索引权重（0~1）
    --vocal-gain 0 \               # 人声增益（dB）
    --inst-gain 0 \                # 伴奏增益（dB）
    --bitrate 320k \               # 输出码率（128k/192k/256k/320k）
    --device mps                   # 推理设备（mps / cuda / cpu）
```

输出文件：`data/output/my_song_alice.mp3`

---

## 分步脚本

如需单独调试某个环节，可直接调用 `scripts/` 下的脚本：

```bash
# 音频预处理
python scripts/preprocess.py --user-id alice --audio-dir raw/alice

# 人声分离
python scripts/separate.py --song songs/my_song.mp3

# RVC 推理
python scripts/infer.py \
    --vocal  data/separated/my_song/vocal.wav \
    --model  models/alice/model.pth \
    --index  models/alice/model.index \
    --out    data/separated/my_song/user_vocal.wav \
    --key    0

# 混音
python scripts/mix.py \
    --vocal  data/separated/my_song/user_vocal.wav \
    --inst   data/separated/my_song/inst.wav \
    --out    data/output/my_song_alice.mp3
```

---

## 项目结构

```
free-svc/
├── svc/                    # 核心库（可导入模块）
│   ├── __init__.py         # 公开 API：preprocess / separate / train / infer / mix
│   ├── preprocess.py
│   ├── separate.py
│   ├── train.py
│   ├── infer.py
│   └── mix.py
├── cli.py                  # CLI 入口（train / cover 子命令）
├── scripts/                # 独立调试脚本（与 svc/ 功能对应）
├── models/                 # 用户模型（.pth + .index）
│   └── {user_id}/
├── data/
│   ├── users/              # 预处理后的音频切片
│   │   └── {user_id}/slices/
│   ├── separated/          # 人声分离结果
│   │   └── {song_name}/
│   └── output/             # 最终翻唱成品
├── vendor/
│   └── Applio/             # RVC v2 引擎（git submodule）
├── docs/
│   ├── plan.md             # 项目执行计划
│   └── decisions.md        # 技术决策记录
└── .venv/                  # Python 虚拟环境
```

---

## 技术栈

| 组件                                                   | 版本   | 用途                       |
| ------------------------------------------------------ | ------ | -------------------------- |
| [Applio (RVC v2)](https://github.com/IAHispano/Applio) | latest | 音色转换引擎               |
| [Demucs](https://github.com/facebookresearch/demucs)   | 4.0.1  | 人声/伴奏分离              |
| PyTorch                                                | 2.10.0 | 深度学习框架（MPS/CUDA）   |
| pydub                                                  | latest | 音频处理（切片、格式转换） |
| ffmpeg                                                 | 8.0.1  | 音频编解码                 |

---

## 文档

- [执行计划](docs/plan.md) — 里程碑规划与当前进度
- [技术决策](docs/decisions.md) — 关键技术选型的背景与理由

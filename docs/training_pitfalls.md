# RVC Model Training — Pitfalls & Improvements

> 记录 2026-02-19 首次在 AutoDL 远程实例上训练 RVC 声音模型时踩过的坑，供后续训练参考。

---

## 环境信息

| 项目        | 值                                              |
| ----------- | ----------------------------------------------- |
| 远程实例    | AutoDL RTX 4090                                 |
| SSH 连接    | `ssh -p 10407 root@connect.bjb1.seetacloud.com` |
| Python      | `/root/miniconda3/bin/python`（3.12.3）         |
| Applio 路径 | `/root/free-svc/vendor/Applio/`                 |
| 项目路径    | `/root/free-svc/`                               |

---

## 坑 1：`python3` 命令不在 PATH 中

### 现象

SSH 连接后直接执行 `python3` 报 `command not found`。

### 原因

AutoDL 实例的默认 shell 没有将 `/root/miniconda3/bin` 加入 `PATH`，非交互式 SSH 会话不会加载 `.bashrc`。

### 解决方案

所有远程命令都显式指定完整路径，或在命令前加 `export PATH=/root/miniconda3/bin:$PATH`：

```bash
# 推荐写法
export PATH=/root/miniconda3/bin:$PATH
/root/miniconda3/bin/python scripts/train.py ...
```

### 改进建议

在 `scripts/train.py` 的远程调用逻辑中，始终使用绝对路径调用 Python 解释器，不依赖 PATH。

---

## 坑 2：ffmpeg / ffprobe 未安装

### 现象

运行 `scripts/preprocess.py` 时报错：

```
FileNotFoundError: [Errno 2] No such file or directory: 'ffprobe'
```

### 原因

AutoDL 实例默认没有安装 `ffmpeg`，而 `pydub` 依赖 `ffprobe` 来读取 `.m4a` 等非 WAV 格式音频。

### 解决方案

用 conda 安装 ffmpeg，并确保 PATH 包含 conda bin 目录：

```bash
/root/miniconda3/bin/conda install -y -c conda-forge ffmpeg
export PATH=/root/miniconda3/bin:$PATH
```

> ⚠️ 注意：`apt-get install ffmpeg` 在该实例上失败（源中找不到包），必须用 conda 安装。

### 改进建议

在 `scripts/setup.sh`（或环境初始化脚本）中加入 ffmpeg 安装步骤，避免每次重建实例都要手动安装。

---

## 坑 3：Applio preprocess 不支持 `.m4a` 格式

### 现象

Applio 的 `preprocess.py` 处理了 0 秒音频，`sliced_audios` 目录为空。

### 原因

Applio 的 preprocess 脚本只处理 `.wav`、`.mp3`、`.flac`、`.ogg` 格式，**不支持 `.m4a`**。用户提供的原始音频是 `.m4a` 格式，直接传入 Applio 会被跳过。

### 解决方案

`scripts/preprocess.py` 已经负责将 `.m4a` 转换并切片为 `.wav`，切片结果存放在 `data/users/{user_id}/slices/`。后续只需将这些 `.wav` 切片传给 Applio 的 preprocess 即可。

### 改进建议

在 `scripts/train.py` 的 `step_preprocess` 中，明确记录日志说明传入 Applio 的是已切片的 `.wav` 文件，避免混淆。

---

## 坑 4：Applio preprocess 接收到相对路径导致找不到切片文件

### 现象

Applio 的 preprocess 步骤报 `No wav file found`，`sliced_audios` 目录为空。

### 原因

`scripts/train.py` 中 `data_dir` 默认值是相对路径 `"data"`，导致 `slices_dir` 也是相对路径（如 `data/users/user/slices`）。但 Applio 的 preprocess 脚本在 `cwd=APPLIO_DIR`（`/root/free-svc/vendor/Applio/`）下运行，相对路径解析错误，找不到切片文件。

### 解决方案

运行 `scripts/train.py` 时，通过 `--data-dir` 和 `--models-dir` 参数传入**绝对路径**：

```bash
python scripts/train.py \
  --user-id user \
  --data-dir /root/free-svc/data \
  --models-dir /root/free-svc/models \
  --epochs 300
```

### 改进建议

在 `scripts/train.py` 中，将 `data_dir` 和 `models_dir` 在传给 Applio 之前统一转换为绝对路径（`Path.resolve()`），避免依赖调用者传入绝对路径：

```python
# scripts/train.py 中应加入
data_dir = Path(args.data_dir).resolve()
models_dir = Path(args.models_dir).resolve()
```

---

## 坑 5：预训练底模（f0G40k.pth / f0D40k.pth）缺失

### 现象

训练日志出现警告：

```
Pretrained base model not found, training from scratch
```

训练从零开始，收敛极慢。

### 原因

Applio 的预训练底模需要单独下载，仓库中只有 `.gitkeep` 占位文件。`pretrained_selector.py` 使用相对路径（相对于 APPLIO_DIR）查找底模，而底模目录为空。

### 解决方案

在 AutoDL 实例上，从 HuggingFace 镜像下载底模到正确位置：

```bash
cd /root/free-svc/vendor/Applio
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import hf_hub_download
import shutil, os

dest = 'rvc/models/pretraineds/hifi-gan'
os.makedirs(dest, exist_ok=True)

for fname in ['f0G40k.pth', 'f0D40k.pth']:
    path = hf_hub_download(
        repo_id='IAHispano/Applio',
        filename=f'Resources/pretrained_v2/{fname}',
        local_dir='/tmp/pretrained',
        local_dir_use_symlinks=False
    )
    shutil.copy(path, os.path.join(dest, fname))
    print(f'Saved: {dest}/{fname}')
"
```

> ⚠️ HuggingFace 文件路径为 `Resources/pretrained_v2/`，不是 `assets/pretrained_v2/`。

### 改进建议

- 将底模下载脚本加入 `scripts/setup_remote.sh`，在首次使用实例时一键完成
- 或将底模上传到项目自己的存储（如 OSS），避免依赖 HuggingFace 镜像

---

## 坑 6：`pretrained_selector` 使用相对路径，在非 APPLIO_DIR 下调用时返回空

### 现象

`scripts/train.py` 的 `step_train` 函数调用 `pretrained_selector("HiFi-GAN", sample_rate)` 返回 `None`，导致传给 Applio `train.py` 的底模路径为字符串 `"None"`。

### 原因

`pretrained_selector.py` 内部用 `os.path.exists("rvc/models/pretraineds/hifi-gan/f0G40k.pth")` 检查文件是否存在，这是相对于当前工作目录的路径。当 `scripts/train.py` 在项目根目录（`/root/free-svc/`）下运行时，该相对路径解析为 `/root/free-svc/rvc/models/...`，文件不存在，返回 `None`。

### 解决方案

在调用 `pretrained_selector` 之前，临时切换到 APPLIO_DIR：

```python
import os
old_cwd = os.getcwd()
os.chdir(APPLIO_DIR)
pretrainG, pretrainD = pretrained_selector("HiFi-GAN", sample_rate)
os.chdir(old_cwd)
```

或者直接构造绝对路径，绕过 `pretrained_selector`：

```python
pretrainG = str(APPLIO_DIR / "rvc/models/pretraineds/hifi-gan/f0G40k.pth")
pretrainD = str(APPLIO_DIR / "rvc/models/pretraineds/hifi-gan/f0D40k.pth")
```

---

## 坑 7：Applio `DistributedBucketSampler` bucket 边界过小，导致所有样本被丢弃

### 现象

训练脚本立即退出（约 7 秒），日志输出：

```
Not enough data present in the training set.
Perhaps you forgot to slice the audio files in preprocess?
```

但实际上有 114 个切片，数据量充足。

### 原因

Applio 的 `train.py` 中 `DistributedBucketSampler` 的 bucket 边界硬编码为：

```python
[50, 100, 200, 300, 400, 500, 600, 700, 800, 900]
```

`_bisect` 函数在 `x > boundaries[-1]`（即 x > 900）时返回 `-1`，该样本被**丢弃**。

我们的切片文件大小约 1.1MB，按公式 `size // (3 * hop_length)` 估算长度：

```
1,120,058 // (3 * 400) = 933 帧
```

933 > 900，所有 114 个切片全部被丢弃，DataLoader 为空，触发退出条件。

### 解决方案

修改 `vendor/Applio/rvc/train/train.py` 第 366 行，扩展 bucket 边界：

```python
# 原始
[50, 100, 200, 300, 400, 500, 600, 700, 800, 900]

# 修改后
[50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1200, 1800, 2400]
```

```bash
sed -i 's/\[50, 100, 200, 300, 400, 500, 600, 700, 800, 900\]/[50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1200, 1800, 2400]/' \
  /root/free-svc/vendor/Applio/rvc/train/train.py
```

### 改进建议

- 在 `scripts/train.py` 中，训练前自动检测切片的估算长度，并动态 patch Applio 的 bucket 边界
- 或者向 Applio 上游提 PR，将 bucket 边界改为动态计算（基于实际数据分布）

---

## 坑 8：SSH 非 TTY 环境下 tqdm 进度条输出被丢弃

### 现象

通过 `sshpass + ssh` 运行训练脚本时，所有输出为空（空行），无法判断训练是否正常进行。

### 原因

Applio 的 `train.py` 使用 `tqdm` 进度条，tqdm 检测到非 TTY 环境时会将输出写到 stderr，而 SSH 非交互式会话对 tqdm 的 `\r` 控制字符处理异常，导致输出被截断或丢弃。

### 解决方案

1. 使用 `screen -dm` 后台运行，避免 SSH 会话超时问题
2. 用 `subprocess.run(capture_output=True)` 捕获输出，而非直接在 SSH 中查看
3. 将训练日志重定向到文件，通过 `tail -f` 查看

```bash
# 推荐：用 screen 后台运行
screen -dmS train bash -c "
  cd /root/free-svc/vendor/Applio && \
  python rvc/train/train.py ... > /root/free-svc/train.log 2>&1
"

# 查看进度
tail -f /root/free-svc/train.log
```

---

## 完整的正确训练流程（Quick Reference）

```bash
# 1. 连接远程实例
sshpass -p 'PASSWORD' ssh -p PORT root@HOST

# 2. 设置环境
export PATH=/root/miniconda3/bin:$PATH

# 3. 上传音频（本地执行）
sshpass -p 'PASSWORD' scp -P PORT audio.m4a root@HOST:/root/free-svc/raw/user/

# 4. 下载预训练底模（首次使用时）
cd /root/free-svc/vendor/Applio
HF_ENDPOINT=https://hf-mirror.com python -c "..."  # 见坑5

# 5. 预处理（本地 scripts/preprocess.py 已处理切片，直接用绝对路径）
cd /root/free-svc
python scripts/preprocess.py --user-id user --audio-dir /root/free-svc/raw/user

# 6. 修复 bucket 边界（首次使用时）
sed -i 's/\[50, 100, 200, 300, 400, 500, 600, 700, 800, 900\]/[50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1200, 1800, 2400]/' \
  /root/free-svc/vendor/Applio/rvc/train/train.py

# 7. 启动训练（screen 后台）
screen -dmS train bash -c "
  cd /root/free-svc/vendor/Applio && \
  export PATH=/root/miniconda3/bin:\$PATH && \
  python rvc/train/train.py user 25 300 \
    rvc/models/pretraineds/hifi-gan/f0G40k.pth \
    rvc/models/pretraineds/hifi-gan/f0D40k.pth \
    0 8 40000 True True False False 50 False HiFi-GAN False \
    > /root/free-svc/train.log 2>&1
"

# 8. 查看训练进度
tail -f /root/free-svc/train.log

# 9. 训练完成后下载模型（本地执行）
sshpass -p 'PASSWORD' scp -P PORT \
  root@HOST:/root/free-svc/vendor/Applio/logs/user/user_300e_Xs.pth \
  ./models/user/
```

---

## 待改进事项汇总（训练阶段）

| 优先级 | 改进点                                                                         | 涉及文件           |
| ------ | ------------------------------------------------------------------------------ | ------------------ |
| 🔴 高  | `scripts/train.py` 中 `data_dir`/`models_dir` 统一转为绝对路径                 | `scripts/train.py` |
| 🔴 高  | `pretrained_selector` 调用前切换到 APPLIO_DIR，或直接用绝对路径                | `scripts/train.py` |
| 🔴 高  | 训练前自动检测并 patch Applio 的 bucket 边界                                   | `scripts/train.py` |
| 🟡 中  | 创建 `scripts/setup_remote.sh`，一键完成 ffmpeg 安装 + 底模下载 + bucket patch | 新建文件           |
| 🟡 中  | 预处理脚本支持 `.m4a` 格式的说明文档                                           | `docs/`            |
| 🟢 低  | 将底模托管到自有存储，避免依赖 HuggingFace 镜像                                | 运维               |

---

---

# RVC Model Inference — Pitfalls & Improvements

> 记录 2026-02-19 在 macOS (Apple Silicon) 本地推理时踩过的坑，供后续参考。

---

## 环境信息

| 项目        | 值                               |
| ----------- | -------------------------------- |
| 本地机器    | macOS Apple Silicon (M 系列芯片) |
| Python      | `.venv/bin/python`（3.10）       |
| PyTorch     | 2.x，支持 MPS 后端               |
| Applio 路径 | `vendor/Applio/`                 |
| 推理脚本    | `scripts/run_infer.py`           |

---

## 坑 9：zsh 多行 `-c "..."` 中的单引号导致 `dquote>` 死循环

### 现象

在 zsh 中用 `-c "..."` 传多行 Python 代码时，终端进入 `dquote>` 等待状态，命令无法执行：

```
$ python -c "
...
vc.get_vc('/path/to/model.pth', 0)
dquote>
```

### 原因

zsh 的双引号字符串中，单引号 `'` 不会被转义，但代码中的单引号（如字符串字面量 `'rmvpe'`、`'contentvec'`）会被 zsh 解析为字符串定界符，导致引号不匹配，shell 进入等待输入状态。

### 解决方案

将 Python 代码写成独立的 `.py` 文件，再用 `python script.py` 执行，完全避免 shell 引号冲突：

```bash
# 错误写法（在 zsh 中会触发 dquote>）
python -c "
import sys
vc.get_vc('/path/to/model.pth', 0)
"

# 正确写法：写成文件再执行
python scripts/run_infer.py
```

### 改进建议

所有需要传入多行 Python 代码的场景，统一写成 `.py` 脚本文件，不要用 `-c "..."` 内联方式。

---

## 坑 10：Applio 推理需要在 APPLIO_DIR 下运行（相对路径依赖）

### 现象

在项目根目录运行推理脚本时报错：

```
FileNotFoundError: rvc/configs/48000.json not found
```

或模型加载失败，找不到配置文件。

### 原因

Applio 的 `config.py`、`infer.py` 等内部使用相对路径（如 `rvc/configs/48000.json`、`rvc/models/embedders/contentvec/`），这些路径相对于 `vendor/Applio/` 目录。在其他目录下运行时，相对路径解析失败。

### 解决方案

在推理脚本开头，显式切换工作目录到 APPLIO_DIR，并将其加入 `sys.path`：

```python
import sys, os

APPLIO_DIR = '/path/to/free-svc/vendor/Applio'
os.chdir(APPLIO_DIR)
sys.path.insert(0, APPLIO_DIR)
```

---

## 坑 11：macOS 上 `torch.stft` 在 CPU/MPS 模式下 Segmentation Fault

### 现象

推理过程中，在 "Converting audio" 阶段程序崩溃，输出：

```
Segmentation fault: 11
```

有时 `faulthandler` 会输出类似：

```
Fatal Python error: Segmentation fault
Thread 0x... (most recent call first):
  File ".../RMVPE.py", line XXX in forward
```

### 原因

Applio 的 `RMVPE.py` 中 `MelSpectrogram.forward` 调用了 `torch.stft`。在 macOS 上，PyTorch 2.x 的 `torch.stft` 在以下情况下存在内存安全问题：

- **CPU 模式**：`return_complex=True` 在某些 PyTorch 版本下有 bug
- **MPS 模式**：MPS 后端对 `torch.stft` 的支持不完整，会触发 fallback 或直接崩溃

### 解决方案

修改 `vendor/Applio/rvc/lib/predictors/RMVPE.py`，在 `MelSpectrogram.forward` 中强制将 audio 移到 CPU 做 stft，结果再移回原设备：

```python
def forward(self, audio, keyshift=0, speed=1, center=True):
    # ... 原有代码 ...
    orig_device = audio.device
    # torch.stft is unstable on MPS/CPU on macOS; run it on CPU always
    stft_device = torch.device("cpu")
    keyshift_key = str(keyshift) + "_cpu"
    if keyshift_key not in self.hann_window:
        self.hann_window[keyshift_key] = torch.hann_window(win_length_new).to(stft_device)
    fft = torch.stft(
        audio.to(stft_device),
        ...
    )
    fft = fft.to(orig_device)  # 移回原设备
```

### 改进建议

将此修复提交为 Applio 的 patch，或在 `scripts/setup_local.sh` 中自动应用该修复。

---

## 坑 12：Applio `config.py` 不支持 MPS 设备，Apple Silicon 被降级为 CPU

### 现象

在 Apple Silicon Mac 上运行推理，`vc.config.device` 输出为 `cpu`，而非 `mps`，导致推理速度慢，且 CPU 模式下 `torch.stft` 更容易触发 segfault。

### 原因

Applio 的 `rvc/configs/config.py` 中设备选择逻辑只检查 CUDA，不检查 MPS：

```python
# 原始代码
self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
```

Apple Silicon 的 MPS 后端被完全忽略。

### 解决方案

修改 `vendor/Applio/rvc/configs/config.py`，添加 MPS 支持：

```python
# 修改后
if torch.cuda.is_available():
    self.device = "cuda:0"
elif torch.backends.mps.is_available():
    self.device = "mps"
else:
    self.device = "cpu"
```

同时修改 `device_config` 方法，避免 MPS 被强制改为 CPU：

```python
def device_config(self):
    if self.device.startswith("cuda"):
        self.set_cuda_config()
    elif self.device == "mps":
        pass  # MPS device — keep as-is
    else:
        self.device = "cpu"
```

运行时需要设置环境变量，让不支持 MPS 的算子自动 fallback 到 CPU：

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/run_infer.py
```

---

## 坑 13：`VoiceConverter.convert_audio` 参数签名与 `scripts/infer.py` 不匹配

### 现象

调用 `scripts/infer.py` 时报错，或参数传递不正确导致推理结果异常。

### 原因

`scripts/infer.py` 是项目自定义的封装脚本，其参数与 Applio 内部 `VoiceConverter.convert_audio` 的实际参数签名存在差异（如 `post_process`、`resample_sr` 等参数在某些版本中不存在）。

### 解决方案

直接在推理脚本中调用 `VoiceConverter.convert_audio`，使用 Applio 实际支持的参数：

```python
vc.convert_audio(
    audio_input_path=VOCAL_INPUT,
    audio_output_path=VOCAL_OUTPUT,
    model_path=MODEL_PATH,
    index_path='',
    pitch=0,
    f0_method='rmvpe',
    index_rate=0.0,
    volume_envelope=1.0,
    protect=0.5,
    hop_length=128,
    split_audio=True,
    f0_autotune=False,
    embedder_model='contentvec',
    clean_audio=False,
    export_format='WAV',
    sid=0,
)
```

---

## 完整的正确本地推理流程（Quick Reference）

```bash
# 1. 设置环境变量（Apple Silicon 必须）
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 2. 确认模型文件存在
ls models/user/user_300e_4800s.pth
ls vendor/Applio/rvc/models/predictors/rmvpe.pt
ls vendor/Applio/rvc/models/embedders/contentvec/

# 3. 运行声音转换
python scripts/run_infer.py
# 输出：data/output/贝加尔湖畔_converted.wav

# 4. 混音（转换后人声 + 原始伴奏）
ffmpeg -y \
  -i data/output/贝加尔湖畔_converted.wav \
  -i data/separated/贝加尔湖畔/inst.wav \
  -filter_complex "[0:a]aresample=44100,aformat=channel_layouts=stereo,volume=1.0[v];[1:a]volume=0.9[i];[v][i]amix=inputs=2:duration=first:dropout_transition=0[out]" \
  -map "[out]" -ar 44100 -ac 2 \
  data/output/贝加尔湖畔_final.wav
```

---

## 待改进事项汇总（推理阶段）

| 优先级 | 改进点                                                                      | 涉及文件                 |
| ------ | --------------------------------------------------------------------------- | ------------------------ |
| 🔴 高  | 将 `torch.stft` CPU 强制修复封装为自动 patch，避免手动修改 Applio 源码      | `scripts/setup_local.sh` |
| 🔴 高  | `config.py` MPS 支持修复封装为自动 patch                                    | `scripts/setup_local.sh` |
| 🟡 中  | `scripts/run_infer.py` 支持命令行参数（`--vocal`、`--model`、`--pitch` 等） | `scripts/run_infer.py`   |
| 🟡 中  | 推理完成后自动调用 ffmpeg 混音，输出最终成品                                | `scripts/run_infer.py`   |
| 🟢 低  | 支持批量推理多首歌曲                                                        | `scripts/run_infer.py`   |

# CudaVox-Transcriber

基于 `FunASR + pyannote.audio + CAM++` 的中文语音转写与说话人区分项目。

当前版本在保留原有主流程的基础上，已经完成一轮面向后续扩展的重构：核心结果不再只是“说话人分离片段”，而是统一收敛到可复用的转写领域模型，便于后续继续增加：

- 基于现有 `SRT` 结果切割音频
- 只复用语音识别能力的独立工作流
- 读取外部字幕再做后处理的工作流

## 当前能力

- 使用 CUDA 运行中文语音识别
- 使用 `pyannote.audio` 做说话人分离
- 使用 `CAM++` 生成与持久化声纹
- 跨音频提供已有声纹推荐，通过人工审核确认说话人身份
- 默认使用专用 ASR 后端 `FunASR`，可通过配置切换到 `SenseVoice`
- 可选使用 `Qwen3.6` 做整文件摘要和结构化输出
- Llama.cpp 服务支持配置 API Key；健康检查和模型列表请求会携带认证信息
- 日志统一写入 `logs/`，以 UTF-8 滚动保留；文件与控制台均保留原始日志内容
- pyannote 返回异常结果时提供整段单说话人兜底，避免流程直接中断
- 输出 `json / txt / srt`
- 在 HTML 审核页试听当前音频片段并手动标记说话人

近期入口和交互更新：程序通过 `cudavox-transcriber.py` 启动轻量 GUI，随后自动打开 HTML 工作台。关闭浏览器页面后，可从 GUI 再次打开；退出 GUI 或关闭其窗口会关闭本机服务。转写与声纹样本导出不再提供 CLI 命令。

项目专用的设计记录、更新日志和本地运行笔记放在 `docs/`。该目录只保存在本地，不纳入 Git 同步；面向仓库使用者的运行说明维护在本 README。

## 本次更新（2026-12-22）

- 转写进度显示模型加载、当前片段及其音频时间范围、已完成数、百分比、耗时和预计剩余时间。
- 页面刷新后从后台快照恢复进度；连接中断自动重试，任务失败显示错误，长任务日志截断后仍可继续读取进度。
- FunASR 和 SenseVoice 在转写前显式准备模型，加载阶段与片段推理分别上报状态；失败片段不会计入完成数。
- Windows Code Runner 在每次启动 Python 前合并系统、用户最新 PATH 与已有进程 PATH，并去重，解决安装 FFmpeg 后旧终端仍找不到命令的问题。
- 文件日志与控制台使用相同格式，移除金额自动遮蔽。

## 主流程

1. 把输入音频统一转成 `16kHz / mono / wav`
2. 用 `pyannote/speaker-diarization-community-1` 做说话人分离
3. 按片段切分临时音频
4. 用配置的 ASR backend 做中文转写，默认 `FunASR`，可选 `SenseVoice`
5. 把同一文件里的本地说话人片段拼成 profile 音频
6. 用 `CAM++` 提取声纹 embedding
7. 与本地声纹库比较并提供推荐，身份采用和新声纹登记由人工审核确认
8. 将结果写出为统一的转写文档，再导出 `json / txt / srt`

## 重构后的结构

当前代码大致分成下面几层：

- 入口层：
  [cudavox-transcriber.py](cudavox-transcriber.py)（启动控制窗口和 HTML 工作台）
- 编排层：
  [pipeline.py](FunASRNano/pipeline.py)
- 模型适配层：
  [funasr_service.py](FunASRNano/funasr_service.py)、
  [pyannote_service.py](FunASRNano/pyannote_service.py)、
  [voiceprint_service.py](FunASRNano/voiceprint_service.py)
- 通用音频工具：
  [audio.py](FunASRNano/audio.py)
- 转写领域模型：
  [schemas.py](FunASRNano/schemas.py)
- 转写读写层：
  [transcript_io.py](FunASRNano/transcript_io.py)

## 核心数据模型

重构后新增了两个核心对象：

- `TranscriptSegment`
  统一表示一个带时间轴的转写片段，可同时承载文本、说话人、来源、切片音频路径等信息
- `TranscriptDocument`
  统一表示一个音频文件的完整转写结果，包含 `segments`、`raw_segments`、输入音频路径、标准化音频路径和元数据

这层模型定义在 [schemas.py](FunASRNano/schemas.py)。

兼容性说明：

- 代码里仍保留了 `DiarizedSegment` 兼容别名，便于逐步迁移
- JSON 输出仍保留 `local_speaker`，同时新增更通用的 `speaker_label`

## SRT 相关基础能力

当前已经有一层可复用的 SRT 读写能力，位于 [transcript_io.py](FunASRNano/transcript_io.py)：

- 可把统一转写文档写出为 `json / txt / srt`
- 可把已有 `SRT` 解析为 `TranscriptSegment` 列表

注意：

- 当前通过 HTML 工作台进行交互，不提供转写或导出命令行入口
- 但底层能力已经具备：`load_srt_segments(...)` 可读字幕，`cut_audio_clip(...)` 可按时间切音频
- 后续如果要加这个工作流，建议新增独立脚本，而不是继续塞进现有 `pipeline.py`

## 推荐环境

推荐使用 `Python 3.10` 或 `Python 3.11`。

```powershell
conda create -n cudavox python=3.10 -y
conda activate cudavox
```

先安装与你 CUDA 版本匹配的 PyTorch：

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

再安装项目依赖：

```powershell
pip install -r requirements.txt
```

## 重要前置条件

### 1. 安装 ffmpeg

项目会用 `ffmpeg` 做音频标准化、片段切分和样本导出，并用 `ffprobe` 读取时长。两者应安装到系统或用户 PATH 中；默认无需在 `common.env` 配置 FFmpeg 路径。

```powershell
ffmpeg -version
ffprobe -version
```

FunASR 内部的音频读取也会直接调用 PATH 中的 `ffmpeg`。若安装后普通终端可运行而 VS Code 仍报找不到命令，请结束旧的项目进程再启动。项目的 `.vscode/settings.json` 已为 Code Runner 增加 PATH 刷新；在其他机器使用时，先将其中的 Python 解释器路径调整到本机环境。

### 2. 准备 Hugging Face Token

`pyannote.audio` 的 `community-1` 需要：

- 先接受 `pyannote/speaker-diarization-community-1` 的使用条款
- 再创建 Hugging Face access token

把 token 填到 `common.env`：

```env
HUGGINGFACE_TOKEN=hf_xxx
```

## 运行方式

启动 HTML 转写工作台：

```powershell
python cudavox-transcriber.py
```

启动后先显示一个小型控制窗口，并自动打开浏览器和本机服务。“启动音频识别 HTML 界面”按钮可在关闭浏览器页面后重新打开页面；服务线程正常时会复用，不会重复启动。关闭浏览器只关闭页面，服务继续运行。点击“退出”或控制窗口右上角关闭，会停止本机服务并结束后台处理进程。

处理区会显示模型加载状态、正在转写的片段、已完成片段数、百分比和耗时，完成首个片段后按平均处理速度估算剩余时间。刷新页面会自动恢复后台进度；任务失败时会显示错误信息。进度百分比表示当前音频的片段转写进度，达到 100% 后仍可能需要整理文本并保存结果。

页面支持选择单个或多个本地音频，也支持选择音频文件夹；输入位置通过本机文件选择对话框传给后台读取。处理完成后，页面将结果写入用户选择的本地输出文件夹。输入和输出位置不再从 `config.yaml` 或 env 文件读取。

新录音的本地说话人会与已有声纹进行相似度排序，并在声纹审核页给出推荐身份。推荐仅供人工审核；可采用推荐身份、改选其他声纹，或选择“登记为新声纹”并填写姓名/标记。登记后，`voiceprints/speakers.json` 保存人名、标记、特征向量和特征音频路径，`voiceprints/<speaker_id>.npy` 保存匹配使用的向量文件，`voiceprints/profiles/<speaker_id>.wav` 保存特征音频。

登记新声纹前，请在审核页逐段试听，修正片段的说话人归属或标记噪音，并勾选只有该说话人且噪音较小的片段；系统只使用勾选的片段生成登记声纹。登记时可选温和去噪，原始录音不会改变。片段归属用于声纹选样，现有合并转写文本不会自动按修正后的边界拆分。

从 HTML 页面打开文件或文件夹选择框时，对话框由本机启动器置顶的 Tk 窗口拥有，因此会显示在浏览器页面前方。

模型、ASR 和声纹参数仍由 `config.yaml` 与 `common.env` 提供。外部 AI 管理程序需先启动 OpenAI 兼容服务，本项目仅连接该服务，不启动或停止其进程。

日志文件：

- 启动器日志默认写入 `logs/cudavox-transcriber.log`；流水线初始化后使用 `logs/main.log`
- 采用 UTF-8 滚动文件，每个日志文件上限 10 MiB，保留 5 个备份
- 控制台与文件保留相同的原始日志内容，不再自动遮蔽金额

本地 AI：

- 由外部程序启动并管理服务
- 本项目在需要文本处理时检查健康状态并发送 API 请求
- 服务地址与 API Key 仍由 `config.yaml` / `common.env` 配置

切换 ASR backend：

```powershell
$env:DEVICE="cuda:0"
$env:ASR_BACKEND="funasr"
python cudavox-transcriber.py

$env:ASR_BACKEND="sensevoice"
python cudavox-transcriber.py
```

## 输出目录

默认输出到 `./output`：

- `output/<音频名>/<音频名>.json`
- `output/<音频名>/<音频名>.txt`
- `output/<音频名>/<音频名>.srt`
- `voiceprints/speakers.json`
- `voiceprints/<speaker_id>.npy`

## JSON 输出说明

JSON 仍兼容原有字段，同时补充了更通用的字段，便于后续新增工作流：

- `segments`: 合并后的片段
- `raw_segments`: 合并前的原始片段
- `speaker_label`: 当前文件内的本地说话人标签
- `local_speaker`: 兼容旧逻辑保留的别名字段
- `segment_audio_path`: 片段音频路径
- `raw_text`: ASR 原始识别文本
- `source`: 片段来源，例如 `diarization`
- `metadata`: 文档级元数据，包含 `asr_backend`、`asr_model`、`text_model`，以及启用时的 `summary` 和 `structured`

## 声纹姓名映射

如果你希望转写结果直接显示人名，而不是 `speaker_0001` 这类 ID，可以单独放到私密文件 `voiceprint_name_map.env` 里：

```text
speaker_0001=罗亚
speaker_0002=李四
```

说明：

- `voiceprint_name_map.env` 默认不会同步到 git，适合放人名这类敏感映射
- 使用格式 `speaker_id=姓名`
- 一行一个映射，方便人工维护
- 只需要维护 `speaker_id` 到姓名的对应关系，不要手动改 `.npy` 文件名
- 程序启动时会自动先加载 `common.env`，再加载 `voiceprint_name_map.env`，并把这个映射同步到 `voiceprints/speakers.json`
- 后续输出的 `json / txt / srt` 会直接带上这个姓名

如果映射里写了不存在的 `speaker_id`，程序会跳过并在日志里提示。

## 历史音频与人工声纹审核

HTML 工作台会在项目根目录的 `.cudavox/recordings.json` 维护已处理音频索引。每条记录以原始音频文件的 SHA-256 为键，并保存来源路径、处理时间和转写 JSON 路径，便于在后续启动工作台时重新打开已完成的结果。相同文件改名后仍可由哈希识别；重新编码后的音频字节不同，会作为新文件记录。

`voiceprints/` 是项目根目录下的全局声纹数据库（`speakers.json` 和 `.npy`），已加入 `.gitignore`，避免把声纹向量和个人数据提交到代码仓库。数据库路径由 `VOICEPRINT_DB_DIR` 配置，默认值为 `./voiceprints`。HTML 工作台的音频历史索引仍保存在 `.cudavox/recordings.json`。

工作台底部标签提供文件识别、声纹审核和声纹数据库浏览，数据库页可试听特征音频。在声纹审核页，每个本地说话人可以选择：

- **待审核**：不更改现有说话人归属。
- **采用已有声纹**：从当前声纹库检索并选择一个已保存身份，应用到该录音对应的全部片段。
- **登记为新声纹**：填写姓名或标记，保存特征音频和向量至声纹库。
- **不采用已有声纹**：清除该录音片段的全局声纹身份，保留本录音的本地说话人标签和人工标记。

新转写结果默认使用本地 `speaker_label`，提供已有声纹推荐，不自动采用或登记。保存审核后会回写转写 JSON 的 `segments` 和 `raw_segments`，并重新生成对应 TXT、SRT。人工审核只修改当前录音结果，不会将该录音 embedding 自动合并进全局声纹样本。

## 配置说明

核心配置在 [config.yaml](config.yaml)，环境变量在 `common.env`。

几个常用项：

- `device.preferred`: 默认 `cuda:0`
- `asr.backend`: ASR 后端，默认 `funasr`，可选 `sensevoice`
- `funasr.model`: 默认 `FunAudioLLM/Fun-ASR-Nano-2512`
- `funasr.language`: 默认 `中文`
- `funasr.itn`: 默认 `true`
- `funasr.trust_remote_code`: 默认 `false`
- `sensevoice.model`: 默认 `iic/SenseVoiceSmall`
- `sensevoice.language`: 默认 `zh`
- `qwen_text.enabled`: 是否启用 Qwen3.6 文本后处理
- `qwen_text.enable_segment_cleanup`: 是否逐段校对文本，默认 `false`
- `qwen_text.enable_summary`: 是否生成整文件摘要
- `qwen_text.enable_structured_output`: 是否生成结构化 metadata
- `campp.similarity_threshold`: 声纹命中阈值，默认 `0.72`
- `campp.relaxed_similarity_threshold`: 对已有稳定声纹启用保守复用的次级阈值，默认 `0.69`
- `campp.named_similarity_threshold`: 对已命名说话人的跨音频复用阈值，默认 `0.64`
- `pyannote.num_speakers`: 已知说话人数时可直接指定
- `pipeline.merge_gap_seconds`: 合并相邻同说话人片段的时间间隔

## 验证

```powershell
python -m unittest discover -s tests -v
node tests/progress_ui.test.cjs
```

本次验证通过 3 项 Python 回归测试和前端脚本回归检查，覆盖模型加载与当前片段的可见性、失败片段计数、日志截断后的进度恢复，以及页面刷新、连接重试、错误显示和新任务重置。测试使用模拟模型和临时文件，未替代真实音频的完整 GPU 转写验收。

FFmpeg 环境另以项目解释器验证音频标准化和 FunASR 音频读取。排查 `data_src` 未赋值错误时，应查看此前的音频读取异常：本机曾出现 TorchCodec 缺失后回退至 FFmpeg，但旧进程 PATH 找不到 FFmpeg 的情况。该二次异常来自 FunASR 的错误处理，本次未修改第三方包。

## 后续扩展建议

后续功能继续集成到 HTML 工作台，不新增 CLI 入口。

## 参考资料

- FunASR 官方 README: https://github.com/modelscope/FunASR
- pyannote.audio 官方 README: https://github.com/pyannote/pyannote-audio
- 3D-Speaker / CAM++ 官方仓库: https://github.com/modelscope/3D-Speaker

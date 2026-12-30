# 音色查重

每条新增音色只和指定的已有库比较。工具不做新增音色之间的比较，不复制、改名或修改两侧的音频。输出包括可复用的声纹索引、相似度表和本地试听报告。

| 配置项 | 指向哪里 | 工具如何使用 |
| --- | --- | --- |
| `paths.new_voices` | 本次新增音频，或筛选流程导出的 `final/<语种>/<数据集>/audio/` | 只读，按文件逐条检索 |
| `paths.existing_voices` | 合作方提供的旧库，未知时留 `null` | 只读，作为检索底库 |
| `paths.workspace` | 默认 `voice_workspace/` | 写入缓存、索引、查重报告和复核表 |
| `paths.models` | 默认 `model/wespeaker_simamresnet100_ft/` | 下载时写入权重，推理时只读 |

以上默认目录相对于仓库根目录列出。修改 [`configs/local.yaml` 的模板](../configs/local.example.yaml)时，相对路径从 YAML 所在目录解析。例如 `../final/english/MySpeech/audio` 指向筛选流程的交付音频。不同合作方请分别指定 `workspace`，以免离线复查时误用其他项目的索引。

## 安装

以下命令在项目根目录执行。需要 Python 3.10–3.12、FFmpeg 和可用的 venv 或 uv。默认使用 CPU。安装查重环境和下载模型时需要联网，查重可离线执行，不会发送音频，也不依赖 ASR、TTS 服务或密钥。

```bash
bash scripts/setup.sh dedup
source .venv-dedup/bin/activate
python run.py models download
```

安装脚本只在本机配置不存在时复制 [配置模板](../configs/local.example.yaml)。若使用自定义路径，先修改 `paths.models`，再下载。下载器只提取指定的两份文件，校验压缩包和文件的 SHA-256，拒绝覆盖不同的已有权重。离线机器可以复制同一版本的 `avg_model.pt`、`config.yaml` 到该目录。请只使用可信来源的权重。网络环境可通过各自的 pip 或 uv 配置指定镜像。

Windows PowerShell 可直接安装相同依赖。运行前将 FFmpeg 加入 PATH。

```powershell
py -3.11 -m venv .venv-dedup
$py = ".venv-dedup/Scripts/python.exe"
& $py -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements/dedup.txt
if (!(Test-Path configs/local.yaml)) { Copy-Item configs/local.example.yaml configs/local.yaml }
& $py run.py models download
```

## 目前只有新增音频

在 `configs/local.yaml` 中修改 `paths.new_voices`。其余配置可保留默认值。以 YAML 文件所在目录解析相对路径，Windows 建议使用正斜杠。不要将原始输入、工作目录或模型目录互相嵌套。

```yaml
paths:
  new_voices: /data/incoming
  existing_voices: null
  workspace: /data/voice_workspace
```

```bash
python run.py check
python run.py index --side new
python run.py stats
```

这一步先把新增音色的声纹保存在 `workspace/indexes/new/`。还没有参考库时，`dedup` 将有效样本标为 `empty_bank`，此时没有相似度可供判断。

## 获得已有音色路径后

将 `paths.existing_voices` 设为已有音频根目录。保持同一项目的工作目录不变，即可复用已提取的声纹。只需要对方的音频路径，无需对方先生成向量或改名。

```yaml
paths:
  existing_voices: /data/partner/audio
  new_voices: /data/incoming
  workspace: /data/voice_workspace
```

```bash
python run.py check
python run.py dedup
python run.py dashboard
```

每个输入支持一个目录、一个音频文件，或者一份清单。清单内的相对路径从清单所在目录解析。对方无须提供文本、性别、语种和编号。

| 输入 | 约定 |
| --- | --- |
| 目录 | 递归读取 WAV、FLAC、MP3、M4A、AAC、OGG、Opus、AIF、AIFF、WMA、WebM。目录中其他扩展名忽略，建议使用专门的参考音频目录 |
| TXT | 每行一个路径 |
| CSV | 必须有 `audio_path` 列 |
| JSONL | 每行一个对象，例如 `{"audio_path":"audio/001.wav"}` |

清单使用 UTF-8，相对路径以清单所在目录为准。清单不得重复引用同一路径。每个文件应为一个说话人的参考录音，多个文件代表同一人时仍分别返回。扫描不会跟随子目录符号链接，遇到这种情况请用显式清单。只有成功解码的有效人声参与检索。

## 查看结果和人工复核

每次查重在 `workspace/runs/<运行编号>/` 下生成独立报告。终端会输出报告路径。可用本机浏览器打开 `report.html` 搜索路径、筛选状态、试听候选。播放器引用本机原文件，浏览器需支持对应格式。若在服务器执行，使用有权读取相同路径的本地浏览器，或按 CSV 中的相对路径取样复核。单独复制 HTML 不包含声音。该命令不开公网端口。

| 文件 | 内容 |
| --- | --- |
| summary.json | 模型与处理版本指纹、覆盖数、判定计数及阈值 |
| results.csv | 每条新增音色的最高分、匹配路径、判定及文件摘要 |
| top_matches.csv | 每条新增音色的前 K 个匹配，默认 5 |
| candidates.csv | 全部达到复核线的匹配，数量可超过 K。未设阈值时为空 |
| duplicates.csv | 文件重复和高度疑似 |
| review.csv | 供试听核对的新增音色及最佳匹配，包含 `unrated`、`review`、`suspected` |
| errors.csv | 新旧两侧的异常、无法解码文件和低一致性记录 |

报告只供查看和导出。未设阈值时，优先按 `results.csv` 的 `max_sim` 从高到低试听。相似度无法单独确认说话人身份。异常样本请先查看 `errors.csv`，修复输入后再运行查重。

### 用一个文件验证查重和缓存

准备一条有足够清晰人声的音频，在两个不同目录各放一份完全相同的文件，分别作为 `new_voices` 和 `existing_voices`。使用独立的测试工作目录。运行两次 `python run.py dedup`，再运行 `python run.py compare`。

1. 查看 `results.csv`，相同文件应显示 `exact`。两份音频都成功提取声纹时，`max_sim` 应接近 1。若有异常，请先看 `errors.csv`。
2. 两次 `dedup` 的结果应一致，第二次 `extracted` 应为 0。`compare` 只读快照，不重新扫描原文件。源音频有改变时请使用 `dedup`。
3. 再换成同一人说不同句子的录音，确认 `top_matches.csv` 中的匹配路径和分数。未配置阈值时，有效且文件内容不同的样本显示 `unrated`。即使相似度很高，仍须人工复核。

## 设置复核阈值与解读报告

在独立的同人、异人录音及人工复核样本上评估误拦截和漏查，再选取阈值。S10 和 S11 的阈值不直接用于新旧音色之间的判定。在 `dedup` 下将 `review_threshold` 设置为已验证的复核线，可另设更高的 `duplicate_threshold`。范围为 -1 到 1，边界包含等号。

| 状态 | 含义 |
| --- | --- |
| exact | 与已有文件的 SHA-256 相同 |
| invalid | 解码失败、人声不足或音频内部一致性偏低，单独复核输入 |
| suspected | 达到高阈值，建议优先试听 |
| incomplete | 参考音频存在异常，修复输入后重跑 |
| empty_bank | 未提供已有库，无法计算相似度 |
| unrated | 未配置复核线，只报告排名和分数 |
| review | 达到复核线，建议试听核对 |
| passed | 底库完整，最高相似度低于复核线 |

`passed` 仅表示本次检索未达到复核阈值。若底库音频损坏或缺少可用声纹，报告会标记 `incomplete` 并列出可用底库数量。

## 索引、更新和迁移

- 使用 FFmpeg 在内存中转为 16 kHz 单声道。Silero VAD 阈值 0.5。有效人声少于 3 秒不打分，3–8 秒整段提取，超过 8 秒按约 6 秒均衡分窗。WeSpeaker SimAMResNet100 各窗单位向量等权平均后再归一化，输出 256 维 float32。多窗内部最小余弦低于 `min_window_similarity` 时标为异常，默认值 0.70 可调整或用 null 关闭。它是内部一致性检查，不保证识别所有多人录音。
- 全库计算余弦相似度，逐条查询，不保存整个 N × M 矩阵。声纹相似度只提供复核依据。索引和缓存包含敏感声纹信息，仅在授权范围内保存、迁移。
- `index` 和 `update` 自动刷新已配置输入，也可以用 `--side existing` 或 `--side new`。每次读取文件内容计算 SHA-256，按内容复用向量。改名、移动、调阈值无需重复推理。文件删除后退出当前快照，缓存保留。模型、处理协议或关键依赖版本不同需重提。
- 每个 `workspace/indexes/{existing,new}/` 含 `embeddings.npy`、`metadata.jsonl` 和 `index_info.json`。最后一份保存模型信息和摘要。解码或提取失败的记录没有向量，已提取但内部一致性偏低的记录仍需复核。迁移时复制整个索引目录并修改 YAML 的根路径。复制 `workspace/cache/` 可额外复用历史内容。索引应来自可信来源。
- `python run.py compare` 只比较工作目录中已有的 `new` 和 `existing` 两份快照，无需读取原始音频或加载模型。两份索引须使用相同的模型和预处理版本。若输入发生变化，请先执行 `dedup` 刷新。离线比较只需安装 NumPy 和 PyYAML，试听仍需要访问原音频。
- 配置不在默认位置时，在子命令后加 `--config /path/to/local.yaml`。检查 `workspace` 指向的项目后再复用已有索引。

## GPU 和原有筛选流程

默认 `runtime.device: cpu`、`gpu_ids: []`。GPU 主机先安装匹配的 PyTorch 和 torchaudio，例如 uv 安装脚本可以通过 `TORCH_BACKEND` 选通道，pip 走 `TORCH_INDEX_URL`。确认允许使用的空闲物理卡后再配置 `device: cuda` 和明确的 `gpu_ids` 列表。工具按设备分配待提取的音频，不自行选择 GPU。

`python run.py screen --help` 透传现有筛选入口。需要完整筛选时，Linux 上的 `bash scripts/setup.sh all` 会为各阶段安装单独的 Python 环境。请在新克隆中执行，已有部署请按[环境与模型表](03-architecture-and-ops.md)复用本机环境。该命令不自动获取受限模型、录音或 API 密钥。原有筛选仍按数据集配置执行，不自动触发查重。

查重离线测试命令为 `python -m unittest discover -s tests -p test_voice_dedup.py -v`。测试只使用临时文件。

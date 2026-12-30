# 音色查重和入库

只比较新增音频与已存在的音色。已有库由外部只读音频和本工具以往归档的音频组成。新增音频之间不做声纹比较，同一批内容字节完全相同的文件只归档一份。

| 配置项 | 指向哪里 | 工具如何使用 |
| --- | --- | --- |
| `paths.new_voices` | 本次新增音频，或筛选流程导出的 `final/<语种>/<数据集>/audio/` | 只读，按文件逐条检索 |
| `paths.existing_voices` | 合作方提供的旧库，未知时留 `null` | 只读，作为检索底库 |
| `paths.workspace` | 默认 `voice_workspace/` | 写入缓存、索引、查重报告和复核表 |
| `paths.voice_bank` | 默认 `managed_bank/` | 保存本工具归档的音频和编号，下一批自动参与比较 |
| `paths.models` | 默认 `model/wespeaker_simamresnet100_ft/` | 下载时写入权重，推理时只读 |

以上默认目录相对于仓库根目录列出。修改 [`configs/local.yaml` 的模板](../configs/local.example.yaml)时，相对路径从 YAML 所在目录解析。例如 `../final/english/MySpeech/audio` 指向筛选流程的交付音频。不同合作方请分别指定 `workspace` 和 `voice_bank`，避免把之前的快照或归档带入新的比较。

## 安装

以下命令在项目根目录执行。需要 Python 3.10–3.12、FFmpeg 和可用的 venv 或 uv。默认使用 CPU。安装查重环境和下载模型时需要联网，查重与入库可离线执行，不会发送音频，也不依赖 ASR、TTS 服务或密钥。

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

在 `configs/local.yaml` 中修改 `paths.new_voices`。其余配置可保留默认值。以 YAML 文件所在目录解析相对路径，Windows 建议使用正斜杠。不要将原始输入、受管库、工作目录或模型目录互相嵌套。

```yaml
paths:
  new_voices: /data/incoming
  existing_voices: null
  workspace: /data/voice_workspace
  voice_bank: /data/managed_bank
```

```bash
python run.py check
python run.py index --side new
python run.py stats
```

这一步会保存新增音色的声纹，**不会导入正式库**。没有可比较的参考库时，查重只返回 `empty_bank`。只有明确要从零创建自己的受管库时，才运行 `python run.py import --bootstrap`。该命令要求没有配置外部库、受管库为空，跳过无效音频。等待合作方提供底库时不用执行。

## 获得已有音色路径后

将 `paths.existing_voices` 设为已有音频根目录。保持同一项目的工作目录不变，即可复用已提取的声纹。只需要对方的音频路径，无需对方先生成向量或改名。

```yaml
paths:
  existing_voices: /data/partner/audio
  new_voices: /data/incoming
  workspace: /data/voice_workspace
  voice_bank: /data/managed_bank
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
| candidates.csv | 全部达到复核线的匹配，可超过 K 条；未设阈值时为空 |
| duplicates.csv | 文件重复和高度疑似 |
| review.csv | 可人工决定的样本，保留 token 列，只编辑 decision 列 |
| errors.csv | 新旧两侧的异常、无法解码文件和低一致性记录 |
| import.json | 入库命令实际新增的编号和文件，重复执行可能为空 |

**默认不自动按相似度放行。** 无阈值的有效样本进入 `unrated`。在 `review.csv` 中为允许入库的行填写 `approve`，拒绝填 `reject`，暂缓留空，保留 UTF-8 CSV 格式。

```bash
python run.py import --approvals /data/voice_workspace/runs/RUN_ID/review.csv
```

入库会重新核查现有音频、已归档音色及策略。若原复核记录过期，请重新查重。相同文件、无效音频、缺少完整底库时无法通过编辑复核表放行。出现异常的旧音频仍计入覆盖率分母，未解决前暂停所有自动放行。

### 用一个文件验证查重和缓存

准备一条有足够清晰人声的音频，在两个不同目录各放一份完全相同的文件，分别作为 `new_voices` 和 `existing_voices`。使用独立的测试工作目录和空受管库。运行两次 `python run.py dedup`，再运行 `python run.py compare`。

1. 查看 `results.csv`，相同文件应显示 `exact`。两份音频都成功提取声纹时，`max_sim` 应接近 1。若有异常，请先看 `errors.csv`。
2. 两次 `dedup` 的结果应一致，第二次 `extracted` 应为 0。`compare` 只读快照，不重新扫描原文件。源音频有改变时请使用 `dedup`。
3. 再换成同一人说不同句子的录音，确认 `top_matches.csv` 中的匹配路径和分数。未配置阈值时，有效且文件内容不同的样本显示 `unrated`。即使相似度很高，仍须人工复核。

## 校准后启用自动导入

在独立的同人、异人录音及人工复核样本上评估误拦截和漏查，再选取阈值。S10 和 S11 的阈值不直接用于新旧音色之间的判定。在 `dedup` 下将 `review_threshold` 设置为已验证的复核线，可另设更高的 `duplicate_threshold`。范围为 -1 到 1，边界包含等号。

| 状态 | 处理 |
| --- | --- |
| exact | 与已有文件 SHA-256 相同，禁止重复归档 |
| invalid | 解码失败、人声不足或音频内部一致性偏低，单独复核输入 |
| suspected | 达到高阈值，默认暂停，可在底库完整时人工确认 |
| incomplete | 参考音频存在异常，修复输入后重跑 |
| empty_bank | 未提供底库且受管库为空，禁止按普通查重结果自动入库 |
| unrated | 未配置复核线，只报告排名和分数 |
| review | 达到复核线，等待人工决定 |
| passed | 低于复核线，且底库完整，可以自动入库 |

`python run.py dedup-import` 与 `python run.py import` 等效，自动导入所有 passed，若指定复核表也会导入有有效批准的行。只想出报告时用 `dedup`。建议从小批只读查重开始，确认阈值和输出路径后再导入。

## 索引、更新和迁移

- 使用 FFmpeg 在内存中转为 16 kHz 单声道。Silero VAD 阈值 0.5。有效人声少于 3 秒不打分，3–8 秒整段提取，超过 8 秒按约 6 秒均衡分窗。WeSpeaker SimAMResNet100 各窗单位向量等权平均后再归一化，输出 256 维 float32。多窗内部最小余弦低于 `min_window_similarity` 时标为异常，默认值 0.70 可调整或用 null 关闭。它是内部一致性检查，不保证识别所有多人录音。
- 全库计算余弦相似度，逐条查询，不保存整个 N × M 矩阵。声纹相似度只提供复核依据。索引和缓存包含敏感声纹信息，仅在授权范围内保存、迁移。
- `index` 和 `update` 自动刷新已配置输入，也可以用 `--side existing` 或 `--side new`。每次读取文件内容计算 SHA-256，按内容复用向量。改名、移动、调阈值无需重复推理。文件删除后退出当前快照，缓存保留。模型、处理协议或关键依赖版本不同需重提。
- 每个 `workspace/indexes/{existing,new}/` 含 `embeddings.npy`、`metadata.jsonl` 和 `index_info.json`。最后一份保存模型信息和摘要。解码或提取失败的记录没有向量，已提取但内部一致性偏低的记录仍需复核。迁移时复制整个索引目录并修改 YAML 的根路径。复制 `workspace/cache/` 可额外复用历史内容。索引应来自可信来源。
- `compare` 使用已保存的两侧快照及已存在的受管库索引，不读取原始音频、不加载模型、不执行入库。各快照必须使用相同版本。未配置外部库、也没有 existing 快照时，支持只与已归档的受管库比较。若源文件改变，先用 `dedup` 刷新。离线比较可以仅安装 numpy 和 PyYAML。导入始终要求原始音频可用。
- 受管库复制原音频并按 `VB000001` 等编号命名，保留原格式。目录中有 `audio/`、`catalog.csv`、`bank.json` 和声纹索引。移动时复制整个目录。不得将对方已有库作为受管库。导入中断且存在 pending.json 时，使用 `python run.py recover` 恢复后再继续。避免在查重时并行编辑音频。
- 配置不在默认位置时，在子命令后加 `--config /path/to/local.yaml`。不同合作方建议分开配置工作目录与受管库，防止混入其他项目的音色。

## GPU 和原有筛选流程

默认 `runtime.device: cpu`、`gpu_ids: []`。GPU 主机先安装匹配的 PyTorch 和 torchaudio，例如 uv 安装脚本可以通过 `TORCH_BACKEND` 选通道，pip 走 `TORCH_INDEX_URL`。确认允许使用的空闲物理卡后再配置 `device: cuda` 和明确的 `gpu_ids` 列表。工具按设备分配待提取的音频，不自行选择 GPU。

`python run.py screen --help` 透传现有筛选入口。需要完整筛选时，Linux 上的 `bash scripts/setup.sh all` 会为各阶段安装单独的 Python 环境。请在新克隆中执行，已有部署请按[环境与模型表](03-architecture-and-ops.md)复用本机环境。该命令不自动获取受限模型、录音或 API 密钥。原有筛选仍按数据集配置执行，不自动触发查重或入库。

查重离线测试命令为 `python -m unittest discover -s tests -p test_voice_dedup.py -v`。测试使用临时文件，不会向正式库写数据。

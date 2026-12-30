# Voice Bank Expand

从多语种录音中筛选音色，评测克隆语音的可懂度和音色稳定性。已有参考音频时，可独立运行查重和入库。

| 手上的数据 | 从哪里开始 | 产物 |
| --- | --- | --- |
| 一批新音色，暂时没有旧库 | [只建声纹索引](docs/05-voice-dedup.md#目前只有新增音频) | 可复用的向量和文件清单 |
| 新音色和已有音色库的路径 | [库内查重与复核](docs/05-voice-dedup.md#获得已有音色路径后) | 最高相似度、匹配路径、Top 5、复核表 |
| 原始录音和数据集清单 | [从 S0 开始筛选](docs/04-new-dataset.md) | 参考 WAV、转写、评测与音色清单 |
| 已合成的 50 句、原参考音频及评分记录 | [历史音色相似度回测](docs/04-new-dataset.md#历史音频只读回测) | 逐句 SIM 与每个音色的稳定性统计 |

以下命令都在仓库根目录运行。**查重读取 `configs/local.yaml`，筛选读取 `pipeline/configs/local.yaml` 和数据集配置。** 两套流程可以独立使用，筛选完成后不会自动入库。

## 仓库目录

| 位置 | 作用 |
| --- | --- |
| [run.py](run.py) · [scripts/](scripts) | 命令行入口和环境安装脚本 |
| [configs/](configs) · [requirements/](requirements) | 独立查重与入库的路径模板和依赖 |
| [voice_dedup/](voice_dedup) | 音频扫描、声纹提取与缓存、相似度检索、复核报告 |
| [voice_bank/](voice_bank) | 校验复核决定、分配编号、复制音频和中断恢复 |
| [pipeline/](pipeline/README.md) | S0–S12 筛选和导出。包含独立的环境清单、配置模板、评测文本和模型推理代码 |
| [dashboard/](dashboard) | 从本地批次读取进度，提供只读网页和静态快照 |
| [tests/](tests) | 在临时目录执行的自动化测试 |
| [docs/](docs) | 流程、环境、接入、查重及入库说明 |

录音放在 `data/`，模型放在 `model/`。运行后，`work/` 保存中间结果，`final/` 保存交付文件，`voice_workspace/` 保存查重索引和报告，`managed_bank/` 保存入库音频。这些是本地目录。自定义路径建议放在仓库外。

## 直接用音频路径查重、入库

每个音频文件代表一个音色。支持目录、单个音频、CSV、TXT 和 JSONL，只比较新音色与已有库。默认使用 CPU，无需转写、说话人编号或合成服务密钥。

```bash
# Linux，Python 3.10–3.12，FFmpeg，venv 或 uv
bash scripts/setup.sh dedup
source .venv-dedup/bin/activate
python run.py models download
```

在安装脚本创建的 `configs/local.yaml` 中填写音频路径，其他字段可保留[模板默认值](configs/local.example.yaml)。相对路径从配置文件所在目录解析。

```yaml
paths:
  new_voices: /data/incoming
  existing_voices: null       # 拿到旧库后，换成对方给的路径
```

```bash
# 只有新音色时，先保存声纹
python run.py check
python run.py index --side new
python run.py stats

# 已填 existing_voices 时，可以直接执行下面两步
python run.py dedup
python run.py dashboard
```

`dedup` 只生成报告，原库保持只读。默认在 `voice_workspace/runs/` 下查看报告，在 `voice_workspace/indexes/` 下保存索引。重复运行会按文件内容复用声纹，终端的 `extracted` 表示本次新提取的数量。

默认未启用自动放行。需要入库时，在对应报告的 `review.csv` 填写 `approve` 或 `reject`，再执行 `python run.py import --approvals /path/to/review.csv`。审核通过的音频复制到独立的 `managed_bank/`。首次创建空库、阈值校准和索引迁移见[查重入库指南](docs/05-voice-dedup.md)。

## 从原始语料筛选音色

![多语种音色筛选主流程](docs/assets/pipeline-flow.svg)

**接自己的数据请从[新数据集接入指南](docs/04-new-dataset.md)开始。** 支持 CSV、TSV、JSONL 和带 `audio.bytes` 的 Parquet 定位清单。已有 [CSV 示例](pipeline/examples/manifest.csv) 和 [YAML 模板](pipeline/examples/new_dataset.yaml)。

默认执行到本地 REF 时长验收。只有显式运行 `s11_minimax` 并指定 `--allow-minimax-upload` 才会上传通过的参考音频并调用可能计费的克隆和合成。请先核实数据使用和声音克隆授权。

**S11 如何看稳定性**　每个音色生成 50 句，每句只和合成时使用的参考音频比较。先看平均相似度，再看总体标准差和最低 5 句均值，定位偶发的音色偏移。新版批次要求 50 个分数齐全，默认仅按整音色 CER/WER 决定是否放行。可在校准后启用[三项 SIM 门槛](docs/01-pipeline-overview.md#参考音色相似度)。

## 先用三条测试音频验证安装

在仓库根目录执行。以下命令适用于 Bash，需要 Python 3.11、FFmpeg 和 ffprobe。测试数据是本地生成的纯音与静音，不需要 GPU、模型权重或密钥。

```bash
python3 -m venv pipeline/.venv
PY=pipeline/.venv/bin/python
"$PY" -m pip install -r pipeline/requirements/offline.txt

B=work/english/Demo/run01
"$PY" -m pipeline.examples.make_demo --out data/english/Demo
"$PY" -m pipeline.src.stages.s0_build_manifest \
  --source data/english/Demo/manifest.csv --dataset-name Demo --language en \
  --out "$B/s0_manifest"

"$PY" run.py screen --config data/english/Demo/demo.json --batch "$B" --to s1 --preflight
"$PY" run.py screen --config data/english/Demo/demo.json --batch "$B" --to s1
```

打开 `work/english/Demo/run01/s1_basic/summary.json`。预期读取 3 条，通过 1 条，采样率过低和静音各淘汰 1 条。原样重跑最后一条命令应显示待处理 0 条。这个演练只验证 S0 和 S1。`run.py screen` 与 `-m pipeline.src.runner` 接受相同的筛选参数。

## 换成自己的语料

1. 参照[环境与模型表](docs/03-architecture-and-ops.md)准备要跑的阶段。把本机解释器、模型路径写在 `pipeline/configs/local.yaml`。
2. 一批只放一个数据集和一种语言。先核查原文是否可信、说话人编号能否跨录音复用，再选 [S6 与 S10 策略](docs/04-new-dataset.md#选择原文与身份策略)。
3. 先运行 `--check-input`，再对计划执行的区间做 `--preflight`。用小批验证后再扩大范围。`--dry-run` 只打印命令。
4. 确认 REF 数量和音频可外发后，按[分段执行说明](docs/04-new-dataset.md#分段运行与验收)继续。最后一步 `--to export` 会自动再执行一次 `--verify-only`。

## 本地查看与验证

```bash
"$PY" -m dashboard.server --host 127.0.0.1 --port 8890
# 另开一个终端，在仓库根目录执行离线测试
pipeline/.venv/bin/python -X utf8 -m unittest discover -s tests -v
```

打开 [本地看板](http://127.0.0.1:8890)。默认仅展示批次统计，空仓库也可以启动。离线测试使用真实 FFmpeg、合成 PCM 和可控的模型输出，MiniMax 请求在进程内替换为测试函数。

| 文档 | 用途 |
| --- | --- |
| [音色查重与入库](docs/05-voice-dedup.md) | 路径配置、声纹缓存、候选复核、增量入库与迁移 |
| [新数据集接入](docs/04-new-dataset.md) | 清单字段、配置选择、续跑、验收和常见错误 |
| [筛选规范](docs/01-pipeline-overview.md) | S0 到 S12、REF 的判断标准与各语种阈值 |
| [有原文模板](pipeline/examples/new_dataset.yaml) · [无可靠原文模板](pipeline/examples/unlabelled.yaml) | 根据原文可靠性和说话人标签配置筛选 |
| [环境与运维](docs/03-architecture-and-ops.md) | Python 环境、权重文件、看板与静态导出 |
| [流水线入口](pipeline/README.md) | 代码和配置索引 |

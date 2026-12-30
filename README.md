# Voice Bank Expand

从语音数据集中筛出可用于音色评测的完整片段，按说话人组装参考 WAV，经过可懂度、音色还原度与稳定性评测及听感标注后交付音色清单、转写与音频。

## 直接用音频路径查重、入库

已有参考音频时可跳过 S0–S12。支持递归目录、单个音频、CSV、TXT 和 JSONL。默认 CPU 运行，只比较新音色与已有库。详见[音色查重和入库指南](docs/05-voice-dedup.md)。

```bash
# Linux，Python 3.10–3.12，FFmpeg，venv 或 uv
bash scripts/setup.sh dedup
source .venv-dedup/bin/activate
python run.py models download

# 在 configs/local.yaml 中填写 paths.new_voices
python run.py check
python run.py index --side new

# 拿到对方音频后填写 paths.existing_voices
python run.py dedup
python run.py dashboard
```

默认先出报告，不修改原库。声纹索引持久化，更新时按音频内容增量提取。未校准时，用报告目录里的 `review.csv` 填写人工决定，再运行 `python run.py import --approvals <复核表路径>`。首次创建空库的选项和自动导入规则见指南。

## 从原始语料筛选音色

![多语种音色筛选主流程](docs/assets/pipeline-flow.svg)

**接自己的数据请从[新数据集接入指南](docs/04-new-dataset.md)开始。** 支持 CSV、TSV、JSONL 和带 `audio.bytes` 的 Parquet 定位清单。已有 [CSV 示例](pipeline/examples/manifest.csv) 和 [YAML 模板](pipeline/examples/new_dataset.yaml)。

默认执行到本地 REF 时长验收。只有显式运行 `s11_minimax` 并指定 `--allow-minimax-upload` 才会上传通过的参考音频并调用可能计费的克隆和合成。请先核实数据使用和声音克隆授权。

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

"$PY" -m pipeline.src.runner --config data/english/Demo/demo.json --batch "$B" --to s1 --preflight
"$PY" -m pipeline.src.runner --config data/english/Demo/demo.json --batch "$B" --to s1
```

打开 `work/english/Demo/run01/s1_basic/summary.json`。预期读取 3 条，通过 1 条，采样率过低和静音各淘汰 1 条。原样重跑最后一条命令应显示待处理 0 条。重新生成输入请使用新的数据和批次目录。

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
| [新数据集接入](docs/04-new-dataset.md) | 清单字段、配置选择、续跑、验收和常见错误 |
| [筛选规范](docs/01-pipeline-overview.md) | S0 到 S12、REF 的判断标准与各语种阈值 |
| [数据集配置](pipeline/configs/datasets) | 按语料选择和覆盖筛选参数 |
| [环境与运维](docs/03-architecture-and-ops.md) | Python 环境、权重文件、看板与静态导出 |
| [流水线入口](pipeline/README.md) | 代码和配置索引 |

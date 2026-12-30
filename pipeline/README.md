# 音色筛选流水线

所有模块从仓库根目录运行。先按[安装演练](../README.md)验证 FFmpeg 和 S1，再用[新数据集接入指南](../docs/04-new-dataset.md)准备清单、选择分组与 ASR 策略，最后分段验收。

`python run.py screen` 等价于 `python -m pipeline.src.runner`。只需比较两批参考音频时，使用[独立查重入口](../docs/05-voice-dedup.md)，无需创建筛选批次。

| 位置 | 作用 |
| --- | --- |
| [examples](examples) | CSV、YAML 模板和纯音样例生成器 |
| [configs/default.yaml](configs/default.yaml) | 通用标准及 8 个语种的差异 |
| [configs/local.yaml.example](configs/local.yaml.example) | 本机解释器和模型目录模板 |
| [有原文](examples/new_dataset.yaml) · [无可靠原文](examples/unlabelled.yaml) | 自定义数据集配置示例，复制到本地后校准 |
| [configs/export.example.json](configs/export.example.json) | 本地数据集简称与可选的已有音色清单 |
| [src/runner.py](src/runner.py) | 生成命令、预检并顺序执行 |
| [src/preflight.py](src/preflight.py) · [src/batch.py](src/batch.py) | 输入及环境验证、批次配置与状态 |
| [src/shared](src/shared) | 路径、读写、清单字段、并发锁、断点与音色编号 |
| [src/stages](src/stages) | S0–S12、REF 和导出实现 |
| [resources](resources) | 评测文本、语种阈值和数据集简称 |
| [requirements](requirements) | 分环境安装清单，详见[运维指南](../docs/03-architecture-and-ops.md) |

## 执行顺序

S0 单独生成 `s0_manifest/manifest.jsonl`。runner 默认执行如下本地区间。

```text
s1 → s2 → s3 → s4 → s5 → s6 → s7 → s8 → s9 → s10 → s11_prepare → ref
```

确认授权并显式开启上传后，可继续运行以下区间。

```text
s11_minimax → s11_score → s11_sim → s11_gate → s12 → export
```

`--from` 和 `--to` 都包含指定阶段。已有本批次的合成凭据时，使用 `--from s11_score --to s11_gate` 重算本地评分。`s11_sim` 对每个音色计算 50 个相对 REF 的余弦相似度，`s11_gate` 复核音频和分数，并按配置判定。已有旧版结果可执行[只读回测](../docs/04-new-dataset.md#历史音频只读回测)。导出会自动复核。批次目录中保留每个阶段的清单与摘要，最近一次执行状态写入 `pipeline_status.json`。

```bash
python3 -m pipeline.src.runner --help
python3 -m pipeline.src.runner --config pipeline/examples/new_dataset.yaml --show-config
python3 -m pipeline.src.runner --config pipeline/examples/new_dataset.yaml \
  --batch work/english/MySpeech/pilot01 --to export --gpu 0 --dry-run
```

完整筛选标准见[流程规范](../docs/01-pipeline-overview.md)。可用 `--show-config` 核对当前数据集最终生效的参数。

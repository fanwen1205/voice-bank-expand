# `pipeline/` — 音色筛选流水线包说明

🎯 存放统一配置驱动的多语种音色筛选核心代码（S0–S12 + REF）、配置文件、依赖清单与评测资源。进度看板位于根目录 [`dashboard/`](../dashboard/)。

- 筛选主流程规范：[docs/01-pipeline-overview.md](../docs/01-pipeline-overview.md)
- 各数据集调整参考：[docs/02-dataset-adjustments.md](../docs/02-dataset-adjustments.md)
- 代码地图、环境与运维：[docs/03-architecture-and-ops.md](../docs/03-architecture-and-ops.md)

---

### 目录结构

| 子目录 | 用途 |
| :--- | :--- |
| `configs/` | `default.yaml`（通用与 8 语种默认标准）、`local.yaml.example`（本机路径模板）、`datasets/*.yaml`（数据集覆盖示例） |
| `src/runner.py` | 统一配置驱动流水线入口（`--show-config` / `--dry-run` / `--from` / `--to`） |
| `src/shared/` | 公共底层工具（`common.py`、`voice_ids.py`） |
| `src/stages/` | 统一核心阶段模块（S0–S12 + REF） |
| `resources/` | 8 语种 50 句评测文本（`evaluation/texts/`）、语种阈值、简称配置与看板规则源 |
| `requirements/` | 各隔离 Python 环境的依赖清单 |

---

### 快速使用

```bash
# 1. 复制并按本机环境修改路径配置
cp pipeline/configs/local.yaml.example pipeline/configs/local.yaml

# 2. 演练整条流水线（不实际执行）
python3 -B -m pipeline.src.runner --config pipeline/configs/datasets/ja_jvs.yaml \
  --batch work/japanese/JVS/my_run --from s1 --to s12 --gpu 0 --dry-run

# 3. 启动本地只读看板
python3 -B -m dashboard.server --host 127.0.0.1 --port 8890
```

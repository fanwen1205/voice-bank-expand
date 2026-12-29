# Voice Bank Expand — 多语种音色筛选流水线

统一配置驱动的多语种音色筛选框架（S0–S12 + REF）：按语种和数据集配置参数，自动完成音频质检、人声切分、ASR 文本一致、边界与语速筛选、声纹核验、参考音频组装与响度对齐、MiniMax 50 句克隆评测及 Qwen3-Omni 听感标注。

![多语种音色筛选主流程](docs/assets/pipeline-flow.svg)

---

### 快速开始（克隆仓库后直接开跑）

1. **准备环境与本地模型**：按 [docs/03-architecture-and-ops.md](docs/03-architecture-and-ops.md) 创建 Python 虚拟环境，将模型权重放入 `model/`。
2. **配置本机路径与密钥**：复制两份模板（均已加入 `.gitignore`，不会提交）：
   ```bash
   cp pipeline/configs/local.yaml.example pipeline/configs/local.yaml
   cp .env.example .env && chmod 600 .env   # 填入 MINIMAX_API_KEY
   ```
3. **准备待筛选数据集**：下载语料放入 `data/<语种>/<数据集>/`，使用 `s0_build_manifest.py` 或自定义脚本生成标准 `work/<语种>/<数据集>/s0_manifest/manifest.jsonl`。
4. **演练与运行整条流水线**：
   ```bash
   # 先 --dry-run 检查生效参数与命令
   python3 -B -m pipeline.src.runner --language ja \
     --batch work/japanese/MyDataset --from s1 --to s12 --gpu 0 --dry-run

   # 确认无误后去掉 --dry-run 正式执行（如需微调阈值，加 --config pipeline/configs/datasets/<你的配置>.yaml）
   python3 -B -m pipeline.src.runner --language ja \
     --batch work/japanese/MyDataset --from s1 --to s12 --gpu 0
   ```

---

### 文档导航

| 文档 | 内容 |
| :--- | :--- |
| [docs/01-pipeline-overview.md](docs/01-pipeline-overview.md) | **筛选主流程规范（S0–S12 + REF）**：各步骤标准与多语种共同要求 |
| [docs/02-dataset-adjustments.md](docs/02-dataset-adjustments.md) | **各数据集调整参考**：历史语料的参数差异与调参经验 |
| [docs/03-architecture-and-ops.md](docs/03-architecture-and-ops.md) | **代码架构、环境配置与看板运维**：模块结构、venv 清单、模型目录与启动命令 |
| [docs/reports/2026-annual-report.md](docs/reports/2026-annual-report.md) | 2026 年度工作汇报 |

---

### 目录结构

| 目录 | 说明 |
| :--- | :--- |
| `pipeline/configs/` | `default.yaml`（通用与 8 语种默认标准）、`local.yaml.example`（本机路径模板）、`datasets/*.yaml`（数据集覆盖示例） |
| `pipeline/src/` | `runner.py`（总入口）、`shared/`（公共工具）、`stages/`（S0–S12 + REF 核心模块） |
| `pipeline/resources/` | 8 语种 50 句评测文本（`evaluation/texts/`）、语种阈值、简称映射与看板规则源 |
| `pipeline/requirements/` | 各隔离 venv 依赖清单 |
| `dashboard/` | 独立只读进度看板与音频试听 Web 服务 |
| `data/` · `model/` · `work/` | 原始语料、本地模型权重与运行产物（均不入 Git） |

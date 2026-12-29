# 03 · 代码架构、环境配置与运维指南

🎯 本仓库面向多机复现与新数据集接入设计：根目录 `dashboard/` 为独立只读看板，`pipeline/` 专注筛选流水线（统一配置驱动入口 `runner.py` + `configs/`、标准核心 `stages/`、公共底层 `shared/`）。

---

### 1. 仓库代码结构

```text
dashboard/                         # 独立只读进度看板后端、音频流与前端 web/
pipeline/
├── configs/
│   ├── default.yaml               # 通用默认标准 + 8 语种共同规则（对应 01-pipeline-overview.md）
│   ├── local.yaml.example         # 本机 venv 路径配置模板（复制为 local.yaml 使用，不入 Git）
│   └── datasets/                  # 数据集覆盖示例（每份 6–15 行，仅写偏离默认的参数）
│       ├── en_libritts.yaml
│       ├── ja_common_voice.yaml
│       ├── ja_jvs.yaml
│       ├── es_openslr.yaml
│       └── es_yodas3.yaml
├── requirements/                  # 各隔离 Python 环境的依赖清单
├── resources/
│   ├── evaluation/texts/          # 8 语种 50 句正式克隆评测文本（en/ja/es/ko/pt/id/vi/th.txt）
│   ├── dashboard/                 # 看板规则源 stage_rules.md 与配额表
│   ├── dataset-abbreviations.json # 交付编号数据集简称映射
│   └── final-asr-thresholds.json  # 各语种整音色 ASR 上限配置
└── src/
    ├── runner.py                  # 统一配置驱动流水线入口（纯标准库 + PyYAML）
    ├── shared/                    # 公共工具（common.py、voice_ids.py，零向外依赖）
    └── stages/                    # S0–S12 + REF 统一核心阶段（只依赖 shared/）
```

---

### 2. 配置驱动运行方式

配置按 `default.yaml` → `languages.<lang>` → `local.yaml`（若存在）→ `--config <dataset.yaml>` 四层自动合并：

```bash
# 1. 首次部署：复制本机路径与密钥模板并填写（两者均不入 Git）
cp pipeline/configs/local.yaml.example pipeline/configs/local.yaml
cp .env.example .env && chmod 600 .env

# 2. 查看合并后的生效配置
python3 -B -m pipeline.src.runner --config pipeline/configs/datasets/ja_jvs.yaml --show-config

# 3. 演练打印各阶段命令与环境变量（不实际执行）
python3 -B -m pipeline.src.runner --config pipeline/configs/datasets/es_openslr.yaml \
  --batch work/spanish/OpenSLR/my_run --from s1 --to s12 --gpu 0 --dry-run

# 4. 正式执行指定阶段区间（runner 自动加载 .env 与 local.yaml）
python3 -B -m pipeline.src.runner --language ko \
  --batch work/korean/MyDataset --from s1 --to s12 --gpu 0
```

---

### 3. 核心阶段源码索引（`pipeline/src/stages/`）

| 阶段 | 核心模块 | 说明 |
| :--- | :--- | :--- |
| 公共层 | [shared/common.py](../pipeline/src/shared/common.py) · [shared/voice_ids.py](../pipeline/src/shared/voice_ids.py) | 路径映射、`sha256`、`store_json`、`decode_pcm`、JSONL、`ffprobe/ffmpeg`、编号生成 |
| S0 接入 | [stages/s0_build_manifest.py](../pipeline/src/stages/s0_build_manifest.py) | 通用清单构建（LibriTTS / VCTK / Genshin / CML-TTS）；新语料按同格式输出 `manifest.jsonl` 即可 |
| S1–S4 | [stages/s1_basic_check.py](../pipeline/src/stages/s1_basic_check.py) · [s2_vad.py](../pipeline/src/stages/s2_vad.py) · [s3_yamnet.py](../pipeline/src/stages/s3_yamnet.py) · [s4_dnsmos.py](../pipeline/src/stages/s4_dnsmos.py) | 规格、VAD、YAMNet、DNSMOS（CPU/CUDA） |
| S5–S9 | [stages/s5_diarize.py](../pipeline/src/stages/s5_diarize.py) · [s6_asr.py](../pipeline/src/stages/s6_asr.py) · [s6_dual_asr.py](../pipeline/src/stages/s6_dual_asr.py) · [s6_asr_parallel.py](../pipeline/src/stages/s6_asr_parallel.py) · [s7_boundaries.py](../pipeline/src/stages/s7_boundaries.py) · [s8_speech_rate.py](../pipeline/src/stages/s8_speech_rate.py) · [s9_text_dedup.py](../pipeline/src/stages/s9_text_dedup.py) | 单人检测、原文 ASR、通用双识别 ASR、对齐边界、语速、去重 |
| S10 / REF | [stages/s10_speaker_consistency.py](../pipeline/src/stages/s10_speaker_consistency.py) · [s10_calibrate_threshold.py](../pipeline/src/stages/s10_calibrate_threshold.py) · [reference_loudness.py](../pipeline/src/stages/reference_loudness.py) · [reference_duration_filter.py](../pipeline/src/stages/reference_duration_filter.py) | 声纹核验与阈值校准、EBU R128 逐段响度对齐、采样数时长验收 |
| S11 / S12 | [stages/s11_clone_intelligibility.py](../pipeline/src/stages/s11_clone_intelligibility.py) · [s11_minimax.py](../pipeline/src/stages/s11_minimax.py) · [final_asr_gate.py](../pipeline/src/stages/final_asr_gate.py) · [s12_qwen_omni.py](../pipeline/src/stages/s12_qwen_omni.py) · [export_final.py](../pipeline/src/stages/export_final.py) | 评测计划组装、全语种 MiniMax `speech-2.8-hd` 克隆、整音色判定、Qwen3-Omni 标注与导出 |
| 实时看板 | [dashboard/server.py](../dashboard/server.py) · [dashboard/snapshot.py](../dashboard/snapshot.py) | 根目录独立只读服务、快照聚合与音频流 |

---

### 4. 环境依赖与所需模型权重

系统基础依赖：`ffmpeg`、`ffprobe`、`python3`（含 `pyyaml`）。因 YAMNet 要求 `numpy < 2`、Pyannote 要求 `numpy >= 2.2`，各阶段通过隔离 venv 运行并在 `pipeline/configs/local.yaml` 中登记路径：

| 阶段 | 依赖清单 / 环境要求 | 本地模型目录（`model/`） |
| :--- | :--- | :--- |
| S0–S2、S9、REF、门禁 | 基础 venv（`numpy`、`pyarrow`、`silero-vad`、`torch`、`onnxruntime`） | Silero VAD |
| S3 YAMNet | `pipeline/requirements/yamnet.txt`（`numpy < 2`） | `model/yamnet/` |
| S4 DNSMOS | `pipeline/requirements/dnsmos-gpu.txt`（GPU 需匹配 CUDA 12 / cuDNN 9） | `model/dnsmos/` |
| S5 Pyannote | `pipeline/requirements/pyannote.txt`（`numpy >= 2.2`） | `model/pyannote-community-1/` |
| S6 / S7 / S11 ASR / S12 | ASR venv（`qwen-asr`、`jiwer`、`transformers`、`torch`） | `model/Qwen3-ASR-1.7B/` · `model/faster-whisper-large-v3/` · `model/Qwen3-ForcedAligner-0.6B/` · `model/Qwen3-Omni-30B-A3B-Instruct/` |
| S8 语速 | 日语：`pipeline/requirements/japanese-rate.txt`；西语：`espeak-ng` | `pyopenjtalk-plus` / `libespeak-ng.so` |
| S10 声纹 | `pipeline/requirements/spk_constraints.txt` + WeSpeaker | `model/wespeaker_simamresnet100_ft/` |
| S11 克隆 | 含 `requests` 的 Python 环境 + 环境变量 `MINIMAX_API_KEY` | MiniMax API (`speech-2.8-hd`) |

---

### 5. 本地看板启动

```bash
# 启动本地只读进度看板（默认监听 127.0.0.1:8890）
python3 -B -m dashboard.server --host 127.0.0.1 --port 8890

# 健康检查
curl -sS http://127.0.0.1:8890/api/snapshot | python3 -c 'import sys,json; d=json.load(sys.stdin); print("OK", d["generated_at"], "rules:", len(d["pipeline_rules"]))'
```

> ⚠️ 看板的阶段规则文本由 [dashboard/snapshot.py](../dashboard/snapshot.py) 解析 [stage_rules.md](../pipeline/resources/dashboard/stage_rules.md) 中的 `## 3.1`–`## 3.12` 与 `### 参考音频组装与时长筛选` 标题生成。

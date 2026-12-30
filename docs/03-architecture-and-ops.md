# 代码架构、环境与运维

[接入指南](04-new-dataset.md)提供从 CSV 到交付的分段命令。本页说明怎样准备解释器、权重和运行目录。用户数据、模型、密钥和结果都在 Git 版本库之外管理。

只需对已有音频查重时，请按[查重安装说明](05-voice-dedup.md#安装)建立 `.venv-dedup`。它有单独的 [YAML 模板](../configs/local.example.yaml)，不需要下表中的 ASR、对齐器或听感标注模型。

## 配置与目录

推荐从仓库根目录运行 Python 3.11。下面的完整环境示例使用 Linux 和 Bash。Windows 上可用 `python -X utf8` 并将解释器换成 `Scripts/python.exe`。实际 GPU 环境仍需按目标主机验证。

```bash
python3 -m venv pipeline/.venv
PY=pipeline/.venv/bin/python
"$PY" -m pip install -r pipeline/requirements/basic.txt
test -e pipeline/configs/local.yaml || cp pipeline/configs/local.yaml.example pipeline/configs/local.yaml
"$PY" -m pipeline.src.runner --config pipeline/examples/new_dataset.yaml --show-config
```

本机已有配置时保留原文件。配置优先级由低至高为 [default.yaml](../pipeline/configs/default.yaml)、其中的 `languages.<lang>`、本机 `local.yaml`、最后是 `--config` 指定的数据集配置。相对的模型、解释器、评测文本、校准报告和批次路径以仓库根目录为基准。输入表中的相对音频路径以表所在目录为基准。

- [local.yaml.example](../pipeline/configs/local.yaml.example) 中的 `envs` 指向 **Python 可执行文件**。不同项可以指向同一个兼容环境。
- `models` 默认为仓库内的 `model/`。可以在本机文件中改成绝对路径。S4 必须指向 ONNX 文件，其余项指向各自的模型目录。
- `data/` 存输入，`work/<语种目录>/<数据集>/<批次>/` 存清单、断点与过程文件，`final/<语种目录>/<数据集>/` 存正式交付。数据集名和批次名会显示在本地看板上。
- 按需创建根目录 `.env` 并限制权限。仅 MiniMax 生成客户端会读取其中的 `MINIMAX_API_KEY`，外部环境变量优先。其他环境变量直接在启动进程前设置。不要把密钥写入 YAML 或资料清单。

## 分环境安装

FFmpeg 和 ffprobe 需要在 PATH 中，REF 依赖 `loudnorm`、`alimiter` 和重采样。各依赖清单放在 [pipeline/requirements](../pipeline/requirements)。它们按模块列出，未提供跨平台 GPU 锁定环境。先根据机器选择匹配的 PyTorch、torchaudio、CUDA 和 DNSMOS 所需的 ONNX Runtime，再安装对应的清单。

| 解释器键 | 所用步骤与清单 | 本地依赖和主要文件 |
| --- | --- | --- |
| 启动 runner 的 Python | 仅检查配置需要 PyYAML。测试和 S1 可用 `offline.txt` | Parquet 的 S0 和 runner 都要能导入 PyArrow |
| `basic` | S1、S2、S4 CPU、S9、准备、REF、最终门槛。用 `basic.txt` | Silero VAD 使用包内 ONNX 模型 |
| `yamnet` | S3，`yamnet.txt` | `model/yamnet/saved_model.pb`、variables、assets 和类别表。与 Pyannote 分开安装 |
| `dnsmos_gpu` | S4 CUDA，`dnsmos-gpu.txt` | `model/dnsmos/sig_bak_ovr.onnx`，确认 CUDAExecutionProvider 可用 |
| `pyannote` | S5，`pyannote.txt` | `model/pyannote-community-1/config.yaml` 和其引用的已授权权重 |
| `asr` | S6、S7 和 S11 独立识别，`asr.txt` | `Qwen3-ASR-1.7B`、`Qwen3-ForcedAligner-0.6B` 的配置和 safetensors。双识别还需 `faster-whisper-large-v3/model.bin`、分词器与配置 |
| `ja_rate` | S8 日语，`japanese-rate.txt` | pyopenjtalk-plus 与 Sudachi 字典，先在目标机确认本地词典可用 |
| `f5` | 沿用现有键名。用于 S8 英语/西语及 S11 MiniMax 客户端，默认与 basic 共用 | 西语还要可用的 eSpeak NG 动态库和西语语音。系统安装时 `xvoice_root` 留空。MiniMax 客户端使用 requests |
| `speaker` | S10、S11 SIM，`speaker.txt`（含 Silero VAD） | `model/wespeaker_simamresnet100_ft/config.yaml` 和 `avg_model.pt`。模型推理代码随仓库提供 |
| `omni` | S12，`omni.txt` | `model/Qwen3-Omni-30B-A3B-Instruct/` 的配置、分词器、特征提取器、`chat_template.json` 和完整 safetensors 权重 |
| `export` | 导出与复核，默认与 basic 共用 | 需要读取本批次的 REF、S11、S12 全部验收文件和正式输出目录 |

以下为按需创建隔离环境的示例。可以只安装准备执行的部分。

```bash
python3 -m venv pipeline/.venv_yamnet
pipeline/.venv_yamnet/bin/python -m pip install -r pipeline/requirements/yamnet.txt

python3 -m venv pipeline/.venv_asr
pipeline/.venv_asr/bin/python -m pip install -r pipeline/requirements/asr.txt
```

S10、S11 和独立查重共用仓库内的 WeSpeaker 推理代码。按 speaker.txt 安装后可执行导入测试。S12 也应在下载大模型前先确认组件存在。

```bash
pipeline/.venv_speaker/bin/python -c 'from pipeline.src.shared.wespeaker.samresnet import SimAM_ResNet100_ASP'
pipeline/.venv_omni/bin/python -c 'from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerForConditionalGeneration'
```

`--gpu 0` 选择物理卡，子进程通常使用 `cuda:0`。S12 要求一张明确可见的 GPU。模型文件由使用者按许可准备，runner 设置 `HF_HUB_OFFLINE=1`。仅安装 Python 包不能替代下载和校验权重。

### S12 推理环境

部分 PyTorch 版本会在首次矩阵运算时调用 Triton 编译内核。如果日志出现 `fatal error: Python.h: No such file or directory`，先检查启动环境中的 `TORCH_DISABLE_NATIVE_JIT`。S12 推理入口默认设为 `1`，与 S6、S7 一致，保留用户显式设置的值。需要启用原生 JIT 时，先为所用解释器准备匹配的 Python 开发头文件和编译环境，再对该进程设置 `TORCH_DISABLE_NATIVE_JIT=0`。

如果 `s11_gate` 已通过，修复环境后可单独续跑 S12 和导出。下面沿用[接入指南](04-new-dataset.md#分段运行与验收)定义的变量，`GPU` 设为本次可用的物理卡号。

```bash
TORCH_DISABLE_NATIVE_JIT=1 "$PY" run.py screen --config "$CFG" --batch "$B" \
  --from s12 --to export --gpu "$GPU"
```

## 源码索引

| 阶段 | 核心模块 | 说明 |
| :--- | :--- | :--- |
| 公共层 | [shared/common.py](../pipeline/src/shared/common.py) · [shared/voice_ids.py](../pipeline/src/shared/voice_ids.py) | 路径映射、`sha256`、`store_json`、`decode_pcm`、JSONL、`ffprobe/ffmpeg`、编号生成 |
| S0 接入 | [stages/s0_build_manifest.py](../pipeline/src/stages/s0_build_manifest.py) | 内置扫描器及 CSV、TSV、JSONL 导入 |
| S1–S4 | [stages/s1_basic_check.py](../pipeline/src/stages/s1_basic_check.py) · [s2_vad.py](../pipeline/src/stages/s2_vad.py) · [s3_yamnet.py](../pipeline/src/stages/s3_yamnet.py) · [s4_dnsmos.py](../pipeline/src/stages/s4_dnsmos.py) | 规格、VAD、YAMNet、DNSMOS（CPU/CUDA） |
| S5–S9 | [stages/s5_diarize.py](../pipeline/src/stages/s5_diarize.py) · [s6_asr.py](../pipeline/src/stages/s6_asr.py) · [s6_dual_asr.py](../pipeline/src/stages/s6_dual_asr.py) · [s6_asr_parallel.py](../pipeline/src/stages/s6_asr_parallel.py) · [s7_boundaries.py](../pipeline/src/stages/s7_boundaries.py) · [s8_speech_rate.py](../pipeline/src/stages/s8_speech_rate.py) · [s9_text_dedup.py](../pipeline/src/stages/s9_text_dedup.py) | 单人检测、原文 ASR、通用双识别 ASR、对齐边界、语速、去重 |
| S10 / REF | [stages/s10_speaker_consistency.py](../pipeline/src/stages/s10_speaker_consistency.py) · [s10_label_calibration.py](../pipeline/src/stages/s10_label_calibration.py) · [s10_calibrate_threshold.py](../pipeline/src/stages/s10_calibrate_threshold.py) · [reference_loudness.py](../pipeline/src/stages/reference_loudness.py) · [reference_duration_filter.py](../pipeline/src/stages/reference_duration_filter.py) | 声纹核验与阈值校准、EBU R128 逐段响度对齐、采样数时长验收 |
| S11 / S12 | [stages/s11_clone_intelligibility.py](../pipeline/src/stages/s11_clone_intelligibility.py) · [s11_minimax.py](../pipeline/src/stages/s11_minimax.py) · [s11_similarity.py](../pipeline/src/stages/s11_similarity.py) · [final_asr_gate.py](../pipeline/src/stages/final_asr_gate.py) · [s12_qwen_omni.py](../pipeline/src/stages/s12_qwen_omni.py) · [export_final.py](../pipeline/src/stages/export_final.py) | 评测计划组装、全语种 MiniMax `speech-2.8-hd` 克隆、整音色判定、Qwen3-Omni 标注与导出 |
| 实时看板 | [dashboard/server.py](../dashboard/server.py) · [dashboard/snapshot.py](../dashboard/snapshot.py) | 根目录独立只读服务和快照聚合 |
| 独立查重与归档 | [run.py](../run.py) · [voice_dedup](../voice_dedup) · [voice_bank/store.py](../voice_bank/store.py) | 音频扫描、声纹索引、检索、复核和追加归档 |
| 共享声纹模块 | [shared/speaker.py](../pipeline/src/shared/speaker.py) · [WeSpeaker 来源及许可](../pipeline/src/shared/wespeaker/README.md) | S10、S11 SIM 和查重共用声纹模型，各自的分窗和判断规则见对应指南 |

---

## 运行状态与看板

```bash
"$PY" -m dashboard.server --host 127.0.0.1 --port 8890
# 以下命令在另一个终端从仓库根目录执行
curl -fsS http://127.0.0.1:8890/api/snapshot | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["generated_at"], len(d["languages"]))'
```

默认使用[批次看板](../dashboard/portable.py)。服务会发现 `work/` 下的 S0 汇总以及新版 runner 批次，首页只提供汇总，空目录也能启动。所有路径、原文、密钥和音频均不应出现在汇总中。只在可信本地环境使用。页面显示上次写入的阶段状态，不能代替进程监控。

需要静态快照时，选用独立目录并通过本地 HTTP 服务器打开。导出时请勿与包含旧数据的站点共用目录。

```bash
"$PY" -m dashboard.snapshot --export pipeline/dashboard_site/current
"$PY" -m http.server 8891 --bind 127.0.0.1 --directory pipeline/dashboard_site/current
```

已按旧目录布局保存批次的工作区可以设置 `VOICE_BANK_LEGACY_DASHBOARD=1` 启用兼容模式。该模式需要本地批次文件，展示的规则来自[筛选规范](01-pipeline-overview.md)。如需按年龄和性别统计配额，可在本地提供 `work/voice_targets.json`。新数据集直接使用默认模式。

## 验证边界

```bash
"$PY" -X utf8 -m unittest discover -s tests -v
```

测试会在独立临时目录生成 WAV 与 Parquet，使用真实 ffprobe、FFmpeg 和回环 HTTP 服务。模型输出、外部合成请求和 GPU 依赖用测试替身代替。上线前还需通过目标机预检，使用已授权小批次核查实际识别、对齐、音质、声纹误并率和听感标签，并核对外发成本。

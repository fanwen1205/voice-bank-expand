# 新数据集接入指南

这里以英文数据集 `MySpeech` 为例，示范从本地录音到最终交付的全流程。建议先用几十条能覆盖常见异常的录音跑一轮，其中至少包含一位有足够多不同句子、合计有效时长超过一分钟的说话人。请在仓库根目录使用 Bash 执行命令。Windows 可用同一套 Python 模块入口和虚拟环境中的 `Scripts/python.exe`。

## 建立一份清单

按[示例 CSV](../pipeline/examples/manifest.csv)准备 `data/english/MySpeech/manifest.csv`，音频放在同级 `clips/` 下。每行对应一份可独立解码的音频。CSV 和 TSV 带表头，JSONL 每行一个对象，统一使用 UTF-8。文件名中的逗号或带换行的文本请按 CSV 规范加引号。

| 字段 | 如何填写 |
| --- | --- |
| `audio_path` | 必填。本地文件路径。相对路径默认从输入表所在目录解析，也可通过 `--audio-root` 指定基准目录。 |
| `audio_id` | 建议填写能长期稳定追溯到源记录的唯一字符串。缺失时按数据集、语种、原路径和 Parquet 行号生成。改文件名会影响自动 ID。 |
| `dataset`、`language` | 可以省略。若提供，必须与导入命令一致。 |
| `reference_text` | 与物理音频一一对应的完整原文。无可信原文时可留空。 |
| `text_source`、`reference_text_reliable` | 经过核实的原文可填写 `manual`、`human_verified`、`dataset`、`dataset_lab` 或 `dataset_normalized`。显式布尔值优先。CSV 仅用 `true` / `false`。自动字幕应留作不可信文本。 |
| `speaker_id`、`speaker_group_id` | 字符串或整数。已知同人分组 ID 优先。跨文件编号必须属于同一命名空间。不要用统一的占位 ID 表示未知身份。 |
| `speaker_scope` | 已确认跨录音唯一用 `global`，单文件内标签用 `local`，未知用 `unknown`。未声明时一般编号按全局处理，`SPEAKER_00`、`spk1` 等常见局部编号会保守处理。各文件都从 0 编号的情况务必标明 `local`。 |
| `source_audio_id` | 若多个物理切片来自同一原录音，填相同且能唯一标识该录音的 ID。省略时使用本行 `audio_id`。S2 另存 `s2_input_audio_id` 标识物理输入。 |
| `session_id`、`session_source` | 仅在有可靠场次时填写，如 `book-07` 和 `dataset_book`。使用 `session` 分组必须提供这两列。 |
| `parquet_row` | 可选。从 0 开始的全文件行号，`audio_path` 指向文件，音频字节须在 `audio.bytes`。S0、runner 和解码环境都需要 PyArrow。 |
| `extra` | 自定义元数据对象。CSV 中用 JSON 编码。原录音时间坐标或源 ID 可以存放在这里做追溯。 |

只有时间区间的原始标注需要先生成物理切片。通用导入会拒绝直接拿 `start_s` / `end_s`、旧 `voice_id`、`analysis_pcm_path` 或 `sN_*` 阶段结果当 S0 输入。同一音频路径不能作为两条独立记录重复导入，Parquet 按路径和行号区分。路径检查无法识别所有跨文件的重复内容。

```bash
PY=pipeline/.venv/bin/python
B=work/english/MySpeech/pilot01
CFG=data/english/MySpeech/pipeline.yaml
cp pipeline/examples/new_dataset.yaml "$CFG"
"$PY" -m pipeline.src.stages.s0_build_manifest \
  --source data/english/MySpeech/manifest.csv \
  --language en --dataset-name MySpeech --out "$B/s0_manifest"
```

`cp` 只在首次建立配置时执行。若使用内置的 LibriTTS、VCTK、Genshin 或 CML 扫描器，使用 `--datasets` 选择对应语料。LibriTTS 扫描器从数据集根目录读取 `SPEAKERS.txt`。缺少该文件时性别标为未知。使用 LibriTTS 专用声纹试跑工具时，请提供数据集自带的 `data/english/LibriTTS/SPEAKERS.txt` 或用 `--speakers` 指定其路径。空清单、跳读文件、重复 ID、同一物理位置重复出现或混合语种都需要先处理。自写扫描器请输出绝对路径，并保持源文件位置和内容稳定。

正式目录采用 `work/<英文语种全名>/<数据集名>/<批次名>/`。新数据集名请使用单层文件夹名。下列语种代码分别对应目录名。

| 代码 | 目录 | S7 可做强制对齐 | S8 默认规则 |
| --- | --- | --- | --- |
| en | english | 是 | 120–250 词/分钟 |
| ja | japanese | 是 | 6.5–8.5 拍/秒 |
| es | spanish | 是 | 110–200 词/分钟且 4.5–8.5 音节/秒 |
| pt | portuguese | 是 | 未定标，跳过 |
| ko | korean | 是 | 未定标，跳过 |
| id | indonesian | 否 | 未定标，跳过 |
| vi | vietnamese | 否 | 未定标，跳过 |
| th | thai | 否 | 未定标，跳过 |

## 选择原文与身份策略

在 `$CFG` 中修改 `stages` 下的字段。以数据实际含义为准，不要直接复制其他数据集的放宽标准。

| 数据情况 | 建议配置 | 结果如何解释 |
| --- | --- | --- |
| 人工核实的逐条原文 | `s6.mode: reference` | 独立 ASR 与原文比对。不可信或缺失的原文转入复核。 |
| 无原文、弱字幕、长录音自动切分 | `s6.mode: dual_asr` | 使用 Qwen3-ASR 与 faster-whisper 互检，REF 和导出沿用 Qwen 转写。多段切分时不把整篇原文分配给每一段。 |
| 两种文本质量并存 | 分批，或整批选 `dual_asr` | 不会自动逐条切换识别器。双识别一致仍可能共同识别错误，建议抽听。 |
| 说话人编号跨录音可信 | `s10.group_by: speaker` | 先在同一身份内去重，再核声纹。场次必须隔离时选择 `session`。 |
| 同一原录音里有多个未知说话人 | `s10.group_by: source` | 限定在同一原录音内分组，可得到多个说话人组。须正确填写 `source_audio_id`。 |
| 无身份的独立短片 | `s10.group_by: cluster` | 跨录音分组，阈值取基础阈值与 `cluster_threshold` 较高者。成组后再按 S9 规则去重。 |
| 仅部分有身份 | `s10.group_by: auto` | 有可靠标签的部分按身份处理。其余部分若有重复原录音 ID 则按原录音分组，否则按无标签片段聚类。 |

`s7.mode: strict` 要求实测通过。`override` 会保留边界实测并仅放行允许的边界问题。没有对应对齐器的语种先跑到 S6。若业务允许使用原切点，再在新批次明确设置 `s7.mode: passthrough`。关闭语速检查使用 `s8.enabled: false`。跳过的阶段在转交清单中保留 `sN_pass: null`、`sN_mode: skipped` 和跳过原因。不能把这些记录计入实测合格率。

S10 开始提取声纹前会估算片段间候选对和片段内分窗对，两项各受 `s10.max_pairs` 限制，默认各 100 万。未分组的 2,000 条短片会产生 1,999,000 个候选对。超限时先按可信身份或原录音分批，查验异常长的未切分录音。跨批次不会自动核对同一人，交付前需单独复核。

### 在正式筛选前校准声纹阈值

默认 0.70 是试跑起点。新录音环境、语种、切分长度或模型都可能改变异人分数分布。先抽听高分异人对与低分同人对，再评估时长、误并和漏选之间的取舍。将定标结果写入自己的数据集配置。无可靠原文的录音可从[双识别模板](../pipeline/examples/unlabelled.yaml)开始。

**从已核实的身份生成报告。** 小批先运行到 `s10`，复制 `$B/s10_consistency/speaker_labels_template.csv` 到新文件。按候选 `audio_id` 填写独立确认的全局 `speaker_id` 和 `verification_source`，例如经核实的数据集官方编号或人工交叉复核记录。删去未核实的行。不能把待验证的声纹聚类结果当作真值。

```bash
"$PY" -m pipeline.src.stages.s10_label_calibration \
  --stage "$B/s10_consistency" \
  --verified-labels data/english/MySpeech/verified_labels.csv \
  --out data/english/MySpeech/calibration-v1
```

此命令复用本次 S10 的分窗向量并检查摘要，不需要再次加载模型。至少需要 10 个已核实的不同身份，程序按身份稳定划分 80% 校准、20% 验证。校准集还须能组成至少 10,000 个不同的异人音频对。默认每集最多取 20,000 个异人对。查看 `calibration_report.json` 中的 `validation`。没有足够同人对时 `empirical_frr` 为 `null`。核实结果后在**新批次**把 `stages.s10.calibration` 设为 `data/english/MySpeech/calibration-v1/calibration_report.json`。保留报告、配对 CSV 和原核实记录。

**已有异人分数时。** 如有独立核实的异人对，按 `s10_consistency/calibration_pairs_template.csv` 准备分数。每行需要两条不同音频 ID、异人确认标记、核实来源、原始余弦分数、模型 SHA-256 和协议 ID。可从 S10 的 `run_config.json` 核对模型和协议。校准工具要求至少 10,000 个不重复的已确认异人对。不要直接把所有跨组比较当作已确认异人。

```bash
"$PY" -m pipeline.src.stages.s10_calibrate_threshold \
  --pairs data/english/MySpeech/confirmed_pairs.csv \
  --model-sha256 "$MODEL_SHA256" --max-far 0.001 \
  --out data/english/MySpeech/calibration.json
```

运行前将 `MODEL_SHA256` 设为上面记录的 `model_sha256` 值。设置 `stages.s10.calibration` 指向报告，并保留原始 CSV。报告优先于 `threshold`。校准集上的误通率不能保证新语料的实际误通率。

## 分段运行与验收

### 先检查配置和输入

```bash
"$PY" -m pipeline.src.runner --config "$CFG" --show-config
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" --check-input
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" --to export --gpu 0 --dry-run
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" --to ref --gpu 0 --preflight
```

`--check-input` 会统计 `trusted_text`、`needs_dual_asr`、`global_speaker` 和 `unlabelled_or_local` 等字段，未出现的计数视为 0。它核查清单和文件位置，完整音频解码在 S1 执行。S0 的原文覆盖率也不代表切分后仍保有相同覆盖率。

`--dry-run` 只显示计划。`--preflight` 检查所选阶段的解释器、模块、模型文件布局和系统工具。西语 S8 启用时还会试加载 eSpeak NG 西语语音。它允许在执行前检查后半段环境，不会替代上游验收，也不测试 GPU 能否加载权重、模型推理效果或远端账户权限。计划外发之前建议再检查一次 `--from s11_minimax --to export --gpu 0 --preflight`。

### 本地筛选到 REF

```bash
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" --to s2
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" --from s3 --to ref --gpu 0
```

也可一次从 S1 跑到默认终点 REF。查看 `pipeline_status.json` 中每步的数量和状态，复核 `summary.json`。S2 的汇总中可查看物理输入数、拆分源数、无通过候选的输入数和缺可信原文的通过条数。S1 的计数单位是物理输入，S2 之后通常是候选片段，REF 后是音色，评测句另计。

- S6 的 `passed.jsonl`、`rejected.jsonl`、`review.jsonl`、`errors.jsonl` 互斥。质量拒绝与执行错误应分别排查。
- S10 每个一致组至少有两个可用候选。只有单条、相互不一致或组内文本重复都可能使最终音色数明显减少。
- `s11_prepare` 先按组生成 WAV 和计划。参考时长默认最短 58 秒、目标 60 秒、最长 65 秒。整句策略可显式设 `stages.ref.max_seconds: null`，仍保留最短和目标限制。查看 `s11_clone_minimax/unassembled.jsonl` 排查未能组装的组。
- 先抽听 `s11_clone_minimax/references/` 并查看 `reference_duration/passed.jsonl`。后者是外发范围。不要只拿 `plan.json` 的音色总数计算费用。

**如果运行完成但 REF 为 0**，先沿 `pipeline_status.json` 查找数量明显减少的阶段。物理切片贴着语音边界时，S7 可能因 `source_tail_unavailable` 或 `source_head_unavailable` 淘汰整批录音。检查 `s7_boundaries/summary.json` 和 `review.jsonl`，回到原录音保留自然停顿，再用新批次筛选。若 S10 已有候选，核对 `unassembled.jsonl` 中的 `duration_s` 和 `candidate_ids`。总录音时长充足也可能因筛选损失或整句组合限制而无法达到 REF 要求。

### 单独授权克隆合成

按本批次的数据许可、对外传输和声音克隆授权决定是否继续。MiniMax 会收到 REF 音频、克隆请求及测试文本，可能产生费用。只做本地筛选可停在上一步。密钥通过环境变量 `MINIMAX_API_KEY` 或仓库根目录的 `.env` 提供，勿写入 YAML、命令行参数或提交记录。

下面示例允许整份 REF 通过清单最多包含 **1 个音色**。超过上限会在请求前停止，不会只取第一条。每个音色固定 50 个目标句，另有上传、克隆请求和可能的重试。该参数限制音色数量，无法限定实际账单。有关断点状态不明确的远端请求，应先核对服务记录，避免重复消费。

```bash
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" \
  --from s11_minimax --to s11_minimax --allow-minimax-upload --max-voices 1
```

### 本地评分、标注和交付

```bash
"$PY" -m pipeline.src.runner --config "$CFG" --batch "$B" \
  --from s11_score --to export --gpu 0

# 如需以后再独立复核
"$PY" -m pipeline.src.stages.export_final --batch "$B" --verify-only
```

从 `s11_score` 开始只运行本地步骤。以下路径相对于 `$B/s11_clone_minimax/`。

| 阶段 | 主要文件 | 验收方法 |
| --- | --- | --- |
| `s11_score` | `clips_results.jsonl`、`summary.json` | 核对生成回执和 WAV，每个音色应有 50 句有效 ASR 评分 |
| `s11_sim` | `similarity/clips.jsonl`、`similarity/voices.csv`、`similarity/summary.json` | 使用 S10 的模型和设备，检查 `complete`、`pending` 和 `scored_clips`，每个音色应有 50 个相似度 |
| `s11_gate` | `final_asr_voices.csv`、`final_asr_gate.json` | 查看整音色错误率、[SIM 统计](01-pipeline-overview.md#参考音色相似度)和 `decision` |

若新版批次已有完整的 `s11_score` 凭据，使用 `--from s11_sim --to s11_gate --gpu 0` 可只复算相似度与最终结论。重跑会使后续阶段的状态失效，交付前需再执行 `--from s12 --to export`。不要把独立历史回测的输出复制进正式批次。

S12 需要明确一张可用 GPU。听感标签是模型估计，不能作为真实年龄或身份认定。环境问题见 [S12 推理环境](03-architecture-and-ops.md#s12-推理环境)。

`export` 在 `final/english/MySpeech/` 下合并发布，并自动复核。每个语种、数据集使用四位序号，最多 9,999 个编号。多个批次共用输出目录，跨批去重需单独执行。

### 导出编号与迁移

内置扫描器使用[预设简称](../pipeline/resources/dataset-abbreviations.json)，其他数据集默认从名称生成稳定简称。需要自定义简称或沿用已有昵称时，将 [export.example.json](../pipeline/configs/export.example.json) 复制为 `pipeline/configs/export.local.json`。首次导出前配置好，迁移时连同 `work/` 中的编号映射和 `final/` 一起保留。

```json
{
  "dataset_abbreviations": {"MySpeech": "ms"},
  "prior_catalogs": ["../../data/existing/catalog.csv"]
}
```

- 简称只含小写字母和数字，不能重复。已有编号的数据集请沿用原简称，避免更换编号前缀。
- `prior_catalogs` 可留空。路径相对于这个 JSON 文件。已有 CSV 应包含 `语种` 和 `voice_id`，可选 `昵称` 和 `性别`。导出时只读取这些清单，用于避开已有昵称及补充性别信息。声纹查重需单独运行。
- 旧批次优先读取 S12 保存的 S11 目录。未记录目录且存在两套 S11 结果时，程序会停止，需先核对原始记录。新版批次按本批次配置及校验凭据执行。

要把交付结果送入独立查重流程，将 `configs/local.yaml` 的 `paths.new_voices` 设为 `../final/english/MySpeech/audio`。该目录可能包含同一数据集的多个批次。只查本批时，用 `audio_path` 清单限定范围。按[库内查重指南](05-voice-dedup.md)执行，正式导出目录保持只读。

### 断点与异常处理

- S1 到 S7 续跑时，已记录的执行错误会先归档到对应阶段的 `previous_errors.jsonl`，再尝试重算。已通过、质量拒绝和需要补标注的条目不会因为续跑重复推理。
- 同批恢复时保持清单、文件、配置和权重稳定，用 `--from` 指定第一个未完成阶段，并显式设置 `--to`。例如合成已完成后，只需要从 `s11_score` 继续。不要为了重算评分重复授权外发。
- 批次保存 `pipeline_config.json`、`pipeline_status.json` 和阶段产物。状态文件表示最近一次写入时的进度，强制终止后可能暂留 `running`。单批同时只运行一个 runner。重跑前面阶段会使后续状态失效，恢复时要按顺序补齐。
- 输入清单、配置或源文件发生变化后使用**新批次目录**，保留旧批作对照。源文件检查使用路径、大小、纳秒修改时间和文件编号，不能代替全库音频内容哈希。正式 REF 和合成 WAV 另做内容摘要校验。
- 旧版批次缺少新版执行凭证，不能从中间阶段直接接续。可以核对并复制旧版合规的 S0 清单到新批次，重新从 S1 开始。更换主机时请重新导入路径并核验权重。
- 如果所有输入都被判为执行错误，runner 会报错。若质量筛选后确实无可用片段，后续结果可以为空。先看最早出现 0 条的阶段，检查 `review.jsonl`、`errors.jsonl` 或 `results.jsonl` 中的原因，再决定是否调整规则。
- 每次只改一项关键策略，在有代表性的小批次上对照通过量、误选和损失。通过率本身无法衡量同人纯度或可懂度。

### 历史音频只读回测

使用 `speaker` 环境，指定包含 `plan.json`、`clips_results.jsonl` 和 `generated/` 的旧 S11 目录。每个音色须保留原计划引用的 REF 和 50 句已评分的生成 WAV。换了切点或重新组装的参考音频不能替换合成时的 REF。历史模式核对 REF、生成音频的摘要和目标文本，复用已有 ASR 记录，只重算 SIM，不发起合成，也不产生正式通过凭据。

```bash
SPEAKER_PY=pipeline/.venv_speaker/bin/python
OLD_S11=work/english/MySpeech/previous/s11_clone_minimax
NEW_REPORT=reports/MySpeech/sim-replay-01
CUDA_VISIBLE_DEVICES='' "$SPEAKER_PY" -m pipeline.src.stages.s11_similarity \
  --stage "$OLD_S11" --history-output "$NEW_REPORT" --device cpu \
  --model model/wespeaker_simamresnet100_ft
```

按实际路径修改上面的变量和模型目录。`NEW_REPORT` 必须尚不存在且位于旧 S11 目录之外。只回测指定音色时追加 `--voice-ids ID1 ID2`。完成后查看 `$NEW_REPORT/voices.csv` 和 `summary.json`。如有错误，检查 `pending` 后用新的输出目录重试。

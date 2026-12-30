"""统一配置驱动的多语种音色筛选 Pipeline Runner（对应 docs/01-pipeline-overview.md）。

配置合并优先级（后者覆盖前者）：
  1. pipeline/configs/default.yaml（通用默认标准）
  2. default.yaml 中的 languages.<lang>（语种共同标准）
  3. pipeline/configs/local.yaml（本机设置）
  4. --config <dataset.yaml>（可选，单数据集特化覆盖）

用法示例：
  # 查看合并后的生效配置
  python3 -m pipeline.src.runner --language ja --config pipeline/configs/datasets/ja_jvs.yaml --show-config

  # 仅打印各阶段将执行的真实命令（不执行）
  python3 -m pipeline.src.runner --config pipeline/configs/datasets/es_openslr.yaml \
      --batch work/spanish/OpenSLR/my_run --from s1 --to s12 --gpu 1 --dry-run

  # 正式执行指定阶段区间
  python3 -m pipeline.src.runner --config pipeline/configs/datasets/ja_common_voice.yaml \
      --batch work/japanese/Common-Voice/my_run --from s1 --to ref --gpu 1
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pipeline.src import batch as batches, preflight
from pipeline.src.shared.common import store_json
from pipeline.src.shared.eligibility import skip_stage
from pipeline.src.shared.locking import directory_lock

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "pipeline/configs/default.yaml"
LOCAL_CONFIG = ROOT / "pipeline/configs/local.yaml"

STAGE_ORDER = (
    "s1", "s2", "s3", "s4", "s5",
    "s6", "s7", "s8", "s9", "s10",
    "s11_prepare", "ref", "s11_minimax", "s11_score", "s11_sim", "s11_gate",
    "s12", "export",
)


def unique_mapping(items):
    result = {}
    for key, value in items:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"配置键须为不重复的字符串：{key!r}")
        result[key] = value
    return result


def load_config_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw, object_pairs_hook=unique_mapping)
        if not isinstance(data, dict):
            raise ValueError(f"配置文件顶层必须为字典：{path}")
        return data
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"读取 {path} 需要 PyYAML（请安装 pyyaml 或使用包含 pyyaml 的 Python 解释器运行）"
        ) from exc
    class ConfigLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            return unique_mapping(self.construct_pairs(node, deep=deep))

    try:
        data = yaml.load(raw, Loader=ConfigLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 格式错误：{path}，{exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须为字典：{path}")
    return data


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_config(language: str | None, override_path: Path | None) -> dict:
    base = load_config_file(DEFAULT_CONFIG)
    local = load_config_file(LOCAL_CONFIG) if LOCAL_CONFIG.is_file() else {}
    override = load_config_file(override_path) if override_path else {}
    if language and "language" in override and language != override["language"]:
        raise ValueError("--language 与配置文件中的 language 冲突")
    lang = language or override.get("language")
    if not lang:
        raise ValueError("必须通过 --language 或配置文件中的 language 指定语种（en/ja/es/ko/pt/id/vi/th）")

    languages = base.get("languages", {})
    if not isinstance(lang, str) or lang not in languages:
        raise ValueError(f"未登记的语种：{lang}（支持：{', '.join(sorted(languages))}）")

    merged_stages = deep_merge(base.get("stages", {}), languages[lang])
    schema = dict(envs=base["envs"], models=base["models"], stages=merged_stages)
    preflight.check_keys(local, schema)
    preflight.check_keys(override, dict(schema, dataset=None, language=None))
    if "stages" in local:
        merged_stages = deep_merge(merged_stages, local["stages"])
    if "stages" in override:
        merged_stages = deep_merge(merged_stages, override["stages"])

    merged_envs = deep_merge(deep_merge(base.get("envs", {}), local.get("envs", {})), override.get("envs", {}))
    merged_models = deep_merge(deep_merge(base.get("models", {}), local.get("models", {})), override.get("models", {}))

    cfg = {
        "dataset": override.get("dataset"),
        "language": lang,
        "envs": merged_envs,
        "models": merged_models,
        "stages": merged_stages,
        "sources": {
            "default": str(DEFAULT_CONFIG.relative_to(ROOT)),
            "local": str(LOCAL_CONFIG.relative_to(ROOT)) if LOCAL_CONFIG.is_file() else None,
            "override": str(override_path) if override_path else None,
        },
    }
    preflight.validate_config(cfg)
    return cfg


def _abs(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else ROOT / path)


def _cuda_lib_path(cfg: dict) -> str:
    if not cfg["envs"]["cuda_nvidia_root"]:
        return ""
    nvidia_root = ROOT / cfg["envs"]["cuda_nvidia_root"]
    if not nvidia_root.is_dir():
        return ""
    return os.pathsep.join(str(p) for p in sorted(nvidia_root.glob("*/lib")))


def build_stage_plan(cfg: dict, batch: Path, gpu: str | None) -> dict[str, dict]:
    envs = cfg["envs"]
    models = cfg["models"]
    st = cfg["stages"]
    lang = cfg["language"]

    def gpu_env(extra: dict | None = None) -> dict:
        env = {"HF_HUB_OFFLINE": "1"}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if extra:
            env.update(extra)
        return env

    s1_dir = batch / "s1_basic"
    s2_dir = batch / "s2_vad"
    s3_dir = batch / "s3_yamnet"
    s4_dir = batch / "s4_dnsmos"
    s5_dir = batch / "s5_diarize"
    s6_dir = batch / "s6_asr"
    s7_dir = batch / "s7_boundaries"
    s8_dir = batch / "s8_speech_rate"
    s9_dir = batch / "s9_text_dedup"
    s10_dir = batch / "s10_consistency"
    ref_dir = batch / "reference_duration"
    s11_dir = batch / st["s11"]["directory"]

    plan: dict[str, dict] = {}

    # S1: 基础规格检测
    c = st["s1"]
    plan["s1"] = {
        "title": "S1 基础规格检测（ffprobe/ffmpeg）",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s1_basic_check",
            "--manifest", str(batch / "s0_manifest/manifest.jsonl"),
            "--out", str(s1_dir),
            "--min-sr", str(c["min_sr"]),
            "--min-bits", str(c["min_bits"]),
            "--silence-peak-dbfs", str(c["silence_peak_dbfs"]),
            "--workers", str(c["workers"]),
        ],
        "env": {},
    }

    # S2: VAD 切分与电平跳变
    c = st["s2"]
    plan["s2"] = {
        "title": "S2 人声切分与电平跳变（Silero VAD）",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s2_vad",
            "--input", str(s1_dir / "passed.jsonl"),
            "--out", str(s2_dir),
            "--long-s", str(c["long_s"]),
            "--vad-threshold", str(c["vad_threshold"]),
            "--min-speech", str(c["min_speech"]),
            "--min-ratio", str(c["min_ratio"]),
            "--max-internal-silence", str(c["max_internal_silence"]),
            "--margin", str(c["margin"]),
            "--max-level-jump", str(c["max_level_jump"]),
            "--workers", str(c["workers"]),
        ],
        "env": {},
    }

    # S3: 音乐与异常发声
    c = st["s3"]
    plan["s3"] = {
        "title": "S3 音乐与异常发声过滤（YAMNet）",
        "cmd": [
            _abs(envs["yamnet"]), "-B", "-m", "pipeline.src.stages.s3_yamnet",
            "--input", str(s2_dir / "passed.jsonl"),
            "--out", str(s3_dir),
            "--model", _abs(models["yamnet"]),
            "--single-threshold", str(c["single_threshold"]),
            "--pair-threshold", str(c["pair_threshold"]),
            "--workers", str(c["workers"]),
        ],
        "env": {},
    }

    # S4: DNSMOS 感知音质
    c = st["s4"]
    s4_use_gpu = str(c["device"]).startswith("cuda")
    s4_extra = {}
    if s4_use_gpu:
        cuda_libs = _cuda_lib_path(cfg)
        if cuda_libs:
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            s4_extra["LD_LIBRARY_PATH"] = f"{cuda_libs}:{cur}" if cur else cuda_libs
    plan["s4"] = {
        "title": "S4 感知音质筛选（DNSMOS P.835）",
        "cmd": [
            _abs(envs["dnsmos_gpu"] if s4_use_gpu else envs["basic"]),
            "-B", "-m", "pipeline.src.stages.s4_dnsmos",
            "--input", str(s3_dir / "passed.jsonl"),
            "--out", str(s4_dir),
            "--model", _abs(models["dnsmos"]),
            "--device", str(c["device"]),
            "--min-sig", str(c["min_sig"]),
            "--min-bak", str(c["min_bak"]),
            "--min-ovrl", str(c["min_ovrl"]),
            "--decode-workers", str(c["decode_workers"]),
        ],
        "env": gpu_env(s4_extra) if s4_use_gpu else {},
    }

    # S5: 单人与重叠检测
    c = st["s5"]
    plan["s5"] = {
        "title": "S5 单人与重叠语音检测（pyannote）",
        "cmd": [
            _abs(envs["pyannote"]), "-B", "-m", "pipeline.src.stages.s5_diarize",
            "--input", str(s4_dir / "passed.jsonl"),
            "--out", str(s5_dir),
            "--model", _abs(models["pyannote"]),
            "--device", str(c["device"]),
        ],
        "env": gpu_env(),
    }

    # S6: ASR 文本一致性（reference 原文核对 | dual_asr 双识别互检）
    c = st["s6"]
    if c.get("mode") == "dual_asr":
        plan["s6"] = {
            "title": f"S6 双 ASR 一致性核对（Qwen3-ASR + Whisper，{c.get('metric', 'wer').upper()} ≤ {c['max_error_rate']:.0%}）",
            "cmd": [
                _abs(envs["asr"]), "-B", "-m", "pipeline.src.stages.s6_dual_asr",
                "--input", str(s5_dir / "passed.jsonl"),
                "--out", str(s6_dir),
                "--qwen-model", _abs(models["asr"]),
                "--whisper-model", _abs(models["whisper"]),
                "--device", str(c["device"]),
                "--max-error-rate", str(c["max_error_rate"]),
                "--batch-size", str(c.get("dual_batch_size", 8)),
            ],
            "env": gpu_env(),
        }
    else:
        plan["s6"] = {
            "title": f"S6 独立 ASR 与原文核对（{c.get('metric', 'wer').upper()} ≤ {c['max_error_rate']:.0%}）",
            "cmd": [
                _abs(envs["asr"]), "-B", "-m", "pipeline.src.stages.s6_asr",
                "--input", str(s5_dir / "passed.jsonl"),
                "--out", str(s6_dir),
                "--model", _abs(models["asr"]),
                "--device", str(c["device"]),
                "--max-error-rate", str(c["max_error_rate"]),
                "--batch-size", str(c["batch_size"]),
            ],
            "env": gpu_env(),
        }

    # S7: 首尾边界检查
    c = st["s7"]
    if c["mode"] == "passthrough":
        plan["s7"] = {
            "title": "S7 边界沿用原切点（passthrough）",
            "action": "skip", "stage_number": 7,
            "src": s6_dir / "passed.jsonl",
            "dst_dir": s7_dir,
            "cmd": None,
            "env": {},
        }
    else:
        s7_cmd = [
            _abs(envs["asr"]), "-B", "-m", "pipeline.src.stages.s7_boundaries",
            "--input", str(s6_dir / "passed.jsonl"),
            "--out", str(s7_dir),
            "--model", _abs(models["aligner"]),
            "--device", str(c["device"]),
            "--min-margin", str(c["min_margin"]),
        ]
        if c["mode"] == "override":
            s7_cmd.append("--accept-boundary-failures")
        plan["s7"] = {
            "title": f"S7 首尾边界检查（mode={c['mode']}，≥{c['min_margin']*1000:.0f}ms）",
            "cmd": s7_cmd,
            "env": gpu_env(),
        }

    # S8: 有效人声语速筛选
    c = st["s8"]
    if not c.get("enabled", True):
        plan["s8"] = {
            "title": f"S8 有效人声语速筛选（{lang} 已按配置跳过）",
            "cmd": None,
            "action": "skip", "stage_number": 8,
            "src": s7_dir / "passed.jsonl",
            "dst_dir": s8_dir,
            "env": {},
        }
    else:
        s8_py = envs["ja_rate"] if lang == "ja" else envs["f5"]
        s8_env = {}
        s8_cmd = [
            _abs(s8_py), "-B", "-m", "pipeline.src.stages.s8_speech_rate",
            "--input", str(s7_dir / "passed.jsonl"),
            "--out", str(s8_dir),
        ]
        if "min_wpm" in c:
            s8_cmd += ["--min-wpm", str(c["min_wpm"]), "--max-wpm", str(c["max_wpm"])]
        if "es_syllables_per_second" in c:
            lo, hi = c["es_syllables_per_second"]
            s8_cmd += ["--es-syllables-per-second", str(lo), str(hi)]
            if envs["xvoice_root"]:
                xvoice = ROOT / envs["xvoice_root"]
                s8_env["PYTHONPATH"] = str(xvoice / "site-packages")
                s8_env["PHONEMIZER_ESPEAK_LIBRARY"] = str(xvoice / "native/lib/libespeak-ng.so")
        if "min_mora_per_s" in c:
            s8_cmd += ["--min-mora-per-s", str(c["min_mora_per_s"]), "--max-mora-per-s", str(c["max_mora_per_s"])]
        plan["s8"] = {
            "title": f"S8 有效人声语速筛选（{lang}）",
            "cmd": s8_cmd,
            "env": s8_env,
        }

    # S9: 同人文本去重（跳过 S8 的记录保留真实的未测状态）
    c = st["s9"]
    s9_input = s8_dir / "passed.jsonl"
    plan["s9"] = {
        "title": "S9 同人文本去重",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s9_text_dedup",
            "--input", str(s9_input),
            "--out", str(s9_dir),
            "--similarity-threshold", str(c["similarity_threshold"]),
            "--min-near-units", str(c["min_near_units"]),
            "--group-by", st["s10"]["group_by"],
        ],
        "env": {},
    }

    # S10: 说话人声纹一致性（支持 auto / speaker / session / source / cluster）
    c = st["s10"]
    s10_cmd = [
        _abs(envs["speaker"]), "-B", "-m", "pipeline.src.stages.s10_speaker_consistency",
        "--input", str(s9_dir / "passed.jsonl"),
        "--out", str(s10_dir),
        "--model", _abs(models["speaker"]),
        "--device", str(c["device"]),
        "--group-by", str(c["group_by"]),
        "--max-pairs", str(c["max_pairs"]),
        "--dedup-similarity", str(st["s9"]["similarity_threshold"]),
        "--dedup-min-units", str(st["s9"]["min_near_units"]),
    ]
    if c.get("within_groups_only", True):
        s10_cmd.append("--within-groups-only")
    if c.get("calibration"):
        s10_cmd += ["--calibration", _abs(c["calibration"])]
    elif c.get("threshold") is not None:
        s10_cmd += ["--threshold", str(c["threshold"])]
    if c.get("cluster_threshold") is not None:
        s10_cmd += ["--cluster-threshold", str(c["cluster_threshold"])]
    plan["s10"] = {
        "title": f"S10 说话人声纹一致性核验（WeSpeaker，group_by={c.get('group_by', 'auto')}）",
        "cmd": s10_cmd,
        "env": gpu_env(),
    }

    # REF: 参考音频组装与时长筛选
    c = st["ref"]
    ref_cmd = [
        _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.reference_duration_filter",
        "--stage", str(s11_dir),
        "--out", str(ref_dir),
        "--min-seconds", str(c["min_seconds"]),
    ]
    if c.get("max_seconds") is not None:
        ref_cmd += ["--max-seconds", str(c["max_seconds"])]
    plan["ref"] = {
        "title": f"REF 参考音频时长验收（≥{c['min_seconds']}s，上限={c.get('max_seconds')}）",
        "cmd": ref_cmd,
        "env": {},
    }

    # S11: 准备评测计划 -> MiniMax 合成 -> Qwen3-ASR 评分 -> REF SIM -> 整音色门槛判定
    c = st["s11"]
    plan["s11_prepare"] = {
        "title": "S11 组装参考音频并生成 50 句评测计划",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s11_clone_intelligibility",
            "prepare",
            "--input", str(s10_dir / "passed.jsonl"),
            "--out", str(s11_dir),
            "--texts", _abs(c["texts"]),
            "--asr-model", _abs(models["asr"]),
            "--backend", c["clone_backend"],
            "--language", lang,
            "--min-seconds", str(st["ref"]["min_seconds"]),
            "--target-seconds", str(st["ref"]["target_seconds"]),
            "--max-seconds", str(st["ref"]["max_seconds"]),
            "--count", str(c["count"]),
            "--max-error-rate", str(c["max_clip_error_rate"]),
            "--asr-batch-size", str(c["asr_batch_size"]),
        ],
        "env": {},
    }
    plan["s11_minimax"] = {
        "title": f"S11 MiniMax {c['model']} 克隆生成（{lang}，每音色 {c['count']} 句）",
        "cmd": [
            _abs(envs["f5"]), "-B", "-m", "pipeline.src.stages.s11_minimax",
            "--plan", str(s11_dir / "plan.json"),
            "--out", str(s11_dir),
            "--language", lang,
            "--workers", str(c["workers"]),
        ],
        "env": {},
    }
    plan["s11_score"] = {
        "title": "S11 Qwen3-ASR 独立识别与汇总评分",
        "cmd": [
            _abs(envs["asr"]), "-B", "-m", "pipeline.src.stages.s11_clone_intelligibility",
            "score-all", "--device", st["s6"]["device"],
            "--out", str(s11_dir),
        ],
        "env": gpu_env(),
    }
    plan["s11_sim"] = {
        "title": "S11 逐句参考音色相似度与稳定性",
        "cmd": [
            _abs(envs["speaker"]), "-B", "-m", "pipeline.src.stages.s11_similarity",
            "--stage", str(s11_dir), "--model", _abs(models["speaker"]),
            "--device", st["s10"]["device"],
        ],
        "env": gpu_env(),
    }
    plan["s11_gate"] = {
        "title": f"S11 整音色累计 {c['metric'].upper()} ≤ {c['max_voice_error_rate']*100:.2f}% 与音色相似度判定",
        "action": "write_threshold_and_run",
        "threshold_file": batch / "final-asr-threshold.json",
        "threshold_payload": {
            "language": lang,
            "metric": c["metric"],
            "max_error_rate": c["max_voice_error_rate"],
        },
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.final_asr_gate",
            "--batch", str(batch),
            "--s11-directory", str(c["directory"]),
        ],
        "env": {},
    }

    # S12: Qwen3-Omni 听感标注
    plan["s12"] = {
        "title": "S12 Qwen3-Omni 整段听感属性标注",
        "cmd": [
            _abs(envs["omni"]), "-B", "-m", "pipeline.src.stages.s12_qwen_omni",
            "--model", _abs(models["omni"]),
            "--batch", str(batch),
            "--s11-directory", str(c["directory"]),
            "--infer",
        ],
        "env": gpu_env(),
    }

    # Export: 导出标准清单、转写与参考 WAV
    plan["export"] = {
        "title": "导出标准音色清单、转写与参考音频",
        "cmd": [
            _abs(envs["export"]), "-B", "-m", "pipeline.src.stages.export_final",
            "--batch", str(batch),
        ],
        "env": {},
    }

    return plan


def format_cmd(step: dict) -> str:
    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in step.get("env", {}).items())
    body = " ".join(shlex.quote(a) for a in step["cmd"])
    return f"{prefix} {body}".strip()



def run_stage(command, env):
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def execute(sid, step, language):
    if step.get("action") == "skip":
        skip_stage(step["src"], step["dst_dir"], step["stage_number"], language)
        return
    if step.get("action") == "write_threshold_and_run":
        store_json(step["threshold_file"], step["threshold_payload"])
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1")
    if sid != "s11_minimax":
        env.pop("MINIMAX_API_KEY", None)
    env.update(step.get("env", {}))
    run_stage(step["cmd"], env)
    if sid == "export":
        run_stage([*step["cmd"], "--verify-only"], env)


def run(args):
    cfg = resolve_config(args.language, Path(args.config) if args.config else None)
    if args.show_config:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return
    if not args.batch:
        raise ValueError("请提供 --batch")
    batch = (ROOT / args.batch).resolve()
    i0, i1 = STAGE_ORDER.index(args.start), STAGE_ORDER.index(args.end)
    if i0 > i1:
        raise ValueError(f"起始阶段 {args.start} 不能晚于结束阶段 {args.end}")
    selected = STAGE_ORDER[i0:i1+1]
    plan = build_stage_plan(cfg, batch, args.gpu)
    if args.max_voices is not None:
        if args.max_voices < 0 or "s11_minimax" not in selected:
            raise ValueError("--max-voices 只用于包含 s11_minimax 的区间且不能为负")
        plan["s11_minimax"]["cmd"].extend(["--max-voices", str(args.max_voices)])
    if args.allow_minimax_upload:
        plan["s11_minimax"]["cmd"].append("--allow-minimax-upload")
    print(f"Pipeline | language={cfg['language']} | dataset={cfg['dataset'] or '-'} | "
          f"stages={args.start}..{args.end} | batch={batch}", flush=True)
    if args.dry_run:
        print("仅显示计划，未检查输入、依赖或上游执行状态。")
        for sid in selected:
            step = plan[sid]
            print(f"[{sid}] {step['title']}")
            print("  " + (format_cmd(step) if step["cmd"] else "保留未测标记并传递合格候选"))
        if "export" in selected:
            print("导出后自动重跑 --verify-only")
        return

    if "s11_minimax" in selected and not (args.allow_minimax_upload or args.preflight or args.check_input):
        raise ValueError("该区间涉及上传 REF 到 MiniMax 和可能计费的合成，请先运行到 ref，确认授权后显式指定 --allow-minimax-upload")
    info = preflight.manifest_summary(batch, cfg)
    print("S0", json.dumps(info, ensure_ascii=False), flush=True)
    if info.get("needs_dual_asr") and cfg["stages"]["s6"]["mode"] == "reference":
        print("注意：缺少可信原文的样本在 S6 将转入复核。可按原文可靠性拆批，或明确选择 dual_asr。")
        if not info.get("trusted_text") and "s6" in selected:
            raise ValueError("没有可信原文，请提供已核实的标注或改用 stages.s6.mode: dual_asr")
    try:
        batches.check_layout(ROOT, batch, info)
    except ValueError as exc:
        if "export" in selected or "s11_minimax" in selected:
            raise
        print(f"注意：此目录不能直接用于正式导出。{exc}")
    if cfg["stages"]["s7"]["mode"] == "passthrough":
        print("S7 沿用原切点，不测量边界。")
    if not cfg["stages"]["s8"]["enabled"]:
        print("S8 已关闭，语速未测。")
    if args.check_input:
        return
    preflight.validate_route(cfg, selected, args.gpu)
    preflight.check_runtime(cfg, plan, selected, parquet=bool(info.get("parquet")))
    if args.preflight:
        print("输入、配置和所选阶段的环境预检通过。未加载模型、运行推理、核验历史产物或调用服务。")
        return

    with directory_lock(batch, wait=False):
        config = batches.contract(ROOT, batch, cfg, info)
        state = batches.check_resume(batch, config, STAGE_ORDER, args.start)
        store_json(batch / "pipeline_config.json", config)
        # A rerun can invalidate all following stage receipts, even if it fails.
        for sid in STAGE_ORDER[i0:]:
            state["stages"].pop(sid, None)
        for sid in selected:
            step = plan[sid]
            print(f"[{sid}] {step['title']}", flush=True)
            batches.mark(batch, state, sid, "running")
            try:
                execute(sid, step, cfg["language"])
                result = batches.receipt(batch, config, sid, state["stages"])
            except BaseException:
                batches.mark(batch, state, sid, "failed")
                raise
            state["stages"][sid] = result
            batches.mark(batch, state, sid, "complete")
            if sid == "ref":
                print(f"REF 通过 {result['passed']} 个音色，预计 {result['passed']*50} 条目标句（不含重试）。", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="统一配置驱动的多语种音色筛选 Pipeline Runner")
    parser.add_argument("--language", help="语种代码，若 --config 已声明可省略")
    parser.add_argument("--config", help="数据集覆盖配置文件（YAML 或 JSON）")
    parser.add_argument("--batch", help="批次目录，例如 work/japanese/JVS/my_run")
    parser.add_argument("--from", dest="start", choices=STAGE_ORDER, default="s1")
    parser.add_argument("--to", dest="end", choices=STAGE_ORDER, default="ref", help="默认停在 ref，不外发")
    parser.add_argument("--gpu", default=None, help="指定物理 GPU 编号，写入 CUDA_VISIBLE_DEVICES")
    parser.add_argument("--allow-minimax-upload", action="store_true", help="允许本轮上传参考音频和付费合成")
    parser.add_argument("--max-voices", type=int, help="允许的最大 REF 音色数，超限不执行")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show-config", action="store_true", help="仅打印合并后的配置")
    mode.add_argument("--dry-run", action="store_true", help="仅显示计划，不校验文件")
    mode.add_argument("--check-input", action="store_true", help="检查 S0 清单、文件及配置")
    mode.add_argument("--preflight", action="store_true", help="检查输入与所选阶段环境，不执行阶段")
    try:
        run(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

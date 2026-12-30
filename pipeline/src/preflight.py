"""Early validation using only the runner environment's standard library."""

from collections import defaultdict
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess

from pipeline.src.shared.common import sha256
from pipeline.src.shared.manifest import inspect_rows

ROOT = Path(__file__).resolve().parents[2]
ALIGNMENT_LANGS = {"en", "es", "pt", "ja", "ko"}
DIRECTORIES = ("s11_clone", "s11_clone_minimax")


def check_keys(data, schema, prefix=""):
    if not isinstance(data, dict):
        raise ValueError(f"{prefix} 需要一个配置字典")
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if key not in schema:
            raise ValueError(f"未知配置字段 {name}")
        if isinstance(schema[key], dict):
            check_keys(value, schema[key], name)


def validate_config(cfg):
    st, lang = cfg["stages"], cfg["language"]
    if cfg["dataset"] is not None and (not isinstance(cfg["dataset"], str) or not cfg["dataset"].strip()):
        raise ValueError("dataset 须为非空字符串")
    for section in ("envs", "models"):
        for key, val in cfg[section].items():
            if not isinstance(val, str) or (not val and key not in {"cuda_nvidia_root", "xvoice_root"}):
                raise ValueError(f"{section}.{key} 路径无效")
    for stage, options in st.items():
        for key, value in options.items():
            field = f"{stage}.{key}"
            if key in {"enabled", "within_groups_only"} and type(value) is not bool:
                raise ValueError(f"{field} 须为布尔值")
            if key in {
                "workers",
                "decode_workers",
                "min_sr",
                "min_bits",
                "batch_size",
                "dual_batch_size",
                "max_pairs",
                "min_near_units",
                "count",
                "asr_batch_size",
            }:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{field} 须为正整数")
            if key == "device" and (
                not isinstance(value, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", value)
            ):
                raise ValueError(f"{field} 须为 auto、cpu、cuda 或 cuda:N")
            if key in {
                "mode",
                "device",
                "metric",
                "calibration",
                "group_by",
                "loudness_method",
                "clone_backend",
                "model",
                "directory",
                "texts",
                "backend",
            }:
                if key == "calibration" and value is None:
                    continue
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} 须为非空字符串")
                continue
            if key in {"enabled", "within_groups_only", "es_syllables_per_second"}:
                continue
            if key in {"min_sim_mean", "max_sim_std", "min_sim_bottom5_mean"}:
                lower = 0 if key == "max_sim_std" else -1
                if value is not None and (type(value) not in (float, int) or not lower <= value <= 1):
                    raise ValueError(f"{field} 须为空或在 [{lower},1] 内")
                continue
            if value is None and key in {"threshold", "cluster_threshold", "max_seconds"}:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field} 须为有限数")
            if key in {
                "max_error_rate",
                "max_voice_error_rate",
                "max_clip_error_rate",
                "vad_threshold",
                "min_ratio",
                "single_threshold",
                "pair_threshold",
                "similarity_threshold",
            }:
                if not 0 <= value <= 1:
                    raise ValueError(f"{field} 应在 [0,1] 内")
            if key in {"threshold", "cluster_threshold"} and not -1 <= value <= 1:
                raise ValueError(f"{field} 应在 [-1,1] 内")
            if key in {"min_sig", "min_bak", "min_ovrl"} and not 1 <= value <= 5:
                raise ValueError(f"{field} 应在 [1,5] 内")
            if (
                key in {"long_s", "min_speech", "similarity_threshold", "min_wpm", "min_mora_per_s"}
                and value <= 0
            ):
                raise ValueError(f"{field} 必须为正数")
            if key in {"max_internal_silence", "margin", "max_level_jump", "min_margin"} and value < 0:
                raise ValueError(f"{field} 必须非负")
    if st["s1"]["silence_peak_dbfs"] > 0:
        raise ValueError("静音峰值阈值不能高于 0 dBFS")
    if not 0 < st["s3"]["pair_threshold"] <= st["s3"]["single_threshold"] <= 1:
        raise ValueError("S3 要求 0 < pair_threshold ≤ single_threshold ≤ 1")
    if st["s6"]["mode"] not in ("reference", "dual_asr"):
        raise ValueError("s6.mode 只支持 reference / dual_asr")
    if st["s7"]["mode"] not in ("strict", "override", "passthrough"):
        raise ValueError("s7.mode 只支持 strict / override / passthrough")
    if st["s8"]["enabled"] and lang not in {"en", "es", "ja"}:
        raise ValueError(f"{lang} 未实现 S8 语速计量，请先定标或显式保留 enabled: false")
    for low, high in (("min_wpm", "max_wpm"), ("min_mora_per_s", "max_mora_per_s")):
        if low in st["s8"] and st["s8"][low] > st["s8"][high]:
            raise ValueError("S8 语速范围无效")
    if "es_syllables_per_second" in st["s8"]:
        bounds = st["s8"]["es_syllables_per_second"]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(type(x) in (int, float) and math.isfinite(x) for x in bounds)
            or not 0 < bounds[0] <= bounds[1]
        ):
            raise ValueError("西语音节范围不合法")
    if st["s10"]["group_by"] not in ("auto", "speaker", "session", "source", "cluster"):
        raise ValueError("s10.group_by 无效")
    if not st["s10"]["calibration"] and st["s10"]["threshold"] is None:
        raise ValueError("正式筛选需要提供声纹校准报告或显式阈值")
    ref = st["ref"]
    if not 0 < ref["min_seconds"] <= ref["target_seconds"] or (
        ref["max_seconds"] is not None and ref["target_seconds"] > ref["max_seconds"]
    ):
        raise ValueError("要求 0 < REF 最短 ≤ 目标 ≤ 最长，最长可以为 null")
    if ref["loudness_method"] != "segment_mean":
        raise ValueError("仅支持逐段平均响度 segment_mean")
    if st["s6"]["metric"] != ("wer" if lang in {"en", "es", "pt", "id"} else "cer"):
        raise ValueError("S6 指标与语种不符")
    if st["s11"]["metric"] != ("cer" if lang in {"ja", "ko", "th"} else "wer"):
        raise ValueError("S11 指标与语种不符")
    if st["s11"]["count"] != 50 or st["s11"]["directory"] not in DIRECTORIES:
        raise ValueError("正式 S11 要求 50 句，目录为 s11_clone 或 s11_clone_minimax")
    if st["s11"]["clone_backend"] != "minimax" or st["s11"]["model"] != "speech-2.8-hd":
        raise ValueError("当前正式克隆只实现 MiniMax speech-2.8-hd")
    if st["s12"]["backend"] != "qwen_omni":
        raise ValueError("当前正式 S12 只支持 qwen_omni")


def manifest_summary(batch, cfg):
    path = batch / "s0_manifest/manifest.jsonl"
    info = path.with_name("summary.json")
    summary = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else {}
    if not isinstance(summary, dict):
        raise ValueError("S0 汇总文件格式错误")
    if summary.get("skipped_files"):
        raise ValueError("S0 有漏读的文件，请先核查 skipped_files")

    def lines():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    counts = inspect_rows(lines(), language=cfg["language"], dataset=cfg["dataset"])
    if not counts["total"]:
        raise ValueError("S0 清单为空，请核查接入脚本")
    if summary.get("total", counts["total"]) != counts["total"]:
        raise ValueError("S0 清单条数与汇总不符")
    if summary.get("manifest_sha256") and summary["manifest_sha256"] != sha256(path):
        raise ValueError("S0 清单已变化，请核查来源后重新导入")
    if cfg["stages"]["s10"]["group_by"] in ("speaker", "session") and counts.get("unlabelled_or_local"):
        raise ValueError(
            "指定了可靠身份分组，但清单含未标注或仅局部身份的样本。请检查 speaker_scope 或选择 auto"
        )
    if cfg["stages"]["s10"]["group_by"] == "session" and counts.get("no_explicit_session"):
        raise ValueError("session 分组需要显式提供 session_id 和 session_source")
    return counts


def validate_route(cfg, selected, gpu):
    st = cfg["stages"]
    if gpu is not None and not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", str(gpu)):
        raise ValueError("--gpu 需要数字编号，多个编号用逗号分隔")
    if "s7" in selected and cfg["language"] not in ALIGNMENT_LANGS and st["s7"]["mode"] != "passthrough":
        raise ValueError("该语种未支持强制对齐。请先评估是否允许沿用原切点，或只运行到 s6")
    if "s12" in selected and not str(gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "")).isdigit():
        raise ValueError("S12 需要 --gpu 指定一张可见 GPU")


def check_runtime(cfg, plan, selected, *, parquet=False):
    """Check interpreters, modules and model file layout without initializing a GPU."""
    errors = []
    requirements = defaultdict(set)
    stages = cfg["stages"]
    packages = {
        "s1": ["tqdm"],
        "s2": ["tqdm", "torch", "onnxruntime", "silero_vad"],
        "s3": ["tqdm", "tensorflow", "tensorflow_hub"],
        "s4": ["tqdm", "onnxruntime"],
        "s5": ["tqdm", "torch", "pyannote.audio"],
        "s6": ["tqdm", "qwen_asr", "torch", "jiwer"],
        "s7": ["tqdm", "qwen_asr", "torch"],
        "s8": ["tqdm"],
        "s9": ["tqdm"],
        "s10": ["tqdm", "torch", "torchaudio", "yaml"],
        "s11_prepare": ["tqdm"],
        "ref": ["tqdm"],
        "s11_minimax": ["requests"],
        "s11_sim": ["torch", "torchaudio", "silero_vad", "yaml", "tqdm"],
        "s11_score": ["tqdm", "torch", "qwen_asr", "jiwer"],
        "s12": ["torch", "transformers", "accelerate"],
    }
    if stages["s6"]["mode"] == "dual_asr":
        packages["s6"].append("faster_whisper")
    if cfg["language"] == "ja":
        packages["s8"].extend(["pyopenjtalk", "sudachipy", "sudachidict_core"])
    if cfg["language"] == "es":
        packages["s8"].append("phonemizer")
    model_files = {
        "s3": ("yamnet", ["saved_model.pb"]),
        "s4": ("dnsmos", []),
        "s5": ("pyannote", ["config.yaml"]),
        "s6": ("asr", ["config.json", "*.safetensors"]),
        "s7": ("aligner", ["config.json", "*.safetensors"]),
        "s10": ("speaker", ["config.yaml", "avg_model.pt"]),
        "s11_sim": ("speaker", ["config.yaml", "avg_model.pt"]),
        "s11_score": ("asr", ["config.json", "*.safetensors"]),
        "s12": ("omni", ["config.json", "chat_template.json", "*.safetensors"]),
    }

    def check_files(stage, key, names):
        path = ROOT / cfg["models"][key]
        if not names and (not path.is_file() or not path.stat().st_size):
            errors.append(f"{stage} 需要模型文件 {path}")
        for name in names:
            if not any(p.is_file() and p.stat().st_size for p in path.glob(name)):
                errors.append(f"{stage} 缺少 {path / name}")

    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            errors.append(f"PATH 中找不到 {exe}")
    if "s11_prepare" in selected and shutil.which("ffmpeg"):
        probe = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, timeout=30)
        for name in (b"loudnorm", b"alimiter", b"aresample"):
            if name not in probe.stdout:
                errors.append(f"参考音频处理需要 FFmpeg {name.decode()} 滤镜")
    for sid in selected:
        step = plan[sid]
        if not step.get("cmd"):
            continue
        py = step["cmd"][0]
        env = step.get("env", {})
        req = requirements[py, env.get("PYTHONPATH", "")]
        if sid not in ("s11_minimax", "s11_gate", "export"):
            req.add("numpy")
        req.update(packages.get(sid, []))
        if parquet and sid in {"s1", "s2", "s3", "s4", "s5", "s6", "s7", "s10", "s11_prepare"}:
            req.add("pyarrow")
        if sid in model_files:
            check_files(sid, *model_files[sid])
        if sid == "s6" and stages["s6"]["mode"] == "dual_asr":
            check_files(sid, "whisper", ["model.bin"])
        if (
            sid == "s8"
            and env.get("PHONEMIZER_ESPEAK_LIBRARY")
            and not Path(env["PHONEMIZER_ESPEAK_LIBRARY"]).is_file()
        ):
            errors.append("s8 未找到 xvoice_root 中的 eSpeak NG 动态库，使用系统安装请设 xvoice_root 为空")
        if sid == "s10" and stages["s10"]["calibration"]:
            from pipeline.src.stages.s10_calibrate_threshold import load_report

            try:
                weights = ROOT / cfg["models"]["speaker"] / "avg_model.pt"
                load_report(ROOT / stages["s10"]["calibration"], sha256(weights))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"S10 校准报告无效：{exc}")
        if sid == "s11_prepare" and not (ROOT / stages["s11"]["texts"]).is_file():
            errors.append("S11 测试文本不存在")
    script = """import importlib.util,sys
for name in sys.argv[1:]:
    try:
        if importlib.util.find_spec(name) is None: print(name)
    except Exception: print(name)
"""
    for (py, pythonpath), names in requirements.items():
        if not Path(py).is_file() or not os.access(py, os.X_OK):
            errors.append(f"Python 解释器不可用 {py}")
            continue
        env = dict(os.environ)
        env.pop("MINIMAX_API_KEY", None)
        env["PYTHONUTF8"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        if pythonpath:
            env["PYTHONPATH"] = pythonpath
        proc = subprocess.run(
            [py, "-B", "-c", script, *sorted(names)], capture_output=True, text=True, env=env, timeout=90
        )
        if proc.returncode or proc.stdout.strip():
            errors.append(f"{py} 环境缺少模块或无法检查：{proc.stdout.strip() or proc.stderr[-200:]}")
        elif "phonemizer" in names:
            # A successful Python import does not prove that the system voice is usable.
            env.update(plan["s8"].get("env", {}))
            probe = subprocess.run(
                [
                    py,
                    "-B",
                    "-c",
                    "from phonemizer.backend.espeak.wrapper import EspeakWrapper; "
                    "voice = EspeakWrapper(); voice.set_voice('es')",
                ],
                capture_output=True,
                env=env,
                timeout=30,
            )
            if probe.returncode:
                errors.append("S8 无法加载 eSpeak NG 西语语音，请检查动态库、词典和 xvoice_root")
    if errors:
        raise ValueError("运行环境检查失败\n- " + "\n- ".join(errors))

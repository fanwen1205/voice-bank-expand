"""统一配置驱动的多语种音色筛选 Pipeline Runner（对应 docs/01-pipeline-overview.md）。

配置合并优先级（后者覆盖前者）：
  1. pipeline/configs/default.yaml（通用默认标准）
  2. default.yaml 中的 languages.<lang>（语种共同标准）
  3. --config <dataset.yaml>（可选，单数据集特化覆盖）

用法示例：
  # 查看合并后的生效配置
  python3 -m pipeline.src.runner --language ja --config pipeline/configs/datasets/ja_jvs.yaml --show-config

  # 仅打印各阶段将执行的真实命令（不执行）
  python3 -m pipeline.src.runner --config pipeline/configs/datasets/es_openslr.yaml \
      --batch work/spanish/OpenSLR/my_run --from s1 --to s12 --gpu 1 --dry-run

  # 正式执行指定阶段区间
  python3 -m pipeline.src.runner --config pipeline/configs/datasets/ja_common_voice.yaml \
      --batch work/japanese/Common-Voice/my_run --from s4 --to s11_gate --gpu 1
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "pipeline/configs/default.yaml"
LOCAL_CONFIG = ROOT / "pipeline/configs/local.yaml"
DOTENV_FILE = ROOT / ".env"


def load_dotenv(path: Path = DOTENV_FILE) -> None:
    """加载根目录 .env 到当前进程环境（不覆盖已显式导出的变量，不打印密钥值）。"""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


def store_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

STAGE_ORDER = (
    "s1", "s2", "s3", "s4", "s5",
    "s6", "s7", "s8", "s9", "s10",
    "s11_prepare", "ref", "s11_minimax", "s11_score", "s11_gate",
    "s12", "export",
)


def load_config_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(raw)
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"读取 {path} 需要 PyYAML（请安装 pyyaml 或使用包含 pyyaml 的 Python 解释器运行）"
        ) from exc
    data = yaml.safe_load(raw) or {}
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
    lang = language or override.get("language")
    if not lang:
        raise ValueError("必须通过 --language 或配置文件中的 language 指定语种（en/ja/es/ko/pt/id/vi/th）")

    languages = base.get("languages", {})
    if lang not in languages:
        raise ValueError(f"未登记的语种：{lang}（支持：{', '.join(sorted(languages))}）")

    merged_stages = deep_merge(base.get("stages", {}), languages[lang])
    if "stages" in local:
        merged_stages = deep_merge(merged_stages, local["stages"])
    if "stages" in override:
        merged_stages = deep_merge(merged_stages, override["stages"])

    merged_envs = deep_merge(deep_merge(base.get("envs", {}), local.get("envs", {})), override.get("envs", {}))
    merged_models = deep_merge(deep_merge(base.get("models", {}), local.get("models", {})), override.get("models", {}))

    return {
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


def _abs(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else ROOT / path)


def _cuda_lib_path(cfg: dict) -> str:
    nvidia_root = Path(cfg["envs"]["cuda_nvidia_root"])
    if not nvidia_root.is_dir():
        return ""
    return ":".join(str(p) for p in sorted(nvidia_root.glob("*/lib")))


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
            "action": "s7_passthrough",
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
            "title": f"S8 有效人声语速筛选（{lang} 语种暂未定标，已跳过）",
            "cmd": None,
            "note": f"语种 {lang} 尚未配置 S8 语速范围（enabled=false），请先独立定标后再启用。",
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
            xvoice = Path(envs["xvoice_root"])
            s8_env["PYTHONPATH"] = str(xvoice / "site-packages")
            s8_env["PHONEMIZER_ESPEAK_LIBRARY"] = str(xvoice / "native/lib/libespeak-ng.so")
        if "min_mora_per_s" in c:
            s8_cmd += ["--min-mora-per-s", str(c["min_mora_per_s"]), "--max-mora-per-s", str(c["max_mora_per_s"])]
        plan["s8"] = {
            "title": f"S8 有效人声语速筛选（{lang}）",
            "cmd": s8_cmd,
            "env": s8_env,
        }

    # S9: 同人文本去重（若 S8 未启用，直接读取 S7 通过清单）
    c = st["s9"]
    s9_input = s8_dir / "passed.jsonl" if st["s8"].get("enabled", True) else s7_dir / "passed.jsonl"
    plan["s9"] = {
        "title": "S9 同人文本去重",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s9_text_dedup",
            "--input", str(s9_input),
            "--out", str(s9_dir),
            "--similarity-threshold", str(c["similarity_threshold"]),
            "--min-near-units", str(c["min_near_units"]),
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
        "--group-by", str(c.get("group_by", "auto")),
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

    # S11: 准备评测计划 -> MiniMax 合成 -> Qwen3-ASR 评分 -> 整音色门槛判定
    c = st["s11"]
    plan["s11_prepare"] = {
        "title": "S11 组装参考音频并生成 50 句评测计划",
        "cmd": [
            _abs(envs["basic"]), "-B", "-m", "pipeline.src.stages.s11_clone_intelligibility",
            "prepare",
            "--input", str(s10_dir / "passed.jsonl"),
            "--out", str(s11_dir),
            "--texts", _abs(c["texts"]),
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
            "collect",
            "--out", str(s11_dir),
        ],
        "env": gpu_env(),
    }
    plan["s11_gate"] = {
        "title": f"S11 整音色累计 {c['metric'].upper()} ≤ {c['max_voice_error_rate']*100:.2f}% 判定",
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
            _abs(envs["asr"]), "-B", "-m", "pipeline.src.stages.s12_qwen_omni",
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


def run_passthrough_s7(src: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"S7 passthrough 缺少输入：{src}")
    shutil.copy2(src, dst_dir / "passed.jsonl")
    store_json(dst_dir / "run_config.json", {
        "mode": "passthrough",
        "accept_all_s6_passed": True,
        "source": str(src),
    })


def format_cmd(step: dict) -> str:
    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in step.get("env", {}).items())
    body = " ".join(shlex.quote(a) for a in step["cmd"])
    return f"{prefix} {body}".strip()


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="统一配置驱动的多语种音色筛选 Pipeline Runner")
    parser.add_argument("--language", help="语种代码（en/ja/es/ko/pt/id/vi/th），若 --config 已声明可省略")
    parser.add_argument("--config", help="数据集覆盖配置文件（YAML 或 JSON）")
    parser.add_argument("--batch", help="批次工作目录，例如 work/japanese/JVS/my_run")
    parser.add_argument("--from", dest="start", choices=STAGE_ORDER, default="s1", help="起始阶段（默认 s1）")
    parser.add_argument("--to", dest="end", choices=STAGE_ORDER, default="s12", help="结束阶段（默认 s12）")
    parser.add_argument("--gpu", default=None, help="指定物理 GPU 编号（写入 CUDA_VISIBLE_DEVICES）")
    parser.add_argument("--show-config", action="store_true", help="仅打印合并后的生效配置并退出")
    parser.add_argument("--dry-run", action="store_true", help="仅打印将执行的阶段命令，不实际运行")
    args = parser.parse_args()

    cfg = resolve_config(args.language, Path(args.config) if args.config else None)
    if args.show_config:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return 0

    if not args.batch:
        parser.error("执行或 --dry-run 时必须提供 --batch")
    batch = Path(args.batch)
    if not batch.is_absolute():
        batch = ROOT / batch

    i0, i1 = STAGE_ORDER.index(args.start), STAGE_ORDER.index(args.end)
    if i0 > i1:
        parser.error(f"起始阶段 {args.start} 不能晚于结束阶段 {args.end}")

    plan = build_stage_plan(cfg, batch, args.gpu)
    selected = STAGE_ORDER[i0 : i1 + 1]

    print(f"=== Pipeline Runner | language={cfg['language']} | dataset={cfg['dataset'] or '-'} | stages={args.start}..{args.end} ===")
    print(f"Batch: {batch}\n")

    if not args.dry_run:
        store_json(batch / "pipeline_config.json", cfg)

    for stage_id in selected:
        step = plan[stage_id]
        print(f"[{stage_id}] {step['title']}")
        if step.get("action") == "s7_passthrough":
            print(f"  -> copy {step['src']} => {step['dst_dir'] / 'passed.jsonl'} (accept_all_s6_passed=true)")
            if not args.dry_run:
                run_passthrough_s7(step["src"], step["dst_dir"])
            continue
        if step.get("cmd") is None:
            print(f"  -> SKIP / NOTE: {step.get('note', '未配置执行命令')}")
            continue
        if step.get("action") == "write_threshold_and_run" and not args.dry_run:
            store_json(step["threshold_file"], step["threshold_payload"])
        print(f"  $ {format_cmd(step)}")
        if not args.dry_run:
            env = dict(os.environ)
            env.update(step.get("env", {}))
            subprocess.run(step["cmd"], cwd=ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

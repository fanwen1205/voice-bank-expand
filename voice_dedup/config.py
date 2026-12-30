"""Validate only local user configuration. Never infer a CUDA device."""
from dataclasses import dataclass
from pathlib import Path
import os
import warnings
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/local.yaml"


@dataclass
class Config:
    existing: Path | None
    new: Path | None
    work: Path
    model: Path
    gpu_ids: list
    top_k: int
    review: float | None
    duplicate: float | None
    consistency: float | None


def overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def load_config(filename):
    filename = filename.resolve()
    base = yaml.safe_load((ROOT / "configs/local.example.yaml").read_text("utf-8"))
    if filename.exists() or filename != DEFAULT.resolve():
        overrides = yaml.safe_load(filename.read_text("utf-8")) or {}
        for section, values in overrides.items():
            if section == "paths" and isinstance(values, dict) and "voice_bank" in values:
                del values["voice_bank"]
                warnings.warn("旧配置 paths.voice_bank 已忽略，请删除该项。只会检索 existing_voices 指定的音频。")
            if section not in base or not isinstance(values, dict) or values.keys() - base[section].keys():
                raise ValueError(f"未知配置或格式错误: {section}")
            base[section].update(values)
    paths = {}
    for name, value in base["paths"].items():
        if not value and name in ("existing_voices", "new_voices"):
            paths[name] = None
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"路径无效: {name}")
        else:
            paths[name] = (filename.parent / Path(value).expanduser()).resolve()
    work, model = paths["workspace"], paths["models"]
    if overlap(work, model):
        raise ValueError("工作和模型目录不能互相包含")
    if paths["existing_voices"] and paths["new_voices"] and overlap(paths["existing_voices"], paths["new_voices"]):
        raise ValueError("已有库与新增库输入不能互相包含")
    for src in (paths["existing_voices"], paths["new_voices"]):
        if src and any(overlap(src, target) for target in (work, model)):
            raise ValueError("输入与工作、模型目录必须分开")
    rt, opts = base["runtime"], base["dedup"]
    ids = rt["gpu_ids"]
    if (rt["device"] not in ("cpu", "cuda") or not isinstance(ids, list)
            or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)
            or (rt["device"] == "cuda") != bool(ids)):
        raise ValueError("cpu 使用空 gpu_ids，cuda 必须指定不同的物理卡号")
    if type(opts["top_k"]) is not int or opts["top_k"] < 1:
        raise ValueError("top_k 必须为正整数")
    for k, v in opts.items():
        if k != "top_k" and v is not None and (type(v) not in (int, float) or not -1 <= v <= 1):
            raise ValueError(f"{k} 需要 [-1,1] 数值或 null")
    low, high = opts["review_threshold"], opts["duplicate_threshold"]
    if high is not None and (low is None or low >= high):
        raise ValueError("duplicate_threshold 必须高于已设置的 review_threshold")
    return Config(paths["existing_voices"], paths["new_voices"], work, model,
                  ids, opts["top_k"], low, high, opts["min_window_similarity"])


def set_devices(ids):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, ids))

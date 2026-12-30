"""Canonical public voice IDs and conversion of previously published numeric IDs."""
import hashlib
import json
import re
from pathlib import Path

from pipeline.src.shared.common import LANG_CODE

RESOURCES = Path(__file__).resolve().parents[2] / "resources"
LOCAL_EXPORT = RESOURCES.parent / "configs/export.local.json"


def export_settings(path):
    """Optional per-installation aliases and read-only catalogs."""
    settings = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    if not isinstance(settings, dict) or settings.keys() - {"dataset_abbreviations", "prior_catalogs"}:
        raise ValueError(f"{path} 的导出配置字段无效")
    aliases = settings.get("dataset_abbreviations", {})
    catalogs = settings.get("prior_catalogs", [])
    if not isinstance(aliases, dict) or not all(k.strip() for k in aliases):
        raise ValueError("dataset_abbreviations 必须是数据集名和简称的映射")
    if not isinstance(catalogs, list) or not all(isinstance(p, str) and p.strip() for p in catalogs):
        raise ValueError("prior_catalogs 必须是已有音色清单的路径列表")
    codes = json.loads((RESOURCES / "dataset-abbreviations.json").read_text(encoding="utf-8"))
    codes.update(aliases)
    if (not all(isinstance(code, str) and re.fullmatch("[a-z0-9]+", code) for code in codes.values())
            or len(set(codes.values())) != len(codes)):
        raise ValueError("数据集简称必须唯一且仅由小写字母或数字组成")
    return codes, tuple((path.parent / p).resolve() for p in catalogs)


DATASETS, PRIOR_CATALOGS = export_settings(LOCAL_EXPORT)
PUBLIC_ID = re.compile(r"vb_([a-z]{2})_([a-z0-9]+)_([0-9]{4})")
PREVIOUS_ID = re.compile(r"vb_([a-z]{2})_([a-z0-9]+)_([0-9]{4}|[0-9]{6})")


def dataset_code(dataset):
    if dataset in DATASETS:
        return DATASETS[dataset]
    # Stable across shards and machines. A registered short code takes precedence.
    code = "x" + hashlib.sha256(dataset.encode("utf-8")).hexdigest()[:12]
    if code in DATASETS.values():
        raise ValueError("自动简称与已登记简称冲突，请手动登记")
    return code


def prefix_for(key):
    language, dataset = key
    return f"vb_{LANG_CODE[language]}_{dataset_code(dataset)}_"


def canonical_id(voice, key):
    m = PREVIOUS_ID.fullmatch(voice)
    lang, dataset = key
    old_code = re.sub(r"[^a-z0-9]", "", dataset.lower())
    canonical_prefix = prefix_for(key)
    if (not m or m[1] != LANG_CODE[lang] or m[2] not in (dataset_code(dataset), old_code)
            or not 1 <= int(m[3]) <= 9999):
        raise ValueError(f"音色编号与语种、数据集或四位序号范围不符：{voice}")
    return f"{canonical_prefix}{int(m[3]):04d}"

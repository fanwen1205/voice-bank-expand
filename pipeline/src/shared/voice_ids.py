"""Canonical public voice IDs and conversion of previously published numeric IDs."""
import json
import re
from pathlib import Path

from pipeline.src.shared.common import LANG_CODE

DATASETS = json.loads((Path(__file__).resolve().parents[2] / "resources/dataset-abbreviations.json").read_text())
if len(set(DATASETS.values())) != len(DATASETS) or any(not re.fullmatch("[a-z0-9]+", code) for code in DATASETS.values()):
    raise ValueError("数据集简称必须唯一且仅由小写字母或数字组成")
PUBLIC_ID = re.compile(r"vb_([a-z]{2})_([a-z0-9]+)_([0-9]{4})")
PREVIOUS_ID = re.compile(r"vb_([a-z]{2})_([a-z0-9]+)_([0-9]{4}|[0-9]{6})")


def prefix_for(key):
    language, dataset = key
    if dataset not in DATASETS:
        raise ValueError(f"请在 dataset-abbreviations.json 中登记数据集简称：{dataset}")
    return f"vb_{LANG_CODE[language]}_{DATASETS[dataset]}_"


def canonical_id(voice, key):
    m = PREVIOUS_ID.fullmatch(voice)
    lang, dataset = key
    old_code = re.sub(r"[^a-z0-9]", "", dataset.lower())
    canonical_prefix = prefix_for(key)
    if (not m or m[1] != LANG_CODE[lang] or m[2] not in (DATASETS[dataset], old_code)
            or not 1 <= int(m[3]) <= 9999):
        raise ValueError(f"音色编号与语种、数据集或四位序号范围不符：{voice}")
    return f"{canonical_prefix}{int(m[3]):04d}"

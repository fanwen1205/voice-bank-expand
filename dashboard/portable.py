"""Aggregate-only dashboard for independent runs. Never read audio, transcripts or model paths."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from pipeline.src.batch import STAGE_DIRS
from pipeline.src.shared.common import LANG_CODE

IGNORED = frozenset(STAGE_DIRS.values()) | {
    "s0_manifest",
    "s11_clone_minimax",
    "s11_clone",
    "screening_runs",
    "s12_age_gender",
    "archive",
    "final",
    "audio",
    "data",
    "model",
    "voice_annotations",
}
TITLES = {
    "s1": "基础规格",
    "s2": "人声切分",
    "s3": "音乐与异常发声",
    "s4": "感知音质",
    "s5": "单人及重叠",
    "s6": "文本一致性",
    "s7": "首尾边界",
    "s8": "语速",
    "s9": "同人文本去重",
    "s10": "声纹一致性",
    "s11_prepare": "组装参考音频",
    "ref": "参考时长",
    "s11_minimax": "合成",
    "s11_score": "独立识别",
    "s11_sim": "音色相似度与稳定性",
    "s11_gate": "整音色验收",
    "s12": "听感标注",
    "export": "导出并复核",
}
COUNTS = {
    "total",
    "candidates",
    "passed",
    "errors",
    "skipped",
    "forwarded",
    "review_required",
    "voices",
    "unassembled",
    "scored_clips",
    "requested_clips",
    "rejected",
    "complete_voices",
    "pending",
    "boundary_check_passed",
}


def read(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("invalid receipt")
    return obj


def discover(work):
    for folder, code in LANG_CODE.items():
        base = work / folder
        if not base.is_dir() or base.is_symlink():
            continue
        for parent, children, files in os.walk(base, followlinks=False):
            path = Path(parent)
            children[:] = sorted(
                child
                for child in children
                if not child.startswith(".") and (path == base or child not in IGNORED)
            )
            if path == base:
                continue
            if "pipeline_config.json" in files or (path / "s0_manifest/summary.json").is_file():
                yield path, code


def snapshot(work, languages):
    groups = defaultdict(list)
    invalid = 0
    for path, code in discover(work):
        try:
            config_path = path / "pipeline_config.json"
            config = read(config_path) if config_path.is_file() else {}
            if config and config.get("schema_version") != 2:
                continue  # historical runner, no per-stage receipts
            record = config.get("manifest") or read(path / "s0_manifest/summary.json")
            if record.get("language", code) != code or config.get("language", code) != code:
                raise ValueError("language does not match folder")
            total = record["total"]
            if type(total) is not int or total < 0:
                raise ValueError("invalid total")
            status_path = path / "pipeline_status.json"
            state = read(status_path) if status_path.is_file() else {}
            completed = state.get("stages", {})
            stage = state.get("current_stage", "s0")
            status = state.get("status", "ready")
            if stage not in (*TITLES, "s0") or status not in ("running", "failed", "complete", "ready"):
                raise ValueError("invalid status")
            steps = []
            for sid, title in TITLES.items():
                if sid not in completed:
                    continue
                counts = {
                    k: v for k, v in completed[sid].items() if k in COUNTS and type(v) is int and v >= 0
                }
                steps.append(dict(id=sid, title=title, **counts))
            key = path.relative_to(work / next(k for k, v in LANG_CODE.items() if v == code))
            uid = hashlib.sha256(path.relative_to(work).as_posix().encode()).hexdigest()[:16]
            stamp = state.get("updated_at")
            if stamp:
                stamp = datetime.fromisoformat(stamp).isoformat(timespec="seconds")
            groups[code].append(
                dict(
                    id=uid,
                    name=key.parts[0],
                    run="/".join(key.parts[1:]) or "默认批次",
                    source_recordings=total,
                    stages=steps,
                    status=status,
                    stage=stage,
                    updated_at=stamp,
                    title=TITLES.get(stage, "清单导入"),
                )
            )
        except (OSError, KeyError, AttributeError, ValueError, TypeError):
            invalid += 1
    return dict(
        schema_version=3,
        portable=True,
        skipped_batches=invalid,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        languages=[
            dict(code=code, name=name, datasets=groups[code])
            for code, name, *_ in languages
            if code in groups
        ],
    )

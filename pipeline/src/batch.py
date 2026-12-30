"""Durable stage receipts for runner-managed batches. No ML imports or secrets."""

from datetime import datetime, timezone
import json

from pipeline.src.shared.checkpoints import source_fingerprint
from pipeline.src.shared.common import DATASET_DIRECTORY, LANG_CODE, read_jsonl, sha256, store_json
from pipeline.src.shared.voice_ids import dataset_code

STAGE_DIRS = {
    "s1": "s1_basic",
    "s2": "s2_vad",
    "s3": "s3_yamnet",
    "s4": "s4_dnsmos",
    "s5": "s5_diarize",
    "s6": "s6_asr",
    "s7": "s7_boundaries",
    "s8": "s8_speech_rate",
    "s9": "s9_text_dedup",
    "s10": "s10_consistency",
    "ref": "reference_duration",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_layout(root, batch, info):
    """Export keys are determined by the first two directories under work/."""
    name = DATASET_DIRECTORY.get(info["dataset"], info["dataset"])
    language = next(k for k, lang in LANG_CODE.items() if lang == info["language"])
    if name in (".", "..") or any(x in name for x in ("/", "\\", "\0")):
        raise ValueError("数据集名须为合法的单层目录名")
    expected = (root / "work" / language / name).resolve()
    if not batch.is_relative_to(expected):
        raise ValueError(f"批次应放在 {expected}/<run>/，以便导出使用正确语种和数据集")
    dataset_code(name)


def contract(root, batch, cfg, info):
    source = batch / "s0_manifest/manifest.jsonl"
    config = dict(
        cfg,
        schema_version=2,
        dataset=info["dataset"],
        manifest=info,
        manifest_sha256=sha256(source),
        sources_stat_sha256=source_fingerprint(read_jsonl(source)),
    )
    for name, path in (
        ("calibration", cfg["stages"]["s10"]["calibration"]),
        ("texts", cfg["stages"]["s11"]["texts"]),
    ):
        if path:
            config[name + "_sha256"] = sha256(root / path)
    return config


def check_resume(batch, config, order, start):
    path = batch / "pipeline_config.json"
    status = batch / "pipeline_status.json"
    if not path.exists():
        reserved = [
            *STAGE_DIRS.values(),
            "s11_clone_minimax",
            "s11_clone",
            "s12_age_gender",
            "screening_runs",
            "pipeline_status.json",
            "final-asr-threshold.json",
        ]
        if any((batch / d).exists() for d in reserved):
            raise ValueError("发现无配置凭证的历史产物，请新建批次")
        if start != "s1":
            raise ValueError("新批次须从 s1 开始，或先用 --preflight 检查后续阶段")
        return {"schema_version": 2, "stages": {}}
    old = load(path)
    for key in sorted((set(config) | set(old)) - {"envs", "sources"}):
        if old.get(key) != config.get(key):
            raise ValueError(f"批次的 {key} 已变更。为防止复用旧结果，请新建批次")
    state = load(status) if status.exists() else {"schema_version": 2, "stages": {}}
    previous = order[: order.index(start)]
    for sid in previous:
        if sid not in state["stages"]:
            raise ValueError(f"缺少 {sid} 成功记录，请从该阶段继续")
        # Check the immediate predecessor plus all upstream plans and receipts
        # used after reference assembly. Avoid rereading every large ledger.
        if sid == previous[-1] or sid not in STAGE_DIRS or sid == "ref":
            for filename, digest in state["stages"][sid]["files"].items():
                path = batch / filename
                if not path.is_file() or sha256(path) != digest:
                    raise ValueError(f"{sid} 产物丢失或变化，请先重跑 {sid}：{filename}")
    return state


def receipt(batch, config, sid, prior):
    stage = batch / config["stages"]["s11"]["directory"]
    counts = {}
    files = []
    if sid in STAGE_DIRS:
        folder = batch / STAGE_DIRS[sid]
        summary = load(folder / "summary.json")
        files = [folder / "passed.jsonl"]
        counts = {
            key: summary[key]
            for key in (
                "total",
                "candidates",
                "passed",
                "errors",
                "skipped",
                "review_required",
                "forwarded",
                "boundary_check_passed",
            )
            if key in summary
        }
        total = summary.get("total", summary.get("candidates"))
        if total and summary.get("errors") == total:
            raise RuntimeError(f"{sid} 全部 {total} 条执行出错，请检查 {folder} 下的结果")
        if total and summary.get("passed") == 0:
            print(f"注意：{sid} 通过数为 0，请复核 {folder / 'summary.json'}")
    elif sid == "s11_prepare":
        files = [stage / "plan.json"]
        counts["voices"] = len(load(files[0])["voices"])
        counts["unassembled"] = sum(1 for _ in read_jsonl(stage / "unassembled.jsonl"))
    elif sid == "s11_minimax":
        counts["voices"] = prior["ref"]["passed"]
        counts["requested_clips"] = counts["voices"] * config["stages"]["s11"]["count"]
    elif sid == "s11_score":
        files = [stage / name for name in ("voices_evaluated.jsonl", "clips_results.jsonl", "summary.json")]
        summary = load(files[-1])
        counts = {k: summary[k] for k in ("voices", "complete_voices", "scored_clips", "requested_clips")}
    elif sid == "s11_sim":
        files = [stage / "similarity" / name for name in ("clips.jsonl", "voices.csv", "summary.json")]
        summary = load(files[-1])
        if not summary["complete"] or summary["scored_clips"] != 50 * prior["ref"]["passed"]:
            raise ValueError("Incomplete S11 similarity scores")
        counts = {k: summary[k] for k in ("voices", "scored_clips")}
    elif sid == "s11_gate":
        files = [
            stage / "final_asr_gate.json",
            stage / "final_asr_voices.csv",
            batch / "final-asr-threshold.json",
        ]
        summary = load(files[0])
        counts = {k: summary[k] for k in ("voices", "passed", "pending", "rejected")}
    elif sid == "s12":
        files = [batch / "s12_age_gender/summary.json", batch / "s12_age_gender/results.jsonl"]
        counts["voices"] = load(files[0])["completed_voices"]
    elif sid == "export":
        counts["voices"] = prior["s12"]["voices"]
    return dict(counts, files={str(p.relative_to(batch)): sha256(p) for p in files})


def mark(batch, state, sid, status):
    state.update(
        current_stage=sid, status=status, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    store_json(batch / "pipeline_status.json", state)

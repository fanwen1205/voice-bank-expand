"""Cross-check the local REF, S11 generation and scoring ledgers before consuming them."""

import csv
import json
from pathlib import Path
import re

from pipeline.src.shared.common import decode_pcm, read_jsonl, sha256


def qualified_voices(stage, plan, *, language=None):
    """Return only REF-approved voices. Never infer consent or eligibility from plan membership."""
    stage = Path(stage).resolve()
    policy = plan["config"]
    if policy.get("backend") != "minimax" or policy.get("diagnostic") or policy.get("count") != 50:
        raise ValueError("正式评测要求非诊断计划且每音色 50 句")
    folder = stage.parent / "reference_duration"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    ref_config = summary["config"]
    if ref_config["plan_sha256"] != sha256(stage / "plan.json"):
        raise ValueError("REF 与计划不一致，请重新执行 ref")
    if ref_config["min_reference_duration_s"] < policy["min_reference_duration_s"] or (
        policy["max_reference_duration_s"] is not None
        and (
            ref_config.get("max_reference_duration_s") is None
            or ref_config["max_reference_duration_s"] > policy["max_reference_duration_s"]
        )
    ):
        raise ValueError("REF 验收条件比本批次组装策略宽松")
    ledger = folder / "passed.jsonl"
    if ref_config.get("passed_sha256") != sha256(ledger):
        raise ValueError("REF 通过清单摘要不符，请重新执行 ref")
    indexed = {v["voice_id"]: v for v in plan["voices"]}
    if len(indexed) != len(plan["voices"]) or len(indexed) != summary["total"]:
        raise ValueError("REF 计划包含重复音色或总数不一致")
    selected, seen, utterances = [], set(), set()
    for row in read_jsonl(ledger):
        vid = row["voice_id"]
        if vid not in indexed or vid in seen or row.get("duration_pass") is not True:
            raise ValueError("REF 清单有未通过、重复或计划之外的音色")
        seen.add(vid)
        voice = indexed[vid]
        if (
            not re.fullmatch(r"voice_[0-9a-f]{16}", vid)
            or not voice.get("upstream_pass")
            or voice.get("diagnostic")
            or voice.get("backend") != "minimax"
            or voice["language"] != policy["language"]
            or (language and voice["language"] != language)
            or any(voice[k] != row[k] for k in ("language", "reference_sha256", "reference_audio_path"))
            or len(voice["utterances"]) != 50
            or len({item["target_text"].strip() for item in voice["utterances"]}) != 50
        ):
            raise ValueError(f"{vid} 未通过正式计划核验")
        path = stage / "references" / (vid + ".wav")
        if path.resolve() != Path(voice["reference_audio_path"]).resolve() or path.is_symlink():
            raise ValueError(f"{vid} 参考音频路径不符")
        frames, digest, silent = decode_pcm(path)
        duration = frames / 24000
        maximum = ref_config.get("max_reference_duration_s")
        if (
            silent
            or digest != row["reference_sha256"]
            or duration != row["reference_duration_s"]
            or duration < ref_config["min_reference_duration_s"]
            or (maximum is not None and duration > maximum)
        ):
            raise ValueError(f"{vid} 参考音频或时长不符")
        for item in voice["utterances"]:
            uid = item["utt_id"]
            if (
                uid in utterances
                or not re.fullmatch(re.escape(vid) + r"_[A-Za-z0-9_-]+", uid)
                or item["voice_id"] != vid
                or item["language"] != voice["language"]
                or item["ref_audio"] != voice["reference_audio_path"]
                or not item["target_text"].strip()
            ):
                raise ValueError(f"{vid} 有重复或不匹配的评测句")
            utterances.add(uid)
        selected.append(voice)
    if len(selected) != summary["passed"]:
        raise ValueError("REF 通过数不一致")
    return selected


def generation_records(stage, voice):
    """Associate each WAV with its original synthesis receipt, reference and target."""
    path = stage / "generated" / voice["voice_id"] / "results.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {r["utt_id"]: r for r in rows}
    if len(records) != len(rows) or records.keys() - {u["utt_id"] for u in voice["utterances"]}:
        raise ValueError("合成结果含重复或计划外的 utterance ID")
    return records


def verify_generated(stage, voice, item, records, *, score=None):
    from pipeline.src.stages.s11_minimax import MODEL, clone_id

    uid = item["utt_id"]
    wav = stage / "generated" / voice["voice_id"] / (uid + ".wav")
    receipt = records.get(uid, {})
    if (
        receipt.get("status") != "ok"
        or receipt.get("model") != MODEL
        or receipt.get("remote_voice_id") != clone_id(voice, voice["language"])
        or receipt.get("output_path") != str(wav)
        or receipt.get("speaker_id") != ("" if item.get("speaker_id") is None else str(item["speaker_id"]))
        or any(receipt.get(key) != item[key] for key in ("language", "target_text", "ref_audio"))
        or not wav.is_file()
        or wav.is_symlink()
        or sha256(wav) != receipt.get("audio_sha256")
    ):
        raise ValueError(f"{uid} 合成 WAV 或回执与计划不符，请核查生成阶段")
    if score is not None and (
        score.get("audio_sha256") != receipt["audio_sha256"]
        or score.get("target_text") != item["target_text"]
        or score.get("voice_id") != voice["voice_id"]
        or score.get("language") != voice["language"]
    ):
        raise ValueError(f"{uid} 评分版本不符，请重新评分")
    return receipt["audio_sha256"]

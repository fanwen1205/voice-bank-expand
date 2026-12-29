"""Calibrate on independently verified candidate identities from a pilot S10 run."""

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations, islice
import json
from pathlib import Path

import numpy as np

from pipeline.src.shared.common import read_jsonl, sha256, store_json
from pipeline.src.shared.manifest import present
from pipeline.src.stages.s10_calibrate_threshold import PROTOCOL_ID, create_report
from pipeline.src.stages.s10_speaker_consistency import minimum_cross_cosine
from pipeline.src.stages.s10_trial import negative_pairs, stable_key, write_scores


def load_labels(path):
    """Never use inferred speaker assignments or official IDs without verification."""
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"audio_id", "speaker_id", "verification_source"}
        if not required.issubset(reader.fieldnames or []) or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError("需要音频 ID、已确认的全局身份和核实来源")
        for n, row in enumerate(reader, 2):
            if not all(present(row.get(k)) for k in required) or None in row:
                raise ValueError(f"标签第 {n} 行不完整，请删除未核实的行")
            aid = row["audio_id"]
            if aid in labels:
                raise ValueError(f"重复候选 {aid}")
            labels[aid] = row["speaker_id"].strip()
    if len(set(labels.values())) < 10:
        raise ValueError("按身份划分校准和验证集需要至少 10 个已确认的全局身份")
    return labels


def load_vectors(stage, labels):
    vectors = {}
    sources = set()
    for row in read_jsonl(stage / "results.jsonl"):
        aid = row["audio_id"]
        if aid not in labels:
            continue
        if aid in vectors or row.get("s10_embedding_extracted") is not True:
            raise ValueError(f"重复或无声纹的候选 {aid}")
        sources.add((row["dataset"], row["language"]))
        name = hashlib.sha256(aid.encode()).hexdigest()[:24] + "_windows.npy"
        path = stage / "embeddings" / name
        if path.is_symlink() or sha256(path) != row.get("s10_window_embeddings_sha256"):
            raise ValueError(f"{aid} 的分窗声纹摘要不符，请用新版 S10 重新提取")
        vec = np.load(path, allow_pickle=False)
        if (
            vec.shape != (row["s10_window_count"], 256)
            or not len(vec)
            or not np.isfinite(vec).all()
            or np.any(np.linalg.norm(vec, axis=1) == 0)
        ):
            raise ValueError(f"{aid} 的分窗声纹无效")
        vectors[aid] = vec
    if vectors.keys() != labels.keys() or len(sources) != 1:
        raise ValueError("每条人工核实的记录须对应同一试跑批次中的一条候选")
    return vectors


def calibrate(stage, labels_file, output, limit=20000, max_far=0.001):
    if limit < 10000 or not 0 <= max_far <= 0.001:
        raise ValueError("校准异人对至少 10,000 对，目标 FAR 需在 [0, 0.001] 内")
    stage, output = stage.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(stage):
        raise ValueError("请使用 S10 目录以外的全新输出目录")
    config = json.loads((stage / "run_config.json").read_text(encoding="utf-8"))
    if config["protocol_id"] != PROTOCOL_ID or config.get("diagnostic"):
        raise ValueError("需要与当前协议一致、非诊断的 S10 试跑结果")
    model_hash = config["model_sha256"]
    labels_hash = sha256(labels_file)
    labels = load_labels(labels_file)
    speakers = sorted(set(labels.values()), key=stable_key)
    cut = int(len(speakers) * 0.8)
    train, held_out = set(speakers[:cut]), set(speakers[cut:])
    by = {aid: dict(audio_id=aid, speaker_id=sid) for aid, sid in labels.items()}
    pairs = negative_pairs(by.values(), train, limit)
    if len(pairs) < 10000:
        raise ValueError(f"按身份隔离后校准集只有 {len(pairs)} 对，至少需要 10,000 对")
    validation = negative_pairs(by.values(), held_out, limit)
    vectors = load_vectors(stage, labels)
    if sha256(labels_file) != labels_hash:
        raise ValueError("标注文件在校准过程中发生变化")
    output.mkdir(parents=True)
    calibration_file = output / "calibration_pairs.csv"
    validation_file = output / "validation_pairs.csv"
    source = "independently verified speaker labels"
    write_scores(calibration_file, pairs, by, vectors, model_hash, labels_hash, source=source)
    report = create_report(calibration_file, model_hash, max_far)
    threshold = report["threshold"]
    scores = write_scores(validation_file, validation, by, vectors, model_hash, labels_hash, source=source)
    groups = defaultdict(list)
    for aid, sid in labels.items():
        if sid in held_out:
            groups[sid].append(aid)
    same = (p for speaker in sorted(held_out) for p in combinations(sorted(groups[speaker]), 2))
    genuine = [minimum_cross_cosine(vectors[a], vectors[b]) for a, b in islice(same, limit)]
    false_accepts = sum(score >= threshold for score in scores)
    false_rejects = sum(score < threshold for score in genuine)
    report.update(
        label_source=source,
        labels_sha256=labels_hash,
        pilot_config_sha256=sha256(stage / "run_config.json"),
        calibration_speakers=sorted(train),
        validation_speakers=sorted(held_out),
        validation_pairs_sha256=sha256(validation_file),
        validation=dict(
            negative_pairs=len(scores),
            false_accepts=false_accepts,
            empirical_far=false_accepts / len(scores),
            positive_pairs=len(genuine),
            false_rejects=false_rejects,
            empirical_frr=false_rejects / len(genuine) if genuine else None,
        ),
    )
    store_json(output / "calibration_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="试跑批次的 s10_consistency 目录")
    parser.add_argument("--verified-labels", required=True, type=Path, help="独立核实身份的 CSV")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--negative-pairs", type=int, default=20000)
    parser.add_argument("--max-far", type=float, default=0.001)
    args = parser.parse_args()
    try:
        report = calibrate(args.stage, args.verified_labels, args.out, args.negative_pairs, args.max_far)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: report[k] for k in ("threshold", "negative_pairs", "empirical_far", "validation")}))


if __name__ == "__main__":
    main()

"""Prepare delivered reference WAVs and compare S12 predictions by delivery ID and audio digest."""
import argparse
import csv
import json
import os
import statistics
from collections import Counter
from pathlib import Path

from pipeline.src.stages.export_final import CATALOG, MAPPING, read_csv
from pipeline.src.shared.common import sha256, store_json
from pipeline.src.shared.common import read_jsonl, write_jsonl
from pipeline.src.stages.s12_age_gender import GENDER_AGE_CATALOG, PERCEIVED_AGE_BANDS, by_voice


def prepare(batch, delivery, output, expected):
    stage = batch / "s12_age_gender"
    summary = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
    results = stage / "results.jsonl"
    labels = stage / GENDER_AGE_CATALOG
    if (summary["state"] != "complete" or sha256(results) != summary["results_sha256"]
            or sha256(labels) != summary["catalog_sha256"]):
        raise ValueError("S12 基线不完整，或结果与清单的 SHA-256 不符")
    mappings = by_voice(read_csv(stage / MAPPING))
    baseline = by_voice(read_jsonl(results))
    catalog = by_voice(read_csv(labels))
    published = by_voice(read_csv(delivery / CATALOG))
    source_ids = {row["source_voice_id"] for row in mappings.values()}
    if (len(source_ids) != len(mappings) or source_ids != baseline.keys() or source_ids != catalog.keys()
            or not mappings.keys() <= published.keys() or len(mappings) != summary["completed_voices"]
            or len(mappings) != summary["voices"] or (expected is not None and len(mappings) != expected)):
        raise ValueError("映射、基线及交付清单的音色 ID 或数量不符")
    rows = []
    for voice_id, mapping in sorted(mappings.items()):
        source_id = mapping["source_voice_id"]
        model = baseline[source_id]
        label = catalog[source_id]
        audio = (delivery / "audio" / f"{voice_id}.wav").resolve()
        if (audio.parent != (delivery / "audio").resolve() or sha256(audio) != mapping["reference_sha256"]
                or model["reference_sha256"] != mapping["reference_sha256"]):
            raise ValueError(f"{voice_id} 的交付 WAV 与原始 S12 摘要不一致")
        if (model["perceived_age_label"] != label["年龄段"]
                or model["perceived_gender_label"] != label["性别"]
                or model["perceived_age_years"] != int(label["听感年龄（岁）"])
                or any(published[voice_id][k] != mapping[k] for k in ("名称", "昵称"))):
            raise ValueError(f"{voice_id} 的交付身份或原始 S12 标签不一致")
        rows.append(dict(voice_id=voice_id, source_voice_id=source_id, sha256=mapping["reference_sha256"],
                         audio_path=str(audio), baseline_gender=label["性别"], baseline_age_band=label["年龄段"],
                         baseline_age_years=model["perceived_age_years"]))
    write_jsonl(output, rows)
    return len(rows)


def compare(inputs, predictions, output, segment_consistency=None):
    manifest = by_voice(read_jsonl(inputs))
    predicted = by_voice(read_jsonl(predictions))
    if not manifest or manifest.keys() != predicted.keys():
        missing = sorted(manifest.keys() - predicted.keys())
        extra = sorted(predicted.keys() - manifest.keys())
        raise ValueError(f"对照集为空或 ID 不一致，缺 {missing}，多 {extra}")
    segments = {}
    if segment_consistency is not None:
        rows = list(read_jsonl(segment_consistency))
        segments = {r["public_voice_id"]: r for r in rows}
        if len(rows) != len(segments) or segments.keys() != manifest.keys():
            raise ValueError("成对台词结果与交付录音列表不一致")
    bands = [label for _, _, _, label in PERCEIVED_AGE_BANDS]
    gender_pairs, age_pairs = Counter(), Counter()
    age_deltas, comparisons = [], []
    for voice_id, ref in sorted(manifest.items()):
        record = predicted[voice_id]
        if record["status"] != "ok" or record["sha256"] != ref["sha256"]:
            raise ValueError(f"{voice_id} 缺成功推理或音频摘要不符")
        profile = record["profile"]
        gender, age = profile["gender"], profile["age_band"]
        old_gender, old_age, old_years = ref["baseline_gender"], ref["baseline_age_band"], ref["baseline_age_years"]
        gender_pairs[old_gender, gender] += 1
        age_pairs[old_age, age] += 1
        new_years = profile["age_years"]
        delta = None if new_years is None else new_years - old_years
        if delta is not None:
            age_deltas.append(delta)
        row = {"交付编号": voice_id, "源音色编号": ref["source_voice_id"], "WAV SHA-256": ref["sha256"],
               "原模型性别": old_gender, "Qwen性别": gender, "性别一致": int(old_gender == gender),
               "原模型年龄段": old_age, "Qwen年龄段": age, "年龄段一致": int(old_age == age),
               "原模型听感年龄（岁）": old_years, "Qwen听感年龄（岁）": new_years, "Qwen减原模型（岁）": delta}
        for field, heading in (("pitch", "音高感"), ("timbre", "音色特质"), ("speed", "语速感"),
                               ("emotion", "情绪"), ("environment", "录音环境")):
            value = profile[field]
            row[heading] = "、".join(value) if isinstance(value, list) else value
        row["整段是否限定词表重推"] = "是" if record.get("generation_mode") == "fixed_vocabulary_repair" else "否"
        if segments:
            pair = segments[voice_id]
            for suffix in ("a", "b"):
                sample = pair["profile_" + suffix]
                heading = "片段" + suffix.upper()
                row[heading + "开始（秒）"] = pair["start_s_" + suffix]
                row[heading + "结束（秒）"] = pair["end_s_" + suffix]
                row[heading + "性别"] = sample["gender"]
                row[heading + "年龄段"] = sample["age_band"]
                row[heading + "听感年龄（岁）"] = sample["age_years"]
                row[heading + "音色特质"] = "、".join(sample["timbre"])
            row["两片段共有特质"] = "、".join(pair["timbre_shared"])
            row["整段与两片段共有特质"] = "、".join(
                tag for tag in profile["timbre"] if tag in pair["timbre_shared"])
        row["参考WAV（相对本表）"] = os.path.relpath(ref["audio_path"], output)
        comparisons.append(row)

    def agreements(pairs, known_labels):
        matches = sum(n for (left, right), n in pairs.items() if left == right and left in known_labels)
        paired = sum(n for (left, right), n in pairs.items() if left in known_labels and right in known_labels)
        return dict(matches=matches, total=len(manifest), both_labeled=paired,
                    baseline_to_qwen=[dict(baseline=left, qwen=right, count=n)
                                      for (left, right), n in sorted(pairs.items())])

    summary = dict(voices=len(manifest), inputs_sha256=sha256(inputs), predictions_sha256=sha256(predictions),
                   gender=agreements(gender_pairs, ["男生", "女生"]), age_band=agreements(age_pairs, bands),
                   age_years={"paired": len(age_deltas),
                              "mean_qwen_minus_baseline": statistics.mean(age_deltas) if age_deltas else None,
                              "mean_absolute_difference": statistics.mean(map(abs, age_deltas)) if age_deltas else None})
    output.mkdir(parents=True, exist_ok=True)
    target = output / "comparison.csv"
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.DictWriter(stream, list(comparisons[0]))
        table.writeheader()
        table.writerows(comparisons)
    temporary.replace(target)
    store_json(output / "comparison-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--batch", required=True, type=Path)
    prep.add_argument("--delivery", required=True, type=Path)
    prep.add_argument("--expect", type=int)
    prep.add_argument("--out", required=True, type=Path, help="独立试验的输入 JSONL")
    stats = commands.add_parser("compare")
    stats.add_argument("--inputs", required=True, type=Path)
    stats.add_argument("--predictions", required=True, type=Path)
    stats.add_argument("--segments", type=Path, help="成对台词对照结果 segment-consistency.jsonl")
    stats.add_argument("--out", required=True, type=Path, help="独立试验的对照输出目录")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.batch, args.delivery, args.out, args.expect))
    else:
        print(json.dumps(compare(args.inputs, args.predictions, args.out, args.segments), ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Select disjoint original utterances in delivered WAVs and compare blind S12 profiles."""
import argparse
import hashlib
import json
import re
import statistics
import wave
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pipeline.src.stages.export_final import MAPPING, read_csv
from pipeline.src.shared.common import sha256, store_json
from pipeline.src.shared.common import read_jsonl, write_jsonl
from pipeline.src.shared.voice_ids import PUBLIC_ID
from pipeline.src.stages.s12_age_gender import by_voice


SCALARS = ("gender", "age_band", "pitch", "speed", "emotion", "environment")
REVIEW = "待复核"


def select_pair(segments, wave_file):
    rate = wave_file.getframerate()
    candidates = []
    for segment in segments:
        start = round(segment["reference_start_s"] * rate)
        end = round(segment["reference_end_s"] * rate)
        if not 0 <= start < end <= wave_file.getnframes():
            raise ValueError(f"原台词越过交付 WAV 边界：{segment['audio_id']}")
        words = tuple(re.findall(r"\w+", segment["text"].casefold()))
        if words:
            candidates.append((end - start, start, end, segment["audio_id"], words, segment))
    # Maximize the shorter utterance first, then the longer one. Resolve ties by chronology and ID.
    candidates.sort(key=lambda c: (-c[0], c[1], c[3]))
    pairs = []
    for a, b in combinations(candidates, 2):
        if (a[3] == b[3] or a[4] == b[4] or min(a[2], b[2]) > max(a[1], b[1])):
            continue
        x, y = a[5], b[5]
        if (x["source_audio_id"] == y["source_audio_id"]
                and min(x["source_end_s"], y["source_end_s"]) > max(x["source_start_s"], y["source_start_s"])):
            continue
        pairs.append((a, b))
    if not pairs:
        raise ValueError("找不到两个台词不同且互不重叠的原片段")
    best = max(pairs, key=lambda pair: (pair[1][0], pair[0][0]))
    chosen = []
    for _, start, end, segment_id, _, segment in sorted(best, key=lambda c: (c[1], c[3])):
        wave_file.setpos(start)
        digest = hashlib.sha256(wave_file.readframes(end - start)).hexdigest()
        if digest != segment["pcm16_sha256"]:
            raise ValueError(f"{segment_id} 的交付 PCM 与 S10 记录不符")
        chosen.append(dict(segment_id=segment_id, source_audio_id=segment["source_audio_id"],
                           start_s=start / rate, end_s=end / rate, segment_pcm16_sha256=digest))
    return chosen


def prepare(batch, delivery, output, expected):
    mappings = by_voice(read_csv(batch / "s12_age_gender" / MAPPING))
    references = by_voice(read_jsonl(batch / "s10_reference_duration" / "passed.jsonl"))
    sources = {row["source_voice_id"] for row in mappings.values()}
    if (not mappings or len(sources) != len(mappings) or not sources <= references.keys()
            or (expected is not None and len(mappings) != expected)):
        raise ValueError("正式交付 ID 映射数量、唯一性或 S10 引用有误")
    rows = []
    for public_id, mapping in sorted(mappings.items()):
        if not PUBLIC_ID.fullmatch(public_id):
            raise ValueError(f"无效交付编号：{public_id}")
        audio = (delivery / "audio" / f"{public_id}.wav").resolve()
        source_id = mapping["source_voice_id"]
        reference = references[source_id]
        digest = sha256(audio)
        if not digest == reference["reference_sha256"] == mapping["reference_sha256"]:
            raise ValueError(f"{public_id} 的交付 WAV、批次映射及 S10 摘要不符")
        with wave.open(str(audio)) as wave_file:
            if wave_file.getsampwidth() != 2 or wave_file.getnchannels() != 1:
                raise ValueError(f"{public_id} 需要单声道 PCM16 交付 WAV")
            selected = select_pair(reference["selected_segments"], wave_file)
        for slot, segment in zip(("A", "B"), selected):
            rows.append(dict(voice_id=f"{public_id}@{slot}", public_voice_id=public_id,
                             source_voice_id=source_id, audio_path=str(audio), sha256=digest, **segment))
    return write_jsonl(output, rows)


def compare(inputs, predictions, output):
    manifest = by_voice(read_jsonl(inputs))
    results = by_voice(read_jsonl(predictions))
    if not manifest or manifest.keys() != results.keys():
        raise ValueError("片段清单与预测中的 ID 不一致，或清单为空")
    pairs = defaultdict(dict)
    for key, row in manifest.items():
        result = results[key]
        public = row["public_voice_id"]
        slot = key.rsplit("@", 1)[-1]
        if (slot not in ("A", "B") or key != f"{public}@{slot}" or result["status"] != "ok"
                or any(row[field] != result[field] for field in ("sha256", "start_s", "end_s"))
                or not 0 <= row["start_s"] < row["end_s"]):
            raise ValueError(f"{key} 推理状态、音频摘要或选片边界不符")
        pairs[public][slot] = row, result["profile"]

    scalar_counts = {field: Counter() for field in SCALARS}
    tag_counts = Counter()
    age_differences, overlaps, details = [], [], []
    for public, pair in sorted(pairs.items()):
        if pair.keys() != {"A", "B"}:
            raise ValueError(f"{public} 缺少一段台词")
        (a, first), (b, second) = pair["A"], pair["B"]
        if (a["sha256"] != b["sha256"] or a["end_s"] > b["start_s"]
                or a["segment_id"] == b["segment_id"]):
            raise ValueError(f"{public} 两段台词来自不同 WAV、重叠或重复")
        for field, counts in scalar_counts.items():
            left, right = first[field], second[field]
            counts["both_labeled"] += left != REVIEW and right != REVIEW
            counts["matches"] += left == right and left != REVIEW
        age_a, age_b = first["age_years"], second["age_years"]
        if age_a is not None and age_b is not None:
            age_differences.append(abs(age_a - age_b))
        tags_a, tags_b = set(first["timbre"]), set(second["timbre"])
        for tags in (tags_a, tags_b):
            tag_counts.update(tags)
        jaccard = None
        if tags_a and tags_b:
            jaccard = len(tags_a & tags_b) / len(tags_a | tags_b)
            overlaps.append(jaccard)
        details.append(dict(public_voice_id=public, voice_id_a=a["voice_id"], voice_id_b=b["voice_id"],
                            start_s_a=a["start_s"], end_s_a=a["end_s"], start_s_b=b["start_s"], end_s_b=b["end_s"],
                            profile_a=first, profile_b=second, timbre_shared=sorted(tags_a & tags_b),
                            timbre_jaccard=jaccard))
    summary = dict(
        voices=len(pairs), segments=len(manifest), inputs_sha256=sha256(inputs),
        predictions_sha256=sha256(predictions), scalar_agreement=scalar_counts,
        age_years=dict(both_labeled=len(age_differences),
                       mean_absolute_difference=statistics.mean(age_differences) if age_differences else None),
        timbre=dict(both_labeled=len(overlaps), exact_matches=overlaps.count(1.0),
                    at_least_one_shared=sum(score > 0 for score in overlaps),
                    mean_jaccard=statistics.mean(overlaps) if overlaps else None,
                    tag_counts_across_segments=dict(sorted(tag_counts.items()))),
    )
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "segment-consistency.jsonl", details)
    store_json(output / "segment-consistency-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--batch", required=True, type=Path)
    prep.add_argument("--delivery", required=True, type=Path)
    prep.add_argument("--expect", type=int)
    prep.add_argument("--out", required=True, type=Path, help="片段输入 JSONL")
    stats = commands.add_parser("compare")
    stats.add_argument("--inputs", required=True, type=Path)
    stats.add_argument("--predictions", required=True, type=Path)
    stats.add_argument("--out", required=True, type=Path, help="一致性统计输出目录")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.batch, args.delivery, args.out, args.expect))
    else:
        print(json.dumps(compare(args.inputs, args.predictions, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()

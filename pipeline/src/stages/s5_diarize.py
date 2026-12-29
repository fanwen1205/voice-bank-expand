#!/usr/bin/env python3
"""S5：community-1 说话人分段／重叠检测，只接收 S1~S4 全通过的候选。

单人且无重叠直接保留。多人／重叠记录留档，非重叠单人区域写入 review.jsonl，
须经 ASR 句子边界对齐并重新检查切片后才可进入后续 passed 清单。
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from pipeline.src.shared.checkpoints import retry_errors
from pipeline.src.shared.common import ROOT, DEFAULT_RUN, build_tasks, dump_line, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s3_yamnet import crop_candidate
from pipeline.src.stages.s4_dnsmos import sha256, validate_record as validate_s3_record

MODEL_ID = "pyannote/speaker-diarization-community-1"


def validate_record(rec):
    validate_s3_record(rec)
    if rec.get("s4_pass") is not True:
        raise ValueError(f"{rec['audio_id']}: S5 只接收 S1~S4 均为 true 的候选")


def load_input(path, limit=None):
    rows, seen = [], set()
    for r in read_jsonl(path):
        validate_record(r)
        if r["audio_id"] in seen:
            raise ValueError(f"重复 audio_id：{r['audio_id']}")
        seen.add(r["audio_id"])
        rows.append(r)
        if limit is not None and len(rows) >= limit:
            break
    return rows


class Community1:
    def __init__(self, model, revision, cache_dir, threads, device="auto"):
        os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError("请使用 pipeline/.venv_pyannote；依赖见 pipeline/requirements/pyannote.txt") from exc
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("请求了 GPU，但当前 PyTorch/执行环境无法访问 CUDA；请使用 CUDA 版 PyTorch 并检查驱动访问")
        self.pipeline = Pipeline.from_pretrained(model, revision=revision, cache_dir=str(cache_dir))
        if self.pipeline is None:
            raise RuntimeError("模型加载失败：请在 Hugging Face 接受 community-1 条件并配置本机登录凭据")
        self.pipeline.to(torch.device(self.device))
        print(f"community-1 推理设备：{self.device}", flush=True)

    def __call__(self, waveform):
        # 用内存波形，避免额外的音频解码差异；不预设说话人数。
        result = self.pipeline({"waveform": self.torch.from_numpy(waveform[None, :]), "sample_rate": 16000})
        # exclusive_speaker_diarization 会消除重叠，不能用于本步判定。
        annotation = result.speaker_diarization
        return [(float(turn.start), float(turn.end), str(speaker))
                for turn, _, speaker in annotation.itertracks(yield_label=True)]


def analyze_turns(turns, duration):
    """裁剪到候选内，按唯一说话人数计算重叠；同一标签的重合不算多人。"""
    normalized = []
    for start, end, speaker in turns:
        if not math.isfinite(start) or not math.isfinite(end) or end <= start or not speaker:
            raise ValueError("模型返回无效说话人区间")
        start, end = max(0., start), min(duration, end)
        if end > start:
            normalized.append((start, end, speaker))
    normalized.sort()
    points = sorted({v for start, end, _ in normalized for v in (start, end)})
    spans = []
    for start, end in zip(points, points[1:]):
        mid = (start + end) / 2
        active = tuple(sorted({speaker for a, b, speaker in normalized if a <= mid < b}))
        if not active:
            continue
        if spans and spans[-1][1] == start and spans[-1][2] == active:
            spans[-1] = (spans[-1][0], end, active)
        else:
            spans.append((start, end, active))
    return normalized, spans


def evaluate(rec, turns, duration):
    normalized, spans = analyze_turns(turns, duration)
    speakers = sorted({speaker for _, _, speaker in normalized})
    overlap = [(a, b) for a, b, labels in spans if len(labels) > 1]
    offset = rec["start_s"]
    reasons = []
    if not speakers:
        reasons.append("no_detected_speaker")
    if overlap:
        reasons.append("overlapping_speech")
    if len(speakers) > 1:
        reasons.append("multiple_speakers_needs_alignment")
    review = []
    if len(speakers) > 1:
        for i, (start, end, labels) in enumerate(spans):
            if len(labels) != 1:
                continue
            # 新切片没有经过 S2~S4 的独立验证；不能继承父候选的通过标志。
            review.append(dict(audio_id=f"{rec['audio_id']}_d{i:03d}", parent_audio_id=rec["audio_id"],
                               source_audio_id=rec["source_audio_id"], audio_path=rec["audio_path"],
                               parquet_row=rec.get("parquet_row"), dataset=rec["dataset"], language=rec["language"],
                               speaker_id=rec.get("speaker_id"), local_speaker_id=labels[0],
                               start_s=offset + start, end_s=offset + end, segment_duration_s=end-start,
                               reference_text=None, text_source="dropped_by_diarization",
                               s1_pass=True, s2_pass=None, s3_pass=None, s4_pass=None, s5_pass=False,
                               s5_review_required=True, s5_reasons=["sentence_boundary_unverified"],
                               needs_revalidation=["S2", "S3", "S4", "ASR_sentence_boundaries"]))
    return dict(rec, s5_pass=not reasons, s5_reasons=reasons, s5_error=None,
                detected_speaker_count=len(speakers),
                local_speaker_id=speakers[0] if len(speakers) == 1 else None,
                speaker_segments=[dict(start_s=offset+a, end_s=offset+b, local_speaker_id=speaker)
                                  for a, b, speaker in normalized],
                overlap_segments=[dict(start_s=offset+a, end_s=offset+b) for a, b in overlap],
                overlap_duration_s=round(sum(b-a for a, b in overlap), 6),
                s5_review_required=bool(review), s5_review_candidates=review)


def failed(rec, reason, error):
    return dict(rec, s5_pass=False, s5_reasons=[reason], s5_error=str(error)[:500],
                detected_speaker_count=None, local_speaker_id=None, speaker_segments=[],
                overlap_segments=[], overlap_duration_s=None,
                s5_review_required=False, s5_review_candidates=[])


def process_one(rec, data, model):
    validate_record(rec)
    try:
        waveform = crop_candidate(rec, data)
    except Exception as exc:
        return failed(rec, "decode_error", exc)
    try:
        return evaluate(rec, model(waveform), len(waveform) / 16000)
    except Exception as exc:
        return failed(rec, "inference_error", exc)


def summarize(rows, cfg):
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['dataset']}|{r['language']}"].append(r)
    by = {}
    for key, group in sorted(groups.items()):
        good = [r for r in group if r["s5_pass"]]
        by[key] = dict(total=len(group), passed=len(good), rejected=len(group)-len(good),
                       passed_duration_s=round(sum(r["end_s"]-r["start_s"] for r in good), 3),
                       reasons=dict(Counter(reason for r in group for reason in r["s5_reasons"])),
                       speaker_counts=dict(Counter(str(r["detected_speaker_count"]) for r in group)))
    return dict(total=len(rows), passed=sum(r["s5_pass"] for r in rows),
                rejected=sum(not r["s5_pass"] for r in rows),
                review_candidates=sum(len(r["s5_review_candidates"]) for r in rows),
                by_dataset_language=by, config=cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_RUN / "s4_dnsmos/passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=MODEL_ID, help="模型 ID 或已授权下载的本地目录")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--cache-dir", default=str(ROOT / "model/pyannote_cache"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto（优先 GPU）/cpu/cuda/cuda:0 等")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's5_diarize'))
    except ValueError as error:
        ap.error(str(error))
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        ap.error("threads/limit 必须为正整数")
    inp, out = Path(args.input).resolve(), Path(args.out).resolve()
    if inp in [out/n for n in ("results.jsonl", "passed.jsonl", "rejected.jsonl", "review.jsonl")]:
        ap.error("输出不能覆盖输入")
    rows = load_input(inp, args.limit)
    model_path = Path(args.model)
    model_files = ({str(p.relative_to(model_path)): sha256(p) for p in sorted(model_path.rglob("*"))
                    if p.is_file() and p.suffix in (".yaml", ".bin", ".npz", ".safetensors")}
                   if model_path.is_dir() else None)
    cfg = dict(input=str(inp), input_sha256=sha256(inp), model=args.model, revision=args.revision,
               limit=args.limit, device=args.device, overlap_source="speaker_diarization",
               multi_speaker_policy="review_and_revalidate_clean_turns", model_file_sha256=model_files)
    out.mkdir(parents=True, exist_ok=True)
    res, config = out/"results.jsonl", out/"run_config.json"
    latest = {}
    if res.exists() and not args.restart:
        if not config.exists() or json.loads(config.read_text()) != cfg:
            ap.error("输入或配置有变化；请换目录或 --restart")
        for r in read_jsonl(res):
            validate_record(r)
            latest[r["audio_id"]] = r
        if set(latest)-{r["audio_id"] for r in rows}:
            ap.error("已有结果不属于本次输入")
    retry_errors(res, latest, "s5")
    pending = [r for r in rows if r["audio_id"] not in latest]
    print(f"S1~S4 全通过 {len(rows)} 条；已完成 {len(latest)}，待处理 {len(pending)}", flush=True)
    t0 = time.time()
    model = Community1(args.model, args.revision, args.cache_dir, args.threads, args.device) if pending else None
    config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with res.open("w" if args.restart else "a", encoding="utf-8") as f, tqdm(total=len(pending), unit="条") as bar:
        for task in build_tasks(pending, 16):
            for rec, data, err in iter_task_audio(task):
                result = failed(rec, "decode_error", err) if err else process_one(rec, data, model)
                f.write(dump_line(result)); f.flush()
                latest[rec["audio_id"]] = result
                bar.update(1)
    results = [latest[r["audio_id"]] for r in rows]
    write_jsonl(out/"passed.jsonl", (r for r in results if r["s5_pass"]))
    write_jsonl(out/"rejected.jsonl", (r for r in results if not r["s5_pass"]))
    write_jsonl(out/"review.jsonl", (c for r in results for c in r["s5_review_candidates"]))
    summary = summarize(results, cfg)
    summary["errors"] = sum(bool(r.get("s5_error")) for r in results)
    summary["inference_device_this_run"] = model.device if model is not None else None
    summary["elapsed_s_this_run"] = round(time.time()-t0, 2)
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

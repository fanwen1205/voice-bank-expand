#!/usr/bin/env python3
"""第 2 步：VAD 人声检测（Silero VAD）+ 音量突变检查。

做法：
  音频统一由 ffmpeg 解码为 16 kHz 单声道，送入 Silero VAD 得到人声区间。
  短音频（≤ --long-s 秒）：整条作为一个候选，所有人声区间归为一组。
  长音频（>  --long-s 秒）：在超过 --max-internal-silence 的停顿处切开，每组人声作为一个候选。
  每个候选去掉多余的首尾留白，首尾各保留至多 --margin 秒（受原音频边界限制）。

候选通过条件（文档 3.2）：
  有效人声时长 speech_duration_s ≥ 5 s                          -> short_speech
  人声占比 speech_ratio = 人声时长 / 候选时长 ≥ 0.70           -> low_speech_ratio
  最长内部非语音间隔 max_internal_silence_s ≤ 1.0 s           -> long_internal_silence
  音量突变：1 秒窗口 RMS(dBFS)，相邻有效窗口电平差 ≤ 6 dB      -> level_jump
    有效窗口 = 窗口长度 ≥ 0.5 s 且被 VAD 人声覆盖 ≥ 50%
  首尾余量 < --min-margin（默认 0.05 s）只记录在 margin_ok，加 --enforce-margin 才淘汰 -> short_margin
  无人声 -> no_speech；解码失败 -> decode_error

输入：
  work/english/LibriTTS/s1_basic/passed.jsonl（第 1 步输出；只取 s1_pass=true 的条目）

输出（默认 work/s2_vad/）：
  results.jsonl   每行一个候选片段（断点续跑时追加写入）
  passed.jsonl    s2_pass=true 的候选（第 3 步 YAMNet 的输入）
  rejected.jsonl  未通过的候选，s2_reasons 给出原因
  summary.json    按数据集/语言统计源音频数、候选数、通过数、通过人声时长、淘汰原因

新增字段（时间均相对原音频，单位秒）：
  audio_id（= 源编号_sNNN）, source_audio_id, start_s, end_s, segment_duration_s, vad_segments,
  speech_duration_s, speech_ratio, max_internal_silence_s, head_margin_s, tail_margin_s, margin_ok,
  window_rms_dbfs, max_level_jump_db, is_long_source, s2_pass, s2_reasons, s2_error
  长音频被切开后，原 reference_text 与片段不再对应，置空并记 text_source="dropped_by_split"。
"""
import argparse
import json
import math
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.common import DEFAULT_RUN, build_tasks, dump_line, ffmpeg_decode, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import DEFAULT_BOUNDARY_MARGIN_S, stage_output
from pipeline.src.shared.checkpoints import checkpoint
from pipeline.src.shared.manifest import trusted_text

SR = 16000
CFG = {}
MODEL = {}

NEW_FIELDS = ("source_audio_id", "start_s", "end_s", "segment_duration_s", "vad_segments",
              "speech_duration_s", "speech_ratio", "max_internal_silence_s", "head_margin_s",
              "tail_margin_s", "margin_ok", "window_rms_dbfs", "max_level_jump_db", "is_long_source",
              "s2_pass", "s2_reasons", "s2_error")


def init_worker(cfg):
    # A Pool respawns failed initializers indefinitely. Surface a bad environment
    # as a task failure instead so the parent process can stop the batch.
    MODEL.clear()
    try:
        load_vad(cfg)
    except Exception as exc:
        MODEL["init_error"] = f"{type(exc).__name__}: {exc}"


def load_vad(cfg):
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    torch.set_num_threads(1)
    CFG.update(cfg)
    MODEL["model"] = load_silero_vad(onnx=True)
    MODEL["fn"] = get_speech_timestamps
    MODEL["torch"] = torch


def failed(rec, reason, error=None):
    out = dict(rec)
    out.update({k: None for k in NEW_FIELDS})
    out.update(audio_id=f"{rec['audio_id']}_s000", source_audio_id=rec.get("source_audio_id") or rec["audio_id"],
               s2_pass=False, s2_reasons=[reason], s2_error=error)
    return out


def run_vad(x):
    if not x.flags.writeable:
        x = x.copy()
    ts = MODEL["fn"](MODEL["torch"].from_numpy(x), MODEL["model"], sampling_rate=SR,
                     threshold=CFG["vad_threshold"], min_speech_duration_ms=250,
                     min_silence_duration_ms=100, speech_pad_ms=0)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def window_levels(x, start, end, segs):
    """1 秒窗口内人声部分的 RMS(dBFS)；无效窗口记 None。
    只统计 VAD 判为人声的采样，否则窗口里的句间停顿会被误当成音量突变。"""
    levels = []
    t = start
    while t < end - 1e-6:
        w_end = min(t + 1.0, end)
        if w_end - t >= 0.5:
            parts = [x[int(max(s, t) * SR):int(min(e, w_end) * SR)] for s, e in segs if s < w_end and e > t]
            covered = sum(len(p) for p in parts) / SR
            if covered / (w_end - t) >= 0.5:
                w = np.concatenate(parts)
                rms = float(np.sqrt(np.mean(np.square(w, dtype=np.float64))))
                levels.append(round(20 * math.log10(rms), 2) if rms > 0 else None)
            else:
                levels.append(None)
        t = w_end
    return levels


def make_candidate(rec, idx, segs, x, dur, is_long, single):
    first, last = segs[0][0], segs[-1][1]
    start = max(0.0, first - CFG["margin"])
    end = min(dur, last + CFG["margin"])
    speech = sum(e - s for s, e in segs)
    gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    seg_dur = end - start
    levels = window_levels(x, start, end, segs)
    jumps = [abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1)
             if levels[i] is not None and levels[i + 1] is not None]
    head, tail = first - start, end - last

    out = dict(rec)
    out.update(
        audio_id=f"{rec['audio_id']}_s{idx:03d}", source_audio_id=rec.get("source_audio_id") or rec["audio_id"],
        start_s=round(start, 3), end_s=round(end, 3), segment_duration_s=round(seg_dur, 3),
        vad_segments=[[round(s, 3), round(e, 3)] for s, e in segs],
        speech_duration_s=round(speech, 3), speech_ratio=round(speech / seg_dur, 4) if seg_dur > 0 else 0.0,
        max_internal_silence_s=round(max(gaps), 3) if gaps else 0.0,
        head_margin_s=round(head, 3), tail_margin_s=round(tail, 3),
        margin_ok=head >= CFG["min_margin"] - 1e-6 and tail >= CFG["min_margin"] - 1e-6,
        window_rms_dbfs=levels, max_level_jump_db=round(max(jumps), 2) if jumps else None,
        is_long_source=is_long, s2_error=None)
    if not single:
        out.update(reference_text=None, text_source="dropped_by_split")

    reasons = []
    # VAD 区间来自整数采样点，避免浮点相减把恰好达标的片段筛掉。
    speech_samples = sum(round(e * SR) - round(s * SR) for s, e in segs)
    if speech_samples < CFG["min_speech"] * SR:
        reasons.append("short_speech")
    if out["speech_ratio"] < CFG["min_ratio"]:
        reasons.append("low_speech_ratio")
    if out["max_internal_silence_s"] > CFG["max_internal_silence"]:
        reasons.append("long_internal_silence")
    if out["max_level_jump_db"] is not None and out["max_level_jump_db"] > CFG["max_level_jump"]:
        reasons.append("level_jump")
    if CFG["enforce_margin"] and not out["margin_ok"]:
        reasons.append("short_margin")
    out.update(s2_pass=not reasons, s2_reasons=reasons)
    return out


def process_one(rec, data):
    x, err = ffmpeg_decode(rec["audio_path"], 1, data, out_sr=SR)
    if x is None:
        return [failed(rec, "decode_error", err)]
    x = np.ascontiguousarray(x[:, 0])
    return process_waveform(rec, x)


def process_waveform(rec, x, segments=None):
    """Apply the same VAD rules to a decoded 16 kHz mono waveform or memmap."""
    dur = len(x) / SR
    segs = run_vad(x) if segments is None else segments
    if not segs:
        return [failed(rec, "no_speech")]

    is_long = dur > CFG["long_s"]
    if not is_long:
        groups = [segs]
    else:
        groups = [[segs[0]]]
        for s, e in segs[1:]:
            if s - groups[-1][-1][1] > CFG["max_internal_silence"]:
                groups.append([])
            groups[-1].append((s, e))
    single = len(groups) == 1
    return [make_candidate(rec, i, g, x, dur, is_long, single) for i, g in enumerate(groups)]


def run_task(task):
    if "init_error" in MODEL:
        raise RuntimeError(f"Silero VAD 初始化失败：{MODEL['init_error']}")
    res = []
    for r, data, err in iter_task_audio(task):
        segments = [failed(r, "decode_error", err)] if err else process_one(r, data)
        for segment in segments:
            segment.update(s2_input_audio_id=r["audio_id"], s2_source_count=len(segments))
        res.extend(segments)
    return res


def summarize(rows, cfg):
    by = defaultdict(lambda: {"sources": set(), "candidates": 0, "passed": 0,
                              "passed_speech_hours": 0.0, "reasons": Counter()})
    for r in rows:
        b = by[f"{r['dataset']}|{r['language']}"]
        b["sources"].add(r["source_audio_id"])
        b["candidates"] += 1
        if r["s2_pass"]:
            b["passed"] += 1
            b["passed_speech_hours"] += r["speech_duration_s"] / 3600
        b["reasons"].update(r["s2_reasons"])
    out = {k: {"sources": len(v["sources"]), "candidates": v["candidates"], "passed": v["passed"],
               "pass_rate": round(v["passed"] / v["candidates"], 4) if v["candidates"] else None,
               "passed_speech_hours": round(v["passed_speech_hours"], 2), "reasons": dict(v["reasons"])}
           for k, v in sorted(by.items())}
    inputs = Counter(r.get("s2_input_audio_id") or r["source_audio_id"] for r in rows)
    passed_inputs = {r.get("s2_input_audio_id") or r["source_audio_id"] for r in rows if r["s2_pass"]}
    return {"by_dataset_language": out,
            "input_recordings": len(inputs),
            "split_inputs": sum(n > 1 for n in inputs.values()),
            "inputs_without_passed_candidate": len(inputs) - len(passed_inputs),
            "passed_without_trusted_text": sum(r["s2_pass"] and (not r.get("reference_text") or not trusted_text(r))
                                                for r in rows),
            "candidates": sum(v["candidates"] for v in out.values()),
            "passed": sum(v["passed"] for v in out.values()),
            "config": cfg}


def load_input(path, done, limit, per_group):
    recs, seen = [], Counter()
    for r in read_jsonl(path):
        if not r.get("s1_pass"):
            continue
        key = (r["dataset"], r["language"])
        if per_group and seen[key] >= per_group:
            continue
        seen[key] += 1
        recs.append(r)
        if limit and len(recs) >= limit:
            break
    return [r for r in recs if r["audio_id"] not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_RUN / "s1_basic" / "passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--long-s", type=float, default=30.0, help="超过该时长按长音频处理（切候选）")
    ap.add_argument("--vad-threshold", type=float, default=0.5)
    ap.add_argument("--min-speech", type=float, default=5.0)
    ap.add_argument("--min-ratio", type=float, default=0.70)
    ap.add_argument("--max-internal-silence", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.20, help="裁剪时首尾各保留的留白")
    ap.add_argument("--min-margin", type=float, default=DEFAULT_BOUNDARY_MARGIN_S)
    ap.add_argument("--enforce-margin", action="store_true", help="首尾余量不足时直接淘汰")
    ap.add_argument("--max-level-jump", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条源音频（调试用）")
    ap.add_argument("--per-group", type=int, default=None, help="每个数据集×语言最多取 N 条（抽样测试用）")
    ap.add_argument("--restart", action="store_true", help="忽略已有 results.jsonl，从头开始")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's2_vad'))
    except ValueError as error:
        ap.error(str(error))

    cfg = {k: getattr(args, k) for k in ("long_s", "vad_threshold", "min_speech", "min_ratio",
                                         "max_internal_silence", "margin", "min_margin",
                                         "enforce_margin", "max_level_jump")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = checkpoint(out, args.input, dict(cfg, limit=args.limit, per_group=args.per_group),
                      args.restart, split=True)
    recs = load_input(args.input, done, args.limit, args.per_group)
    print(f"待处理源音频 {len(recs)} 条（已完成 {len(done)} 条）", flush=True)

    t0 = time.time()
    if recs:
        tasks = build_tasks(recs, args.chunk)
        with open(res_path, "a", encoding="utf-8") as f, \
                Pool(min(args.workers, len(tasks)), initializer=init_worker, initargs=(cfg,)) as pool, \
                tqdm(total=len(recs), unit="条", smoothing=0.05) as bar:
            for res in pool.imap_unordered(run_task, tasks):
                f.write("".join(dump_line(r) for r in res))
                f.flush()
                bar.update(len({r["s2_input_audio_id"] for r in res}))

    latest = {}
    for r in read_jsonl(res_path):
        if r["audio_id"] in latest:
            raise ValueError("S2 检出重复候选 ID")
        latest[r["audio_id"]] = r
    rows = list(latest.values())
    n_pass = write_jsonl(out / "passed.jsonl", (r for r in rows if r["s2_pass"]))
    n_rej = write_jsonl(out / "rejected.jsonl", (r for r in rows if not r["s2_pass"]))
    summary = summarize(rows, cfg)
    summary["errors"] = sum(bool(r.get("s2_error")) for r in rows)
    summary["elapsed_s_this_run"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_dataset_language"], ensure_ascii=False, indent=2))
    print(f"候选通过 {n_pass} / 淘汰 {n_rej}，输出目录 {out}")


if __name__ == "__main__":
    main()

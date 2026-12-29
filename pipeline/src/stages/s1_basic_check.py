#!/usr/bin/env python3
"""第 1 步：基础性检测（ffprobe + ffmpeg）。

规则：
  ① 能正常读取，存在音频流且能完整解码        -> 否则 no_audio_stream / probe_error / decode_error / empty_audio
  ② 不能全静音：所有声道峰值 < --silence-peak-dbfs  -> silent
  ③ 采样率 ≥ --min-sr（默认 24000）               -> low_sample_rate
  ④ 整数 PCM / 无损整数编码位深 ≥ --min-bits（默认 16） -> low_bit_depth
     MP3/Opus 等有损编码不按位深筛选（source_bit_depth=null）；浮点 PCM 只记录 format_class=float_pcm
  ⑤ 多声道不淘汰，标记 downmix_required=true，后续统一合并为单声道

输入：
  work/english/LibriTTS/s0_manifest/manifest.jsonl（第 0 步输出）

输出（默认 work/english/LibriTTS/s1_basic/）：
  results.jsonl   全部条目 = 清单字段 + 检测字段（断点续跑时追加写入）
  passed.jsonl    s1_pass=true 的条目（第 2 步 VAD 的输入）
  rejected.jsonl  未通过的条目，s1_reasons 给出原因
  summary.json    按数据集/语言统计通过率、淘汰原因、采样率/位深/声道分布、通过总时长

新增字段：
  duration_s, header_duration_s, sample_rate, channels, codec, sample_fmt, format_class,
  source_bit_depth, peak_dbfs, rms_dbfs, downmix_required, s1_pass, s1_reasons, s1_error
"""
import argparse
import json
import math
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.common import (DEFAULT_RUN, build_tasks, dump_line, ffmpeg_decode, ffprobe, iter_task_audio,
                    read_jsonl, write_jsonl)
from pipeline.src.shared.common import stage_output
from pipeline.src.shared.manifest import inspect_rows
from pipeline.src.shared.checkpoints import checkpoint

LOSSY = {"mp3", "mp2", "opus", "aac", "vorbis", "wmav1", "wmav2", "ac3", "eac3",
         "amr_nb", "amr_wb", "speex", "gsm", "adpcm_ima_wav", "adpcm_ms"}
LOSSLESS_INT = {"flac", "alac", "wavpack", "ape", "tta", "mlp", "truehd"}
SAMPLE_FMT_BITS = {"u8": 8, "u8p": 8, "s16": 16, "s16p": 16, "s32": 32, "s32p": 32, "s64": 64, "s64p": 64}

CFG = {}


def _int(v):
    try:
        v = int(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def classify(stream):
    """返回 (format_class, source_bit_depth)。"""
    codec = stream.get("codec_name", "")
    fmt = stream.get("sample_fmt", "")
    raw = _int(stream.get("bits_per_raw_sample"))
    bps = _int(stream.get("bits_per_sample"))
    if codec.startswith("pcm_f") or (codec.startswith("pcm_") and fmt.startswith(("flt", "dbl"))):
        return "float_pcm", bps or (64 if fmt.startswith("dbl") else 32)
    if codec.startswith("pcm_"):
        return "int_pcm", bps or raw or SAMPLE_FMT_BITS.get(fmt)
    if codec in LOSSLESS_INT:
        return "lossless_int", raw or bps or SAMPLE_FMT_BITS.get(fmt)
    if codec in LOSSY:
        return "lossy", None
    return "other", raw or bps


def dbfs(v):
    return round(20 * math.log10(v), 2) + 0.0 if v > 0 else None


def blank_result(rec, reasons=(), error=None):
    out = dict(rec)
    out.update(duration_s=None, header_duration_s=None, sample_rate=None, channels=None, codec=None,
               sample_fmt=None, format_class=None, source_bit_depth=None, peak_dbfs=None, rms_dbfs=None,
               downmix_required=None, s1_pass=False, s1_reasons=list(reasons), s1_error=error)
    return out


def check_one(rec, data=None):
    out = blank_result(rec)
    src = os.fspath(rec["audio_path"])
    archive = data is None and isinstance(src, str) and src.startswith("subfile,,")
    if archive:
        extra = rec["extra"]
        start, size, path = extra["tar_offset"], extra["tar_bytes"], extra["tar_path"]
        if start < 0 or size <= 0 or src != f"subfile,,start,{start},end,{start+size},,:{path}":
            raise ValueError(f"Invalid archive locator for {rec['audio_id']}")
    if data is None and not os.path.isfile(path if archive else src):
        return blank_result(rec, ["file_missing"])

    info, err = ffprobe(src, data)
    if info is None:
        out["s1_reasons"], out["s1_error"] = ["probe_error"], err
        return out
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        out["s1_reasons"] = ["no_audio_stream"]
        return out
    st = streams[0]
    fclass, bits = classify(st)
    sr = _int(st.get("sample_rate"))
    ch = _int(st.get("channels")) or 1
    hdr_dur = st.get("duration") or info.get("format", {}).get("duration")
    out.update(sample_rate=sr, channels=ch, codec=st.get("codec_name"), sample_fmt=st.get("sample_fmt"),
               format_class=fclass, source_bit_depth=bits, downmix_required=ch > 1,
               header_duration_s=round(float(hdr_dur), 4) if hdr_dur not in (None, "N/A") else None)

    if archive:
        samples, peak_db, rms_db, err = archive_levels(src)
        if err:
            out["s1_reasons"], out["s1_error"] = ["decode_error"], err
            return out
    else:
        x, err = ffmpeg_decode(src, ch, data)
        if x is None:
            out["s1_reasons"], out["s1_error"] = ["decode_error"], err
            return out
        return evaluate_waveform(out, x)
    return evaluate_levels(out, samples, peak_db, rms_db)


def evaluate_waveform(out, waveform):
    samples = waveform.shape[0]
    peak_db = dbfs(float(np.max(np.abs(waveform)))) if samples else None
    rms_db = dbfs(float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))) if samples else None
    return evaluate_levels(out, samples, peak_db, rms_db)


def evaluate_levels(out, samples, peak_db, rms_db):
    if not samples:
        out["s1_reasons"] = ["empty_audio"]
        return out

    sr = out["sample_rate"]
    fclass = out["format_class"]
    bits = out["source_bit_depth"]
    out.update(duration_s=round(samples / sr, 4) if sr else None, peak_dbfs=peak_db, rms_dbfs=rms_db)

    reasons = []
    if out["peak_dbfs"] is None or out["peak_dbfs"] < CFG["silence_peak_dbfs"]:
        reasons.append("silent")
    if not sr or sr < CFG["min_sr"]:
        reasons.append("low_sample_rate")
    if fclass in ("int_pcm", "lossless_int") and (bits is None or bits < CFG["min_bits"]):
        reasons.append("low_bit_depth")
    out["s1_reasons"] = reasons
    out["s1_pass"] = not reasons
    return out


def archive_levels(src):
    """Fully decode a bounded tar member and accumulate float PCM levels in FFmpeg."""
    stats = "Peak_level+RMS_level+Number_of_samples+Number_of_NaNs+Number_of_Infs"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-xerror",
               "-threads", "1", "-protocol_whitelist", "file,subfile", "-i", src, "-map", "0:a:0",
               "-filter_threads", "1", "-af", "aformat=sample_fmts=flt,astats=metadata=0:"
               "measure_perchannel=none:measure_overall=" + stats, "-threads", "1",
               "-c:a", "pcm_f32le", "-f", "null", "-"]
    proc = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log = proc.stderr.decode("utf-8", "replace")
    if proc.returncode < 0:
        raise RuntimeError(f"FFmpeg terminated by signal {-proc.returncode}")
    if proc.returncode or "File ended prematurely" in log:
        diagnostic = [line for line in log.splitlines() if "error" in line.lower() or "prematurely" in line]
        return 0, None, None, (" / ".join(diagnostic) or log.strip()[-450:])[:500]
    if "Output file is empty" in log:
        return 0, None, None, None
    values = dict(re.findall(r"^\[Parsed_astats_\d+ @ [^\]]+\] ([^:\n]+): (\S+)\s*$", log, re.M))
    if float(values["Number of NaNs"]) or float(values["Number of Infs"]):
        return 0, None, None, "Non-finite decoded audio"
    def level(name):
        value = float(values[name])
        return None if value == -math.inf else round(value, 2) + 0.0
    return int(values["Number of samples"]), level("Peak level dB"), level("RMS level dB"), None


def init_worker(cfg):
    CFG.update(cfg)


def run_task(task):
    res = []
    for r, data, err in iter_task_audio(task):
        if err == "empty_parquet_blob":
            res.append(blank_result(r, ["empty_audio"]))
        elif err:
            res.append(blank_result(r, ["probe_error"], err))
        else:
            res.append(check_one(r, data=data))
    return res


def summarize(rows, cfg):
    by = defaultdict(lambda: {"total": 0, "passed": 0, "passed_hours": 0.0, "reasons": Counter()})
    dist = {k: Counter() for k in ("sample_rate", "format_class", "source_bit_depth", "channels", "codec")}
    for r in rows:
        b = by[f"{r['dataset']}|{r['language']}"]
        b["total"] += 1
        if r["s1_pass"]:
            b["passed"] += 1
            b["passed_hours"] += (r["duration_s"] or 0) / 3600
        b["reasons"].update(r["s1_reasons"])
        for k in dist:
            dist[k][str(r.get(k))] += 1
    out = {k: {**v, "passed_hours": round(v["passed_hours"], 2), "reasons": dict(v["reasons"]),
               "pass_rate": round(v["passed"] / v["total"], 4) if v["total"] else None}
           for k, v in sorted(by.items())}
    return {"by_dataset_language": out,
            "total": sum(v["total"] for v in out.values()),
            "passed": sum(v["passed"] for v in out.values()),
            "distributions": {k: dict(v.most_common()) for k, v in dist.items()},
            "config": cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_RUN / "s0_manifest" / "manifest.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=64, help="普通文件每个任务的条数")
    ap.add_argument("--min-sr", type=int, default=24000)
    ap.add_argument("--min-bits", type=int, default=16)
    ap.add_argument("--silence-peak-dbfs", type=float, default=-60.0)
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条（调试用）")
    ap.add_argument("--restart", action="store_true", help="忽略已有 results.jsonl，从头开始")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.manifest, args.out, 's1_basic'))
    except ValueError as error:
        ap.error(str(error))

    cfg = {"min_sr": args.min_sr, "min_bits": args.min_bits, "silence_peak_dbfs": args.silence_peak_dbfs}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    inspect_rows(read_jsonl(args.manifest), files=False)
    done = checkpoint(out, args.manifest, dict(cfg, limit=args.limit), args.restart)
    recs = []
    for i, r in enumerate(read_jsonl(args.manifest)):
        if args.limit and i >= args.limit:
            break
        if r["audio_id"] not in done:
            recs.append(r)
    print(f"清单待处理 {len(recs)} 条（已完成 {len(done)} 条）", flush=True)

    t0 = time.time()
    if recs:
        tasks = build_tasks(recs, args.chunk)
        with open(res_path, "a", encoding="utf-8") as f, \
                Pool(min(args.workers, len(tasks)), initializer=init_worker, initargs=(cfg,)) as pool, \
                tqdm(total=len(recs), unit="条", smoothing=0.05) as bar:
            for res in pool.imap_unordered(run_task, tasks):
                f.write("".join(dump_line(r) for r in res))
                f.flush()
                bar.update(len(res))

    latest = {}
    for r in read_jsonl(res_path):
        latest[r["audio_id"]] = r
    rows = list(latest.values())
    n_pass = write_jsonl(out / "passed.jsonl", (r for r in rows if r["s1_pass"]))
    n_rej = write_jsonl(out / "rejected.jsonl", (r for r in rows if not r["s1_pass"]))
    summary = summarize(rows, cfg)
    summary["errors"] = sum(bool(r.get("s1_error")) for r in rows)
    summary["elapsed_s_this_run"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_dataset_language"], ensure_ascii=False, indent=2))
    print(f"通过 {n_pass} / 淘汰 {n_rej}，输出目录 {out}")


if __name__ == "__main__":
    main()

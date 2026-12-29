#!/usr/bin/env python3
"""S3：YAMNet 音乐／特殊发声筛选；只接收 s1_pass 和 s2_pass 均为 true 的候选。

默认输入 work/english/LibriTTS/s2_vad/passed.jsonl。按 S2 start_s/end_s 裁剪后推理，
不会把整条长源音频当作候选。支持普通音频和 parquet 内嵌音频。
输出 results/passed/rejected.jsonl、summary.json，支持同配置断点续跑。
YAMNet 官方接口：https://www.tensorflow.org/hub/tutorials/yamnet
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.checkpoints import model_files, retry_errors
from pipeline.src.shared.common import DEFAULT_RUN, build_tasks, dump_line, ffmpeg_decode, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output

SR = 16000
PATCH_S = 0.96
HOP_S = 0.48
DEFAULT_MODEL = "https://tfhub.dev/google/yamnet/1"
SPECIAL_CLASSES = (
    "Whispering", "Shout", "Bellow", "Yell", "Children shouting", "Screaming",
    "Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan",
    "Singing", "Child singing", "Choir", "Yodeling",
    "Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
)

WORKER_MODEL = None
WORKER_CFG = None


def init_worker(handle, threads, cfg):
    global WORKER_MODEL, WORKER_CFG
    WORKER_MODEL = Yamnet(handle, threads)
    WORKER_CFG = cfg


def process_task(task):
    return [failed(rec, "decode_error", err) if err else
            process_one(rec, data, WORKER_MODEL, WORKER_CFG)
            for rec, data, err in iter_task_audio(task)]


class Yamnet:
    def __init__(self, handle, threads, device="cpu"):
        if device not in ("cpu","cuda"):
            raise ValueError("YAMNet device must be cpu or cuda")
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        else:
            cuda_data = Path(sys.prefix) / "cuda"
            if (cuda_data / "nvvm/libdevice/libdevice.10.bc").is_file():
                flags = os.environ.get("XLA_FLAGS", "")
                if "--xla_gpu_cuda_data_dir" not in flags:
                    os.environ["XLA_FLAGS"] = (flags+" --xla_gpu_cuda_data_dir="+str(cuda_data)).strip()
                os.environ["PATH"] = str(cuda_data / "bin") + os.pathsep + os.environ.get("PATH","")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import tensorflow as tf
            import tensorflow_hub as hub
        except ImportError as exc:
            raise RuntimeError(
                "缺少 YAMNet 依赖，请先安装 pipeline/requirements/yamnet.txt；"
                "参见 pipeline/README.md。"
            ) from exc
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        if device == "cuda":
            physical = tf.config.list_physical_devices("GPU")
            if len(physical) != 1:
                raise RuntimeError("GPU YAMNet requires one explicitly assigned visible card")
            tf.config.experimental.set_memory_growth(physical[0],True)
            tf.config.experimental.enable_tensor_float_32_execution(False)
        self.tf = tf
        self.model = hub.load(handle)
        with tf.io.gfile.GFile(self.model.class_map_path().numpy()) as f:
            self.names = [r["display_name"] for r in csv.DictReader(f)]
        missing = set(("Music",) + SPECIAL_CLASSES) - set(self.names)
        if missing:
            raise ValueError(f"YAMNet 类别表缺少必要类别：{sorted(missing)}")

    def __call__(self, waveform):
        scores, _, _ = self.model(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        return scores.numpy()


def validate_record(rec):
    if rec.get("s1_pass") is not True or rec.get("s2_pass") is not True:
        raise ValueError(f"{rec.get('audio_id')}: S3 只接受 s1_pass=true 且 s2_pass=true 的候选")
    for key in ("audio_id", "audio_path", "source_audio_id", "dataset", "language"):
        if not rec.get(key):
            raise ValueError(f"候选缺少字段 {key}")
    for key in ("start_s", "end_s"):
        value = rec.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{rec['audio_id']}: 无效的 {key}")
    if not 0 <= rec["start_s"] < rec["end_s"]:
        raise ValueError(f"{rec['audio_id']}: 无效的 S2 候选区间")


def load_input(path, limit=None):
    rows, ids = [], set()
    for rec in read_jsonl(path):
        validate_record(rec)
        if rec["audio_id"] in ids:
            raise ValueError(f"输入有重复 audio_id：{rec['audio_id']}")
        rows.append(rec)
        ids.add(rec["audio_id"])
        if limit is not None and len(rows) >= limit:
            break
    return rows


def crop_candidate(rec, data=None):
    # The YODAS runner materializes exactly the same 16 kHz mono analysis signal
    # once per recording. Read only the requested interval on later stages.
    pcm = rec.get("analysis_pcm_path")
    if data is None and pcm and Path(pcm).is_file():
        if rec.get("analysis_sample_rate") != SR:
            raise ValueError("分析缓存采样率不匹配")
        count = Path(pcm).stat().st_size // 4
        if count != rec.get("analysis_samples") or rec["end_s"] > count / SR + .002:
            raise ValueError("分析缓存大小或候选边界不匹配")
        x = np.memmap(pcm, dtype="<f4", mode="r", shape=(count,))
        start, end = round(rec["start_s"] * SR), min(round(rec["end_s"] * SR), count)
        waveform = np.array(x[start:end], dtype=np.float32, copy=True)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError("候选区间为空或包含非有限采样值")
        return waveform
    x, err = ffmpeg_decode(rec["audio_path"], 1, data, out_sr=SR)
    if x is None:
        raise ValueError(err)
    duration = len(x) / SR
    # S2 时间保留到毫秒，容许舍入造成的小幅越界。
    if rec["end_s"] > duration + 0.002:
        raise ValueError(f"S2 end_s={rec['end_s']} 超出源音频时长 {duration:.6f}")
    start = round(rec["start_s"] * SR)
    end = min(round(rec["end_s"] * SR), len(x))
    waveform = np.array(x[start:end, 0], dtype=np.float32, copy=True)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("候选区间为空或包含非有限采样值")
    return waveform


def evaluate_scores(scores, names, rec, cfg):
    scores = np.asarray(scores)
    if (scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] != len(names)
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("YAMNet 返回了无效的逐窗口分数")
    indices = {name: names.index(name) for name in ("Music",) + SPECIAL_CLASSES}
    special = scores[:, [indices[n] for n in SPECIAL_CLASSES]]
    special_scores = special.max(axis=1)
    music = scores[:, indices["Music"]]
    reasons, hits = [], []
    for group, values in (("music", music), ("special_vocalization", special_scores)):
        singles = np.flatnonzero(values >= cfg["single_threshold"])
        pairs = np.flatnonzero((values[:-1] >= cfg["pair_threshold"])
                               & (values[1:] >= cfg["pair_threshold"]))
        if singles.size:
            reasons.append(f"{group}_single")
        if pairs.size:
            reasons.append(f"{group}_consecutive")
        hit_windows = set(singles.tolist())
        for i in pairs:
            hit_windows.update((int(i), int(i) + 1))
        for i in sorted(hit_windows):
            label = "Music" if group == "music" else SPECIAL_CLASSES[int(special[i].argmax())]
            start = rec["start_s"] + i * HOP_S
            hits.append({"group": group, "window_index": i, "class": label,
                         "score": round(float(values[i]), 6),
                         "start_s": round(start, 3),
                         "end_s": round(min(start + PATCH_S, rec["end_s"]), 3)})
    monitored = ("Music",) + SPECIAL_CLASSES
    return {
        "s3_pass": not reasons, "s3_reasons": reasons, "s3_error": None,
        "s3_window_count": len(scores), "s3_window_hop_s": HOP_S,
        "s3_window_duration_s": PATCH_S,
        "s3_music_scores": [round(float(v), 6) for v in music],
        "s3_special_scores": [round(float(v), 6) for v in special_scores],
        "s3_special_top_classes": [SPECIAL_CLASSES[int(i)] for i in special.argmax(axis=1)],
        "s3_class_max_scores": {n: round(float(scores[:, indices[n]].max()), 6) for n in monitored},
        "s3_hits": hits,
    }


def failed(rec, reason, error):
    return dict(rec, s3_pass=False, s3_reasons=[reason], s3_error=str(error)[:500],
                s3_window_count=0, s3_window_hop_s=HOP_S, s3_window_duration_s=PATCH_S,
                s3_music_scores=[], s3_special_scores=[], s3_special_top_classes=[],
                s3_class_max_scores={}, s3_hits=[])


def process_one(rec, data, model, cfg):
    validate_record(rec)
    try:
        waveform = crop_candidate(rec, data)
    except Exception as exc:
        return failed(rec, "decode_error", exc)
    try:
        return dict(rec, **evaluate_scores(model(waveform), model.names, rec, cfg))
    except Exception as exc:
        return failed(rec, "inference_error", exc)


def summarize(rows, cfg):
    by = defaultdict(lambda: {"total": 0, "passed": 0, "passed_duration_s": 0., "reasons": Counter()})
    for r in rows:
        b = by[f"{r['dataset']}|{r['language']}"]
        b["total"] += 1
        if r["s3_pass"]:
            b["passed"] += 1
            b["passed_duration_s"] += r["end_s"] - r["start_s"]
        b["reasons"].update(r["s3_reasons"])
    groups = {k: dict(total=v["total"], passed=v["passed"], rejected=v["total"] - v["passed"],
                      pass_rate=round(v["passed"] / v["total"], 4),
                      passed_duration_s=round(v["passed_duration_s"], 3), reasons=dict(v["reasons"]))
              for k, v in sorted(by.items())}
    return {"total": len(rows), "passed": sum(r["s3_pass"] for r in rows),
            "rejected": sum(not r["s3_pass"] for r in rows), "by_dataset_language": groups, "config": cfg}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_RUN / "s2_vad" / "passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="TF Hub URL 或本地 YAMNet SavedModel 目录")
    ap.add_argument("--single-threshold", type=float, default=0.50)
    ap.add_argument("--pair-threshold", type=float, default=0.30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1, help="独立CPU模型进程数；默认单进程，逐条评分规则不变")
    ap.add_argument("--chunk", type=int, default=32, help="普通文件任务分组大小；单模型顺序推理")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's3_yamnet'))
    except ValueError as error:
        ap.error(str(error))
    if (not 0 < args.pair_threshold <= args.single_threshold <= 1
            or args.threads < 1 or args.workers < 1 or args.chunk < 1 or (args.limit is not None and args.limit < 1)):
        ap.error("阈值须满足 0 < pair <= single <= 1；threads/workers/chunk/limit 须为正整数")
    input_path, out = Path(args.input).resolve(), Path(args.out).resolve()
    if input_path in [out / n for n in ("results.jsonl", "passed.jsonl", "rejected.jsonl")]:
        ap.error("输出目录不能覆盖输入文件")
    recs = load_input(input_path, args.limit)  # 先校验 S1/S2，再加载模型。
    cfg = {"input": str(input_path), "model": args.model, "model_files": model_files(args.model),
           "single_threshold": args.single_threshold, "pair_threshold": args.pair_threshold,
           "special_classes": list(SPECIAL_CLASSES), "special_aggregation": "per_window_max",
           "limit": args.limit,
           "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()}
    out.mkdir(parents=True, exist_ok=True)
    res_path, config_path = out / "results.jsonl", out / "run_config.json"
    if res_path.exists() and not args.restart:
        if not config_path.exists() or json.loads(config_path.read_text()) != cfg:
            ap.error("已有结果的输入或配置不同；请换输出目录或显式使用 --restart")
    latest = {}
    if res_path.exists() and not args.restart:
        for r in read_jsonl(res_path):
            validate_record(r)
            latest[r["audio_id"]] = r
        if set(latest) - {r["audio_id"] for r in recs}:
            ap.error("已有结果包含不属于本次输入的候选")
    retry_errors(res_path, latest, "s3")
    pending = [r for r in recs if r["audio_id"] not in latest]
    print(f"S1/S2 双通过候选 {len(recs)} 条；已完成 {len(latest)}，待处理 {len(pending)}", flush=True)
    t0 = time.time()
    model = Yamnet(args.model, args.threads) if pending else None
    # 模型加载成功才覆盖旧输出；加载失败时保留既有结果。
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with res_path.open("w" if args.restart else "a", encoding="utf-8") as f:
        with tqdm(total=len(pending), unit="条") as bar:
            if args.workers == 1 or not pending:
                batches = ([failed(rec, "decode_error", err) if err else process_one(rec, data, model, cfg)
                            for rec, data, err in iter_task_audio(task)]
                           for task in build_tasks(pending, args.chunk))
                executor = None
            else:
                executor = ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                               initializer=init_worker, initargs=(args.model, args.threads, cfg))
                batches = executor.map(process_task, build_tasks(pending, args.chunk))
            try:
                for batch in batches:
                    for result in batch:
                        f.write(dump_line(result))
                        latest[result["audio_id"]] = result
                    f.flush()
                    bar.update(len(batch))
            finally:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
    rows = [latest[r["audio_id"]] for r in recs]
    write_jsonl(out / "passed.jsonl", (r for r in rows if r["s3_pass"]))
    write_jsonl(out / "rejected.jsonl", (r for r in rows if not r["s3_pass"]))
    summary = summarize(rows, cfg)
    summary["errors"] = sum(bool(r.get("s3_error")) for r in rows)
    summary["execution"] = {"workers": args.workers, "threads_per_worker": args.threads}
    summary["elapsed_s_this_run"] = round(time.time() - t0, 2)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

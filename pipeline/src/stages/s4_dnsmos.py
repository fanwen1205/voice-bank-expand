#!/usr/bin/env python3
"""S4 DNSMOS 音质筛选，仅接收 S1/S2/S3 全通过候选。

非个性化 DNSMOS P.835：SIG>=3.5、BAK>=4.0、OVRL>=3.5。
采用微软官方的重复补长、9.01 秒窗口、1 秒步长和多项式校准，
对校准后的逐窗口均分筛选；不使用与上述三个指标无关的 P.808 模型。
参考：https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py
"""
import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.checkpoints import retry_errors
from pipeline.src.shared.common import ROOT, DEFAULT_RUN, build_tasks, dump_line, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s3_yamnet import crop_candidate, validate_record as validate_s2_record

SR = 16000
WINDOW_S = 9.01
WINDOW_SAMPLES = int(SR * WINDOW_S)
METRICS = ("SIG", "BAK", "OVRL")
# 官方非个性化模型的校准系数，按降幂排列。
CALIBRATION = (
    (-0.08397278, 1.22083953, 0.0052439),
    (-0.13166888, 1.60915514, -0.39604546),
    (-0.06766283, 1.11546468, 0.04602535),
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_record(rec):
    validate_s2_record(rec)
    if rec.get("s3_pass") is not True:
        raise ValueError(f"{rec['audio_id']}: S4 只接受 S1、S2、S3 均为 true 的候选")


def load_input(path, limit=None):
    rows, ids = [], set()
    for r in read_jsonl(path):
        validate_record(r)
        if r["audio_id"] in ids:
            raise ValueError(f"重复 audio_id：{r['audio_id']}")
        ids.add(r["audio_id"])
        rows.append(r)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def prepare_windows(waveform):
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("DNSMOS 输入须为非空、有限的单声道波形")
    repeats = 1
    while len(x) < WINDOW_SAMPLES:
        x = np.concatenate((x, x))
        repeats *= 2
    # 沿用官方窗口数量；采样边界用整数相加，避免 int((i+9.01)*SR)
    # 在浮点舍入时少取一个采样点，导致官方脚本意外跳过某些窗口。
    hops = int(np.floor(len(x) / SR) - WINDOW_S) + 1
    windows = [x[i * SR:i * SR + WINDOW_SAMPLES] for i in range(hops)
               if len(x[i * SR:i * SR + WINDOW_SAMPLES]) == WINDOW_SAMPLES]
    if not windows:
        raise ValueError("DNSMOS 未生成有效分析窗口")
    return windows, repeats


class DNSMOS:
    def __init__(self, path, threads=4, device="cpu", cache_batch_sizes=False):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if device == "auto":
            device = "cuda:0" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        if device == "cuda":
            device = "cuda:0"
        if device.startswith("cuda:"):
            index = device.split(":", 1)[1]
            if not index.isdigit():
                raise ValueError("CUDA设备须为cuda或cuda:<非负整数>")
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("当前ONNX Runtime没有CUDA支持，请使用GPU环境或显式指定cpu")
            providers = [("CUDAExecutionProvider", {"device_id": int(index),
                          "cudnn_conv_algo_search": "DEFAULT", "use_tf32": 0}), "CPUExecutionProvider"]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError("设备须为auto、cpu、cuda或cuda:<非负整数>")
        self.batch_sessions = None
        if cache_batch_sizes and device.startswith("cuda:"):
            # Reuse the device arena across sessions that run different original batch widths.
            info = ort.OrtMemoryInfo("Cuda", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR,
                                     int(index), ort.OrtMemType.DEFAULT)
            arena = ort.OrtArenaCfg({"max_mem": 48 * 1024**3, "arena_extend_strategy": 1})
            ort.create_and_register_allocator_v2("CUDAExecutionProvider", info, {"device_id": index}, arena)
            options.add_session_config_entry("session.use_env_allocators", "1")
            providers[0][1]["arena_extend_strategy"] = "kSameAsRequested"
            self.batch_sessions = {}

        def create_session():
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            if device.startswith("cuda:") and session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA初始化失败，已停止运行；请检查驱动和CUDA/cuDNN运行库")
            return session

        self.create_session = create_session
        self.session = create_session()
        if self.batch_sessions is not None:
            self.batch_sessions[1] = self.session
        self.device = device
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        print(f"DNSMOS设备：{self.device}；providers={self.providers}", flush=True)

    def run_windows(self, inputs):
        session = self.session
        if self.batch_sessions is not None:
            # Switching batch shapes rebuilds cuDNN's convolution plan. Keep the original input intact.
            size = len(inputs)
            if size not in self.batch_sessions:
                self.batch_sessions[size] = self.create_session()
            session = self.batch_sessions[size]
        return session.run(None, {self.input_name: inputs})[0]

    def __call__(self, waveform):
        windows, repeats = prepare_windows(waveform)
        raw = []
        for window in windows:
            values = np.asarray(self.run_windows(window[None, :])).reshape(-1)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError("DNSMOS 模型返回无效分数，预期 SIG、BAK、OVRL 三个值")
            raw.append(values.astype(np.float64))
        raw = np.asarray(raw)
        calibrated = np.column_stack([np.polyval(coef, raw[:, i]) for i, coef in enumerate(CALIBRATION)])
        return raw, calibrated, repeats


def evaluate(raw, calibrated, repeats, cfg):
    raw, calibrated = np.asarray(raw), np.asarray(calibrated)
    if (raw.ndim != 2 or raw.shape[1] != 3 or not len(raw)
            or raw.shape != calibrated.shape or not np.isfinite(raw).all()
            or not np.isfinite(calibrated).all()):
        raise ValueError("无效 DNSMOS 窗口分数")
    means = calibrated.mean(axis=0)
    reasons = [f"low_{m.lower()}" for i, m in enumerate(METRICS) if means[i] < cfg[f"min_{m.lower()}"]]
    result = dict(s4_pass=not reasons, s4_reasons=reasons, s4_error=None,
                  s4_window_count=len(raw), s4_repeat_factor=repeats,
                  s4_window_duration_s=WINDOW_S, s4_window_hop_s=1.,
                  s4_windows=[dict(window_index=i, analysis_start_s=float(i),
                                   raw={m: round(float(v), 6) for m, v in zip(METRICS, r)},
                                   calibrated={m: round(float(v), 6) for m, v in zip(METRICS, c)})
                              for i, (r, c) in enumerate(zip(raw, calibrated))])
    result.update({f"s4_{m.lower()}": round(float(v), 6) for m, v in zip(METRICS, means)})
    result.update({f"s4_{m.lower()}_raw": round(float(v), 6) for m, v in zip(METRICS, raw.mean(axis=0))})
    return result


def failed(rec, reason, error):
    out = dict(rec, s4_pass=False, s4_reasons=[reason], s4_error=str(error)[:500],
               s4_window_count=0, s4_repeat_factor=None, s4_windows=[])
    out.update({f"s4_{m.lower()}{suffix}": None for m in METRICS for suffix in ("", "_raw")})
    return out


def process_one(rec, data, model, cfg):
    validate_record(rec)
    try:
        waveform = crop_candidate(rec, data)
    except Exception as exc:
        return failed(rec, "decode_error", exc)
    try:
        return dict(rec, **evaluate(*model(waveform), cfg))
    except Exception as exc:
        return failed(rec, "inference_error", exc)


def prefetched_results(recs, chunk, workers, model, cfg):
    """有界并发解码，主线程仍按输入顺序用同一模型和规则评分。"""
    records = ((rec, data, err) for task in build_tasks(recs, chunk)
               for rec, data, err in iter_task_audio(task))
    def decode(rec, data, error):
        if error:
            raise ValueError(error)
        return crop_candidate(rec, data)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < workers * 2:
                try:
                    rec, data, error = next(records)
                except StopIteration:
                    exhausted = True
                    break
                pending.append((rec, pool.submit(decode, rec, data, error)))
            if not pending:
                break
            rec, future = pending.popleft()
            try:
                waveform = future.result()
            except Exception as exc:
                yield failed(rec, "decode_error", exc)
                continue
            try:
                yield dict(rec, **evaluate(*model(waveform), cfg))
            except Exception as exc:
                yield failed(rec, "inference_error", exc)


def summarize(rows, cfg):
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['dataset']}|{r['language']}"].append(r)
    by = {}
    for key, group in sorted(groups.items()):
        good = [r for r in group if r["s4_pass"]]
        scores = {}
        for m in METRICS:
            values = [r[f"s4_{m.lower()}"] for r in group if r.get(f"s4_{m.lower()}") is not None]
            scores[m] = ({"min": min(values), "mean": round(float(np.mean(values)), 6), "max": max(values)}
                         if values else None)
        by[key] = dict(total=len(group), passed=len(good), rejected=len(group) - len(good),
                       pass_rate=round(len(good) / len(group), 4),
                       passed_duration_s=round(sum(r["end_s"] - r["start_s"] for r in good), 3),
                       reasons=dict(Counter(reason for r in group for reason in r["s4_reasons"])),
                       scores=scores)
    return dict(total=len(rows), passed=sum(r["s4_pass"] for r in rows),
                rejected=sum(not r["s4_pass"] for r in rows), by_dataset_language=by, config=cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_RUN / "s3_yamnet" / "passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=str(ROOT / "model/dnsmos/sig_bak_ovr.onnx"))
    ap.add_argument("--device", default="auto", help="auto/cpu/cuda/cuda:0；显式CUDA失败时中止，避免静默退回CPU")
    ap.add_argument("--min-sig", type=float, default=3.5)
    ap.add_argument("--min-bak", type=float, default=4.)
    ap.add_argument("--min-ovrl", type=float, default=3.5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--decode-workers", type=int, default=1, help="并发解码预取数量；GPU运行建议8或16，评分规则不变")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's4_dnsmos'))
    except ValueError as error:
        ap.error(str(error))
    if (args.threads < 1 or args.decode_workers < 1 or args.chunk < 1 or (args.limit is not None and args.limit < 1)
            or any(not np.isfinite(v) or not 1 <= v <= 5 for v in (args.min_sig, args.min_bak, args.min_ovrl))):
        ap.error("threads/decode-workers/chunk/limit 须为正整数，MOS 阈值须在 1~5 之间")
    inp, out, model_path = Path(args.input).resolve(), Path(args.out).resolve(), Path(args.model).resolve()
    if inp in [out / n for n in ("results.jsonl", "passed.jsonl", "rejected.jsonl")]:
        ap.error("输出不能覆盖输入")
    recs = load_input(inp, args.limit)
    cfg = dict(input=str(inp), input_sha256=sha256(inp), model=str(model_path), model_sha256=sha256(model_path),
               min_sig=args.min_sig, min_bak=args.min_bak, min_ovrl=args.min_ovrl,
               execution_device=args.device,
               limit=args.limit, calibration="non_personalized_P835", aggregation="mean_calibrated_windows",
               short_audio="repeat_doubling", window_s=WINDOW_S, hop_s=1.,
               sample_boundaries="integer_start_plus_window_length")
    out.mkdir(parents=True, exist_ok=True)
    res, config = out / "results.jsonl", out / "run_config.json"
    latest = {}
    if res.exists() and not args.restart:
        if not config.exists() or json.loads(config.read_text()) != cfg:
            ap.error("断点输入、模型或配置不同；请换输出目录或 --restart")
        for r in read_jsonl(res):
            validate_record(r)
            latest[r["audio_id"]] = r
        if set(latest) - {r["audio_id"] for r in recs}:
            ap.error("已有结果不属于本次输入")
    retry_errors(res, latest, "s4")
    pending = [r for r in recs if r["audio_id"] not in latest]
    print(f"S1/S2/S3 全通过 {len(recs)} 条，已完成 {len(latest)}，待处理 {len(pending)}", flush=True)
    t0 = time.time()
    model = DNSMOS(model_path, args.threads, args.device) if pending else None
    config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with res.open("w" if args.restart else "a", encoding="utf-8") as f, tqdm(total=len(pending), unit="条") as bar:
        if args.decode_workers == 1:
            results = (failed(rec, "decode_error", err) if err else process_one(rec, data, model, cfg)
                       for task in build_tasks(pending, args.chunk)
                       for rec, data, err in iter_task_audio(task))
        else:
            results = prefetched_results(pending, args.chunk, args.decode_workers, model, cfg)
        for result in results:
            f.write(dump_line(result))
            f.flush()
            latest[result["audio_id"]] = result
            bar.update(1)
    rows = [latest[r["audio_id"]] for r in recs]
    write_jsonl(out / "passed.jsonl", (r for r in rows if r["s4_pass"]))
    write_jsonl(out / "rejected.jsonl", (r for r in rows if not r["s4_pass"]))
    summary = summarize(rows, cfg)
    summary["errors"] = sum(bool(r.get("s4_error")) for r in rows)
    summary["execution_device_this_run"] = model.device if model is not None else None
    summary["execution_providers_this_run"] = model.providers if model is not None else None
    summary["decode_workers_this_run"] = args.decode_workers
    summary["elapsed_s_this_run"] = round(time.time() - t0, 2)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

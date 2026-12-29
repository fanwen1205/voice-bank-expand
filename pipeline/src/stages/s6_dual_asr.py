#!/usr/bin/env python3
"""S6 双识别模式：使用 Qwen3-ASR-1.7B 与 faster-whisper-large-v3 独立转写并互相核对。

适用于无可靠原文或仅含自动字幕的任意语种语料（只接收 S1~S5 全通过候选）。
两模型分别独立转写、不传提示词或彼此结果；按语种规范化后，编辑距离 / 较长长度 <= 阈值通过。
下游边界对齐与语速统一读取 s6_asr_text（千问转写）。
"""
import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.common import (
    DEFAULT_RUN, ROOT, build_tasks, dump_line, iter_task_audio, read_jsonl, sha256, stage_output, write_jsonl,
)
from pipeline.src.stages import s6_asr
from pipeline.src.stages.s3_yamnet import crop_candidate

WHISPER_LANG_CODE = {
    "en": "en", "es": "es", "pt": "pt", "id": "id",
    "ja": "ja", "ko": "ko", "vi": "vi", "th": "th",
}


def compare_dual(rec, qwen_text, whisper_text, max_error_rate):
    """按语种规范化两份转写，以较长一份为分母计算编辑距离比例。"""
    lang = rec["language"]
    if lang not in s6_asr.LANGUAGES:
        return dict(
            s6_asr.failed(rec, f"unsupported_language:{lang}"),
            s6_mode="dual_asr",
            s6_qwen_text=qwen_text,
            s6_whisper_text=whisper_text,
        )
    lang_name, metric = s6_asr.LANGUAGES[lang]
    q_norm = s6_asr.normalize(qwen_text, metric)
    w_norm = s6_asr.normalize(whisper_text, metric)
    q_units = len(q_norm.split()) if metric == "wer" else len(q_norm)
    w_units = len(w_norm.split()) if metric == "wer" else len(w_norm)

    if not q_norm or not w_norm:
        reason = "empty_dual_asr_transcript"
        result = dict(
            rec,
            s6_pass=False,
            s6_status="rejected",
            s6_reasons=[reason],
            s6_error=None,
            s6_metric=metric,
            s6_error_rate=None,
            s6_reference_units=max(q_units, w_units),
            s6_hits=0,
            s6_substitutions=0,
            s6_deletions=0,
            s6_insertions=0,
            s6_threshold=max_error_rate,
            s6_reference_normalized=w_norm if w_units >= q_units else q_norm,
            s6_hypothesis_normalized=q_norm if w_units >= q_units else w_norm,
        )
        ref_model = "whisper" if w_units >= q_units else "qwen"
    else:
        if w_units >= q_units:
            ref_raw, hyp_raw, ref_model = whisper_text, qwen_text, "whisper"
        else:
            ref_raw, hyp_raw, ref_model = qwen_text, whisper_text, "qwen"
        result = s6_asr.evaluate(dict(rec, reference_text=ref_raw), hyp_raw, lang_name, max_error_rate)

    return dict(
        result,
        reference_text=rec.get("reference_text"),
        s6_mode="dual_asr",
        s6_asr_text=qwen_text,
        s6_asr_language=lang_name,
        s6_qwen_text=qwen_text,
        s6_whisper_text=whisper_text,
        s6_scoring_reference_model=ref_model,
        s6_qwen_normalized=q_norm,
        s6_whisper_normalized=w_norm,
    )


class WhisperASR:
    def __init__(self, model_path, device):
        from faster_whisper import WhisperModel
        is_cuda = str(device).startswith("cuda")
        compute_type = "float16" if is_cuda else "int8"
        dev = "cuda" if is_cuda else "cpu"
        idx = int(str(device).split(":")[1]) if is_cuda and ":" in str(device) else 0
        self.model = WhisperModel(
            str(model_path), device=dev, device_index=idx,
            compute_type=compute_type, cpu_threads=4, local_files_only=True,
        )
        print(f"faster-whisper 推理设备：{dev}:{idx} ({compute_type})", flush=True)

    def __call__(self, waveform, lang_code):
        segments, _ = self.model.transcribe(
            waveform,
            language=WHISPER_LANG_CODE.get(lang_code),
            task="transcribe",
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()


def run_batch(records, waveforms, qwen, whisper, max_error_rate):
    langs = [s6_asr.LANGUAGES[r["language"]][0] for r in records]
    qwen_out = qwen.transcribe_batch(waveforms, langs)
    results = []
    for rec, wave, (q_text, _) in zip(records, waveforms, qwen_out):
        w_text = whisper(wave, rec["language"])
        results.append(compare_dual(rec, q_text.strip(), w_text.strip(), max_error_rate))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_RUN / "s5_diarize/passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--qwen-model", default=str(ROOT / "model/Qwen3-ASR-1.7B"))
    ap.add_argument("--whisper-model", default=str(ROOT / "model/faster-whisper-large-v3"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-error-rate", type=float, default=0.05)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()

    out = Path(stage_output(args.input, args.out, "s6_asr")).resolve()
    inp = Path(args.input).resolve()
    if inp in [out / n for n in ("results.jsonl", "passed.jsonl", "rejected.jsonl", "errors.jsonl")]:
        ap.error("输出不能覆盖输入")
    out.mkdir(parents=True, exist_ok=True)

    rows = s6_asr.load_input(inp, args.limit)
    cfg = dict(
        input=str(inp),
        input_sha256=sha256(inp),
        mode="dual_asr",
        qwen_model=str(Path(args.qwen_model).resolve()),
        whisper_model=str(Path(args.whisper_model).resolve()),
        device=args.device,
        max_error_rate=args.max_error_rate,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    cfg_path = out / "run_config.json"
    ckpt = out / "results.jsonl"
    done = {}
    if not args.restart and ckpt.is_file() and cfg_path.is_file():
        if json.loads(cfg_path.read_text(encoding="utf-8")) != cfg:
            ap.error("已有输出目录配置不同，请使用新目录或加 --restart")
        for r in read_jsonl(ckpt):
            done[r["audio_id"]] = r
    else:
        ckpt.write_text("", encoding="utf-8")
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pending = [r for r in rows if r["audio_id"] not in done]
    started = time.perf_counter()
    if pending:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        qwen = s6_asr.QwenASR(Path(args.qwen_model).resolve(), args.device, args.max_new_tokens, args.batch_size)
        whisper = WhisperASR(Path(args.whisper_model).resolve(), qwen.device)

        buf_recs, buf_waves = [], []
        with ckpt.open("a", encoding="utf-8") as sink, tqdm(total=len(pending), unit="条") as bar:
            def flush():
                if not buf_recs:
                    return
                try:
                    batch_res = run_batch(buf_recs, buf_waves, qwen, whisper, args.max_error_rate)
                except Exception:  # noqa: BLE001
                    batch_res = []
                    for r, w in zip(buf_recs, buf_waves):
                        try:
                            q_text, _ = qwen(w, s6_asr.LANGUAGES[r["language"]][0])
                            w_text = whisper(w, r["language"])
                            batch_res.append(compare_dual(r, q_text.strip(), w_text.strip(), args.max_error_rate))
                        except Exception as exc:  # noqa: BLE001
                            batch_res.append(dict(s6_asr.failed(r, f"dual_asr_error:{exc}"[:300]), s6_mode="dual_asr"))
                for res in batch_res:
                    done[res["audio_id"]] = res
                    sink.write(dump_line(res))
                    bar.update(1)
                sink.flush()
                buf_recs.clear()
                buf_waves.clear()

            for task in build_tasks(pending, max(16, args.batch_size * 2)):
                for rec, blob, err in iter_task_audio(task):
                    if err:
                        res = dict(s6_asr.failed(rec, f"decode_error:{err}"), s6_mode="dual_asr")
                        done[rec["audio_id"]] = res
                        sink.write(dump_line(res))
                        bar.update(1)
                        continue
                    wave, dec_err = crop_candidate(rec, blob, sr=16000)
                    if dec_err or wave is None or not len(wave):
                        res = dict(s6_asr.failed(rec, f"crop_error:{dec_err or 'empty'}"), s6_mode="dual_asr")
                        done[rec["audio_id"]] = res
                        sink.write(dump_line(res))
                        bar.update(1)
                        continue
                    buf_recs.append(rec)
                    buf_waves.append(np.asarray(wave, dtype=np.float32))
                    if len(buf_recs) >= args.batch_size:
                        flush()
            flush()

    ordered = [done[r["audio_id"]] for r in rows]
    write_jsonl(out / "results.jsonl", ordered)
    write_jsonl(out / "passed.jsonl", (r for r in ordered if r.get("s6_pass") is True))
    write_jsonl(out / "rejected.jsonl", (r for r in ordered if r.get("s6_status") == "rejected"))
    write_jsonl(out / "errors.jsonl", (r for r in ordered if r.get("s6_error")))

    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["audio_id", "language", "s6_metric", "s6_pass", "s6_error_rate",
                  "s6_qwen_text", "s6_whisper_text", "s6_reasons"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in ordered:
            writer.writerow({k: (";".join(r.get(k) or []) if k == "s6_reasons" else r.get(k)) for k in fields})

    reasons = Counter(reason for r in ordered for reason in (r.get("s6_reasons") or []))
    summary = dict(
        mode="dual_asr",
        total=len(ordered),
        passed=sum(r.get("s6_pass") is True for r in ordered),
        rejected=sum(r.get("s6_status") == "rejected" for r in ordered),
        errors=sum(bool(r.get("s6_error")) for r in ordered),
        pass_rate=(sum(r.get("s6_pass") is True for r in ordered) / len(ordered)) if ordered else 0.0,
        reasons=dict(reasons),
        elapsed_seconds=round(time.perf_counter() - started, 3),
        config=cfg,
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

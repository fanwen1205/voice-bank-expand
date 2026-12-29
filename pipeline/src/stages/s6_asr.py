#!/usr/bin/env python3
"""S6：Qwen3-ASR 转写与原文一致性筛选，只接收 S1~S5 全通过候选。

英语/西语/葡语/印尼语使用 WER；日语/韩语/越语/泰语使用 CER，默认 <=5%。
没有可靠原文的候选写入 review.jsonl，等待双 ASR；不以单模型转写冒充一致性通过。
"""
import argparse
import csv
import json
import math
import os
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from pipeline.src.shared.checkpoints import retry_errors
from pipeline.src.shared.manifest import SOURCES as RELIABLE_SOURCES, trusted_text

from pipeline.src.shared.common import ROOT, DEFAULT_RUN, build_tasks, dump_line, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s3_yamnet import crop_candidate
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages.s5_diarize import validate_record as validate_s4_record

LANGUAGES = {"en": ("English", "wer"), "es": ("Spanish", "wer"),
             "pt": ("Portuguese", "wer"), "id": ("Indonesian", "wer"),
             "ja": ("Japanese", "cer"), "ko": ("Korean", "cer"),
             "vi": ("Vietnamese", "cer"), "th": ("Thai", "cer")}


def validate_record(rec):
    validate_s4_record(rec)
    if rec.get("s5_pass") is not True:
        raise ValueError(f"{rec['audio_id']}: S6 只接受 S1~S5 全通过候选")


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


def normalize(text, metric):
    text = unicodedata.normalize("NFKC", text or "").lower().replace("’", "'").replace("‘", "'")
    chars = []
    for ch in text:
        if unicodedata.category(ch)[0] in ("L", "N", "M") or (metric == "wer" and ch == "'"):
            chars.append(ch)
        elif metric == "wer":
            chars.append(" ")
    return " ".join("".join(chars).split()) if metric == "wer" else "".join(chars)


def review_reason(rec):
    if rec["language"] not in LANGUAGES:
        return "unsupported_language"
    reference = rec.get("reference_text")
    if not isinstance(reference, str) or not reference.strip():
        return "needs_dual_asr_no_reference"
    if not trusted_text(rec):
        return "needs_dual_asr_unreliable_reference"
    if not normalize(reference, LANGUAGES[rec["language"]][1]):
        return "empty_normalized_reference"
    return None


class QwenASR:
    def __init__(self, model_path, device, max_new_tokens, batch_size=1):
        # torch 2.14 的可选 native JIT 需要本机 Python 开发头文件。
        # 默认使用内置 CUDA 算子，仍在 GPU 推理，不要求现场编译。
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
        import torch
        from qwen_asr import Qwen3ASRModel
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("显式请求了 CUDA，但当前环境无法访问 GPU")
        torch.manual_seed(0)
        self.model = Qwen3ASRModel.from_pretrained(
            str(model_path), dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            device_map=self.device, attn_implementation="sdpa",
            max_inference_batch_size=batch_size, max_new_tokens=max_new_tokens)
        print(f"Qwen3-ASR 推理设备：{self.device}", flush=True)

    def __call__(self, waveform, language):
        # 不传 reference_text，不用词汇提示，避免影响独立一致性评测。
        result = self.model.transcribe(audio=(waveform, 16000), language=language,
                                       context="", return_time_stamps=False)
        if len(result) != 1:
            raise ValueError("Qwen3-ASR 未返回唯一转写结果")
        return result[0].text, result[0].language


    def transcribe_batch(self, waveforms, languages):
        if len(waveforms) != len(languages) or not waveforms:
            raise ValueError("批量音频与语言数量须相等且非空")
        # 每个样本独立提示；不传原文、热词或其他样本的转写结果。
        results = self.model.transcribe(audio=[(x, 16000) for x in waveforms],
                                        language=languages, context="", return_time_stamps=False)
        if len(results) != len(waveforms):
            raise ValueError("批量ASR返回数量与输入不符")
        return [(r.text, r.language) for r in results]


def evaluate(rec, transcript, asr_language, max_error_rate):
    from jiwer import process_characters, process_words
    metric = LANGUAGES[rec["language"]][1]
    reference, hypothesis = normalize(rec["reference_text"], metric), normalize(transcript, metric)
    if not reference:
        raise ValueError("规范化原文为空，不能评分")
    measures = process_words(reference, hypothesis) if metric == "wer" else process_characters(reference, hypothesis)
    score = float(measures.wer if metric == "wer" else measures.cer)
    if not math.isfinite(score):
        raise ValueError("非有限的 ASR 错误率")
    reasons = []
    if score > max_error_rate:
        reasons.append(f"high_{metric}")
    if not hypothesis:
        reasons.append("empty_transcript")
    return dict(rec, s6_pass=not reasons, s6_status="rejected" if reasons else "passed", s6_reasons=reasons, s6_error=None, s6_review_required=False,
                s6_mode="reference_comparison", s6_asr_text=transcript, s6_asr_language=asr_language,
                s6_metric=metric, s6_error_rate=score, s6_threshold=max_error_rate,
                s6_reference_normalized=reference, s6_hypothesis_normalized=hypothesis,
                s6_reference_units=measures.hits+measures.substitutions+measures.deletions,
                s6_hits=measures.hits, s6_substitutions=measures.substitutions,
                s6_deletions=measures.deletions, s6_insertions=measures.insertions,
                s6_alignment=[dict(type=a.type, ref_start=a.ref_start_idx, ref_end=a.ref_end_idx,
                                   hyp_start=a.hyp_start_idx, hyp_end=a.hyp_end_idx)
                              for a in measures.alignments[0]])


def failed(rec, reason, error=None, review=False):
    status = "review" if review else "error"
    detail = (str(error) or type(error).__name__) if error is not None else reason
    return dict(rec, s6_pass=False, s6_status=status, s6_reasons=[reason], s6_error=None if review else detail[:500],
                s6_review_required=review, s6_mode="pending_dual_asr" if review else None,
                s6_asr_text=None, s6_asr_language=None,
                s6_metric=LANGUAGES.get(rec["language"], (None, None))[1], s6_error_rate=None,
                s6_reference_units=None, s6_hits=None, s6_substitutions=None, s6_deletions=None,
                s6_insertions=None, s6_alignment=[])


def process_one(rec, data, model, cfg):
    validate_record(rec)
    reason = review_reason(rec)
    if reason:
        return failed(rec, reason, review=True)
    try:
        waveform = crop_candidate(rec, data)
    except Exception as exc:
        return failed(rec, "decode_error", exc)
    try:
        text, language = model(waveform, LANGUAGES[rec["language"]][0])
        return evaluate(rec, text, language, cfg["max_error_rate"])
    except Exception as exc:
        return failed(rec, "inference_error", exc)


def process_batch(items, model, cfg):
    """批量转写，仍用相同的逐条文本规范化、错误率和质量门槛。"""
    outputs = [None] * len(items)
    ready = []
    for index, (rec, data, error) in enumerate(items):
        validate_record(rec)
        reason = review_reason(rec)
        if error:
            outputs[index] = failed(rec, "decode_error", error)
        elif reason:
            outputs[index] = failed(rec, reason, review=True)
        else:
            try:
                ready.append((index, rec, crop_candidate(rec, data)))
            except Exception as exc:
                outputs[index] = failed(rec, "decode_error", exc)
    if ready:
        try:
            transcripts = model.transcribe_batch([x for _, _, x in ready],
                                                 [LANGUAGES[r['language']][0] for _, r, _ in ready])
            if len(transcripts) != len(ready):
                raise ValueError("ASR 批量返回数量不符")
        except Exception as exc:
            # 批次运行异常时逐条重试，避免将一个批次问题冒充整批音频质量不合格。
            batch_error = str(exc)[:500]
            for index, rec, waveform in ready:
                try:
                    text, language = model(waveform, LANGUAGES[rec['language']][0])
                    outputs[index] = dict(evaluate(rec, text, language, cfg['max_error_rate']),
                                          s6_inference_batch_size=1, s6_batch_fallback_reason=batch_error)
                except Exception as item_error:
                    outputs[index] = failed(rec, "inference_error", item_error)
        else:
            for (index, rec, _), (text, language) in zip(ready, transcripts):
                try:
                    outputs[index] = dict(evaluate(rec, text, language, cfg['max_error_rate']),
                                          s6_inference_batch_size=len(ready))
                except Exception as exc:
                    outputs[index] = failed(rec, "inference_error", exc)
    return outputs


def decision_counts(rows):
    counts = Counter(r["s6_status"] for r in rows)
    if set(counts) - {"passed", "rejected", "error", "review"}:
        raise ValueError("存在未知 S6 结果状态")
    return dict(total=len(rows), passed=counts["passed"], rejected=counts["rejected"],
                errors=counts["error"], review_required=counts["review"])


def publish_decisions(out, rows):
    for r in rows:
        if (r["s6_pass"] != (r["s6_status"] == "passed")
                or bool(r.get("s6_review_required")) != (r["s6_status"] == "review")
                or bool(r.get("s6_error")) != (r["s6_status"] == "error")):
            raise ValueError(f"S6 状态冲突：{r['audio_id']}")
    counts = decision_counts(rows)
    for state, filename in (("passed", "passed"), ("rejected", "rejected"), ("error", "errors"), ("review", "review")):
        write_jsonl(out / (filename+".jsonl"), (r for r in rows if r["s6_status"] == state))
    return counts


def summarize(rows, cfg):
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['dataset']}|{r['language']}"].append(r)
    by = {}
    for key, group in sorted(groups.items()):
        good = [r for r in group if r["s6_pass"]]
        scored = [r for r in group if r["s6_error_rate"] is not None]
        units = sum(r["s6_reference_units"] for r in scored)
        errors = sum(r["s6_substitutions"]+r["s6_deletions"]+r["s6_insertions"] for r in scored)
        by[key] = dict(**decision_counts(group),
                       passed_duration_s=round(sum(r["end_s"]-r["start_s"] for r in good), 3),
                       corpus_error_rate=errors/units if units else None,
                       reasons=dict(Counter(reason for r in group for reason in r["s6_reasons"])))
    return dict(**decision_counts(rows), by_dataset_language=by, config=cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_RUN/"s5_diarize/passed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=str(ROOT/"model/Qwen3-ASR-1.7B"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-error-rate", type=float, default=0.05)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1, help="每次独立批量转写数量；默认1保留原调用行为")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's6_asr'))
    except ValueError as error:
        ap.error(str(error))
    if (not math.isfinite(args.max_error_rate) or not 0 <= args.max_error_rate <= 1
            or args.max_new_tokens < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1)):
        ap.error("错误率阈值须在 0~1；max-new-tokens/batch-size/limit 须为正整数")
    inp, out, model_path = Path(args.input).resolve(), Path(args.out).resolve(), Path(args.model).resolve()
    if inp in [out/n for n in ("results.jsonl", "passed.jsonl", "rejected.jsonl", "review.jsonl")]:
        ap.error("输出不能覆盖输入")
    recs = load_input(inp, args.limit)
    if not (model_path/"config.json").is_file():
        ap.error("请指定本地 Qwen3-ASR 模型目录")
    cfg = dict(schema_version=2, input=str(inp), input_sha256=sha256(inp), model=str(model_path),
               model_configs={p.name:sha256(p) for p in sorted(model_path.glob('*.json'))},
               model_weights={p.name:dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                              for p in sorted(model_path.glob('*.safetensors'))},
               device=args.device, max_error_rate=args.max_error_rate, max_new_tokens=args.max_new_tokens,
               inference_batch_size=args.batch_size,
               limit=args.limit, normalization="nfkc_lowercase_punctuation_v1", reference_prompt=False,
               reliable_text_sources=sorted(RELIABLE_SOURCES))
    cfg["native_jit_disabled"] = os.environ.get("TORCH_DISABLE_NATIVE_JIT", "1") == "1"
    out.mkdir(parents=True, exist_ok=True)
    res, config = out/"results.jsonl", out/"run_config.json"
    latest = {}
    if res.exists() and not args.restart:
        if not config.exists() or json.loads(config.read_text()) != cfg:
            ap.error("输入/模型/配置不同；请换目录或 --restart")
        for r in read_jsonl(res):
            validate_record(r)
            latest[r["audio_id"]] = r
        if set(latest)-{r["audio_id"] for r in recs}:
            ap.error("断点结果不属于本次输入")
    retry_errors(res, latest, "s6")
    pending = [r for r in recs if r["audio_id"] not in latest]
    print(f"S1~S5 全通过 {len(recs)} 条；已完成 {len(latest)}，待处理 {len(pending)}", flush=True)
    t0 = time.time()
    model = QwenASR(model_path, args.device, args.max_new_tokens, args.batch_size) if any(not review_reason(r) for r in pending) else None
    config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with res.open("w" if args.restart else "a", encoding="utf-8") as f, tqdm(total=len(pending), unit="条") as bar:
        batch = []
        for task in build_tasks(pending, 16):
            for rec, data, err in iter_task_audio(task):
                if args.batch_size == 1:
                    results = [failed(rec, "decode_error", err) if err else process_one(rec, data, model, cfg)]
                else:
                    batch.append((rec, data, err))
                    if len(batch) < args.batch_size:
                        continue
                    results = process_batch(batch, model, cfg)
                    batch = []
                for r in results:
                    f.write(dump_line(r)); f.flush()
                    latest[r["audio_id"]] = r
                    bar.update(1)
        if batch:
            for r in process_batch(batch, model, cfg):
                f.write(dump_line(r)); f.flush()
                latest[r["audio_id"]] = r
                bar.update(1)
    rows = [latest[r["audio_id"]] for r in recs]
    publish_decisions(out, rows)
    fields = ["audio_id", "speaker_id", "reference_text", "s6_asr_text", "s6_metric", "s6_error_rate",
              "s6_substitutions", "s6_deletions", "s6_insertions", "s6_pass", "s6_reasons"]
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, s6_reasons=";".join(r["s6_reasons"])))
    summary = summarize(rows, cfg)
    summary["inference_device_this_run"] = model.device if model else None
    summary["elapsed_s_this_run"] = round(time.time()-t0, 2)
    summary["inference_batch_size_this_run"] = args.batch_size
    summary["batch_fallback_candidates"] = sum(bool(r.get("s6_batch_fallback_reason")) for r in rows)
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""S7：VAD + Qwen3-ForcedAligner 检查首尾余量，输入须 S1~S6 全通过。

两侧各至少保留 50 ms 真实源音频。不能用补静音替代；扩展导致候选改变时，
仅生成待重验的扩展方案，不能直接继承旧候选的 S2~S6 通过标志。
"""
import argparse
import csv
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.checkpoints import retry_errors
from pipeline.src.shared.common import ROOT, DEFAULT_RUN, build_tasks, dump_line, ffmpeg_decode, iter_task_audio, read_jsonl, write_jsonl
from pipeline.src.shared.common import DEFAULT_BOUNDARY_MARGIN_S, stage_output
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages.s6_asr import LANGUAGES, validate_record as validate_s5_record

SUPPORTED = {"en", "es", "pt", "ja", "ko"}
SR = 16000
EPS = 1e-9
BOUNDARY_REASONS = {'insufficient_head_margin', 'insufficient_tail_margin',
                    'source_head_unavailable', 'source_tail_unavailable',
                    'extension_requires_revalidation'}


def validate_record(rec):
    validate_s5_record(rec)
    if rec.get("s6_pass") is not True:
        raise ValueError(f"{rec['audio_id']}: S7 只接受 S1~S6 全通过的候选")
    segments = rec.get("vad_segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"{rec['audio_id']}: 缺少前面 VAD 时间轴")
    for seg in segments:
        if (len(seg) != 2 or not all(isinstance(t, (int,float)) and math.isfinite(t) for t in seg)
                or not 0 <= seg[0] < seg[1]
                or seg[0] < rec['start_s']-.002 or seg[1] > rec['end_s']+.002):
            raise ValueError(f"{rec['audio_id']}: 无效的 VAD 时间轴")


def load_input(path, limit=None):
    rows, seen = [], set()
    for rec in read_jsonl(path):
        validate_record(rec)
        if rec['audio_id'] in seen:
            raise ValueError(f"重复 audio_id：{rec['audio_id']}")
        rows.append(rec); seen.add(rec['audio_id'])
        if limit is not None and len(rows) >= limit:
            break
    return rows


class ForcedAligner:
    def __init__(self, model_path, device):
        os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')
        import torch
        from qwen_asr import Qwen3ForcedAligner
        self.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('请求了 GPU，但当前执行环境无法访问 CUDA')
        self.model = Qwen3ForcedAligner.from_pretrained(
            str(model_path), device_map=self.device, attn_implementation='sdpa',
            dtype=torch.bfloat16 if self.device.startswith('cuda') else torch.float32)
        print(f'Qwen3-ForcedAligner 推理设备：{self.device}', flush=True)

    def __call__(self, waveform, text, language):
        result = self.model.align(audio=(waveform, SR), text=text, language=language)
        if len(result) != 1 or not len(result[0]):
            raise ValueError('对齐模型未返回有效词级时间戳')
        return [dict(text=w.text, start_s=float(w.start_time), end_s=float(w.end_time)) for w in result[0]]


class LazyAligner:
    """仅在确有可能通过时加载模型，避免为已确定失败的边界运行对齐。"""
    def __init__(self,path,device):
        self.path,self.requested_device,self.instance=path,device,None

    @property
    def device(self):
        return self.instance.device if self.instance is not None else None

    def __call__(self,waveform,text,language):
        if self.instance is None:
            if not (self.path/'config.json').is_file() or not list(self.path.glob('*.safetensors')):
                raise RuntimeError('需要词级对齐，但本地 ForcedAligner 权重未下载完整')
            self.instance=ForcedAligner(self.path,self.requested_device)
        return self.instance(waveform,text,language)


def decode_candidate(rec, data):
    x, err = ffmpeg_decode(rec['audio_path'], 1, data, out_sr=SR)
    if x is None:
        raise ValueError(err)
    source_duration = len(x)/SR
    if rec['end_s'] > source_duration+.002:
        raise ValueError('候选结束位置超出源文件时长')
    start = round(rec['start_s']*SR)
    end = min(round(rec['end_s']*SR), len(x))
    waveform = np.array(x[start:end,0], dtype=np.float32, copy=True)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError('候选区间为空或包含非法采样值')
    return waveform, source_duration


def evaluate(rec, words, source_duration, min_margin, *, text=None, text_source='s6_asr_text'):
    if not words:
        raise ValueError('空对齐结果')
    candidate_start, candidate_end = rec['start_s'], min(rec['end_s'], source_duration)
    candidate_duration = candidate_end-candidate_start
    previous_start = -1.
    normalized_words = []
    for w in words:
        a,b = w['start_s'],w['end_s']
        # 允许模型时间量化造成最多 40 ms 的末端偏差，保留原值供复核。
        if (not isinstance(w.get('text'),str) or not w['text'].strip()
                or not math.isfinite(a) or not math.isfinite(b) or not 0 <= a <= b
                or b > candidate_duration+.04 or a < previous_start):
            raise ValueError('无效或逆序的词级时间戳')
        normalized_words.append(dict(text=w['text'], start_s=candidate_start+a, end_s=candidate_start+b))
        previous_start=a
    if max(w['end_s'] for w in words) <= min(w['start_s'] for w in words):
        raise ValueError('对齐结果没有有效时长')
    zero_words=sum(w['start_s']==w['end_s'] for w in words)
    return evaluate_aligned(rec,normalized_words,zero_words,source_duration,min_margin,
                            text=text,text_source=text_source)


def evaluate_aligned(rec, normalized_words, zero_words, source_duration, min_margin, *, text=None, text_source='s6_asr_text'):
    """Apply the margin to validated word timestamps on the original source timeline."""
    candidate_start, candidate_end = rec['start_s'], min(rec['end_s'], source_duration)
    vad_first=min(s for s,e in rec['vad_segments'])
    vad_last=min(source_duration,max(e for s,e in rec['vad_segments']))
    word_first=min(w['start_s'] for w in normalized_words)
    word_last=min(source_duration,max(w['end_s'] for w in normalized_words))
    # 两个模型有分歧时，取更早的人声起点和更晚的终点，保守保证真实余量。
    speech_start=min(vad_first,word_first)
    speech_end=max(vad_last,word_last)
    head=max(0.,speech_start-candidate_start)
    tail=max(0.,candidate_end-speech_end)
    reasons=[]
    if head+EPS < min_margin: reasons.append('insufficient_head_margin')
    if tail+EPS < min_margin: reasons.append('insufficient_tail_margin')
    required_start=speech_start-min_margin
    required_end=speech_end+min_margin
    if zero_words: reasons.append('zero_duration_alignment_token')
    proposal=None
    # 只能利用同一个源文件中的真实上下文；这里不自动接纳未重验的扩展。
    fixable=(required_start>=-EPS and required_end<=source_duration+EPS)
    needs_extension=head+EPS<min_margin or tail+EPS<min_margin
    if needs_extension and fixable and not zero_words:
        start=max(0.,min(candidate_start,required_start))
        end=min(source_duration,max(candidate_end,required_end))
        proposal=dict(audio_id=rec['audio_id']+'_expanded', parent_audio_id=rec['audio_id'],
                      source_audio_id=rec['source_audio_id'], audio_path=rec['audio_path'],
                      parquet_row=rec.get('parquet_row'), dataset=rec['dataset'],language=rec['language'],
                      speaker_id=rec.get('speaker_id'),start_s=start,end_s=end,segment_duration_s=end-start,
                      reference_text=rec.get('reference_text'),reference_text_reliable=False,
                      text_source='parent_candidate_requires_recheck',s1_pass=True,
                      s2_pass=None,s3_pass=None,s4_pass=None,s5_pass=None,s6_pass=None,s7_pass=False,
                      s7_review_required=True,needs_revalidation=['S2','S3','S4','S5','S6','S7'])
        reasons.append('extension_requires_revalidation')
    if head+EPS<min_margin and required_start < -EPS: reasons.append('source_head_unavailable')
    if tail+EPS<min_margin and required_end > source_duration+EPS: reasons.append('source_tail_unavailable')
    return dict(rec,s7_pass=not reasons,s7_reasons=reasons,s7_error=None,
                s7_alignment_executed=True,s7_decision_basis='vad_and_word_timestamps',
                s7_review_required=proposal is not None or bool(zero_words),
                s7_source_duration_s=source_duration,s7_min_margin_s=min_margin,
                s7_head_margin_s=round(head,6),s7_tail_margin_s=round(tail,6),
                s7_vad_head_margin_s=round(max(0.,vad_first-candidate_start),6),
                s7_vad_tail_margin_s=round(max(0.,candidate_end-vad_last),6),
                s7_word_head_margin_s=round(max(0.,word_first-candidate_start),6),
                s7_word_tail_margin_s=round(max(0.,candidate_end-word_last),6),
                s7_words=normalized_words,s7_alignment_text=rec['s6_asr_text'] if text is None else text,
                s7_alignment_text_source=text_source,s7_zero_duration_tokens=zero_words,
                s7_suspected_truncation=bool(needs_extension and not fixable),
                s7_extension_proposal=proposal)


def impossible_source_margin(rec,source_duration,min_margin):
    """VAD 已表明整个源文件也没有足够余量时，可直接拒绝；不能据此放行。"""
    first=min(s for s,e in rec['vad_segments'])
    last=min(source_duration,max(e for s,e in rec['vad_segments']))
    source_head=first
    source_tail=max(0.,source_duration-last)
    reasons=[]
    if source_head+EPS<min_margin:
        reasons+=['insufficient_head_margin','source_head_unavailable']
    if source_tail+EPS<min_margin:
        reasons+=['insufficient_tail_margin','source_tail_unavailable']
    if not reasons:
        return None
    head=max(0.,first-rec['start_s'])
    tail=max(0.,min(rec['end_s'],source_duration)-last)
    return dict(rec,s7_pass=False,s7_reasons=reasons,s7_error=None,s7_review_required=False,
                s7_source_duration_s=source_duration,s7_min_margin_s=min_margin,
                s7_head_margin_s=round(head,6),s7_tail_margin_s=round(tail,6),
                s7_vad_head_margin_s=round(head,6),s7_vad_tail_margin_s=round(tail,6),
                s7_word_head_margin_s=None,s7_word_tail_margin_s=None,s7_words=[],
                s7_alignment_executed=False,s7_decision_basis='unrecoverable_vad_source_boundary',
                s7_suspected_truncation=True,s7_extension_proposal=None)


def failed(rec, reason, error=None, review=False):
    return dict(rec,s7_pass=False,s7_reasons=[reason],s7_error=str(error)[:1500] if error else None,
                s7_review_required=review,s7_head_margin_s=None,s7_tail_margin_s=None,s7_words=[],
                s7_alignment_executed=False,s7_extension_proposal=None)


def accept_boundary_failure(rec):
    """显式用户豁免仅改变余量筛选结论，保留检测事实；不豁免运行错误或异常对齐。"""
    out=dict(rec,s7_boundary_check_pass=rec['s7_pass'],
             s7_boundary_check_reasons=list(rec['s7_reasons']),
             s7_boundary_check_review_required=rec['s7_review_required'],
             s7_boundary_filter_policy='record_only',s7_user_override=False)
    if (not rec['s7_pass'] and not rec.get('s7_error') and rec['s7_reasons']
            and set(rec['s7_reasons']) <= BOUNDARY_REASONS):
        out.update(s7_pass=True,s7_reasons=[],s7_review_required=False,
                   s7_user_override=True,
                   s7_override_reason='user_requested_accept_boundary_failures')
    return out


def process_one(rec, data, model, cfg):
    validate_record(rec)
    try:
        waveform,duration=decode_candidate(rec,data)
    except Exception as exc:
        return failed(rec,'decode_error',exc)
    if not cfg.get('force_alignment',False):
        impossible=impossible_source_margin(rec,duration,cfg['min_margin_s'])
        if impossible is not None:
            return impossible
    if rec['language'] not in SUPPORTED:
        return failed(rec,'alignment_language_unsupported',review=True)
    if not isinstance(rec.get('s6_asr_text'),str) or not rec['s6_asr_text'].strip():
        return failed(rec,'missing_asr_text',review=True)
    try:
        words=model(waveform,rec['s6_asr_text'],LANGUAGES[rec['language']][0])
        return evaluate(rec,words,duration,cfg['min_margin_s'])
    except (RuntimeError, ImportError, OSError):
        # A missing dependency, invalid weights or CUDA failure is not an audio rejection.
        raise
    except Exception as exc:
        return failed(rec,'alignment_error',exc,review=True)


def summarize(rows,cfg):
    groups=defaultdict(list)
    for r in rows: groups[f"{r['dataset']}|{r['language']}"].append(r)
    by={}
    for key,group in sorted(groups.items()):
        good=[r for r in group if r['s7_pass']]
        by[key]=dict(total=len(group),passed=len(good),rejected=len(group)-len(good),
                     passed_duration_s=round(sum(r['end_s']-r['start_s'] for r in good),3),
                     review_required=sum(r['s7_review_required'] for r in group),
                     reasons=dict(Counter(reason for r in group for reason in r['s7_reasons'])))
    return dict(total=len(rows),passed=sum(r['s7_pass'] for r in rows),
                rejected=sum(not r['s7_pass'] for r in rows),by_dataset_language=by,config=cfg)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default=str(DEFAULT_RUN/'s6_asr/passed.jsonl'))
    ap.add_argument('--out',default=None)
    ap.add_argument('--model',default=str(ROOT/'model/Qwen3-ForcedAligner-0.6B'))
    ap.add_argument('--device',default='auto')
    ap.add_argument('--min-margin',type=float,default=DEFAULT_BOUNDARY_MARGIN_S)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--restart',action='store_true')
    ap.add_argument('--force-alignment',action='store_true',help='即使 VAD 已确定边界失败，也运行词级对齐供复核')
    ap.add_argument('--accept-boundary-failures',action='store_true',
                    help='按用户明确要求放行余量不足候选，保留原检测结论；不放行解码或对齐错误')
    args=ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's7_boundaries'))
    except ValueError as error:
        ap.error(str(error))
    if not math.isfinite(args.min_margin) or args.min_margin<0 or (args.limit is not None and args.limit<1):
        ap.error('余量须非负；limit 须为正整数')
    inp,out,model_path=Path(args.input).resolve(),Path(args.out).resolve(),Path(args.model).resolve()
    if inp in [out/n for n in ('results.jsonl','passed.jsonl','rejected.jsonl','review.jsonl')]:
        ap.error('输出不能覆盖输入')
    recs=load_input(inp,args.limit)
    unsupported = {r["language"] for r in recs} - SUPPORTED
    if unsupported:
        ap.error(f"当前对齐器不支持 {sorted(unsupported)}，请明确配置 S7 策略")
    cfg=dict(input=str(inp),input_sha256=sha256(inp),model=str(model_path),device=args.device,
             min_margin_s=args.min_margin,limit=args.limit,boundary_policy='vad_word_union',
             force_alignment=args.force_alignment,
             extension_policy='same_source_proposal_requires_revalidation',
             model_configs={p.name:sha256(p) for p in sorted(model_path.glob('*.json'))},
             model_weights={p.name:dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
                            for p in sorted(model_path.glob('*.safetensors'))})
    if args.accept_boundary_failures:
        cfg['boundary_filter_policy']='record_only_user_requested'
    out.mkdir(parents=True,exist_ok=True)
    res,config=out/'results.jsonl',out/'run_config.json'
    latest={}
    if res.exists() and not args.restart:
        if not config.exists() or json.loads(config.read_text())!=cfg:
            ap.error('输入、模型或配置变化；请换目录或 --restart')
        for r in read_jsonl(res):
            validate_record(r);latest[r['audio_id']]=r
        if set(latest)-{r['audio_id'] for r in recs}: ap.error('断点结果不属于本次输入')
    retry_errors(res, latest, "s7")
    pending=[r for r in recs if r['audio_id'] not in latest]
    print(f'S1~S6 全通过 {len(recs)} 条；已完成 {len(latest)}，待处理 {len(pending)}',flush=True)
    t0=time.time()
    model=LazyAligner(model_path,args.device)
    config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    with res.open('w' if args.restart else 'a',encoding='utf-8') as f,tqdm(total=len(pending),unit='条') as bar:
        for task in build_tasks(pending,16):
            for rec,data,err in iter_task_audio(task):
                r=failed(rec,'decode_error',err) if err else process_one(rec,data,model,cfg)
                if args.accept_boundary_failures:
                    r=accept_boundary_failure(r)
                f.write(dump_line(r));f.flush();latest[rec['audio_id']]=r;bar.update(1)
    rows=[latest[r['audio_id']] for r in recs]
    write_jsonl(out/'passed.jsonl',(r for r in rows if r['s7_pass']))
    write_jsonl(out/'rejected.jsonl',(r for r in rows if not r['s7_pass']))
    write_jsonl(out/'review.jsonl',(r['s7_extension_proposal'] or r for r in rows if r['s7_review_required']))
    fields=['audio_id','speaker_id','s7_vad_head_margin_s','s7_vad_tail_margin_s',
            's7_word_head_margin_s','s7_word_tail_margin_s','s7_head_margin_s','s7_tail_margin_s','s7_pass','s7_reasons']
    if args.accept_boundary_failures:
        fields+=['s7_boundary_check_pass','s7_boundary_check_reasons','s7_user_override']
    with (out/'boundaries.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in rows: writer.writerow(dict(r,s7_reasons=';'.join(r['s7_reasons'])))
    summary=summarize(rows,cfg)
    summary["errors"] = sum(bool(r.get("s7_error")) for r in rows)
    summary['inference_device_this_run']=model.device
    if args.accept_boundary_failures:
        summary['boundary_check_passed']=sum(r['s7_boundary_check_pass'] for r in rows)
        summary['boundary_check_failed']=sum(not r['s7_boundary_check_pass'] for r in rows)
        summary['user_overridden']=sum(r['s7_user_override'] for r in rows)
    summary['alignment_executed']=sum(r.get('s7_alignment_executed',False) for r in rows)
    summary['elapsed_s_this_run']=round(time.time()-t0,2)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()

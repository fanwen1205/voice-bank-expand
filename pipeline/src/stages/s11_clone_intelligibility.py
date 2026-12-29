#!/usr/bin/env python3
"""S11：每音色 50 条克隆生成、独立 ASR 和汇总 WER/CER。

prepare/run 在基础环境运行，score 在已有 ASR 环境运行。
正式评测另按语种汇总 50 句的编辑计数，生成逐音色最终 ASR 判定。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.src.shared.eligibility import eligible
from pipeline.src.shared.checkpoints import source_fingerprint
from pipeline.src.stages.s11_contract import generation_records, qualified_voices, verify_generated
from pipeline.src.shared.common import (
    REFERENCE_MAX_SECONDS, REFERENCE_MIN_SECONDS, REFERENCE_TARGET_SECONDS,
    ROOT, ffmpeg_decode, read_jsonl, store_json, write_jsonl,
)
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages.s6_asr import LANGUAGES,normalize
from pipeline.src.stages.final_asr_gate import THRESHOLDS, publish as publish_final_asr
from pipeline.src.stages.reference_loudness import SEGMENT_MEAN_LOUDNESS, align_reference
from pipeline.src.stages.s9_text_dedup import quality_key
from pipeline.src.stages.s10_speaker_consistency import validate_record as validate_s9_record

HERE=Path(__file__).resolve()
ASR_PYTHON=Path(sys.executable)
BACKENDS={
    'qwen':dict(python=ROOT/'model/qwen3_tts/.venv/bin/python',script=ROOT/'model/qwen3_tts/scripts/batch_generate.py',
                model=ROOT/'model/Qwen3-TTS-12Hz-1.7B-Base'),
    'omni':dict(python=ROOT/'model/omnivoice/.venv/bin/python',script=ROOT/'model/omnivoice/scripts/batch_generate.py',
                model=ROOT/'model/OmniVoice')}


def evaluation_metric(language):
    return THRESHOLDS.get(language, {}).get('metric', LANGUAGES[language][1])


def backend_for(language):
    if language in ('en','es','pt','ja','ko'):return 'qwen'
    if language in ('id','vi','th'):return 'omni'
    raise ValueError(f'未配置语言 {language}')


def validate_record(rec,diagnostic):
    validate_s9_record(rec,diagnostic)
    if diagnostic:
        if rec.get('s10_embedding_extracted') is not True or not isinstance(rec.get('s10_pass'),bool):
            raise ValueError('诊断须已完成 S10 embedding 提取，且保留真实通过标志')
    elif rec.get('s10_pass') is not True or rec.get('s10_consistency_pass') is not True:
        raise ValueError('正式 S11 只接受 S1~S10 全通过的候选')


def read_texts(path,count,default_language=None):
    path=Path(path)
    by={};seen_ids=set();seen_texts=set()
    if path.suffix.lower()=='.txt':
        language=default_language or path.stem.lower()
        if language not in LANGUAGES:
            raise ValueError(f'无法从 {path.name} 识别语种，请使用语种代码文件名（如 ja.txt）或 CSV 格式')
        lines=[s.strip() for s in path.read_text(encoding='utf-8').splitlines()
               if s.strip() and not s.lstrip().startswith('#')]
        for idx,text in enumerate(lines[:count],start=1):
            tid=f'{language}_{idx:02d}'
            key=(language,normalize(text,evaluation_metric(language)))
            if key in seen_texts:raise ValueError(f'测试文本重复：{text}')
            seen_texts.add(key)
            by.setdefault(language,[]).append(dict(language=language,text_id=tid,text=text))
        return by
    with open(path,newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            language=r['language'];text=r['text'].strip();tid=r['text_id']
            if language not in LANGUAGES or not text:raise ValueError('测试文本语言或内容无效')
            if not tid or any(not (c.isascii() and (c.isalnum() or c in '_-')) for c in tid):
                raise ValueError('text_id 只能使用 ASCII 字母、数字、下划线和短横线')
            key=(language,normalize(text,evaluation_metric(language)))
            if tid in seen_ids or key in seen_texts:raise ValueError('测试文本或 ID 重复')
            seen_ids.add(tid);seen_texts.add(key);by.setdefault(language,[]).append(r)
    return {lang:items[:count] for lang,items in by.items()}


def group_records(rows,diagnostic):
    groups={}
    for r in rows:
        if diagnostic:key=('diagnostic_candidate',r['audio_id'])
        elif r.get('s10_group'):key=('s10_group',json.dumps(r['s10_group'],ensure_ascii=False))
        else:raise ValueError('正式候选缺少已验证的 S10 分组')
        groups.setdefault(key,[]).append(r)
    return list(groups.items())


def read_reference_cut(rec):
    if rec.get('parquet_row') is not None:
        from pipeline.src.shared.common import build_tasks,iter_task_audio
        task=build_tasks([rec],1)[0];_,blob,err=next(iter_task_audio(task))
        if err:raise ValueError(err)
    else:blob=None
    pcm,err=ffmpeg_decode(rec['audio_path'],1,blob,out_sr=24000)
    if pcm is None:raise ValueError(err)
    a=round(rec['start_s']*24000);b=min(round(rec['end_s']*24000),len(pcm))
    return np.array(pcm[a:b,0],copy=True)


def fitting_clips(clips, gap, minimum, target, maximum):
    """Select complete clips near the target using exact feasible sample counts."""
    # Count one gap per clip during selection and subtract the final gap from the sum.
    lower, ideal, upper = (n + gap for n in (minimum, target, maximum))
    weights = [len(audio) + gap for _, _, audio in clips]
    mask = (1 << (upper + 1)) - 1
    reachable = [1] * (len(weights) + 1)
    for i in range(len(weights) - 1, -1, -1):
        tail = reachable[i + 1]
        reachable[i] = (tail | tail << weights[i]) & mask if weights[i] <= upper else tail
    possible = reachable[0]
    below = (possible & ((1 << (ideal + 1)) - 1)).bit_length() - 1
    above = possible >> ideal
    if above:
        nearest_above = ideal + (above & -above).bit_length() - 1
        remaining = below if below >= lower and ideal - below <= nearest_above - ideal else nearest_above
    else:
        remaining = below
    selected = []
    for i, weight in enumerate(weights):
        rest = remaining - weight
        if rest >= 0 and (reachable[i + 1] >> rest) & 1:
            selected.append(clips[i])
            remaining = rest
        if not remaining:
            break
    return selected


def build_reference(records, path, target_s=REFERENCE_TARGET_SECONDS, gap_s=.075, *,
                    minimum_s=REFERENCE_MIN_SECONDS, maximum_s=REFERENCE_MAX_SECONDS,
                    order_key=quality_key, read_cut=read_reference_cut,
                    loudness_target_lufs=SEGMENT_MEAN_LOUDNESS):
    rate = 24000
    gap_frames = round(gap_s * rate)
    minimum, target = math.ceil(minimum_s * rate), math.ceil(target_s * rate)
    maximum = None if maximum_s is None else math.floor(maximum_s * rate)
    if maximum is not None and not 0 < minimum <= target <= maximum:
        raise ValueError('参考音频须满足 0 < 最小时长 ≤ 目标时长 ≤ 最大时长')

    def decoded():
        for rec in sorted(records, key=order_key):
            text = (rec.get('s6_asr_text') if rec.get('s6_mode') == 'dual_asr'
                    or rec.get('reference_text_reliable') is False else rec.get('reference_text') or rec.get('s6_asr_text'))
            if not isinstance(text, str) or not text.strip():
                raise ValueError('参考片段没有可用文本')
            audio = read_cut(rec)
            if not audio.size or not np.isfinite(audio).all():
                raise ValueError('无效参考波形')
            yield rec, text.strip(), audio

    pending = decoded()
    clips = []
    frames, seconds = 0, 0.
    for clip in pending:
        gap = gap_frames if clips else 0
        frames += gap + len(clip[2])
        seconds += gap / rate
        seconds += len(clip[2]) / rate
        clips.append(clip)
        reached_target = frames >= target if maximum is not None else seconds >= target_s
        if reached_target:
            break
    if not clips:
        raise ValueError('没有参考片段')
    if maximum is not None and frames > maximum:
        prefix_frames = frames - len(clips[-1][2]) - (gap_frames if len(clips) > 1 else 0)
        if prefix_frames >= minimum:
            clips.pop()
        else:
            clips.extend(pending)
            clips = fitting_clips(clips, gap_frames, minimum, target, maximum)

    parts, texts, segments = [], [], []
    cursor = 0
    for rec, text, audio in clips:
        if parts:
            parts.append(np.zeros(gap_frames, dtype=np.float32))
            cursor += gap_frames
        stop = cursor + len(audio)
        segments.append(dict(audio_id=rec['audio_id'], text=text, source_start_s=rec['start_s'], source_end_s=rec['end_s'],
                             reference_start_s=cursor / rate, reference_end_s=stop / rate))
        parts.append(audio)
        texts.append(text)
        cursor = stop
    if not parts:
        return dict(reference_text='', duration_s=0., selected_segments=[], source_audio_ids=[],
                    reference_audio_path=None, reference_sha256=None)
    audio=np.concatenate(parts)
    pcm16=np.rint(audio*32768).clip(-32768,32767).astype('<i2')
    loudness = {}
    if loudness_target_lufs is None:
        for seg in segments:
            start = round(seg['reference_start_s'] * rate)
            stop = round(seg['reference_end_s'] * rate)
            seg['pcm16_sha256'] = hashlib.sha256(pcm16[start:stop].tobytes()).hexdigest()
    else:
        pcm16, segments, stats = align_reference(pcm16, segments, rate, loudness_target_lufs)
        loudness['reference_loudness'] = stats
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000);f.writeframes(pcm16.tobytes())
    return dict(reference_text=' '.join(texts),duration_s=len(audio)/rate,selected_segments=segments,
                source_audio_ids=[seg['audio_id'] for seg in segments],reference_audio_path=str(path),
                reference_sha256=sha256(path),**loudness)


def prepare(args):
    inp,text_path,out=Path(args.input).resolve(),Path(args.texts).resolve(),Path(args.out).resolve()
    if inp.parent==out:raise ValueError('输出须使用新阶段目录，不能覆盖上游输入')
    rows=list(read_jsonl(inp));ids=set()
    for r in rows:
        validate_record(r,args.diagnostic)
        if r['audio_id'] in ids:raise ValueError('重复输入 audio_id')
        ids.add(r['audio_id'])
    languages = {r["language"] for r in rows}
    language = args.language or (next(iter(languages)) if len(languages)==1 else text_path.stem)
    if language not in LANGUAGES or languages - {language}:
        raise ValueError("计划只允许同一语种的候选")
    if not args.diagnostic and args.count != 50:
        raise ValueError("正式 S11 固定 50 句，短测试请使用独立诊断目录")
    if (not math.isfinite(args.target_seconds) or not 0 < args.min_seconds <= args.target_seconds
            or (args.max_seconds is not None and (not math.isfinite(args.max_seconds)
                                                  or args.max_seconds < args.target_seconds))):
        raise ValueError("需满足 0 < REF 最短 ≤ 目标 ≤ 最长，最长可以为 none")
    texts=read_texts(text_path,args.count,language)
    if len(texts.get(language,[])) != args.count:
        raise ValueError("评测文本条数不符")
    for r in rows:
        if len(texts.get(r['language'],[]))!=args.count:
            raise ValueError(f"{r['language']} 需要 {args.count} 条不重复测试文本")
    if args.backend == "minimax":
        from pipeline.src.stages.s11_minimax import adapter
        adapters = {"minimax": adapter(language)}
    else:
        key = backend_for(language)
        local = BACKENDS[key]
        adapters = {key: dict(script=str(local["script"]), script_sha256=sha256(local["script"]),
                              model=str(local["model"]), model_config_sha256=sha256(local["model"]/"config.json"))}
    identity = dict(schema_version=2, language=language, backend=args.backend,
                    input=str(inp), input_sha256=sha256(inp), sources_stat_sha256=source_fingerprint(rows),
                    texts=str(text_path), texts_sha256=sha256(text_path), diagnostic=args.diagnostic,
                    count=args.count, max_error_rate=args.max_error_rate, seed=args.seed,
                    batch_size=args.batch_size, max_new_tokens=512, retries=2,
                    asr_model=str(Path(args.asr_model).resolve()), asr_batch_size=args.asr_batch_size,
                    voice_rejection_policy=None, reference_gap_s=.075, target_reference_s=args.target_seconds,
                    min_reference_duration_s=args.min_seconds, max_reference_duration_s=args.max_seconds,
                    reference_loudness_policy=SEGMENT_MEAN_LOUDNESS, generation_adapters=adapters)
    plan_path = out / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["config"] != identity:
            raise ValueError("输入、文本或生成参数变化，请使用新输出目录")
        for v in plan["voices"]:
            if sha256(v["reference_audio_path"]) != v["reference_sha256"]:
                raise ValueError("参考音频已变化，不能混用既有生成结果")
        print("现有计划与配置匹配，可续跑", flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    voices = []
    short_groups = []
    for key,group in group_records(rows,args.diagnostic):
        languages={r['language'] for r in group}
        if len(languages)!=1:raise ValueError('同一音色组语言不一致')
        language=next(iter(languages));backend='minimax' if args.backend=='minimax' else backend_for(language)
        vid=('diag_' if args.diagnostic else 'voice_')+hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        path = out/'references'/f'{vid}.wav'
        maximum = None if args.diagnostic else args.max_seconds
        reference=build_reference(group,path,target_s=args.target_seconds,minimum_s=args.min_seconds,maximum_s=maximum)
        if not args.diagnostic and reference['duration_s'] < args.min_seconds:
            short_groups.append(dict(group=key, duration_s=reference['duration_s'], candidate_ids=[r['audio_id'] for r in group]))
            if reference['reference_audio_path'] is not None:
                path.unlink()
            continue
        manifest=out/'manifests'/f'{vid}.csv';manifest.parent.mkdir(exist_ok=True)
        utterances=[]
        for item in texts[language]:
            utterances.append(dict(utt_id=vid+'_'+item['text_id'],voice_id=vid,speaker_id=group[0].get('speaker_id'),
                                   target_text=item['text'],language=language,ref_audio=reference['reference_audio_path'],
                                   ref_text=reference['reference_text']))
        with manifest.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(utterances[0]));writer.writeheader();writer.writerows(utterances)
        voices.append(dict(voice_id=vid,speaker_id=group[0].get('speaker_id'),language=language,backend=backend,
                           manifest=str(manifest),utterances=utterances,diagnostic=args.diagnostic,
                           upstream_pass=all(eligible(r,10) for r in group),
                           source_records=group,**reference))
    plan=dict(config=identity,voices=voices)
    write_jsonl(out/'unassembled.jsonl', short_groups)
    store_json(plan_path, plan)
    print(f'已准备 {len(voices)} 个音色，每音色 {args.count} 条，共 {len(voices)*args.count} 条',flush=True)


def text_score(target,hypothesis,language,max_error_rate=.05):
    from jiwer import process_words,process_characters
    metric=evaluation_metric(language)
    ref,hyp=normalize(target,metric),normalize(hypothesis,metric)
    if not ref:raise ValueError('目标文本规范化后为空')
    result=process_words(ref,hyp) if metric=='wer' else process_characters(ref,hyp)
    error_rate=float(result.wer if metric=='wer' else result.cer)
    return dict(metric=metric,error_rate=error_rate,intelligibility_pass=error_rate<=max_error_rate,
                target_normalized=ref,asr_normalized=hyp,hits=result.hits,substitutions=result.substitutions,
                deletions=result.deletions,insertions=result.insertions,
                reference_units=result.hits+result.substitutions+result.deletions)


def voice_statistics(clips,requested):
    scored=[r for r in clips if r['status']=='scored']
    passed=sum(r['intelligibility_pass'] for r in scored)
    units=sum(r['reference_units'] for r in scored)
    substitutions=sum(r['substitutions'] for r in scored)
    deletions=sum(r['deletions'] for r in scored)
    insertions=sum(r['insertions'] for r in scored)
    errors=substitutions+deletions+insertions
    return dict(requested=requested,scored=len(scored),passed_clips=passed,
                failed_intelligibility=len(scored)-passed,
                synthesis_failed=sum(r['status']=='synthesis_failed' for r in clips),
                asr_failed=sum(r['status']=='asr_failed' for r in clips),
                pass_rate=passed/requested if requested else None,
                scored_only_pass_rate=passed/len(scored) if scored else None,
                reference_units=units,substitutions=substitutions,deletions=deletions,
                insertions=insertions,total_errors=errors,
                corpus_error_rate=errors/units if units else None,
                evaluation_complete=len(clips)==requested and len(scored)==requested,
                voice_verdict=None,voice_rejection_policy=None)


def selected_voices(out, plan):
    if plan["config"].get("backend") == "minimax" and not plan["config"]["diagnostic"]:
        return qualified_voices(out, plan)
    return plan["voices"]


def score_version(out, cfg):
    from pipeline.src.stages import s6_asr
    model = Path(cfg.get("asr_model", ROOT/"model/Qwen3-ASR-1.7B"))
    identity = dict(plan=sha256(out/"plan.json"), script=sha256(HERE),
                    normalization=sha256(Path(s6_asr.__file__)), model=str(model),
                    configs={p.name: sha256(p) for p in sorted(model.glob("*.json"))},
                    weights={p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                             for p in sorted(model.glob("*.safetensors"))})
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def score_all(out, device):
    plan = json.loads((out/"plan.json").read_text(encoding="utf-8"))
    if plan["config"].get("diagnostic"):
        raise ValueError("正式评分不可使用诊断计划")
    selected = selected_voices(out, plan)
    cache = {}
    version = score_version(out, plan["config"])
    for voice in selected:
        score_voice(out, voice["voice_id"], voice=voice, cfg=plan["config"],
                    version=version, cache=cache, device=device)
    summary = collect(out)
    if summary["complete_voices"] != len(selected):
        raise ValueError("评分未完成，检查缺失或失败的句子后续跑 s11_score")


def score_voice(out, voice_id, *, voice=None, cfg=None, version=None, cache=None, device="cuda:0"):
    from pipeline.src.stages.s6_asr import QwenASR
    if voice is None:
        plan = json.loads((out/"plan.json").read_text(encoding="utf-8"))
        cfg = plan["config"]
        voice = next(v for v in selected_voices(out, plan) if v["voice_id"] == voice_id)
    version = version or score_version(out, cfg)
    cache = cache if cache is not None else {}
    check_mm = cfg.get("backend") == "minimax" and not cfg["diagnostic"]
    receipts = generation_records(out, voice) if check_mm else {}
    scored_dir=out/'scores'/voice_id;scored_dir.mkdir(parents=True,exist_ok=True)
    path=scored_dir/'results.jsonl'
    old={r['utt_id']:r for r in read_jsonl(path)} if path.exists() else {}
    results=[];pending=[];batch_size=cfg.get('asr_batch_size',1)
    for item in voice['utterances']:
        audio=out/'generated'/voice_id/(item['utt_id']+'.wav')
        record=dict(utt_id=item['utt_id'],voice_id=voice_id,target_text=item['target_text'],score_version=version,
                    language=voice['language'],audio_path=str(audio),diagnostic=voice['diagnostic'],
                    status='synthesis_failed',error=None,asr_text=None,error_rate=None,intelligibility_pass=False)
        if audio.is_file():
            audio_hash = verify_generated(out, voice, item, receipts) if check_mm else sha256(audio)
            prior = old.get(item["utt_id"], {})
            if (prior.get("status") == "scored" and prior.get("audio_sha256") == audio_hash
                    and prior.get("target_text") == item["target_text"] and prior.get("score_version") == version
                    and prior.get("voice_id") == voice_id and prior.get("language") == voice["language"]):
                results.append(prior)
                continue
            record['audio_sha256']=audio_hash
            try:
                pcm,err=ffmpeg_decode(audio,1,out_sr=16000)
                if pcm is None or not len(pcm):raise ValueError(err or 'empty generated audio')
                waveform=np.array(pcm[:,0],copy=True)
                record.update(status='asr_pending',duration_s=len(waveform)/16000)
                pending.append((record,waveform))
            except Exception as exc:
                record.update(status='asr_failed',error=str(exc)[:1500])
        else:record['error']='Expected synthesis WAV is missing; inspect generation log'
        results.append(record)
    if pending and "model" not in cache:
        model_path = Path(cfg.get("asr_model", ROOT/"model/Qwen3-ASR-1.7B"))
        cache["model"] = QwenASR(model_path, device, 1024, batch_size)
    model = cache.get("model")
    for start in range(0,len(pending),batch_size):
        batch=pending[start:start+batch_size]
        try:
            if len(batch)>1:
                predictions=model.transcribe_batch([wave for rec,wave in batch],
                                                   [LANGUAGES[voice['language']][0]]*len(batch))
            else:predictions=[model(batch[0][1],LANGUAGES[voice['language']][0])]
            errors=[None]*len(batch)
        except Exception as exc:
            predictions=[];errors=[]
            for record,waveform in batch:
                record['asr_batch_fallback_reason']=str(exc)[:500]
                try:
                    predictions.append(model(waveform,LANGUAGES[voice['language']][0]));errors.append(None)
                except Exception as single_error:
                    predictions.append(None);errors.append(str(single_error)[:1500])
        for (record,waveform),prediction,error in zip(batch,predictions,errors):
            try:
                if error:raise RuntimeError(error)
                transcript,detected_language=prediction
                record.update(status='scored',asr_text=transcript,asr_language=detected_language,
                              asr_batch_size=len(batch),**text_score(record['target_text'],transcript,
                                                                   voice['language'],cfg['max_error_rate']))
            except Exception as exc:
                record.update(status='asr_failed',error=str(exc)[:1500])
        write_jsonl(path,results)
        print(f'[ASR] {voice_id} {min(start+batch_size,len(pending))}/{len(pending)} pending clips scored',flush=True)
    write_jsonl(path,results)
    summary=voice_statistics(results,len(voice['utterances']))
    (scored_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def collect(out):
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'));voices=[];clips=[]
    version = score_version(out, plan["config"])
    check_mm = plan["config"].get("backend") == "minimax" and not plan["config"]["diagnostic"]
    for voice in selected_voices(out, plan):
        path=out/'scores'/voice['voice_id']/'results.jsonl'
        rows=list(read_jsonl(path)) if path.exists() else []
        expected={r['utt_id'] for r in voice['utterances']}
        if len({r['utt_id'] for r in rows})!=len(rows) or any(r['utt_id'] not in expected for r in rows):
            raise ValueError('评测结果含重复或不属于当前计划的 ID')
        if check_mm:
            items = {item["utt_id"]: item for item in voice["utterances"]}
            receipts = generation_records(out, voice)
            for row in rows:
                if row["status"] == "scored":
                    if row.get("score_version") != version:
                        raise ValueError("评分配置、模型或计划有变化，请重新执行 s11_score")
                    verify_generated(out, voice, items[row["utt_id"]], receipts, score=row)
        stats=voice_statistics(rows,len(expected))
        voices.append(dict(voice_id=voice['voice_id'],speaker_id=voice['speaker_id'],language=voice['language'],
                           diagnostic=voice['diagnostic'],upstream_pass=voice['upstream_pass'],
                           reference_audio_path=voice['reference_audio_path'],reference_text=voice['reference_text'],
                           source_audio_ids=voice['source_audio_ids'],s11_pass=False if voice['diagnostic'] else None,
                           **stats))
        clips+=rows
    write_jsonl(out/'voices_evaluated.jsonl',voices)
    write_jsonl(out/'clips_results.jsonl',clips)
    write_jsonl(out/'clips_passed.jsonl',(r for r in clips if r['status']=='scored' and r['intelligibility_pass']))
    write_jsonl(out/'clips_rejected.jsonl',(r for r in clips if r['status']!='scored' or not r['intelligibility_pass']))
    # These legacy ledgers carry raw evaluation outcomes. The REF-qualified decisions are published separately.
    write_jsonl(out/'passed.jsonl',[]);write_jsonl(out/'rejected.jsonl',[])
    fields=['voice_id','speaker_id','language','requested','scored','passed_clips','failed_intelligibility',
            'synthesis_failed','asr_failed','pass_rate','reference_units','substitutions','deletions',
            'insertions','total_errors','corpus_error_rate','evaluation_complete','diagnostic']
    with (out/'voice_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(voices)
    fields=['utt_id','voice_id','target_text','asr_text','status','metric','error_rate','intelligibility_pass','error']
    with (out/'clip_scores.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(clips)
    summary=dict(voices=len(voices),requested_clips=sum(v['requested'] for v in voices),
                 scored_clips=sum(v['scored'] for v in voices),passed_clips=sum(v['passed_clips'] for v in voices),
                 complete_voices=sum(v['evaluation_complete'] for v in voices),diagnostic=plan['config']['diagnostic'],
                 voice_rejection_policy=None,config=plan['config'])
    # 按语言分别累计原始编辑计数，避免平均各句/各音色错误率或混合 WER 与 CER。
    summary['by_language']={}
    summary['score_version']=version
    summary['plan_sha256']=sha256(out/'plan.json')
    for language in sorted({v['language'] for v in voices}):
        group=[r for r in clips if r['language']==language]
        requested=sum(v['requested'] for v in voices if v['language']==language)
        summary['by_language'][language]=dict(metric=evaluation_metric(language),
                                              **voice_statistics(group,requested))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if not summary['diagnostic'] and not check_mm:
        publish_final_asr(out)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def run(out,gpus,*,voice_ids=None,before_gpu_use=None,collect_at_end=True):
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'));cfg=plan['config']
    ids=[g.strip() for g in gpus.split(',') if g.strip()]
    if not ids or len(set(ids))!=len(ids) or any(not g.isdigit() for g in ids):raise ValueError('GPU 编号须为不重复的整数')
    (out/'logs').mkdir(exist_ok=True)
    voices = plan['voices']
    if voice_ids is not None:
        voices = [v for v in voices if v['voice_id'] in voice_ids]
        if len(voices) != len(voice_ids):
            raise ValueError('待评测音色与当前计划不符')
    remote = [voice for voice in voices if voice['backend'] == 'minimax']
    if remote:
        raise ValueError("MiniMax 计划必须通过 s11_minimax 显式授权，之后运行 score-all")
    def worker(gpu,voices):
        for voice in voices:
            vid=voice['voice_id']
            if sha256(voice['reference_audio_path'])!=voice['reference_sha256']:raise ValueError('参考音频哈希不匹配')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     TORCH_DISABLE_NATIVE_JIT='1',PYTHONUNBUFFERED='1')
            env.pop('MINIMAX_API_KEY',None)
            if voice['backend'] != 'minimax':
                backend=BACKENDS[voice['backend']]
                output=out/'generated'/vid;output.mkdir(parents=True,exist_ok=True)
                command=[str(backend['python']),'-u',str(backend['script']),'--manifest',voice['manifest'],
                         '--output-dir',str(output),'--batch-size',str(cfg['batch_size']),
                         '--seed',str(cfg['seed']),'--retries',str(cfg['retries'])]
                if voice['backend']=='qwen':command+=['--max-new-tokens',str(cfg['max_new_tokens'])]
                if before_gpu_use is not None:
                    before_gpu_use(gpu)
                print(f'[generate] GPU {gpu}: {vid}',flush=True)
                with (out/'logs'/f'{vid}_generate.log').open('a',encoding='utf-8') as log:
                    process=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                if process.returncode not in (0,2):raise RuntimeError(f'TTS 启动或运行失败：{vid}，请查日志')
            if before_gpu_use is not None:
                before_gpu_use(gpu)
            print(f'[score] GPU {gpu}: {vid}',flush=True)
            with (out/'logs'/f'{vid}_score.log').open('a',encoding='utf-8') as log:
                subprocess.run([str(ASR_PYTHON),'-u','-m','pipeline.src.stages.s11_clone_intelligibility','score','--out',str(out),'--voice-id',vid],
                               env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            print(f'[complete] {vid}',flush=True)
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        futures=[pool.submit(worker,gpu,voices[i::len(ids)]) for i,gpu in enumerate(ids)]
        for future in futures:future.result()
    if collect_at_end:
        collect(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='phase',required=True)
    p=sub.add_parser('prepare');p.add_argument('--input',required=True);p.add_argument('--out',required=True)
    p.add_argument('--texts',default=str(ROOT/'pipeline/resources/evaluation/s11_texts_en50.csv'))
    p.add_argument('--diagnostic',action='store_true');p.add_argument('--count',type=int,default=50)
    p.add_argument('--max-error-rate',type=float,default=.05);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--asr-batch-size',type=int,default=1)
    p.add_argument('--asr-model',default=str(ROOT/'model/Qwen3-ASR-1.7B'))
    p.add_argument('--language', choices=tuple(LANGUAGES))
    p.add_argument('--backend', choices=('minimax','legacy'), default='minimax')
    p.add_argument('--min-seconds', type=float, default=REFERENCE_MIN_SECONDS)
    p.add_argument('--target-seconds', type=float, default=REFERENCE_TARGET_SECONDS)
    p.add_argument('--max-seconds', type=lambda s: None if s.lower() in ('none','null') else float(s),
                   default=REFERENCE_MAX_SECONDS)
    p=sub.add_parser('run');p.add_argument('--out',required=True);p.add_argument('--gpus',default='1,2')
    p=sub.add_parser('score');p.add_argument('--out',required=True);p.add_argument('--voice-id',required=True)
    p=sub.add_parser('score-all');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0')
    p=sub.add_parser('collect');p.add_argument('--out',required=True)
    args=ap.parse_args()
    if args.phase=='prepare':
        if args.count<1 or args.batch_size<1 or args.asr_batch_size<1 or not np.isfinite(args.max_error_rate) or not 0<=args.max_error_rate<=1:
            ap.error('count/batch-size 须为正整数；错误率阈值须在 0~1')
        prepare(args)
    elif args.phase=='score-all':score_all(Path(args.out).resolve(),args.device)
    elif args.phase=='run':run(Path(args.out).resolve(),args.gpus)
    elif args.phase=='score':score_voice(Path(args.out).resolve(),args.voice_id)
    else:collect(Path(args.out).resolve())


if __name__=='__main__':main()

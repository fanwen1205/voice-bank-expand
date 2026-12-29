#!/usr/bin/env python3
"""S8 使用独立 ASR 和 VAD 有效人声区间。英语和西语按词/分钟，日语按拍/秒，均含端点。

正式输入须 S1~S7 全通过。--diagnostic 允许分析 S7 未通过的 S1~S6 合格候选，
但只输出诊断结果，绝不将其写入正式 passed.jsonl。
"""
import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from pipeline.src.shared.eligibility import accepted, eligible
from pipeline.src.shared.common import DEFAULT_JA_MORA_RANGE, DEFAULT_RUN, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages.s6_asr import normalize
from pipeline.src.stages.s7_boundaries import validate_record as validate_s6_record

DEFAULT_MIN_WPM = 120.0
DEFAULT_MAX_WPM = 250.0
WORD_RATE_LANGUAGES = ('en', 'es')
RATE_EPSILON = 1e-9
IPA_VOWELS = frozenset("aeiouyɑɒæɐɜɞəɚɝɘɵɛœɶɤɔʌøɨʉɪʏʊɯ")


def validate_record(rec, diagnostic=False):
    validate_s6_record(rec)
    if diagnostic:
        if not isinstance(rec.get('s7_pass'), bool):
            raise ValueError(f"{rec['audio_id']}: 诊断也须保留真实的 S7 判定，不能缺失 s7_pass")
    elif not accepted(rec, 7):
        raise ValueError(f"{rec['audio_id']}: 正式 S8 只接受 S1~S7 全通过的候选")


def speech_duration(rec):
    """对 VAD 区间求并集，排除停顿并防止重叠时间被重复计算。"""
    spans=[]
    for start,end in sorted(rec['vad_segments']):
        start=max(start,rec['start_s'])
        end=min(end,rec['end_s'])
        if end<=start:
            continue
        if spans and start<=spans[-1][1]:
            spans[-1]=(spans[-1][0],max(spans[-1][1],end))
        else:
            spans.append((start,end))
    seconds=sum(end-start for start,end in spans)
    if not math.isfinite(seconds) or seconds<=0:
        raise ValueError('有效人声时长须大于 0')
    return seconds,spans


def japanese_moras(text):
    import pyopenjtalk

    nodes = pyopenjtalk.run_frontend(unicodedata.normalize('NFKC', text))
    for node in nodes:
        if not node['mora_size'] and any(c.isalnum() for c in node['string']):
            raise ValueError(f"无法确定读音：{node['string']}")
    count = sum(node['mora_size'] for node in nodes)
    if not count:
        raise ValueError('日语转写没有可计数的拍')
    reading = ' '.join(node['pron'] for node in nodes if node['mora_size'])
    return count, reading


def spanish_syllables(text, frontend):
    """Count one nucleus per vowel phoneme token, including single-token diphthongs."""
    pronunciation = frontend.text_to_phonemes(unicodedata.normalize('NFKC', text))
    if re.search(r'\([\w-]+\)', pronunciation):
        raise ValueError('转写包含切换语种的读音')
    phones = re.split(r'[_\s]+', pronunciation)
    count = sum(not IPA_VOWELS.isdisjoint(phone) for phone in phones)
    if not count:
        raise ValueError('西语转写没有可计数的音节核')
    return count, pronunciation


def evaluate(rec,min_wpm,max_wpm,diagnostic=False,*,ja_mora_range=DEFAULT_JA_MORA_RANGE,audio_language=None,
             es_syllable_range=None, es_frontend=None):
    validate_record(rec,diagnostic)
    language=rec['language']
    out=dict(rec,s8_mode='diagnostic' if diagnostic else 'pipeline',
             s8_upstream_pass=eligible(rec, 7),
             s8_pass=False,s8_rate_pass=False,s8_reasons=[],s8_error=None,
             s8_speech_duration_s=None,s8_segment_duration_s=None,s8_merged_vad_segments=[])
    if language=='ja':
        lower,upper=ja_mora_range
        out.update(s8_min_mora_per_s=lower,s8_max_mora_per_s=upper,s8_rate_unit='mora_per_second',
                   s8_mora_count=None,s8_mora_per_s=None,s8_segment_mora_per_s=None,
                   s8_review_required=False,s8_rate_pass=None)
        if audio_language is not None:
            detected=audio_language['language']
            out.update(s8_audio_language=detected,s8_language_transcript_prefix=audio_language['transcript_prefix'])
            if 'whisper' in audio_language:
                out.update(s8_language_qwen=audio_language['qwen_language'],s8_language_whisper=audio_language['whisper'])
            if 'whisper_halves' in audio_language:
                out['s8_language_whisper_halves']=audio_language['whisper_halves']
            languages={value.strip() for value in detected.split(',') if value.strip()}
            if languages!={'Japanese'}:
                out['s8_reasons']=['foreign_language_audio' if languages else 'audio_language_unresolved']
                out['s8_review_required']=not languages and not diagnostic
                if diagnostic:out['s8_reasons'].append('diagnostic_only')
                return out
    else:
        lower,upper=min_wpm,max_wpm
        out.update(s8_min_wpm=lower,s8_max_wpm=upper,s8_rate_unit='words_per_minute',
                   s8_word_count=None,s8_wpm=None,s8_segment_wpm=None)
    if language not in WORD_RATE_LANGUAGES and language!='ja':
        out['s8_reasons']=['language_threshold_not_configured']
        return out
    use_syllables = language=='es' and es_syllable_range is not None
    if use_syllables:
        out.update(s8_wpm_pass=None, s8_syllable_rate_pass=None, s8_syllable_count=None,
                   s8_syllables_per_s=None, s8_review_required=False, s8_rate_pass=None)
    try:
        seconds,spans=speech_duration(rec)
        duration=rec['end_s']-rec['start_s']
        out.update(s8_text_source='s6_asr_text',s8_speech_duration_s=round(seconds,6),
                   s8_segment_duration_s=round(duration,6),s8_merged_vad_segments=spans)
        raw_text=rec.get('s6_asr_text')
        if not isinstance(raw_text,str) or not raw_text.strip():
            raise ValueError('缺少 S6 独立 ASR 文本')
        if language=='ja':
            count,text=japanese_moras(raw_text)
            rate=count/seconds
            out.update(s8_mora_count=count,s8_mora_per_s=rate,s8_segment_mora_per_s=count/duration)
        else:
            text=normalize(raw_text,'wer')
            count=len(text.split())
            if not count:
                raise ValueError('规范化 ASR 文本没有词')
            rate=count*60./seconds
            # VAD 时间戳经过浮点相减，恰好在端点的速率可能偏出几个浮点位。
            if lower-RATE_EPSILON <= rate <= upper+RATE_EPSILON:
                rate=min(upper,max(lower,rate))
            out.update(s8_word_count=count,s8_wpm=rate,s8_segment_wpm=count*60./duration)
        reasons=[]
        if rate<lower-RATE_EPSILON: reasons.append('too_slow')
        if rate>upper+RATE_EPSILON: reasons.append('too_fast')
        if use_syllables:
            out['s8_wpm_pass'] = not reasons
            syllables, pronunciation = spanish_syllables(raw_text, es_frontend)
            syllable_rate = syllables / seconds
            low, high = es_syllable_range
            within = low-RATE_EPSILON <= syllable_rate <= high+RATE_EPSILON
            out.update(s8_syllable_count=syllables, s8_syllables_per_s=syllable_rate,
                       s8_syllable_rate_pass=within, s8_pronunciation=pronunciation)
            if not within:
                reasons.append('syllables_too_slow' if syllable_rate<low else 'syllables_too_fast')
        rate_pass=not reasons
        out.update(s8_text_normalized=text,s8_rate_pass=rate_pass,s8_reasons=reasons,
                   s8_pass=rate_pass and out['s8_upstream_pass'] and not diagnostic)
    except (ValueError,ArithmeticError) as exc:
        out['s8_reasons']=['rate_calculation_error']
        out['s8_error']=str(exc)[:500]
        if language=='ja' or use_syllables:
            out['s8_review_required']=not diagnostic
    # 语速单项是否通过与整个流程是否合格是两个字段，诊断不修改 S7。
    if diagnostic:
        out['s8_reasons'].append('diagnostic_only')
        if not out['s8_upstream_pass']:
            out['s8_reasons'].append('upstream_s7_not_passed')
    return out


def summarize(rows,cfg):
    groups=defaultdict(list)
    for r in rows:
        groups[f"{r['dataset']}|{r['language']}"].append(r)
    by={}
    for key,group in sorted(groups.items()):
        metric='mora_per_s' if group[0]['language']=='ja' else 'wpm'
        values=[r['s8_'+metric] for r in group if r.get('s8_'+metric) is not None]
        by[key]=dict(total=len(group),rate_passed=sum(r['s8_rate_pass'] is True for r in group),
                     pipeline_passed=sum(r['s8_pass'] for r in group),
                     diagnostic_count=sum(r['s8_mode']=='diagnostic' for r in group),
                     reasons=dict(Counter(reason for r in group for reason in r['s8_reasons'])))
        by[key]['min_'+metric]=min(values,default=None)
        by[key]['max_'+metric]=max(values,default=None)
        if any('s8_audio_language' in r for r in group):
            by[key]['foreign_audio_languages']=dict(Counter(r['s8_audio_language'] for r in group
                if 'foreign_language_audio' in r['s8_reasons']))
    review=sum(bool(r.get('s8_review_required')) for r in rows)
    return dict(total=len(rows),passed=sum(r['s8_pass'] for r in rows),
                review_required=review,
                rejected=sum(not r['s8_pass'] and r['s8_mode']=='pipeline' for r in rows)-review,
                diagnostic_count=sum(r['s8_mode']=='diagnostic' for r in rows),
                rate_passed=sum(r['s8_rate_pass'] is True for r in rows),
                rate_not_passed=sum(r['s8_rate_pass'] is False for r in rows),
                rate_unmeasured=sum(r['s8_rate_pass'] is None for r in rows),
                by_dataset_language=by,config=cfg)


def compare_previous(rows, directory, input_hash):
    config = json.loads((directory/'run_config.json').read_text())
    if config['input_sha256'] != input_hash or config.get('diagnostic') or config.get('limit') is not None:
        raise ValueError('对比基线与当前 S07 输入不一致，或基线不是整批正式结果')
    old = {}
    results = directory/'results.jsonl'
    for record in read_jsonl(results):
        key = record['audio_id']
        if key in old or not isinstance(record['s8_pass'], bool):
            raise ValueError(f'旧版 S08 判定缺失或编号重复：{key}')
        old[key] = record['s8_pass']
    if old.keys() != {row['audio_id'] for row in rows}:
        raise ValueError('两次 S08 的音频编号集合不一致')
    for row in rows:
        row['s8_previous_pass'] = old[row['audio_id']]
    return dict(original_passed=sum(old.values()), newly_passed=sum(
        row['s8_pass'] and not row['s8_previous_pass'] for row in rows), no_longer_passed=sum(
        row['s8_previous_pass'] and not row['s8_pass'] for row in rows),
        comparison_directory=str(directory.resolve()), comparison_results_sha256=sha256(results))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default=str(DEFAULT_RUN/'s7_boundaries/passed.jsonl'))
    ap.add_argument('--out',default=None)
    ap.add_argument('--min-wpm',type=float,help='每有效人声分钟最少词数，英语默认 120，西语按批次指定')
    ap.add_argument('--max-wpm',type=float,help='每有效人声分钟最多词数，英语默认 250，西语按批次指定')
    ap.add_argument('--es-syllables-per-second', type=float, nargs=2, metavar=('MIN', 'MAX'),
                    help='西语音节/有效人声秒的闭区间，与词速同时筛选')
    ap.add_argument('--compare-with', type=Path, help='同一输入的旧版 S08 结果目录，逐条比较通过情况')
    ap.add_argument('--min-mora-per-s',type=float,default=DEFAULT_JA_MORA_RANGE[0])
    ap.add_argument('--max-mora-per-s',type=float,default=DEFAULT_JA_MORA_RANGE[1])
    ap.add_argument('--ja-audio-languages',type=Path,help='同一输入清单的无语种提示音频语种结果，外语直接筛除')
    ap.add_argument('--diagnostic',action='store_true')
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's8_speech_rate' + ('_diagnostic' if args.diagnostic else '')))
    except ValueError as error:
        ap.error(str(error))
    ja_range=(args.min_mora_per_s,args.max_mora_per_s)
    min_wpm=DEFAULT_MIN_WPM if args.min_wpm is None else args.min_wpm
    max_wpm=DEFAULT_MAX_WPM if args.max_wpm is None else args.max_wpm
    ranges=[(min_wpm,max_wpm),ja_range]
    if args.es_syllables_per_second:
        ranges.append(args.es_syllables_per_second)
    if any(not (0<low<=high and math.isfinite(high)) for low,high in ranges) or (args.limit is not None and args.limit<1):
        ap.error('语速上下限须为有限数并满足 0 < 最低 <= 最高，limit 须为正整数')
    inp=Path(args.input).resolve()
    out=Path(args.out or DEFAULT_RUN/('s8_speech_rate_diagnostic' if args.diagnostic else 's8_speech_rate')).resolve()
    if inp in [out/n for n in ('results.jsonl','passed.jsonl','rejected.jsonl','review.jsonl','diagnostic.jsonl')]:
        ap.error('输出不能覆盖输入')
    # 纯计算步骤每次重算；模式不能在同一目录中混用。
    config=out/'run_config.json'
    if config.exists() and json.loads(config.read_text()).get('diagnostic') != args.diagnostic:
        ap.error('正式/诊断模式须使用不同的输出目录')
    input_hash=sha256(inp)
    if args.compare_with and (args.compare_with.resolve()==out or args.limit or args.diagnostic):
        ap.error('整批对比须使用独立输出目录和完整的正式输入')
    es_frontend=None
    if args.es_syllables_per_second and inp.stat().st_size:
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        es_frontend=EspeakWrapper()
        es_frontend.set_voice('es')
    evidence=None
    if args.ja_audio_languages is None:
        args.ja_audio_languages=next((out/name for name in ('audio_languages_verified.json','audio_languages.json')
                                      if (out/name).is_file()),None)
    if args.ja_audio_languages:
        evidence=json.loads(args.ja_audio_languages.read_text())
        if evidence.get('input_sha256')!=input_hash or 'language_prompt' not in evidence or evidence['language_prompt'] is not None:
            ap.error('音频语种证据须针对同一输入清单，并使用自动语种识别')
    rows=[];seen=set();checked=set()
    for rec in read_jsonl(inp):
        validate_record(rec,args.diagnostic)
        if rec['language']=='es' and (args.min_wpm is None or args.max_wpm is None):
            ap.error('西语批次请用 --min-wpm 和 --max-wpm 指定语速范围')
        if rec['audio_id'] in seen: ap.error(f"重复 audio_id：{rec['audio_id']}")
        seen.add(rec['audio_id'])
        prediction=None
        if evidence is not None and rec['language']=='ja':
            if rec['audio_id'] not in evidence['entries']:ap.error(f"缺少语种识别结果：{rec['audio_id']}")
            prediction=evidence['entries'][rec['audio_id']]
            checked.add(rec['audio_id'])
        rows.append(evaluate(rec,min_wpm,max_wpm,args.diagnostic,ja_mora_range=ja_range,audio_language=prediction,
                             es_syllable_range=args.es_syllables_per_second,es_frontend=es_frontend))
        if args.limit is not None and len(rows)>=args.limit:break
    languages=sorted({r['language'] for r in rows})
    cfg=dict(input=str(inp),input_sha256=input_hash,diagnostic=args.diagnostic,limit=args.limit,
             language=languages[0] if len(languages)==1 else languages,
             text_source='s6_asr_text',denominator='union_of_vad_speech_intervals')
    methods={}
    defaults=True
    word_languages=[language for language in languages if language in WORD_RATE_LANGUAGES]
    if word_languages or not languages:
        cfg.update(min_wpm=min_wpm,max_wpm=max_wpm)
        defaults='es' not in languages and (min_wpm,max_wpm)==(DEFAULT_MIN_WPM,DEFAULT_MAX_WPM)
        for language in word_languages or ['en']:
            methods[language]='s6_nfkc_lowercase_wer_normalization_then_whitespace_words'
    if 'ja' in languages:
        cfg.update(min_mora_per_s=ja_range[0],max_mora_per_s=ja_range[1],
                   japanese_frontend={p:version(p) for p in ('pyopenjtalk-plus','SudachiPy','SudachiDict-core')})
        defaults=defaults and ja_range==DEFAULT_JA_MORA_RANGE
        methods['ja']='nfkc_openjtalk_njd_mora_size'
    if es_frontend:
        if languages!=['es']:
            ap.error('西语音节筛选须使用全西语输入')
        cfg.update(min_syllables_per_second=args.es_syllables_per_second[0],
                   max_syllables_per_second=args.es_syllables_per_second[1], inclusive_bounds=True,
                   syllable_counting='vowel-bearing espeak IPA tokens, one count per token',
                   spanish_frontend=dict(voice='es', espeak_ng='.'.join(map(str,es_frontend.version)),
                                         phonemizer=version('phonemizer'),data_path=str(es_frontend.data_path)))
    if evidence is not None:
        if args.limit is None and checked!=evidence['entries'].keys():
            ap.error('音频语种结果与本次日语候选不一致')
        cfg['audio_language_check']=dict(model=evidence['model'],input_sha256=sha256(args.ja_audio_languages),
                                        evidence=str(args.ja_audio_languages.resolve()),language_prompt=None,
                                        target='Japanese',other_languages='reject',undetermined='review')
        if 'verification_model' in evidence:
            cfg['audio_language_check'].update(verification_model=evidence['verification_model'],
                                              verified_candidates=evidence['verified_candidates'])
    cfg.update(counting=next(iter(methods.values())) if len(methods)==1 else methods,
               threshold_status='configured_default' if defaults else 'command_line_override')
    comparison=compare_previous(rows,args.compare_with,input_hash) if args.compare_with else {}
    summary=summarize(rows,cfg)
    summary["errors"] = sum(bool(r.get("s8_error")) for r in rows)
    if comparison:
        summary.update(comparison)
    if es_frontend:
        summary.update(state='complete',review=summary['review_required'],
                       wpm_passed=sum(r['s8_wpm_pass'] is True for r in rows),
                       syllable_passed=sum(r['s8_syllable_rate_pass'] is True for r in rows),
                       min_wpm=min_wpm,max_wpm=max_wpm,min_syllables_per_second=args.es_syllables_per_second[0],
                       max_syllables_per_second=args.es_syllables_per_second[1])
    out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'results.jsonl',rows)
    write_jsonl(out/'passed.jsonl',(r for r in rows if r['s8_pass']))
    write_jsonl(out/'rejected.jsonl',(r for r in rows if not r['s8_pass'] and not r.get('s8_review_required') and r['s8_mode']=='pipeline'))
    if es_frontend or 'ja' in languages or (out/'review.jsonl').exists():
        write_jsonl(out/'review.jsonl',(r for r in rows if r.get('s8_review_required')))
    write_jsonl(out/'diagnostic.jsonl',(r for r in rows if r['s8_mode']=='diagnostic'))
    fields=['audio_id','speaker_id','s8_word_count','s8_speech_duration_s','s8_wpm',
            's8_segment_duration_s','s8_segment_wpm','s8_rate_pass','s7_pass','s8_pass','s8_mode','s8_reasons']
    if es_frontend:
        fields.extend(['s8_syllable_count','s8_syllables_per_s','s8_wpm_pass','s8_syllable_rate_pass',
                       's8_review_required','s8_error'])
    if comparison:
        fields.append('s8_previous_pass')
    if 'ja' in languages:
        if not word_languages:
            fields=[f for f in fields if f not in ('s8_word_count','s8_wpm','s8_segment_wpm')]
        fields += ['s8_rate_unit','s8_mora_count','s8_mora_per_s','s8_segment_mora_per_s',
                   's8_review_required','s8_error','s8_audio_language']
    with (out/'rates.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in rows:writer.writerow(dict(r,s8_reasons=';'.join(r['s8_reasons'])))
    config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    summary_tmp=out/'summary.json.tmp'
    summary_tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    summary_tmp.replace(out/'summary.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

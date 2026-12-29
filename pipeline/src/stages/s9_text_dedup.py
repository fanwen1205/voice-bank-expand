#!/usr/bin/env python3
"""S9 文本去重：同语言／同说话人组内保留更高质量的重复句子。

正式输入须 S1~S8 全通过；诊断模式只保留单项结果，不生成正式通过记录。
不做 G2P 或发音覆盖。近似去重默认相似度 >=0.90，较短序列至少 10 个单位。
"""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import chain
from pathlib import Path

try:
    from rapidfuzz.distance.Levenshtein import distance as native_edit_distance
except ImportError:
    native_edit_distance = None

from pipeline.src.shared.eligibility import accepted, eligible
from pipeline.src.shared.manifest import present, speaker_key
from pipeline.src.shared.common import DEFAULT_RUN, read_jsonl, write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages.s6_asr import LANGUAGES, normalize
from pipeline.src.stages.s8_speech_rate import validate_record as validate_s7_record


def validate_record(rec, diagnostic=False):
    validate_s7_record(rec, diagnostic)
    if diagnostic:
        if rec.get('s8_rate_pass') is not True or not isinstance(rec.get('s8_pass'),bool):
            raise ValueError(f"{rec['audio_id']}: 诊断也须通过 S8 语速单项并保留真实 s8_pass")
    elif not accepted(rec, 8):
        raise ValueError(f"{rec['audio_id']}: 正式 S9 只接受 S1~S8 全通过候选")
    if rec['language'] not in LANGUAGES:
        raise ValueError(f"{rec['audio_id']}: 未配置此语言的文本规范化")
    if not isinstance(rec.get('s6_asr_text'),str) or not rec['s6_asr_text'].strip():
        raise ValueError(f"{rec['audio_id']}: 缺少独立 ASR 文本")
    if not normalize(rec['s6_asr_text'],LANGUAGES[rec['language']][1]):
        raise ValueError(f"{rec['audio_id']}: 规范化文本为空")
    for field in ('s4_ovrl','s4_sig','s4_bak','s6_error_rate'):
        value=rec.get(field)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f"{rec['audio_id']}: 缺少有效质量指标 {field}")


def speaker_scope(rec, group_by="auto"):
    key = speaker_key(rec)
    # Source/cluster has no verified identity until S10. Defer dedup to its verified groups.
    if key and group_by not in ("source", "cluster"):
        field, value = key
        if group_by == "session":
            if rec.get("session_source") in (None, "file_inferred") or not present(rec.get("session_id")):
                raise ValueError("session 需要明确的 session_id 和 session_source")
            value = json.dumps([value, rec["session_id"]], ensure_ascii=False)
        return rec["language"], field, value
    return rec["language"], "candidate_local", rec["audio_id"]


def quality_key(rec):
    # 整体音质优先，其次人声、背景和识别一致性；ID 决定完全同分时的稳定顺序。
    return (-rec['s4_ovrl'],-rec['s4_sig'],-rec['s4_bak'],rec['s6_error_rate'],rec['audio_id'])


def edit_distance(a,b):
    if native_edit_distance is not None:
        return native_edit_distance(a,b)
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]


def similarity(a,b):
    return 1.-edit_distance(a,b)/max(len(a),len(b)) if a or b else 1.


def select_representatives(rows, threshold, min_near_units, *, text_field, order_key, anchors=(), group_by='auto'):
    """Compare within speaker/language groups, independent of upstream stage policy."""
    seen=set();texts={};units={};groups={}
    anchor_ids={r['audio_id'] for r in anchors}
    for rec in chain(anchors,rows):
        aid=rec['audio_id']
        if aid in seen: raise ValueError(f'重复 audio_id：{aid}')
        seen.add(aid)
        metric=LANGUAGES[rec['language']][1]
        texts[aid]=normalize(rec[text_field],metric)
        units[aid]=texts[aid].split() if metric=='wer' else list(texts[aid])
    for rec in anchors:
        groups.setdefault(speaker_scope(rec, group_by),[]).append(rec)
    decisions={}
    for rec in sorted(rows,key=order_key):
        aid=rec['audio_id'];group=speaker_scope(rec, group_by)
        keepers=groups.setdefault(group,[])
        matches=[]
        for keeper in keepers:
            kid=keeper['audio_id']
            if texts[aid]==texts[kid]:
                matches.append((1.,keeper,'exact_duplicate'))
                continue
            a,b=units[aid],units[kid]
            if min(len(a),len(b))<min_near_units or min(len(a),len(b))/max(len(a),len(b))<threshold:
                continue
            score=similarity(a,b)
            if score+1e-12>=threshold:
                matches.append((score,keeper,'near_duplicate'))
        duplicate_of=None;score=None;reason=None
        if matches:
            # 仅匹配实际保留的代表，不通过 A~B~C 的传递链删掉不相似的 C。
            # A duplicate of an already-published representative retains that reference.
            score,keeper,reason=min(matches,key=lambda m:(m[1]['audio_id'] not in anchor_ids,-m[0],order_key(m[1])))
            duplicate_of=keeper['audio_id']
        else:
            keepers.append(rec)
        unique=duplicate_of is None
        reasons=[] if unique else [reason]
        decisions[aid]=dict(rec,s9_unique=unique,s9_reasons=reasons,s9_error=None,
                            s9_duplicate_of=duplicate_of,s9_similarity=score,
                            s9_similarity_threshold=threshold,s9_min_near_units=min_near_units,
                            s9_text_normalized=texts[aid],s9_text_unit_count=len(units[aid]),
                            s9_similarity_unit='word' if LANGUAGES[rec['language']][1]=='wer' else 'character',
                            s9_group=dict(language=group[0],speaker_scope=group[1],speaker_key=group[2]))
    return [decisions[r['audio_id']] for r in rows]


def deduplicate(rows, threshold=.90, min_near_units=10, diagnostic=False, group_by='auto'):
    for rec in rows:
        validate_record(rec,diagnostic)
    decisions=select_representatives(rows,threshold,min_near_units,text_field='s6_asr_text',order_key=quality_key,group_by=group_by)
    for rec in decisions:
        upstream=eligible(rec, 8)
        rec.update(s9_mode='diagnostic' if diagnostic else 'pipeline',s9_upstream_pass=upstream,
                   s9_pass=rec['s9_unique'] and upstream and not diagnostic)
        if diagnostic:
            rec['s9_reasons'].append('diagnostic_only')
            if not upstream: rec['s9_reasons'].append('upstream_not_eligible')
    return decisions


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default=str(DEFAULT_RUN/'s8_speech_rate/passed.jsonl'))
    ap.add_argument('--out',default=None)
    ap.add_argument('--similarity-threshold',type=float,default=.90)
    ap.add_argument('--min-near-units',type=int,default=10)
    ap.add_argument('--group-by', choices=('auto','source','cluster','session','speaker'),default='auto')
    ap.add_argument('--diagnostic',action='store_true')
    args=ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's9_text_dedup' + ('_diagnostic' if args.diagnostic else '')))
    except ValueError as error:
        ap.error(str(error))
    if not math.isfinite(args.similarity_threshold) or not 0<args.similarity_threshold<=1 or args.min_near_units<1:
        ap.error('相似度须在 (0,1]，min-near-units 须为正整数')
    inp=Path(args.input).resolve()
    out=Path(args.out or DEFAULT_RUN/('s9_text_dedup_diagnostic' if args.diagnostic else 's9_text_dedup')).resolve()
    names=('results.jsonl','passed.jsonl','rejected.jsonl','diagnostic.jsonl','diagnostic_unique.jsonl','duplicates.jsonl')
    if inp in [out/n for n in names]: ap.error('输出不能覆盖输入')
    config=out/'run_config.json'
    if config.exists() and json.loads(config.read_text()).get('diagnostic')!=args.diagnostic:
        ap.error('正式与诊断模式须使用不同目录')
    rows=deduplicate(list(read_jsonl(inp)),args.similarity_threshold,args.min_near_units,args.diagnostic,args.group_by)
    cfg=dict(input=str(inp),input_sha256=sha256(inp),diagnostic=args.diagnostic,
             similarity_threshold=args.similarity_threshold,min_near_units=args.min_near_units,
             similarity='1 - levenshtein_distance / max_unit_length',
             grouping=args.group_by,
             quality_order=['s4_ovrl desc','s4_sig desc','s4_bak desc','s6_error_rate asc','audio_id asc'],
             selection='quality_sorted_greedy_against_retained_representatives',phonetic_coverage=False)
    publish(out, rows, cfg)


def publish(out, rows, cfg):
    config=out/'run_config.json'
    out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'results.jsonl',rows)
    write_jsonl(out/'passed.jsonl',(r for r in rows if r['s9_pass']))
    write_jsonl(out/'rejected.jsonl',(r for r in rows if not r['s9_pass'] and r['s9_mode']=='pipeline'))
    write_jsonl(out/'duplicates.jsonl',(r for r in rows if not r['s9_unique']))
    write_jsonl(out/'diagnostic.jsonl',(r for r in rows if r['s9_mode']=='diagnostic'))
    write_jsonl(out/'diagnostic_unique.jsonl',(r for r in rows if r['s9_mode']=='diagnostic' and r['s9_unique']))
    fields=['audio_id','speaker_id','s6_asr_text','s4_ovrl','s6_error_rate','s9_unique',
            's9_duplicate_of','s9_similarity','s9_pass','s9_mode','s9_reasons']
    with (out/'decisions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in rows:writer.writerow(dict(r,s9_reasons=';'.join(r['s9_reasons'])))
    summary=dict(total=len(rows),unique=sum(r['s9_unique'] for r in rows),
                 duplicates=sum(not r['s9_unique'] for r in rows),
                 passed=sum(r['s9_pass'] for r in rows),
                 rejected=sum(not r['s9_pass'] and r['s9_mode']=='pipeline' for r in rows),
                 diagnostic_count=sum(r['s9_mode']=='diagnostic' for r in rows),
                 speaker_language_groups=len({speaker_scope(r, cfg.get('grouping')) for r in rows}),
                 reasons=dict(Counter(reason for r in rows for reason in r['s9_reasons'])),config=cfg)
    config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

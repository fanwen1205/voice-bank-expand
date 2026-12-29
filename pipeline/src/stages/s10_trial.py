"""S10 全量试运行：官方身份标签校准、按说话人跨章节比较，不输出正式通过。

校准/验证按说话人分离；负对仅由核对过的官方不同 speaker_id 构建。
负对和一致性检查均使用同一预处理及所有跨窗口原始余弦的最小值。
"""
import argparse
import csv
import hashlib
import itertools
import json
import time
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.src.shared.common import ROOT,DEFAULT_RUN,read_jsonl,write_jsonl
from pipeline.src.stages.s10_calibrate_threshold import PAIR_FIELDS,PROTOCOL_ID,create_report
from pipeline.src.stages.s10_speaker_consistency import (
    WeSpeakerEmbedder,validate_record,extract_record,minimum_cross_cosine,
    compare_and_classify,file_hash)


def stable_key(value):
    return hashlib.sha256(('s10_trial_v1|'+str(value)).encode()).hexdigest()


def negative_pairs(records,speaker_ids,limit):
    """先均衡覆盖不同的说话人对，再增加各说话人对内的音频对。"""
    groups=defaultdict(list)
    for r in records:
        if r['speaker_id'] in speaker_ids:groups[r['speaker_id']].append(r['audio_id'])
    if limit < 1:
        return []
    groups = {key: sorted(ids, key=stable_key) for key, ids in groups.items()}
    # The first pass consumes one pair per speaker combination. No other
    # combinations can be reached after the limit, so avoid the full product.
    buckets = list(itertools.islice(itertools.combinations(sorted(groups, key=stable_key), 2), limit))
    selected = []
    depth = 0
    while buckets:
        pending = []
        for a, b in buckets:
            left, right = groups[a], groups[b]
            i, j = divmod(depth, len(right))
            selected.append((left[i], right[j]))
            if len(selected) == limit:
                return selected
            if depth + 1 < len(left) * len(right):
                pending.append((a, b))
        buckets = pending
        depth += 1
    return selected


def write_scores(path,pairs,by,vectors,model_hash,official_hash, *, source="LibriTTS official SPEAKERS.txt"):
    scores=[]
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=PAIR_FIELDS);writer.writeheader()
        for a,b in tqdm(pairs,desc=path.stem,unit='对'):
            if by[a]['speaker_id'] == by[b]['speaker_id']:
                raise ValueError("异人分数不能由同一说话人生成")
            score=minimum_cross_cosine(vectors[a],vectors[b]);scores.append(score)
            provenance=(f'{source} sha256={official_hash};'
                        f"different speaker_id: {by[a]['speaker_id']} vs {by[b]['speaker_id']}")
            writer.writerow(dict(audio_id_a=a,audio_id_b=b,confirmed_different=True,
                                 verification_source=provenance,raw_cosine=score,
                                 model_sha256=model_hash,protocol_id=PROTOCOL_ID))
    return scores


def distribution(values):
    return (dict(count=len(values),**{name:float(np.quantile(values,q))
            for name,q in [('min',0),('p01',.01),('p05',.05),('median',.5),
                           ('p95',.95),('p99',.99),('max',1)]}) if values else dict(count=0))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default=str(DEFAULT_RUN/'s9_text_dedup/passed.jsonl'))
    ap.add_argument('--out',default=str(DEFAULT_RUN/'s10_consistency_trial'))
    ap.add_argument('--model',default=str(ROOT/'model/wespeaker_simamresnet100_ft'))
    ap.add_argument('--speakers',default=str(ROOT/'data/english/LibriTTS/SPEAKERS.txt'))
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--negative-pairs',type=int,default=20000)
    args=ap.parse_args()
    if args.negative_pairs<10000:ap.error('校准负对至少10000')
    inp,out,model_dir,official=map(lambda p:Path(p).resolve(),
                                 (args.input,args.out,args.model,args.speakers))
    if inp.is_relative_to(out):ap.error('试运行输出不能包含上游输入')
    t0=time.time();rows=list(read_jsonl(inp));by={r['audio_id']:r for r in rows}
    if not rows or len(by)!=len(rows):raise ValueError('输入为空或包含重复ID')
    official_ids=set()
    for line in official.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith(';'):
            official_ids.add(line.split('|')[0].strip())
    for r in rows:
        validate_record(r)
        sid=r['speaker_id'].removeprefix('libritts_')
        if (r['dataset']!='LibriTTS' or sid not in official_ids
                or Path(r['audio_path']).resolve().parent.parent.name!=sid):
            raise ValueError('候选身份不能由本地官方LibriTTS标注核对')
    speaker_ids=sorted({r['speaker_id'] for r in rows},key=stable_key)
    if len(speaker_ids)<10:raise ValueError('试运行按身份划分需要至少10名说话人')
    cut=int(len(speaker_ids)*.8);cal_ids=set(speaker_ids[:cut]);val_ids=set(speaker_ids[cut:])
    model_hash=file_hash(model_dir/'avg_model.pt');official_hash=file_hash(official)
    cfg=dict(input=str(inp),input_sha256=file_hash(inp),mode='trial',device=args.device,
             model=str(model_dir),model_sha256=model_hash,
             model_config_sha256=file_hash(model_dir/'config.yaml'),protocol_id=PROTOCOL_ID,
             grouping='language + official speaker_id, cross chapter verification',
             score_definition='minimum raw cosine over every cross-window pair',
             speakers_file=str(official),speakers_sha256=official_hash,
             split='deterministic identity-disjoint 80/20 using s10_trial_v1 SHA256',
             calibration_speakers=sorted(cal_ids),validation_speakers=sorted(val_ids),
             negative_pair_limit=args.negative_pairs,max_empirical_calibration_far=.001,
             singleton_policy='review, not voice rejection',formal_passed=False)
    out.mkdir(parents=True,exist_ok=True);config=out/'run_config.json'
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError('输入、权重或配置已变化，请使用新试运行目录')
    config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    checkpoint=out/'extracted.jsonl'
    cached={r['audio_id']:r for r in read_jsonl(checkpoint)} if checkpoint.exists() else {}
    if set(cached)-set(by):raise ValueError('断点包含本次输入之外的ID')
    extracted=[];vectors={};model=None
    with checkpoint.open('a',encoding='utf-8') as f:
        for r in tqdm(rows,desc='embedding',unit='条'):
            aid=r['audio_id'];old=cached.get(aid)
            if old is not None and old.get('s10_embedding_extracted'):
                if any(old[k]!=v for k,v in r.items()):raise ValueError('断点上游字段变化')
                vec=np.load(old['s10_window_embeddings_path'],allow_pickle=False)
                if vec.shape!=(old['s10_window_count'],256) or not np.isfinite(vec).all():
                    raise ValueError('断点embedding无效')
                result=old
            else:
                if model is None:model=WeSpeakerEmbedder(model_dir,args.device)
                result,vec=extract_record(r,None,model,out,True)
                f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            extracted.append(result)
            if vec is not None:vectors[aid]=vec
    print(f'提取完成 {len(vectors)}/{len(rows)}，开始官方身份负对校准',flush=True)
    valid=[r for r in extracted if r['audio_id'] in vectors]
    calibration_pairs=negative_pairs(valid,cal_ids,args.negative_pairs)
    validation_pairs=negative_pairs(valid,val_ids,args.negative_pairs)
    if len(calibration_pairs)<10000:raise ValueError('提取成功的身份分离校准负对不足10000')
    cal_path=out/'calibration_pairs.csv';val_path=out/'validation_pairs.csv'
    cal_scores=write_scores(cal_path,calibration_pairs,by,vectors,model_hash,official_hash)
    report=create_report(cal_path,model_hash)
    report.update(mode='trial',score_definition=cfg['score_definition'],
                  label_source='LibriTTS official speaker_id; not manual listening labels',
                  speakers_sha256=official_hash,calibration_speakers=sorted(cal_ids),
                  excluded_validation_speakers=sorted(val_ids))
    (out/'calibration_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    threshold=report['threshold']
    val_scores=write_scores(val_path,validation_pairs,by,vectors,model_hash,official_hash)
    classified,pairs,groups=compare_and_classify(extracted,vectors,threshold,True,
                                               group_by='speaker',include_cross_group=False)
    for r in classified:
        status=('error' if r['s10_error'] else 'consistent' if r['s10_consistency_pass'] is True
                else 'inconsistent' if r['s10_consistency_pass'] is False else 'review')
        r.update(s10_mode='trial',s10_trial_status=status,s10_trial_pass=status=='consistent',s10_pass=False)
    for name,records in [('results',classified),('trial_passed',[r for r in classified if r['s10_trial_pass']]),
                         ('trial_rejected',[r for r in classified if r['s10_trial_status']=='inconsistent']),
                         ('review',[r for r in classified if r['s10_trial_status']=='review']),
                         ('errors',[r for r in classified if r['s10_trial_status']=='error']),
                         ('passed',[]),('rejected',[]),('similarities',pairs)]:
        write_jsonl(out/(name+'.jsonl'),records)
    (out/'groups.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2)+'\n')
    fields=['audio_id','speaker_id','s10_window_count','s10_internal_min_cosine',
            's10_trial_status','s10_trial_pass','s10_consistency_pass','s10_pass','s10_reasons']
    with (out/'decisions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in classified:writer.writerow(dict(r,s10_reasons=';'.join(r['s10_reasons'])))
    positive=[p['raw_cosine'] for p in pairs if p['relation']=='same_group_window_min']
    internal=[p['raw_cosine'] for p in pairs if p['relation']=='within_candidate']
    def accepts(scores):return sum(s>=threshold for s in scores)
    stats=dict(total=len(rows),embeddings_extracted=len(vectors),
               embedding_windows=sum(len(v) for v in vectors.values()),
               trial_status_counts=dict(Counter(r['s10_trial_status'] for r in classified)),
               formal_passed=0,formal_rejected=0,group_count=len(groups),
               consistent_groups=sum(g['status']=='verified_multi_candidate' for g in groups),
               singleton_groups=sum(len(g['member_ids'])==1 for g in groups),
               threshold=threshold,calibration=dict(speakers=len(cal_ids),pairs=len(cal_scores),
                   false_accepts=accepts(cal_scores),empirical_far=accepts(cal_scores)/len(cal_scores),
                   distribution=distribution(cal_scores)),
               validation=dict(speakers=len(val_ids),pairs=len(val_scores),
                   false_accepts=accepts(val_scores),empirical_far=accepts(val_scores)/len(val_scores)
                   if val_scores else None,distribution=distribution(val_scores)),
               same_speaker_candidate_pairs=dict(distribution=distribution(positive),
                   at_or_above_threshold=accepts(positive),rate=accepts(positive)/len(positive) if positive else None),
               within_candidate_pairs=dict(distribution=distribution(internal),
                   at_or_above_threshold=accepts(internal)),
               elapsed_s=round(time.time()-t0,2),inference_device=model.device if model else 'cached',
               note='Exploratory trial only. FAR is sample empirical; official IDs provide labels. '
                    'Singletons are review. No formal candidates forwarded to S11.',config=cfg)
    (out/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()

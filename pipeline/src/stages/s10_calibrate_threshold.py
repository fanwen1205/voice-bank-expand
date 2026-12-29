#!/usr/bin/env python3
"""S10 阈值校准接口；只有明确提供的确认异人对才会参与，不自动生成标签。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

PROTOCOL_ID='simam100_ft_pcm32768_fbank80_hamming_cmn_vad_balanced3to6_l2_rawcos_v1'
PAIR_FIELDS=['audio_id_a','audio_id_b','confirmed_different','verification_source',
             'raw_cosine','model_sha256','protocol_id']


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def compute_threshold(scores,max_far=.001):
    if not math.isfinite(max_far) or not 0<=max_far<=.001:
        raise ValueError('本 pipeline 的目标 FAR 须在 [0, 0.001] 内')
    scores=[float(s) for s in scores]
    if len(scores)<10000:raise ValueError('至少需要 10,000 对已确认异人音频')
    if any(not math.isfinite(s) or not -1<=s<=1 for s in scores):
        raise ValueError('必须使用 [-1,1] 的原始余弦分数')
    allowed=math.floor(len(scores)*max_far)
    # 通过条件是 >=threshold；需越过第 allowed+1 个分数，正确处理并列分数。
    boundary=sorted(scores,reverse=True)[allowed]
    threshold=math.nextafter(boundary,math.inf)
    if threshold>1:raise ValueError('无法在有效余弦阈值内达到目标 FAR；请核查模型与异人对')
    accepted=sum(s>=threshold for s in scores)
    return dict(threshold=threshold,negative_pairs=len(scores),false_accepts=accepted,
                empirical_far=accepted/len(scores),max_far=max_far,comparison='raw_cosine >= threshold')


def read_scores(path,model_sha256,protocol_id=PROTOCOL_ID):
    scores=[];seen=set()
    with open(path,newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not set(PAIR_FIELDS).issubset(reader.fieldnames or []):raise ValueError('异人对 CSV 缺少必要列')
        for r in reader:
            a,b=r['audio_id_a'].strip(),r['audio_id_b'].strip()
            if not a or not b or a==b:raise ValueError('异人对必须包含两个不同音频 ID')
            key=tuple(sorted((a,b)))
            if key in seen:raise ValueError('存在重复或反向重复的音频对')
            seen.add(key)
            if r['confirmed_different'].strip().lower() not in ('true','1') or not r['verification_source'].strip():
                raise ValueError('每一对都须明确确认不同说话人，并记录依据')
            if r['model_sha256']!=model_sha256 or r['protocol_id']!=protocol_id:
                raise ValueError('校准模型或预处理协议不匹配')
            scores.append(float(r['raw_cosine']))
    return scores


def create_report(pairs,model_sha256,max_far=.001):
    pairs=Path(pairs).resolve()
    result=compute_threshold(read_scores(pairs,model_sha256),max_far)
    return dict(result,model_sha256=model_sha256,protocol_id=PROTOCOL_ID,
                verified_different_speakers=True,source_pairs=str(pairs),source_pairs_sha256=file_hash(pairs),
                scope='empirical calibration sample only; not a population FAR guarantee')


def load_report(path,model_sha256):
    report=json.loads(Path(path).read_text())
    if report.get('model_sha256')!=model_sha256 or report.get('protocol_id')!=PROTOCOL_ID:
        raise ValueError('校准报告不适用于当前权重或特征协议')
    source=Path(report['source_pairs'])
    if not source.is_file():
        source = Path(path).parent / source.name
    if file_hash(source)!=report['source_pairs_sha256']:raise ValueError('校准分数文件已变化')
    actual=create_report(source,model_sha256,report['max_far'])
    for key in ('threshold','negative_pairs','false_accepts','empirical_far'):
        if actual[key]!=report.get(key):raise ValueError(f'校准报告复算不一致：{key}')
    return actual


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs',required=True,help='确认异人对的原始余弦分数 CSV')
    ap.add_argument('--model-sha256',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--max-far',type=float,default=.001,help='校准样本允许的异人过线比例，取 0 时须零对过线')
    args=ap.parse_args()
    if Path(args.pairs).resolve()==Path(args.out).resolve():ap.error('报告不能覆盖输入 CSV')
    report=create_report(args.pairs,args.model_sha256,args.max_far)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

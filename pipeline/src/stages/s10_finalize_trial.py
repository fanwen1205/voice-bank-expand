"""按用户采用试运行结果的指令生成正式S10记录，复用并核验既有特征。"""
import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.src.shared.common import ROOT,DEFAULT_RUN,read_jsonl,write_jsonl
from pipeline.src.stages.s10_calibrate_threshold import file_hash,load_report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trial',default=str(DEFAULT_RUN/'s10_consistency_trial'))
    ap.add_argument('--out',default=str(DEFAULT_RUN/'s10_consistency'))
    args=ap.parse_args();trial,out=Path(args.trial).resolve(),Path(args.out).resolve()
    if out==trial or out.parent!=trial.parent:ap.error('正式与试运行须为同数据集的不同阶段目录')
    verification=json.loads((trial/'verification.json').read_text())
    for relative,digest in verification['sha256'].items():
        if file_hash(ROOT/relative)!=digest:raise ValueError(f'试运行文件变化：{relative}')
    cfg=json.loads((trial/'run_config.json').read_text())
    model_hash=file_hash(Path(cfg['model'])/'avg_model.pt')
    if model_hash!=cfg['model_sha256']:raise ValueError('模型权重变化')
    calibration=load_report(trial/'calibration_report.json',model_hash)
    identity=dict(input=cfg['input'],input_sha256=cfg['input_sha256'],
                  source_trial=str(trial),source_trial_results_sha256=file_hash(trial/'results.jsonl'),
                  source_trial_verification_sha256=file_hash(trial/'verification.json'),
                  model=cfg['model'],model_sha256=model_hash,protocol_id=cfg['protocol_id'],
                  threshold=calibration['threshold'],grouping=cfg['grouping'],mode='pipeline',
                  promotion_policy='accept existing validated trial decisions; singleton review',
                  user_instruction='可以继续')
    if (out/'verification.json').exists():
        if json.loads((out/'run_config.json').read_text())!=identity:raise ValueError('正式结果已有不同配置')
        for relative,digest in json.loads((out/'verification.json').read_text())['sha256'].items():
            if file_hash(ROOT/relative)!=digest:raise ValueError('既有正式结果变化')
        print('正式S10结果已存在且哈希一致');return
    if out.exists() and any(out.iterdir()):raise ValueError('输出目录已有未完成产物，请先核查')
    out.mkdir(parents=True,exist_ok=True);(out/'embeddings').mkdir()
    rows=[]
    for old in read_jsonl(trial/'results.jsonl'):
        if old.get('s10_trial_status') not in ('consistent','inconsistent','review'):
            raise ValueError('有运行错误的试运行不可直接采用')
        if not all(old.get(f's{i}_pass') is True for i in range(1,10)):
            raise ValueError('候选上游未全部通过')
        row=dict(old);status=row.pop('s10_trial_status');row.pop('s10_trial_pass')
        row.update(s10_mode='pipeline',s10_pass=status=='consistent',
                   s10_reasons=[s for s in old['s10_reasons'] if s!='diagnostic_only'],
                   s10_review_required=status=='review',s10_source_trial_status=status,
                   s10_promoted_from_trial=True,s10_source_trial=str(trial))
        for field in ('s10_window_embeddings_path','s10_embedding_path'):
            source=Path(row[field]);dest=out/'embeddings'/source.name
            shutil.copy2(source,dest)
            if file_hash(source)!=file_hash(dest):raise ValueError('特征复制校验失败')
            row[field]=str(dest)
        rows.append(row)
    passed=[r for r in rows if r['s10_pass']]
    review=[r for r in rows if r['s10_review_required']]
    rejected=[r for r in rows if not r['s10_pass'] and not r['s10_review_required']]
    for name,records in [('results',rows),('passed',passed),('rejected',rejected),('review',review)]:
        write_jsonl(out/(name+'.jsonl'),records)
    for name in ('groups.json','similarities.jsonl','calibration_pairs.csv','validation_pairs.csv'):
        shutil.copy2(trial/name,out/name)
    report=json.loads((trial/'calibration_report.json').read_text())
    report.update(source_pairs=str(out/'calibration_pairs.csv'),mode='accepted_trial_calibration',
                  source_trial_report_sha256=file_hash(trial/'calibration_report.json'))
    (out/'calibration_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    load_report(out/'calibration_report.json',model_hash)
    fields=['audio_id','speaker_id','s10_pass','s10_review_required','s10_consistency_pass',
            's10_internal_min_cosine','s10_reasons']
    with (out/'decisions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in rows:writer.writerow(dict(r,s10_reasons=';'.join(r['s10_reasons'])))
    for source_name,target_name in [('consistent','passed'),('inconsistent','rejected'),('review','review')]:
        source=trial/'listening_examples'/source_name;dest=out/'listening_examples'/target_name
        dest.mkdir(parents=True)
        for p in source.glob('*.wav'):
            name=p.name.replace('试判一致','音色一致')
            shutil.copy2(p,dest/name)
    summary=dict(total=len(rows),passed=len(passed),rejected=len(rejected),review_required=len(review),
                 passed_speakers=len({r['speaker_id'] for r in passed}),threshold=calibration['threshold'],
                 reasons=dict(Counter(s for r in rejected+review for s in r['s10_reasons'])),
                 embedding_reused=True,grouping=cfg['grouping'],config=identity)
    (out/'run_config.json').write_text(json.dumps(identity,ensure_ascii=False,indent=2)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    assert len(rows)==len({r['audio_id'] for r in rows})==len(passed)+len(rejected)+len(review)
    assert all(r['s10_consistency_pass'] is True for r in passed)
    files=[p for p in out.rglob('*') if p.is_file()]
    files+=[Path(__file__).resolve(),trial/'verification.json',Path(identity['input'])]
    audit=dict(verified_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
               total=len(rows),passed=len(passed),rejected=len(rejected),review_required=len(review),
               checks=dict(source_trial_hashes_match=True,model_and_calibration_revalidated=True,
                           copied_embeddings_byte_identical=True,partition_complete=True,
                           upstream_s1_to_s9_and_s7_override_preserved=True,
                           source_trial_unchanged=True),
               sha256={str(p.relative_to(ROOT)):file_hash(p) for p in sorted(files)})
    (out/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

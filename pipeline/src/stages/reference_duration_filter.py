"""按已组装参考WAV的实际时长筛选音色组，保留历史评测和音频原件。"""
import argparse
from collections import Counter
import csv
import json
import math
import wave
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.src.shared.common import DEFAULT_RUN,read_jsonl,write_jsonl
from pipeline.src.stages.s4_dnsmos import sha256


def filter_references(stage,out,min_seconds=None,max_seconds=None):
    stage,out=Path(stage).resolve(),Path(out).resolve()
    if out==stage or stage.is_relative_to(out):raise ValueError('时长筛选须使用独立目录')
    plan=json.loads((stage/'plan.json').read_text(encoding='utf-8'))
    policy=plan['config']
    min_seconds=policy.get('min_reference_duration_s',60.) if min_seconds is None else min_seconds
    max_seconds=policy.get('max_reference_duration_s') if max_seconds is None else max_seconds
    if (not math.isfinite(min_seconds) or min_seconds<=0
            or (max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds < min_seconds))):
        raise ValueError('参考时长范围无效')
    evaluations=stage/'voices_evaluated.jsonl'
    evaluated={r['voice_id']:r for r in read_jsonl(evaluations)} if evaluations.exists() else {}
    rows=[];source_rows=[]
    for v in plan['voices']:
        with wave.open(v['reference_audio_path'],'rb') as w:
            duration=w.getnframes()/w.getframerate()
            if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(24000,1,2):
                raise ValueError('参考音频格式变化')
        if sha256(v['reference_audio_path'])!=v['reference_sha256']:raise ValueError('参考音频变化')
        short=duration<min_seconds
        long=max_seconds is not None and duration>max_seconds
        passed=not (short or long)
        reasons=(['reference_shorter_than_minimum'] if short else
                 ['reference_longer_than_maximum'] if long else [])
        rows.append(dict(voice_id=v['voice_id'],speaker_id=v['speaker_id'],language=v['language'],
                         gender=v['source_records'][0].get('gender','unknown'),
                         reference_audio_path=v['reference_audio_path'],reference_sha256=v['reference_sha256'],
                         source_audio_ids=v['source_audio_ids'],reference_duration_s=duration,
                         min_reference_duration_s=min_seconds,duration_pass=passed,
                         status='retained' if passed else 'rejected_long_reference' if long else 'rejected_short_reference',
                         reasons=reasons,
                         evaluation=None if policy.get('backend')=='minimax' else evaluated.get(v['voice_id']),voice_verdict=None))
        if passed:source_rows.extend(r for r in v['source_records'] if r['audio_id'] in v['source_audio_ids'])
    if len(rows)!=len({r['voice_id'] for r in rows}):raise ValueError('重复音色ID')
    kept=[r for r in rows if r['duration_pass']];removed=[r for r in rows if not r['duration_pass']]
    ids={r['voice_id'] for r in kept}
    clip_path=stage/'clips_results.jsonl'
    clips=[r for r in read_jsonl(clip_path) if r['voice_id'] in ids] if clip_path.exists() else []
    units=sum(r['reference_units'] for r in clips if r['status']=='scored')
    errors=sum(r['substitutions']+r['deletions']+r['insertions'] for r in clips if r['status']=='scored')
    out.mkdir(parents=True,exist_ok=True)
    for name,records in [('results',rows),('passed',kept),('rejected',removed),
                         ('retained_source_candidates',source_rows),('selected_clips_results',clips),
                         ('selected_evaluations',[r['evaluation'] for r in kept if r['evaluation'] is not None])]:
        write_jsonl(out/(name+'.jsonl'),records)
    fields=['voice_id','speaker_id','gender','reference_duration_s','min_reference_duration_s','duration_pass','status']
    with (out/'voices.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    config=dict(source_stage=str(stage),plan_sha256=sha256(stage/'plan.json'),
                evaluations_sha256=sha256(evaluations) if evaluations.exists() else None,min_reference_duration_s=min_seconds,
                metric='assembled WAV sample count / sample rate, including existing inter-clip gaps',
                passed_sha256=sha256(out/'passed.jsonl'),
                wer_voice_verdict='report_only; no additional WER rejection')
    config['max_reference_duration_s']=max_seconds
    summary=dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                 total=len(rows),passed=len(kept),rejected=len(removed),pass_rate=len(kept)/len(rows) if rows else None,
                 unit='voice_group',retained_source_candidates=len(source_rows),
                 selected_evaluation_clips=len(clips),selected_reference_words=units,
                 selected_word_errors=errors,selected_corpus_wer=errors/units if units else None,
                 historical_evaluated_voices=len(evaluated),historical_evaluated_clips=sum(e['requested'] for e in evaluated.values()),
                 config=config)
    if max_seconds is not None:
        summary.update(max_seconds=max_seconds,
                       rejection_counts=dict(Counter(r['reasons'][0] for r in removed)))
    (out/'run_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    audit=dict(checks=dict(all_reference_hashes_match_plan=True,unique_voice_ids=True,
                          partition_complete=len(rows)==len(kept)+len(removed),
                          no_source_audio_or_evaluations_modified=True),
               sha256={str(p.resolve()):sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='verification.json'})
    (out/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',type=Path,default=DEFAULT_RUN/'s11_clone')
    ap.add_argument('--out',type=Path,default=DEFAULT_RUN/'s10_reference_duration')
    ap.add_argument('--min-seconds',type=float)
    ap.add_argument('--max-seconds',type=float)
    args=ap.parse_args();print(json.dumps(filter_references(args.stage,args.out,args.min_seconds,args.max_seconds),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Export complete 50-sentence voice WER reports and unchanged listening WAVs."""
import argparse
import csv
import hashlib
import json
import shutil
import wave
from pathlib import Path

from pipeline.src.shared.common import read_jsonl
from pipeline.src.stages.s4_dnsmos import sha256


def export_report(stage):
    stage = Path(stage).resolve()
    plan = json.loads((stage/'plan.json').read_text())
    voices = list(read_jsonl(stage/'voices_evaluated.jsonl'))
    clips = list(read_jsonl(stage/'clips_results.jsonl'))
    by_voice = {v['voice_id']:v for v in voices}
    by_clip = {c['utt_id']:c for c in clips}
    if (plan['config']['count'] != 50 or plan['config'].get('voice_rejection_policy') is not None
            or len(by_voice) != len(voices)
            or len(by_clip) != len(clips) or len(clips) != len(voices)*50
            or {v['voice_id'] for v in plan['voices']} != set(by_voice)):
        raise ValueError('A complete, unique 50-sentence evaluation is required')
    minimum = plan['config'].get('min_reference_duration_s', 60)
    maximum = plan['config'].get('max_reference_duration_s')
    rows, examples = [], []
    root = stage/'listening_examples'
    for voice in plan['voices']:
        vid = voice['voice_id']
        stats = by_voice[vid]
        expected = {r['utt_id'] for r in voice['utterances']}
        actual = [c for c in clips if c['voice_id'] == vid]
        if ({c['utt_id'] for c in actual} != expected or len(actual) != 50
                or any(c['status'] != 'scored' or c['metric'] != 'wer' for c in actual)
                or not stats['evaluation_complete'] or stats['scored'] != 50
                or stats.get('s11_pass') is not None or stats.get('voice_verdict') is not None):
            raise ValueError(f'{vid}: incomplete evaluation or unexpected voice verdict')
        words = sum(c['reference_units'] for c in actual)
        errors = sum(c['substitutions']+c['deletions']+c['insertions'] for c in actual)
        if words <= 0 or words != stats['reference_units'] or errors != stats['total_errors']:
            raise ValueError(f'{vid}: aggregate edit counts disagree')
        wer = errors/words
        if abs(wer-stats['corpus_error_rate']) > 1e-12:
            raise ValueError(f'{vid}: WER disagrees with edit counts')
        with wave.open(voice['reference_audio_path'], 'rb') as audio:
            duration = audio.getnframes()/audio.getframerate()
            if (duration < minimum or (maximum is not None and duration > maximum)
                    or (audio.getframerate(),audio.getnchannels(),audio.getsampwidth()) != (24000,1,2)):
                raise ValueError(f'{vid}: reference format or duration does not match the plan')
        if sha256(voice['reference_audio_path']) != voice['reference_sha256']:
            raise ValueError(f'{vid}: reference changed')
        # The same first test sentence is used for every voice, without selecting by WER.
        example = by_clip[voice['utterances'][0]['utt_id']]
        text_id = example['utt_id'].removeprefix(vid+'_')
        target = root/'per_voice'/f"{voice['speaker_id']}_{vid}_wer{wer*100:.4f}pct__{text_id}.wav"
        examples.append((example, target))
        rows.append(dict(voice_id=vid,speaker_id=voice['speaker_id'],
                         gender=voice['source_records'][0].get('gender','unknown'),
                         reference_duration_s=duration,evaluated_utterances=50,
                         total_errors=errors,reference_words=words,wer_percent=wer*100,
                         listening_audio_path=str(target),reference_audio_path=voice['reference_audio_path']))
    for bucket, passing in (('wer_le_5pct', True), ('wer_gt_5pct', False)):
        pool = sorted((c for c in clips if (c['error_rate'] <= .05) == passing),
                      key=lambda c:hashlib.sha256(('42|'+c['utt_id']).encode()).digest())
        chosen, seen = [], set()
        for c in pool:
            if c['voice_id'] not in seen:
                chosen.append(c);seen.add(c['voice_id'])
            if len(chosen) == 10:break
        chosen_ids = {c['utt_id'] for c in chosen}
        for c in pool:
            if len(chosen) == 10:break
            if c['utt_id'] not in chosen_ids:
                chosen.append(c);chosen_ids.add(c['utt_id'])
        (root/bucket).mkdir(parents=True,exist_ok=True)
        examples.extend((c,root/bucket/f"{i:02d}_{c['utt_id']}_wer{c['error_rate']*100:.2f}pct.wav")
                        for i,c in enumerate(chosen,1))
    for clip, destination in examples:
        source = Path(clip['audio_path'])
        if sha256(source) != clip['audio_sha256']:
            raise ValueError(f"Generated audio changed: {clip['utt_id']}")
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
    rows.sort(key=lambda r:(r['wer_percent'],r['speaker_id']))
    with (stage/'voice_wer.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['voice_id','speaker_id','gender','reference_duration_s','evaluated_utterances','total_errors',
                'reference_words','wer_percent','listening_audio_path','reference_audio_path']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    words=sum(r['reference_words'] for r in rows);errors=sum(r['total_errors'] for r in rows)
    report=dict(voices=len(rows),scored_clips=len(clips),reference_words=words,word_errors=errors,
                corpus_wer=errors/words if words else None,corpus_wer_percent=errors/words*100 if words else None,
                evaluation_complete=True,voice_verdict_mode='report_only',
                voice_rejection_policy=None,voice_admissions=0,
                listening_examples={name:sum(1 for _ in (root/name).glob('*.wav'))
                                    for name in ('per_voice','wer_le_5pct','wer_gt_5pct')},
                source_sha256={name:sha256(stage/name) for name in
                               ('plan.json','voices_evaluated.jsonl','clips_results.jsonl')},
                listening_sha256={str(p.relative_to(stage)):sha256(p) for p in root.rglob('*.wav')})
    (stage/'wer_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,type=Path)
    args=ap.parse_args()
    report=export_report(args.stage)
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('sha256')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

"""S11: compare each generated sentence only to its own normalized REF centroid."""
import argparse
import csv
import json
import operator
import statistics
from pathlib import Path

from pipeline.src.shared.common import ROOT, read_jsonl, sha256, store_json, write_jsonl
from pipeline.src.stages.s11_contract import qualified_voices, generation_records, verify_generated

FIELDS = ('sim_mean', 'sim_std', 'sim_bottom5_mean', 'sim_gap', 'sim_min', 'sim_max')


def statistics50(values):
    if len(values) != 50 or any(type(x) not in (int, float) or not -1 <= x <= 1 for x in values):
        raise ValueError('Expected exactly 50 valid cosine scores')
    mean = statistics.fmean(values)
    tail = statistics.fmean(sorted(values)[:5])
    return dict(zip(FIELDS, (mean, statistics.pstdev(values), tail, mean-tail, min(values), max(values))))


def waveform(path):
    import torch
    import torchaudio
    x, rate = torchaudio.load(str(path))
    x = x.mean(0)
    if rate != 16000:
        x = torchaudio.functional.resample(x, rate, 16000)
    if len(x) < 1600 or not torch.isfinite(x).all() or x.abs().max() < 1e-6:
        raise ValueError(f'Invalid, short or silent audio: {path}')
    return x


def generated_vector(path, model):
    return model(waveform(path).numpy())


def reference(path, model, vad):
    import numpy as np
    from silero_vad import get_speech_timestamps
    from pipeline.src.shared.speaker import balanced_windows, unit_vector
    x = waveform(path)
    spans = get_speech_timestamps(x, vad, sampling_rate=16000, threshold=0.5)
    rec = dict(start_s=0, end_s=len(x)/16000,
               vad_segments=[(s['start']/16000, s['end']/16000) for s in spans])
    windows = balanced_windows(rec, x.numpy())
    return unit_vector(np.mean([model(w) for w, _ in windows], axis=0))


def score(stage, voice, scores, model, vad, history):
    import numpy as np
    vid = voice['voice_id']
    ref = Path(voice['reference_audio_path'])
    items = voice['utterances']
    if (Path(vid).name != vid or vid in ('', '..')
            or any(Path(u['utt_id']).name != u['utt_id'] or u.get('voice_id') != vid for u in items)):
        raise ValueError(f'{vid}: invalid utterance identity')
    if len(items) != 50 or len({u['utt_id'] for u in items}) != 50 or sha256(ref) != voice['reference_sha256']:
        raise ValueError(f'{vid}: invalid REF or utterance list')
    receipts = None if history else generation_records(stage, voice)
    center = reference(ref, model, vad)
    rows = []
    for item in items:
        uid = item['utt_id']
        path = stage/'generated'/vid/(uid+'.wav')
        row = scores.get(uid, {})
        if (row.get('voice_id') != vid or row.get('target_text') != item['target_text']
                or row.get('status') != 'scored' or row.get('language') != voice['language']):
            raise ValueError(f'{uid}: missing or mismatched ASR score')
        if history:
            if sha256(path) != row.get('audio_sha256'):
                raise ValueError(f'{uid}: historical waveform hash mismatch')
        else:
            verify_generated(stage, voice, item, receipts, score=row)
        sim = float(np.clip(np.dot(center, generated_vector(path, model)), -1, 1))
        rows.append(dict(voice_id=vid, utt_id=uid, audio_sha256=row['audio_sha256'],
                         reference_sha256=voice['reference_sha256'], sim=sim))
    return rows


def load_models(path, device):
    import torch
    from silero_vad import load_silero_vad
    from pipeline.src.shared.speaker import WeSpeakerEmbedder
    model = WeSpeakerEmbedder(path, device)
    torch.set_num_threads(2)
    return model, load_silero_vad()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=ROOT/'model/wespeaker_simamresnet100_ft')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--history-output', type=Path)
    parser.add_argument('--voice-ids', nargs='+')
    args = parser.parse_args()
    stage = args.stage.resolve()
    plan = json.loads((stage/'plan.json').read_text())
    history = args.history_output is not None
    out = args.history_output.resolve() if history else stage/'similarity'
    if history:
        if out.is_relative_to(stage) or out.exists():
            parser.error('Choose a new directory outside the historical S11 stage')
        voices = plan['voices']
        if args.voice_ids:
            index = {v['voice_id']: v for v in voices}
            voices = [index[k] for k in args.voice_ids]
    else:
        if args.voice_ids:
            parser.error('Subsets are for historical evaluation only')
        voices = qualified_voices(stage, plan)
    if len({v['voice_id'] for v in voices}) != len(voices):
        raise ValueError('Duplicate voice IDs')
    scores = {}
    selected = {v['voice_id'] for v in voices}
    for row in read_jsonl(stage/'clips_results.jsonl'):
        if row['voice_id'] not in selected:
            continue
        if row['utt_id'] in scores:
            raise ValueError('Duplicate ASR score')
        scores[row['utt_id']] = row
    out.mkdir(parents=True, exist_ok=not history)
    meta = dict(history=history, stage=str(stage), device=args.device, voices=len(voices),
                plan_sha256=sha256(stage/'plan.json'), asr_sha256=sha256(stage/'clips_results.jsonl'),
                model_sha256=sha256(args.model/'avg_model.pt'), complete=False)
    store_json(out/'summary.json', meta)
    if voices:
        model, vad = load_models(args.model, args.device)
    clips, summaries, errors = [], [], {}
    for v in voices:
        vid = v['voice_id']
        try:
            rows = score(stage, v, scores, model, vad, history)
            stats = statistics50([r['sim'] for r in rows])
        except Exception as exc:
            errors[vid] = str(exc)[:500]
            print(vid, 'pending', errors[vid], flush=True)
            continue
        clips.extend(rows)
        summaries.append(dict(voice_id=vid, **stats))
        print(vid, stats, flush=True)
    write_jsonl(out/'clips.jsonl', clips)
    with (out/'voices.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, ['voice_id', *FIELDS])
        writer.writeheader()
        writer.writerows(summaries)
    store_json(out/'summary.json', dict(meta, complete=not errors, pending=errors,
               scored_clips=len(clips), clips_sha256=sha256(out/'clips.jsonl'),
               voices_sha256=sha256(out/'voices.csv')))
    if errors:
        raise SystemExit('Incomplete SIM evaluation, inspect summary.json')


def passes_sim(stats, policy):
    return all(policy.get(key) is None or compare(stats[field], policy[key])
               for key, field, compare in (
                   ('min_sim_mean', 'sim_mean', operator.ge),
                   ('max_sim_std', 'sim_std', operator.le),
                   ('min_sim_bottom5_mean', 'sim_bottom5_mean', operator.ge)))


def verified_statistics(stage, expected, audio_hashes):
    """Recompute all formal decisions from REF-bound sentence scores."""
    folder = stage/'similarity'
    meta = json.loads((folder/'summary.json').read_text())
    if (meta['history'] or not meta['complete'] or meta['scored_clips'] != len(expected)
            or meta['plan_sha256'] != sha256(stage/'plan.json')
            or meta['asr_sha256'] != sha256(stage/'clips_results.jsonl')
            or meta['clips_sha256'] != sha256(folder/'clips.jsonl')
            or meta['voices_sha256'] != sha256(folder/'voices.csv')):
        raise ValueError('Incomplete or stale SIM results')
    by_voice, seen = {}, set()
    for row in read_jsonl(folder/'clips.jsonl'):
        uid = row['utt_id']
        if uid in seen or uid not in expected:
            raise ValueError(f'Duplicate or unknown SIM sentence: {uid}')
        seen.add(uid)
        voice = expected[uid][0]
        if (row['voice_id'] != voice['voice_id'] or row['reference_sha256'] != voice['reference_sha256']
                or row['audio_sha256'] != audio_hashes.get(uid)):
            raise ValueError(f'Mismatched SIM audio: {uid}')
        by_voice.setdefault(row['voice_id'], []).append(row['sim'])
    if seen != set(expected):
        raise ValueError('Missing SIM sentences')
    return {vid: statistics50(values) for vid, values in by_voice.items()}


if __name__ == '__main__':
    main()

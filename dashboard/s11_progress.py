"""Read the published S11 plan and per-voice ASR checkpoints for the private dashboard."""
import json
from functools import lru_cache

from pipeline.src.shared.common import WORK, local_project_path, read_jsonl
from .japanese_audio import workspace_file, workspace_path

COMMON_VOICE_RUN = WORK / "japanese/Common-Voice/27.0"
COMMON_VOICE_S11_DIRS = {"qwen": "s11_clone", "minimax": "s11_clone_minimax"}


def _cv_reference_run(run, settings):
    sub = settings.get("reference_run_directory")
    if sub is None:
        return run
    if sub not in ("reference-58-65", "reference-reuse", "reference-aligned"):
        raise ValueError("Unknown Common Voice reference run")
    return run / sub


def _cv_s11_dir(settings):
    return COMMON_VOICE_S11_DIRS[settings.get("s11_backend", "qwen")]


@lru_cache(maxsize=4)
def _plan(path, revision):
    plan = json.loads(path.read_text(encoding='utf-8'))
    targets = {voice['voice_id']:frozenset(item['utt_id'] for item in voice['utterances'])
               for voice in plan['voices']}
    return plan['config'], targets


def evaluation_plan(directory):
    path = directory/'plan.json'
    try:
        return _plan(path, path.stat().st_mtime_ns)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@lru_cache(maxsize=256)
def _checkpoint(path, revision, voice_id, targets):
    # A checkpoint can also contain unscored placeholders for later ASR batches.
    rows = {r['utt_id']:r for r in read_jsonl(path)
            if r['voice_id']==voice_id and r['utt_id'] in targets and r['status']=='scored'
            and isinstance(r.get('intelligibility_pass'),bool)}
    return tuple(rows.values())


def checkpoint_scores(directory, eligible):
    plan = evaluation_plan(directory)
    if plan is None:
        return {}
    by_voice = {}
    for voice_id, targets in plan[1].items():
        if voice_id not in eligible:
            continue
        path = directory/'scores'/voice_id/'results.jsonl'
        try:
            rows = _checkpoint(path, path.stat().st_mtime_ns, voice_id, targets)
        except FileNotFoundError:
            rows = ()
        by_voice[voice_id] = rows
    return by_voice


def checkpoint_outcomes(directory, eligible):
    groups = {'passed':[], 'rejected':[]}
    for rows in checkpoint_scores(directory, eligible).values():
        for row in rows:
            groups['passed' if row['intelligibility_pass'] else 'rejected'].append(row)
    return groups


def reference_manifest(directory, batch):
    japanese_batches = ('ja-50000h', 'common-voice-ja-27', 'duplexchat-ja', 'genshin-ja', 'genshin-ja-ovrl35', 'genshin-ja-ovrl30')
    name = 'reference_duration' if batch in japanese_batches else 's10_reference_duration'
    return directory.parent/name/'passed.jsonl'


@lru_cache(maxsize=4)
def _scored_sentences(path, revision):
    by_voice={}
    for row in read_jsonl(path):
        if row.get('status')=='scored' and isinstance(row.get('intelligibility_pass'),bool):
            by_voice.setdefault(row['voice_id'],{})[row['utt_id']]=row
    return by_voice


def scored_sentences(base, voice_id):
    """Open the published sentence results from the currently selected run."""
    try:
        config=json.loads((base/'active_screening.json').read_bytes())
        if 's11' not in config['stage_route']:
            return None, {}
        run=workspace_path(base/config['run_directory'],base)
        if base == COMMON_VOICE_RUN:
            run = _cv_reference_run(run, config)
            directory = run / _cv_s11_dir(config)
        elif (config.get('s11_backend')=='minimax' and
              (base == WORK/'japanese/ja_50000h' or
               (base in (WORK/'japanese/DuplexChat',WORK/'japanese/Genshin')
                and config.get('reference_run_directory')=='reference-aligned'))):
            directory = run / config.get('reference_run_directory','') / 's11_clone_minimax'
            if not (directory/'clips_results.jsonl').is_file():
                plan=evaluation_plan(directory)
                if not plan or voice_id not in plan[1]:
                    return None, {}
                return directory, {r['utt_id']:r for r in checkpoint_scores(directory,{voice_id}).get(voice_id,())}
        else:
            directory = run / 's11_clone' 
        path=workspace_file(directory/'clips_results.jsonl',base)
        stat=path.stat()
        rows=_scored_sentences(path,(stat.st_ino,stat.st_mtime_ns,stat.st_size))
        return directory, rows.get(voice_id,{})
    except FileNotFoundError:
        return None, {}


def sentence_audio(directory, row):
    if row is None:
        return None
    generated=directory/'generated'
    expected=generated/row['voice_id']/(row['utt_id']+'.wav')
    if local_project_path(row['audio_path'])!=expected:
        return None
    try:
        return workspace_file(expected,generated)
    except FileNotFoundError:
        return None

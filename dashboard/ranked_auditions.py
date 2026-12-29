"""Seek to S04 audition clips in descending calibrated DNSMOS score order."""
from bisect import bisect_left
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from threading import Lock
from typing import NamedTuple

import numpy as np

from .auditions import CACHE, audition_run, catalog, item_id, metrics, prepare_example, shard_filename
from .random_auditions import EmptyGroup, sample_url
from .snapshot import COMMON_VOICE_JA_ID, ROOT, quality_reason_label
from pipeline.src.shared.common import local_project_path


METRICS = ('ovrl', 'sig', 'bak')
INDEX_DTYPE = [('negative_score', '<f8'), ('offset', '<u8'), ('ordinal', '<u8')]
BUILD_LOCK = Lock()


class RankedOrder(NamedTuple):
    path: Path
    revision: tuple
    index: np.ndarray
    tag: str
    metric: str


def file_revision(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=16)
def ranked_index(path, revision, expected_count, cache_dir, metric='ovrl'):
    key = hashlib.sha256(f's04-v2|{path}|{revision}|{expected_count}|{metric}'.encode()).hexdigest()[:24]
    target = cache_dir / f'{metric}-order-{key}.npy'
    passed = path.stem == 'passed'
    with BUILD_LOCK:
        if not target.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            candidates = []
            count = offset = 0
            with path.open('rb') as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row.get('s4_pass') is not passed:
                            raise ValueError('S04 outcome file contains a different outcome')
                        score = row.get('s4_'+metric)
                        if type(score) in (int,float) and math.isfinite(score):
                            candidates.append((-score, item_id(row), offset, count))
                        count += 1
                    offset += len(line)
                if count != expected_count or file_revision(os.fstat(stream.fileno())) != revision:
                    raise ValueError('S04 outcome file changed while indexing')
            # The candidate ID provides stable ordering among identical stored scores.
            candidates.sort()
            table = np.fromiter(((score, start, ordinal) for score, _, start, ordinal in candidates),
                                dtype=INDEX_DTYPE, count=len(candidates))
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix='.ranking-', delete=False) as tmp:
                partial = Path(tmp.name)
            try:
                with partial.open('wb') as stream:
                    np.save(stream, table, allow_pickle=False)
                if file_revision(path.stat()) != revision:
                    raise ValueError('S04 outcome file replaced while indexing')
                os.replace(partial, target)
            finally:
                partial.unlink(missing_ok=True)
    return np.load(target, mmap_mode='r', allow_pickle=False)


def ranking(dataset, stage, tag='rejected', metric='ovrl'):
    if tag not in ('passed','rejected') or metric not in METRICS:
        return None
    if dataset['id'] != COMMON_VOICE_JA_ID and (tag,metric) != ('rejected','ovrl'):
        return None
    if (stage['id'] != 's4' or stage.get('status') != 'completed' or not stage.get(tag)
            or stage.get('source_rejected_including_review') or shard_filename(dataset['id'],stage)
            or dataset['id']=='yodas3-th'):
        return None
    directory = ROOT/'work'/dataset['work_directory']/stage['directory']
    path = directory/(tag+'.jsonl')
    if not path.is_file():
        return None
    revision = file_revision(path.stat())
    index = ranked_index(path, revision, stage[tag], CACHE/dataset['id']/'s4', metric)
    return RankedOrder(path, revision, index, tag, metric)


def stage_groups(dataset, stage, *, scores_only=False):
    if scores_only and (dataset['id'] != COMMON_VOICE_JA_ID or stage['id'] != 's4'):
        raise ValueError('Public score lists are available only for Japanese Common Voice S04')
    if stage['id'] != 's4':
        return catalog(dataset,stage)
    common_voice = dataset['id'] == COMMON_VOICE_JA_ID
    ranked = {}
    for tag in (('passed','rejected') if common_voice else ('rejected',)):
        order = ranking(dataset,stage,tag)
        if order is not None and len(order.index):
            ranked[tag] = dict(count=stage[tag],
                               ranking=dict(order='ovrl_desc',metric='ovrl',metrics=METRICS if common_voice else ('ovrl',),
                                            total=len(order.index)),
                               items=[ranked_sample(dataset,stage,order,scores_only=scores_only)])
    # Finished Common Voice groups are fully browsable by rank. Avoid decoding
    # additional seed WAVs that would immediately be replaced by their top rows.
    if scores_only:
        return {tag:ranked.get(tag,dict(count=stage.get(tag) or 0,items=[])) for tag in ('passed','rejected')}
    if set(ranked)=={'passed','rejected'} and not stage.get('review'):
        return ranked
    return {**catalog(dataset,stage), **ranked}


def local_clip(row, base):
    """Locate a scored interval in the reviewer's own copy using the official clip name."""
    path = local_project_path(row['audio_path']) if row.get('audio_path') else None
    filename = (row.get('extra') or {}).get('clip') or (path.name if path else '')
    if not isinstance(filename,str) or not re.fullmatch(r'common_voice_ja_[0-9]+\.mp3',filename):
        return None
    start, end = row.get('start_s'), row.get('end_s')
    if not all(type(x) in (float,int) and math.isfinite(x) for x in (start,end)) or not 0 <= start < end:
        return None
    clip = dict(filename=filename,start_s=start,end_s=end)
    if (path and path.name==filename and path.parent.parent==base/'source_audio'
            and re.fullmatch(r'[0-9]{4}',path.parent.name)):
        clip['shard'] = path.parent.name
    return clip


def ranked_sample(dataset, stage, order, *, rank=1, score=None, scores_only=False):
    if order is None:
        raise EmptyGroup
    path, revision, index, tag, metric = order
    position = rank-1 if score is None else bisect_left(index['negative_score'], -score)
    if not 0 <= position < len(index):
        raise EmptyGroup
    entry = index[position]
    with path.open('rb') as stream:
        if file_revision(os.fstat(stream.fileno())) != revision:
            raise ValueError('S04 ranking source changed')
        stream.seek(int(entry['offset']))
        row = json.loads(stream.readline())
    if row.get('s4_pass') is not (tag=='passed') or row.get('s4_'+metric) != -entry['negative_score']:
        raise ValueError('S04 ranking does not match its source record')
    base = ROOT/'work'/dataset['work_directory']
    if scores_only:
        if dataset['id']!=COMMON_VOICE_JA_ID or stage['id']!='s4':
            raise ValueError('Unexpected public score record')
        public_id = row.get('audio_id') or ''
        if not re.fullmatch(r'common_voice_ja_[0-9]+_s[0-9]+',public_id):
            public_id = f's4-{tag}-{int(entry["ordinal"])+1}'
        reasons = [quality_reason_label(reason,stage) for reason in row.get('s4_reasons') or []
                   if reason in ('low_ovrl','low_sig','low_bak')]
        item = dict(id=public_id,reasons=reasons,local_clip=local_clip(row,base))
        if item['local_clip'] is None:
            item['audio_unavailable_reason'] = '该记录缺少本地试听所需的文件名或起止时间。'
    else:
        item = prepare_example(base,stage,tag,row,None,dataset['id'])
    item.update(rank=position+1, total=len(index), metric=metric, score=row['s4_'+metric])
    for name in METRICS:
        value = row.get('s4_'+name)
        item[name] = value if type(value) in (int,float) and math.isfinite(value) else None
    if scores_only:
        item['metrics'] = metrics('s4',{'s4_'+name:item[name] for name in METRICS})
    elif not item.get('audio_unavailable_reason'):
        stamp = revision[3], revision[2]
        run = audition_run(dataset['id'],stage['id'])
        if run:
            stamp += (run,)
        item['audio'] = sample_url(dataset,stage,tag,stamp,int(entry['ordinal']),row)
    return item

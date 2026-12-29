"""Draw individual audition records from the entire recorded outcome of a stage."""
from array import array
from bisect import bisect_right
from collections import Counter, OrderedDict
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache, partial
import gzip
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import threading
from typing import Callable

from .auditions import (CACHE, audition_run, catalog, duplex_outcome, item_id, public_sample_id, outcome_shard, prepare_example, read_offset,
                        running_local_stage, running_results, shard_filename)
from .s11_progress import checkpoint_outcomes, reference_manifest
from .snapshot import ROOT, measured_release_policy, read
from pipeline.src.shared.common import read_jsonl


class EmptyGroup(Exception):
    pass


@dataclass
class Population:
    size: int
    revision: tuple
    record_at: Callable[[int],dict]


def stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=64)
def line_offsets(path, revision, exclude_review):
    offsets = array('Q')
    offset = 0
    with path.open('rb') as stream:
        for line in stream:
            if not line.isspace() and not (exclude_review and json.loads(line).get(exclude_review)):
                offsets.append(offset)
            offset += len(line)
    return offsets


@lru_cache(maxsize=8)
def evaluated_offsets(clips, references, revision):
    eligible = {row['voice_id'] for row in read_jsonl(references)}
    offsets = {'passed':array('Q'), 'rejected':array('Q')}
    offset = 0
    with clips.open('rb') as stream:
        for line in stream:
            if not line.isspace():
                row = json.loads(line)
                verdict = row.get('intelligibility_pass')
                if row.get('voice_id') in eligible and row['status']=='scored' and isinstance(verdict,bool):
                    offsets['passed' if verdict else 'rejected'].append(offset)
            offset += len(line)
    return offsets


@lru_cache(maxsize=8)
def shard_counts(directory, sid, filename, revision):
    shards = []
    cumulative = {tag:[] for tag in ('passed','rejected','review')}
    for stats in sorted(directory.glob('[0-9][0-9][0-9][0-9]/counts.json')):
        counts = read(stats)
        passed = counts.get(sid+'_pass',0)
        total = counts.get(sid+('_candidates' if sid=='s2' else '_input'),0)
        decisions = {'passed':passed, 'rejected':total-passed, 'review':0}
        if filename=='proposals.jsonl.gz':
            decisions={'passed':0,'rejected':0,'review':counts.get('review_proposals',0)}
        elif 'review' in counts:
            decisions.update(review=counts['review'],rejected=total-passed-counts['review'])
        elif sid=='s7' and total>passed:
            # Review and rejection are distinct dispositions; head/tail reason counts overlap.
            with gzip.open(stats.parent/filename,'rb') as stream:
                decisions = Counter(duplex_outcome(json.loads(line),sid) for line in stream)
        shards.append(stats.parent)
        for tag,ends in cumulative.items():
            ends.append((ends[-1] if ends else 0)+decisions[tag])
    return shards, cumulative


def read_shard(shards, ends, sid, filename, tag, index):
    shard_number = bisect_right(ends,index)
    remaining = index-(ends[shard_number-1] if shard_number else 0)
    shard = shards[shard_number]
    with gzip.open(shard/filename,'rb') as stream:
        for line in stream:
            row = json.loads(line)
            if (filename=='proposals.jsonl.gz' and row.get('s5_review_required')) or duplex_outcome(row,sid)==tag:
                if remaining==0:
                    return dict(row,_shard=shard.name)
                remaining -= 1
    raise ValueError('Committed shard counts disagree with its decisions')


@lru_cache(maxsize=32)
def sqlite_count(uri, stage, outcome, revision):
    with closing(sqlite3.connect(uri,uri=True)) as db:
        return db.execute('SELECT COUNT(*) FROM results WHERE stage=? AND outcome=?',
                          (stage,outcome)).fetchone()[0]


def read_sqlite(uri, stage, outcome, index):
    with closing(sqlite3.connect(uri,uri=True)) as db:
        row = db.execute('SELECT payload FROM results WHERE stage=? AND outcome=? '
                         'ORDER BY rowid LIMIT 1 OFFSET ?', (stage,outcome,index)).fetchone()
    return json.loads(row[0])


def running_population(directory, sid, tag):
    path, identity, offsets = running_results(directory,sid)
    entries = offsets[tag]
    return Population(len(entries),('running',identity),partial(read_offset,path,entries))


def population(dataset, stage, tag):
    sid = stage['id']
    batch = dataset['id']
    live = running_local_stage(batch,stage)
    if (tag not in ('passed','rejected','review') or stage.get('mode') == 'manifest'
            or stage.get('status') in ('skipped','pending','no_input')
            or (not live and sid!='s11' and not stage.get(tag)) or (sid=='s11' and (tag=='review' or not stage.get('total')))):
        raise EmptyGroup
    base = ROOT/'work'/dataset['work_directory']
    directory = base/stage['directory']
    if live:
        result = running_population(directory,sid,tag)
    elif (sid in ('s2','s3','s4') and (directory/'source_commits.jsonl').is_file()
          and (directory/'verification.json').is_file() and not stage.get('source_rejected_including_review')):
        # The writer splits completed outcomes in their original commit order.
        result = running_population(directory,sid,tag)
        result.revision = stamp(directory/(tag+'.jsonl'))
    elif sid=='s11' and stage.get('score_checkpoints'):
        eligible = {v['id'] for v in dataset['voices'] if v['retained']}
        rows = checkpoint_outcomes(directory,eligible)[tag]
        result = Population(len(rows),('s11',str(directory),tag),rows.__getitem__)
    elif shard_filename(batch,stage):
        revision = stamp(directory/'lane-0-of-1.json')
        filename = outcome_shard(batch,stage,tag)
        shards, cumulative = shard_counts(directory,sid,filename,revision)
        ends = cumulative[tag]
        result = Population(ends[-1] if ends else 0,revision,partial(read_shard,shards,ends,sid,filename,tag))
    elif batch=='yodas3-th':
        path = base/'progress.sqlite3'
        uri = path.resolve().as_uri()+'?mode=ro&immutable=1'
        number = int(sid[1:])
        revision = stamp(path)
        result = Population(sqlite_count(uri,number,tag,revision),revision,partial(read_sqlite,uri,number,tag))
    else:
        if sid=='s11':
            path = directory/'clips_results.jsonl'
            references = reference_manifest(directory,batch)
            revision = stamp(path)+stamp(references)
            offsets = evaluated_offsets(path,references,revision)[tag]
        else:
            path = directory/(stage.get('sample_file') or tag+'.jsonl')
            revision = stamp(path)
            if measured_release_policy(stage):
                revision = ('accept_all',)+revision
            exclude_review = sid+'_review_required' if tag=='rejected' and stage.get('source_rejected_including_review') else None
            offsets = line_offsets(path,revision,exclude_review)
        result = Population(len(offsets),revision,partial(read_offset,path,offsets))
        if sid=='s11' and 'evaluation_finalized' in stage:
            result.revision = ('s11',str(directory),tag)
    if not result.size:
        raise EmptyGroup
    run=audition_run(batch,sid)
    if run:
        result.revision+=(run,)
    return result


# Recently requested waveforms support range playback without retaining every draw on disk.
_audio = OrderedDict()
_audio_lock = threading.Lock()
_audio_bytes = 0
_byte_limit = 48*1024*1024


def remember(url, data):
    global _audio_bytes
    if len(data)>_byte_limit:
        return
    with _audio_lock:
        old = _audio.pop(url,None)
        if old is not None:
            _audio_bytes -= len(old)
        _audio[url] = data
        _audio_bytes += len(data)
        while _audio_bytes>_byte_limit or len(_audio)>128:
            _, evicted = _audio.popitem(last=False)
            _audio_bytes -= len(evicted)


def audio_token(pop, row):
    return record_token(pop.revision, row)


def record_token(revision, row):
    identity = f'{revision}|{item_id(row)}'
    if row.get('dataset')=='YODAS3' and 's5_pass' in row and str(row.get('audio_path','')).startswith('subfile,'):
        identity += '|native-frames-v1'
    if revision[0]=='s11':
        identity += '|'+row['audio_sha256']
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def sample_url(dataset, stage, tag, revision, index, row):
    token = record_token(revision,row)
    return f'/api/random-audio/{dataset["id"]}/{stage["id"]}/{tag}/{index}/{token}.wav'


def render(dataset, stage, tag, pop, index, row):
    base = ROOT/'work'/dataset['work_directory']
    url = sample_url(dataset,stage,tag,pop.revision,index,row)
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='draw-', dir=CACHE) as tmp:
        path = Path(tmp)/'sample.wav'
        item = prepare_example(base,stage,tag,row,path,dataset['id'])
        if not path.is_file():
            return item,None
        data = path.read_bytes()
    remember((audition_run(dataset['id'],stage['id']),url),data)
    item['audio'] = url
    return item,data


def draw(dataset, stage, tag, current, recent):
    pop = population(dataset,stage,tag)
    avoid = set(recent)
    avoid.add(current)
    # Uniform record ranks also weight differently sized shards by their actual outcome counts.
    attempts = pop.size if pop.size<=12 else 4
    indices = random.sample(range(pop.size),min(pop.size,len(avoid)+attempts))
    seen, unplayable = [], []
    for index in indices:
        row = pop.record_at(index)
        key = public_sample_id(dataset['id'],item_id(row))
        if key==current and pop.size>1:
            continue
        if key in avoid:
            seen.append((index,row))
            continue
        if len(unplayable)>=attempts:
            continue
        item,_ = render(dataset,stage,tag,pop,index,row)
        if item['audio'] or item.get('audio_unavailable_reason'):
            return item
        unplayable.append(item)
    for index,row in seen:
        item,_ = render(dataset,stage,tag,pop,index,row)
        if item['audio']:
            if unplayable:
                item['draw_note'] = '本次抽到的新记录没有可播放音频，已换到同组可试听样例。'
            return item
        unplayable.append(item)
    if unplayable:
        seeds = catalog(dataset,stage).get(tag,{}).get('items',[])
        playable = [item for item in seeds if item['audio'] and item['id']!=current]
        if playable:
            return dict(random.choice(playable),draw_note='本次抽到的源音频无法播放，已换到同组可试听样例。')
        return unplayable[0]
    raise EmptyGroup


def resolve_draw(url, dataset, stage, tag, index, token):
    measured_release = measured_release_policy(stage) is not None
    if measured_release:
        # Old strict or in-progress URLs can still have WAV bytes in memory.
        pop = population(dataset,stage,tag)
        if not 0<=index<pop.size:
            return None
        row = pop.record_at(index)
        if audio_token(pop,row)!=token:
            return None
    run=audition_run(dataset['id'],stage['id'])
    cache_key=(run,url)
    with _audio_lock:
        if cache_key in _audio:
            _audio.move_to_end(cache_key)
            return _audio[cache_key]
    if measured_release:
        return render(dataset,stage,tag,pop,index,row)[1]
    def playback(pop):
        if 0<=index<pop.size:
            row = pop.record_at(index)
            if audio_token(pop,row)==token:
                _,data = render(dataset,stage,tag,pop,index,row)
                return data
        # Other GPU lanes can finish earlier-ranked voices after the sample was drawn.
        if pop.revision[0]=='s11':
            for rank in range(pop.size):
                row = pop.record_at(rank)
                if audio_token(pop,row)==token:
                    _,data = render(dataset,stage,tag,pop,rank,row)
                    return data
        return None
    data = playback(population(dataset,stage,tag))
    if data is not None or run or running_local_stage(dataset['id'],stage):
        return data
    # Rankings in the append-only log can differ from the final outcome files.
    directory = ROOT/'work'/dataset['work_directory']/stage['directory']
    if (directory/'progress.json').is_file() and stage['id'] not in ('reference','s11'):
        return playback(running_population(directory,stage['id'],tag))
    return None

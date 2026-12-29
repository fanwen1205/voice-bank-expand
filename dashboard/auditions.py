"""Prepare a few attributable, playable examples per stage in the private dashboard cache."""
from pipeline.src.shared.locking import lock_file
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import wave
from array import array
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from pipeline.src.stages.export_listening_examples import REASONS as AUDIO_REASONS, export_audio
from dashboard.snapshot import AUDIO_BATCHES, SPANISH_YODAS_BATCHES, SPANISH_STAGE_BATCHES, REASONS, ROOT, audio_language_label, measured_release_policy, quality_reason_label, read, reason_label, rate_reason_label
from dashboard.s11_progress import checkpoint_outcomes, reference_manifest
from dashboard.japanese_audio import (
    DUPLEX_WORK, GENSHIN_DATA, GENSHIN_WORK, OriginalAudioMissing, copy_pcm16_preview, mounted_original,
    workspace_file, workspace_path,
)
from pipeline.src.shared.common import local_project_path, read_jsonl

CACHE = ROOT/'pipeline/dashboard_site/.local/stage-listening'
SHARDS = {'s1':'s1_basic.jsonl.gz', 's2':'s2_vad.jsonl.gz', 's3':'results.jsonl.gz',
          's4':'results.jsonl.gz', 's5':'results.jsonl.gz', 's6':'results.jsonl.gz', 's7':'results.jsonl.gz'}
LABELS = {**AUDIO_REASONS, **REASONS, 'exact_duplicate':'同人文本完全重复',
          'insufficient_group_evidence':'仅有一条片段，缺少跨片段比对证据',
          'duplicate_text_within_voice_group':'同一声纹组内台词重复',
          'insufficient_distinct_text_peers':'组内台词去重后只剩一段，缺少第二段佐证',
          'reference_too_short':'参考音频不足时长门槛'}
SAMPLE_LIMIT = 3


def audition_run(batch, sid):
    if AUDIO_BATCHES.get(batch) == GENSHIN_WORK and sid in {f's{i}' for i in range(1,11)}:
        # A project raw tree is published by renaming the checked directory into place.
        try:
            stat = workspace_path(GENSHIN_DATA, GENSHIN_DATA).stat()
        except FileNotFoundError:
            return 'project-wavs-v1-pending'
        return f'project-wavs-v1-{stat.st_ino}-{stat.st_mtime_ns}'
    if batch in SPANISH_YODAS_BATCHES and sid in ('s8','s9','s10','reference','s11'):
        try:
            digest=read(AUDIO_BATCHES[batch]/'s8_speech_rate/verification.json').get('results_sha256','')
        except (FileNotFoundError,json.JSONDecodeError):
            digest=''
        return digest if re.fullmatch(r'[0-9a-f]{64}',digest) else 'unverified'
    return ''


def shard_filename(batch, stage):
    return stage.get('shard_results') or (SHARDS.get(stage['id']) if batch=='duplexchat-ja' else None)


def outcome_shard(batch, stage, tag):
    filename = shard_filename(batch,stage)
    if filename and stage['id']=='s5' and tag=='review' and stage.get('pending_proposals'):
        return 'proposals.jsonl.gz'
    return filename


def item_id(row):
    return row.get('audio_id') or row.get('utt_id') or row['voice_id']


def public_sample_id(batch,key):
    if batch not in SPANISH_STAGE_BATCHES:
        return key
    return '样例 '+hashlib.sha256(f'{batch}/{key}'.encode()).hexdigest()[:12]


def original_boundary_outcome(row):
    if row.get('s7_boundary_check_pass') is True:
        return 'passed'
    if row.get('s7_boundary_check_pass') is False:
        return 'review' if row.get('s7_boundary_check_review_required') else 'rejected'


def original_check_outcome(sid,row):
    if sid=='s7':
        return original_boundary_outcome(row)
    if sid=='s8':
        if row.get('s8_rate_pass') is True:
            return 'passed'
        return next((r for r in row.get('s8_rate_check_reasons') or [] if r in ('too_slow','too_fast')),'unmeasured')


@lru_cache(maxsize=8)
def cross_minima(path, mtime_ns, size):
    minima = {}
    for pair in read_jsonl(path):
        if pair['relation']=='same_group_window_min':
            for key in (pair['audio_id_a'],pair['audio_id_b']):
                minima[key] = min(pair['raw_cosine'],minima.get(key,math.inf))
    return minima


def metrics(stage, row):
    values = []
    measured_release = stage=='s7' and row.get('s7_boundary_filter_policy')=='accept_all'
    def put(label, value, unit='', scale=1):
        if value is None:
            return
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            value = f'{value*scale:.6f}'.rstrip('0').rstrip('.')
        values.append([label, f'{value}{unit}'])

    fields = {
        's1':[('原始采样率','sample_rate',' Hz'),('源位深','source_bit_depth',' bit'),
              ('峰值','peak_dbfs',' dBFS'),('解码时长','duration_s',' 秒')],
        's2':[('整段解码时长','duration_s',' 秒'),('有效人声','speech_duration_s',' 秒'),
              ('人声占比','speech_ratio','%',100),('最长内部停顿','max_internal_silence_s',' 秒'),
              ('最大音量跳变','max_level_jump_db',' dB')],
        's4':[('人声 SIG','s4_sig',''),('背景 BAK','s4_bak',''),('整体 OVRL','s4_ovrl','')],
        's5':[('检测说话人','detected_speaker_count',' 位'),('重叠时长','overlap_duration_s',' 秒')],
        's7':[('句首余量','s7_head_margin_s',' 毫秒',1000),('句尾余量','s7_tail_margin_s',' 毫秒',1000),
              ('原首尾余量门槛' if measured_release else '本轮首尾余量门槛','s7_min_margin_s',' 毫秒',1000),
              ('零时长对齐词','s7_zero_duration_tokens',' 个')],
        's8':[('实际语速','s8_wpm',' 词/有效人声分钟'),('有效人声','s8_speech_duration_s',' 秒'),
              ('总词数','s8_word_count',' 词')],
        's9':[('文本比较单位数','s9_text_unit_count',''),('命中相似度','s9_similarity',''),
              ('重复的保留片段','s9_duplicate_of','')],
        's10':[('片段内最低余弦','s10_internal_min_cosine',''),('与原组其他候选的最低余弦','_cross_min',''),
               ('组内候选数','s10_group_member_count',''),('本批余弦门槛','s10_threshold','')],
    }
    if stage=='s10' and 's10_selected_member_count' in row:
        fields['s10']=[('这个标签有几段','s10_group_member_count',' 段'),
                       ('其中通过','s10_selected_member_count',' 段'),
                       ('本段与对照录音的最低相似度','s10_peer_cosine',''),
                       ('本段前后声音的最低相似度','s10_internal_min_cosine',''),
                       ('本批相似度门槛','s10_threshold','')]
        if row.get('dataset')=='YODAS3' and 's10_voice_id' in row:
            fields['s10']=[('原录音编号','source_audio_id',''),('源录音内声纹组','s10_voice_id',''),
                           ('组内保留','s10_selected_member_count',' 段'),('片内人声窗','s10_window_count',' 个'),
                           ('片内最低余弦','s10_internal_min_cosine',''),('与同组对照片段的最低余弦','s10_peer_cosine',''),
                           ('本批余弦门槛','s10_threshold',''),('台词重复的保留片段','s10_text_duplicate_of','')]
    if stage=='s8' and row.get('s8_rate_unit')=='mora_per_second':
        if 's8_audio_language' in row:
            put('音频识别语种',audio_language_label(row['s8_audio_language']))
        if row.get('s8_language_whisper_halves'):
            put('语种复查',f"首遍 {audio_language_label(row['s8_language_qwen'])}，Whisper 整段 {audio_language_label(row['s8_language_whisper']['language'])}，前后半段 " +
                ' / '.join(audio_language_label(x['language']) for x in row['s8_language_whisper_halves']))
        fields['s8']=[('实际语速','s8_mora_per_s',' 拍/有效人声秒'),('拍数','s8_mora_count',' 拍'),
                      ('有效人声','s8_speech_duration_s',' 秒'),('识别文本','s6_asr_text',''),
                      ('计拍读音','s8_text_normalized',''),('计算说明','s8_error','')]
    elif stage=='s8' and row.get('language')=='es' and row.get('s8_rate_unit')=='words_per_minute':
        low,high=row.get('s8_min_wpm'),row.get('s8_max_wpm')
        waived=row.get('s8_rate_filter_policy')=='accept_all'
        if low is not None and high is not None:
            put('原语速范围' if waived else '本批范围',f'{low:g}–{high:g} 词/有效人声分钟，含上下限')
        if 's8_syllables_per_s' in row:
            fields['s8'].extend([('音节速率','s8_syllables_per_s',' 音节/有效人声秒'),
                                 ('估计音节数','s8_syllable_count',' 音节'),
                                 ('原录音 ID','source_audio_id','')])
        if waived:
            outcome=original_check_outcome('s8',row)
            put('原语速判定',{'passed':'达标','too_slow':'偏慢','too_fast':'偏快','unmeasured':'未测得语速'}[outcome])
            put('本轮结果','人工放行' if row.get('s8_user_override') else '通过')
            limits={'rate_limits':[low,high],'rate_display_unit':'词/有效人声分钟'} if low is not None and high is not None else {}
            reasons=[rate_reason_label(r,limits) for r in row.get('s8_rate_check_reasons') or []]
            if reasons:
                put('原判原因','、'.join(reasons))
        fields['s8'].append(('计词用 S06 转写','s6_asr_text',''))
    for label, key, unit, *scale in fields.get(stage, []):
        put(label, row.get(key), unit, *scale)
    if stage == 's1' and row.get('source_bit_depth') is None and row.get('codec'):
        put('编码', row['codec'])
    if stage == 's2' and row.get('s2_vad_executed') is False:
        put('判定依据','整段不足 5 秒，未执行 VAD')
    if stage == 's3':
        for label, key in [('音乐','s3_music_scores'),('特殊发声','s3_special_scores')]:
            scores = row.get(key) or []
            put(label+'单窗最高分', max(scores,default=None))
            put(label+'相邻两窗共同达到的最高分', max((min(a,b) for a,b in zip(scores,scores[1:])),default=None))
    if stage == 's5' and row.get('parent_audio_id') and row.get('s5_review_required'):
        put('原片段', row['parent_audio_id'])
        put('重切起点', row.get('start_s'), ' 秒')
        put('重切终点', row.get('end_s'), ' 秒')
        put('重切时长', row.get('segment_duration_s'), ' 秒')
    if stage in ('s6','s11'):
        prefix = 's6_' if stage=='s6' else ''
        dual_asr = stage=='s6' and 's6_whisper_text' in row
        label = '双转写词差异率' if dual_asr else str(row.get(prefix+'metric') or '错误率').upper()
        put(label, row.get(prefix+'error_rate'), '%', 100)
        put('替换 / 删除 / 插入', ' / '.join(str(row[prefix+k]) for k in ('substitutions','deletions','insertions'))
            if all(row.get(prefix+k) is not None for k in ('substitutions','deletions','insertions')) else None)
        if dual_asr:
            put('Qwen3-ASR 转写', row.get('s6_qwen_text') or '（空）')
            put('Whisper 转写', row.get('s6_whisper_text') or '（空）')
            put('较长转写词数', row.get('s6_reference_units'), ' 词')
        else:
            put('参考文本', row.get('reference_text' if stage=='s6' else 'target_text'))
            put('识别文本', row.get(prefix+'asr_text'))
        if stage=='s6' and row.get('s6_review_required') and row.get('s6_error_rate') is None:
            japanese_source = row.get('language')=='ja' and row.get('dataset') in ('DuplexChat','AI-Hobbyist/Genshin')
            put('核验状态','缺少可比较的切片文本，待复核' if japanese_source else '等待双 ASR 核验，暂无错误率')
    if measured_release:
        put('原边界判定',{'passed':'通过','rejected':'筛除','review':'待复核'}.get(original_boundary_outcome(row)))
        put('本轮结果','人工放行' if row.get('s7_user_override') else '通过')
        reasons = [reason_label(key,row.get('s7_min_margin_s')) for key in row.get('s7_boundary_check_reasons',[])]
        if reasons:
            put('原判原因','、'.join(reasons))
        basis = row.get('s7_decision_basis')
        put('原判依据',{'vad_and_word_timestamps':'VAD 人声区间与词级对齐',
                       'unrecoverable_vad_source_boundary':'VAD 显示原录音无法补足余量'}.get(basis,basis))
        if isinstance(row.get('s7_alignment_executed'),bool):
            put('词级对齐','已执行' if row['s7_alignment_executed'] else '未执行')
        for name,key in [('VAD 句首余量','s7_vad_head_margin_s'),('VAD 句尾余量','s7_vad_tail_margin_s'),
                         ('词级句首余量','s7_word_head_margin_s'),('词级句尾余量','s7_word_tail_margin_s')]:
            put(name,row.get(key),' 毫秒',1000)
    elif stage == 's7' and row.get('s7_user_override'):
        if row.get('s7_decision_basis')=='batch_override_all':
            values[:]=[v for v in values if v[0]!='本轮首尾余量门槛']
            put('本批判定','S06 通过后统一放行，本轮未执行 S07 词级边界判定')
            put('S02 VAD 句首余量',row.get('head_margin_s'),' 毫秒',1000)
            put('S02 VAD 句尾余量',row.get('tail_margin_s'),' 毫秒',1000)
        else:
            put('本批判定','人工放行，原始边界检查'+('通过' if row.get('s7_boundary_check_pass') else '未通过'))
    if stage == 's9':
        group=row.get('s9_group') or {}
        if row.get('language')=='es' and row.get('s9_similarity_unit')=='word':
            if group.get('speaker_scope')=='speaker_id':
                put('去重分组',f"说话人编号 {group['speaker_key']}")
            elif group.get('speaker_scope')=='candidate_local':
                put('去重分组','仅当前片段，跨片段说话人身份未知')
                put('片段内说话人标签',row.get('local_speaker_id'))
            put('比较单位','西班牙语词')
        put('本轮比较文本',row.get('s9_text_normalized'))
        put('去重判定','保留' if row.get('s9_unique') else '与同人文本重复')
    if stage == 'reference':
        put('参考 WAV 时长', row.get('reference_duration_s',row.get('duration_s')), ' 秒')
        put('最低时长（含端点）',row.get('min_reference_duration_s'),' 秒')
        put('组成片段', len(row.get('source_audio_ids',[])), ' 段')
    return values


def local_candidates(directory, outcome, exclude_review_key=None):
    path = directory/(outcome+'.jsonl')
    if not path.is_file():
        return []
    catalog = directory/'listening_examples/catalog.json'
    if catalog.is_file():
        rows = []
        entries = read(catalog).get(outcome,[])
        for entry in entries:
            name, row = entry['filename'], entry['row']
            if Path(name).name != name or not name.endswith('.wav'):
                raise ValueError('试听索引中的文件名无效')
            wav = catalog.parent/outcome/name
            if wav.is_file() and not (exclude_review_key and row.get(exclude_review_key)):
                rows.append(dict(row,_wav=wav))
        if rows and (len(rows)>=SAMPLE_LIMIT or len(rows)==len(entries)):
            return rows[:SAMPLE_LIMIT]
    examples = {}
    for wav in sorted((directory/'listening_examples'/outcome).glob('*.wav')):
        match = re.fullmatch(r'\d+_(.+?)(?:__.*)?', wav.stem)
        if match and len(examples)<SAMPLE_LIMIT:
            examples[match[1]] = wav
    found, fallback = [], []
    with path.open('rb') as stream:
        for line in stream:
            if len(fallback)>=12:
                if not examples or len(found)==len(examples):
                    break
                if not any(key.encode() in line[:400] for key in examples):
                    continue
            row = json.loads(line)
            if exclude_review_key and row.get(exclude_review_key):
                examples.pop(item_id(row),None)
                continue
            if len(fallback)<12:
                fallback.append(row)
            if item_id(row) in examples:
                found.append(dict(row, _wav=examples[item_id(row)]))
    seen = {item_id(r) for r in found}
    return found+[r for r in fallback if item_id(r) not in seen]


def measured_release_candidates(directory,stage):
    sid=stage['id']
    if sid=='s7':
        checked=stage['boundary_check']
        limits={'passed':checked['passed'],'rejected':checked['rejected'],'review':checked['review_required']}
    else:
        checked=stage['rate_check']
        limits={key:checked.get(key,0) for key in ('passed','too_slow','too_fast','unmeasured')}
    pools={tag:[] for tag in limits}
    policy=sid+'_'+measured_release_policy(stage)
    for row in read_jsonl(directory/'passed.jsonl'):
        outcome = original_check_outcome(sid,row)
        if row.get(policy)!='accept_all' or outcome not in pools:
            continue
        if len(pools[outcome])<min(limits[outcome],SAMPLE_LIMIT):
            pools[outcome].append(row)
        if all(len(rows)>=min(limits[tag],SAMPLE_LIMIT) for tag,rows in pools.items()):
            break
    return [row for rows in pools.values() for row in rows]


def duplex_outcome(row,stage):
    if row[stage+'_pass']:return 'passed'
    # S05 child proposals are separate from their rejected parent candidates.
    return 'review' if stage!='s5' and row.get(stage+'_review_required') else 'rejected'


def running_local_stage(batch, stage):
    return (stage.get('status') in ('running','paused','interrupted','failed') and batch not in ('duplexchat-ja','yodas3-th')
            and not stage.get('shard_results') and stage['id'] not in ('reference','s11'))


def read_offset(path, offsets, index):
    offset = offsets[index]
    if isinstance(offset, tuple):
        filename, offset = offset
        path = path/filename
    with path.open('rb') as stream:
        stream.seek(offset)
        return json.loads(stream.readline())


class RunningResults:
    """Index appended, newline-terminated decisions only when an audition is requested."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, identity):
        self.identity = identity
        self.position = 0
        self.seen = set()
        self.offsets = {tag:array('Q') for tag in ('passed','rejected','review')}

    def refresh(self, path, sid):
        with self.lock:
            try:
                stream = path.open('rb')
            except FileNotFoundError:
                self.reset(None)
                return self.identity, self.offsets
            with stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev,stat.st_ino)
                if identity!=self.identity or stat.st_size<self.position:
                    self.reset(identity)
                stream.seek(self.position)
                while self.position<stat.st_size:
                    start = self.position
                    line = stream.readline(stat.st_size-start)
                    if not line.endswith(b'\n'):
                        break
                    if line.strip():
                        row = json.loads(line)
                        key = item_id(row)
                        if key not in self.seen:
                            tag = duplex_outcome(row,sid)
                            self.offsets[tag].append(start)
                            self.seen.add(key)
                    self.position += len(line)
            # The offsets keep their order when more records arrive. A replacement gets new arrays.
            return self.identity, self.offsets


@lru_cache(maxsize=8)
def running_index(path, sid):
    return RunningResults()


@lru_cache(maxsize=64)
def committed_source_offsets(path, identity, sid, begin, end):
    offsets = {tag:array('Q') for tag in ('passed','rejected','review')}
    with path.open('rb') as stream:
        stat = os.fstat(stream.fileno())
        if (stat.st_dev, stat.st_ino) != identity:
            raise ValueError('试听源文件已更换，请重新读取')
        stream.seek(begin)
        while begin < end:
            raw = stream.readline(end-begin)
            if not raw.endswith(b'\n'):
                raise ValueError('已提交的试听记录不完整')
            offsets[duplex_outcome(json.loads(raw), sid)].append(begin)
            begin += len(raw)
    return offsets


class CommittedOffsets:
    """Locate a candidate by rank within an outcome using per-recording counts."""
    def __init__(self, path, identity, sid, tag, ends, totals):
        self.path, self.identity, self.sid, self.tag = path, identity, sid, tag
        self.ends, self.totals = ends, totals
        self.count = totals[-1] if totals else 0

    def __len__(self):
        return self.count

    def __getitem__(self, rank):
        if isinstance(rank, slice):
            return [self[i] for i in range(*rank.indices(self.count))]
        if rank < 0 or rank >= self.count:
            raise IndexError(rank)
        source = bisect_right(self.totals, rank)
        begin = self.ends[source-1] if source else 0
        previous = self.totals[source-1] if source else 0
        offsets = committed_source_offsets(self.path, self.identity, self.sid, begin, self.ends[source])
        return offsets[self.tag][rank-previous]


class CommittedAuditions:
    """Index small append-only commit records; read candidate rows only for selected sources."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, identity):
        self.identity = identity
        self.cursor = 0
        self.ends = array('Q')
        self.totals = {tag:array('Q') for tag in ('passed','rejected','review')}

    def refresh(self, path, sid, manifest):
        with self.lock, manifest.open('rb') as commits:
            journal, results = os.fstat(commits.fileno()), path.stat()
            identity = (results.st_dev, results.st_ino)
            generation = (identity, journal.st_dev, journal.st_ino)
            if (generation != self.identity or journal.st_size < self.cursor
                    or (self.ends and results.st_size < self.ends[-1])):
                self.reset(generation)
            commits.seek(self.cursor)
            while self.cursor < journal.st_size:
                raw = commits.readline(journal.st_size-self.cursor)
                if not raw.endswith(b'\n'):
                    break
                row = json.loads(raw)
                end, count, passed = row['end'], row['candidates'], row['passed']
                if end > results.st_size:
                    break
                if end <= (self.ends[-1] if self.ends else 0) or not 0 <= passed <= count:
                    raise ValueError('试听提交记录与结果不一致')
                self.ends.append(end)
                for tag, amount in (('passed',passed),('rejected',count-passed),('review',0)):
                    totals = self.totals[tag]
                    totals.append((totals[-1] if totals else 0)+amount)
                self.cursor += len(raw)
            return identity, {tag:CommittedOffsets(path, identity, sid, tag, self.ends, totals)
                              for tag, totals in self.totals.items()}


@lru_cache(maxsize=8)
def committed_auditions(path):
    return CommittedAuditions()


class PartitionedResults:
    """Keep playback ordinals stable as concurrent S05/S06 writers append decisions."""
    def __init__(self):
        self.lock = threading.Lock()
        self.files = {}
        self.offsets = {tag:[] for tag in ('passed','rejected','review')}

    def refresh(self, directory, sid):
        with self.lock:
            parts = {}
            for path in sorted(directory.glob('part-*.jsonl')):
                parts[path.name] = running_index(path,sid).refresh(path,sid)
            if any(name not in parts or parts[name][0] != identity
                   or any(len(parts[name][1][tag]) < n for tag,n in counts.items())
                   for name,(identity,counts) in self.files.items()):
                self.files.clear()
                self.offsets = {tag:[] for tag in self.offsets}
            for name,(identity,groups) in parts.items():
                _, previous = self.files.get(name,(None,{}))
                for tag,entries in groups.items():
                    self.offsets[tag].extend((name,offset) for offset in entries[previous.get(tag,0):])
                self.files[name] = identity,{tag:len(entries) for tag,entries in groups.items()}
            stat = directory.stat()
            return (stat.st_dev,stat.st_ino),self.offsets


@lru_cache(maxsize=4)
def partitioned_index(directory):
    return PartitionedResults()


def running_results(directory, sid):
    path = directory/'results.jsonl'
    manifest = directory/'source_commits.jsonl'
    if sid in ('s5','s6') and (directory/'parts').is_dir():
        parts = directory/'parts'
        identity,offsets = partitioned_index(parts).refresh(parts,sid)
        return parts,identity,offsets
    if sid in ('s2','s3','s4') and manifest.is_file() and path.is_file():
        identity, offsets = committed_auditions(path).refresh(path,sid,manifest)
    else:
        identity, offsets = running_index(path,sid).refresh(path,sid)
    return path, identity, offsets


def duplex_candidates(directory, stage, outcome, filename):
    rows = []
    for shard in sorted(directory.glob('[0-9][0-9][0-9][0-9]')):
        path=shard/'counts.json'
        try:
            counts=read(path)
        except FileNotFoundError:
            continue
        if filename=='proposals.jsonl.gz':
            if counts.get('review_proposals'):
                with gzip.open(path.parent/filename,'rt') as stream:
                    for line in stream:
                        rows.append(dict(json.loads(line),_shard=path.parent.name))
                        if len(rows)>=24:return rows
            continue
        passed = counts.get(stage+'_pass',0)
        total = counts.get(stage+('_candidates' if stage=='s2' else '_input'),0)
        if (outcome=='passed' and not passed) or (outcome!='passed' and total==passed):
            continue
        if 'review' in counts and ((outcome=='review' and not counts['review']) or
                (outcome=='rejected' and total==passed+counts['review'])):continue
        if 'review' not in counts and stage=='s7' and outcome=='rejected' and not (
                counts.get('s7_source_head_unavailable') or counts.get('s7_source_tail_unavailable')):
            continue
        with gzip.open(path.parent/filename, 'rb') as stream:
            for line in stream:
                row = json.loads(line)
                tag = duplex_outcome(row,stage)
                if tag==outcome:
                    rows.append(dict(row, _shard=path.parent.name))
                    if len(rows)>=24:
                        return rows
    return rows


def stage_sources(batch, stage, base, live=None, scored=None):
    sid = stage['id']
    directory = base/stage['directory']
    counts = {k:int(stage.get(k) or 0) for k in ('passed','rejected','review')}
    pools = {}
    if live is not None:
        path, _, offsets = live
        counts = {tag:len(entries) for tag,entries in offsets.items()}
        pools = {tag:[read_offset(path,entries,i) for i in range(min(counts[tag],12))]
                 for tag,entries in offsets.items()}
        return counts, pools
    if stage.get('sample_file'):
        from itertools import islice
        with (directory/stage['sample_file']).open('rb') as stream:
            return {'passed':counts['passed']},{'passed':[json.loads(line) for line in islice(stream,12)]}
    if sid=='s11':
        if batch in SPANISH_STAGE_BATCHES:
            counts={'passed':0,'rejected':0}
        if scored is not None:
            return {tag:len(rows) for tag,rows in scored.items()}, {tag:rows[:12] for tag,rows in scored.items()}
        reference = reference_manifest(directory,batch)
        eligible = {r['voice_id'] for r in read_jsonl(reference)}
        pools = {key:[] for key in counts}
        for row in read_jsonl(directory/'clips_results.jsonl'):
            if row['voice_id'] not in eligible or row['status']!='scored' or not isinstance(row.get('intelligibility_pass'),bool):
                continue
            tag = 'passed' if row['intelligibility_pass'] else 'rejected'
            counts[tag] += 1
            if len(pools[tag])<12:
                pools[tag].append(row)
    else:
        for tag,count in counts.items():
            if not count:
                pools[tag] = []
            elif measured_release_policy(stage):
                pools[tag] = measured_release_candidates(directory,stage)
            elif shard_filename(batch,stage):
                pools[tag] = duplex_candidates(directory,sid,tag,outcome_shard(batch,stage,tag))
            elif batch=='yodas3-th':
                uri = (base/'progress.sqlite3').resolve().as_uri()+'?mode=ro&immutable=1'
                with closing(sqlite3.connect(uri,uri=True)) as db:
                    result = db.execute('SELECT payload FROM results WHERE stage=? AND outcome=? LIMIT 24',
                                        (int(sid[1:]),tag))
                    pools[tag] = [json.loads(line) for line, in result]
            elif (sid=='s10' and tag=='review' and stage.get('review_reasons')
                    and not (batch in SPANISH_YODAS_BATCHES and (directory/'listening_examples/catalog.json').is_file())):
                by_reason = {}
                for row in read_jsonl(directory/'review.jsonl'):
                    for reason in row.get('s10_reasons',[]):
                        by_reason.setdefault(reason,row)
                # Put a real A/B comparison first and also represent the single-clip queue.
                preferred = ['pair_needs_listening','singleton_needs_peer','outside_consistent_group']
                pools[tag] = [by_reason[k] for k in dict.fromkeys(preferred+list(by_reason)) if k in by_reason]
            else:
                exclude = sid+'_review_required' if tag=='rejected' and stage.get('source_rejected_including_review') else None
                pools[tag] = local_candidates(directory,tag,exclude)
    return counts, pools


def preview_interval(row):
    start = row.get('start_s')
    if start is None:
        start = row.get('source_start_s') or 0.
    end = row.get('end_s')
    if end is None:
        end = row.get('source_end_s')
    duration = end-start if end is not None else row.get('duration_s')
    if duration is not None and duration<=0:
        raise ValueError('切片没有音频采样')
    return start, min(duration,30.) if duration is not None else 30., (
        '试听该片段前 30 秒' if duration is None or duration>30. else '')


@lru_cache(maxsize=6)
def _spanish_parent_audio(path, revision):
    return {r['audio_id']:{key:r[key] for key in ('audio_path','extra','sample_rate','source_bit_depth') if key in r}
            for r in read_jsonl(path)}


def source_audio(row, base, output):
    if (row.get('dataset')=='YODAS3' and row.get('parent_audio_id') and not row.get('extra')
            and base.parent==ROOT/'work/spanish/YODAS3' and not row.get('_wav')):
        # A proposed recut stores its time span but inherits the source archive from its parent.
        folder='s7_boundaries' if row.get('s7_review_required') else 's5_diarize'
        path=base/folder/'rejected.jsonl'
        parent=_spanish_parent_audio(path,path.stat().st_mtime_ns).get(row['parent_audio_id'])
        if parent and row['audio_path']==parent['audio_path']:
            row={**row,**parent}

    if not row.get('audio_path') and '_shard' in row:
        import pyarrow.parquet as pq
        aid = row.get('source_audio_id') or row['audio_id']
        manifest = base/'s0_manifest'/(row['_shard']+'.parquet')
        result = pq.read_table(manifest, filters=[('audio_id','=',aid)]).to_pylist()
        if len(result)!=1:
            raise ValueError('切片来源不唯一')
        for key in ('audio_path','source_start_s','source_end_s','speaker_id'):
            row[key] = result[0][key]
    source = local_project_path(row.get('reference_audio_path') or row.get('audio_path') or '')
    if row.get('_wav') or row.get('reference_audio_path') or row.get('utt_id'):
        wav = row.get('_wav') or source
        if base in (GENSHIN_WORK, DUPLEX_WORK):
            wav = workspace_file(wav, base)
        shutil.copyfile(wav, output)
        return ''
    source = mounted_original(source, base)
    start, length, note = preview_interval(row)
    if row.get('parquet_row') is not None:
        export_audio(dict(row, audio_path=str(source)),output,start,start+length)
        return note
    extra = row.get('extra') or {}
    locator = str(source)
    options = []
    env = None
    if extra.get('tar_path') and not source.is_file():
        archive = local_project_path(extra['tar_path'])
        offset, size = extra['tar_offset'], extra['tar_bytes']
        if offset < 0 or size <= 0 or offset+size > archive.stat().st_size:
            raise ValueError('原录音归档不完整')
        locator = f'subfile,,start,{offset},end,{offset+size},,:{archive}'
        options = ['-protocol_whitelist','file,subfile']
        if Path(shutil.which('ffmpeg') or '').resolve() == Path('/usr/bin/ffmpeg'):
            env = os.environ.copy()
            env.pop('LD_LIBRARY_PATH',None)
    elif not source.is_file() or not source.stat().st_size:
        raise ValueError('源音频缺失或为空')
    if row.get('dataset')=='YODAS3' and 's5_pass' in row and locator.startswith('subfile,'):
        export_audio(dict(row,audio_path=locator),output,start,start+length,env=env)
        return note
    codec = 'pcm_s32le' if (row.get('source_bit_depth') or 16)>16 else 'pcm_s16le'
    if base == GENSHIN_WORK and codec == 'pcm_s16le' and copy_pcm16_preview(source,output,start,length):
        return note
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1',*options,'-ss',str(start),
        '-i',locator,'-t',str(length),'-map','0:a:0','-filter_threads','1','-threads','1',
        '-c:a',codec,'-y',str(output)],capture_output=True,check=True,timeout=90,env=env)
    return note


def prepare_example(base, stage, tag, row, path, batch=None):
    sid = stage['id']
    reasons = [reason_label(r,row.get('s7_min_margin_s',stage.get('min_margin_s'))) if sid=='s7' and r in REASONS
               else f'两份转写词差异率 >{stage["max_error_rate"]:.0%}' if r=='high_wer' and stage.get('reference_policy')=='dual_asr'
               else '至少一份转写为空' if r=='empty_transcript' and stage.get('reference_policy')=='dual_asr'
               else rate_reason_label(r,stage,row.get('s8_audio_language')) if sid=='s8'
               else quality_reason_label(r,stage) if sid=='s4' and r.startswith('low_')
               else '切片缺少对应交付文本，待复核' if r=='needs_dual_asr_no_reference' and stage.get('reference_policy') in ('duplexchat_transcript','dataset_lab')
               else '缺少同一原录音内可相互佐证的片段' if sid=='s10' and 's10_voice_id' in row and r=='insufficient_group_evidence'
               else LABELS.get(r,r) for r in row.get(sid+'_reasons') or []]
    if sid=='reference' and tag=='rejected':
        minimum=row.get('min_reference_duration_s',stage.get('min_reference_seconds'))
        maximum=row.get('max_reference_duration_s',stage.get('max_reference_seconds'))
        if maximum is not None and 'reference_longer_than_maximum' in row.get('reference_reasons',()):
            reasons = [f'参考音频超过 {maximum:g} 秒，本轮暂缓']
        elif 'reference_no_complete_clip' in row.get('reference_reasons',()):
            reasons = ['完整片段超过时长上限']
        else:
            reasons = [f'参考音频不足 {minimum:g} 秒' if minimum is not None else '参考音频时长低于本批门槛']
    if sid=='s11' and tag=='rejected':
        limit=stage.get('clip_threshold')
        reasons = [f"单句 {row['metric'].upper()} {row['error_rate']:.2%}，超过本批 {limit*100:g}% 门槛"
                   if limit is not None else '单句评测错误率超过本批门槛']
    peer = None
    if sid=='s10' and batch and row.get('s10_peer_id'):
        from .random_auditions import audio_token, population
        peer_tag, index = row['s10_peer_outcome'],row['s10_peer_index']
        dataset = dict(id=batch,work_directory=str(base.relative_to(ROOT/'work')))
        pool = population(dataset,stage,peer_tag)
        other = pool.record_at(index)
        if (item_id(other)!=row['s10_peer_id'] or row['speaker_id']!=other['speaker_id']
                or (row.get('s10_voice_id') and (row['s10_voice_id']!=other.get('s10_voice_id')
                                                or row['source_audio_id']!=other.get('source_audio_id')))):
            raise ValueError('对照录音与本批标签或清单不一致')
        url = f'/api/random-audio/{batch}/{sid}/{peer_tag}/{index}/{audio_token(pool,other)}.wav'
        peer = dict(id=item_id(other),audio=url,cross_recording=row['s10_peer_cross_recording'])
        if base in (GENSHIN_WORK, DUPLEX_WORK):
            try:
                mounted_original(local_project_path(other.get('audio_path') or ''), base)
            except OriginalAudioMissing as error:
                peer.update(audio=None,audio_unavailable_reason=error.label)
    if sid=='s10' and 's10_selected_member_count' not in row:
        pairs = base/stage['directory']/'similarities.jsonl'
        if pairs.is_file():
            stat = pairs.stat()
            row['_cross_min'] = cross_minima(pairs,stat.st_mtime_ns,stat.st_size).get(item_id(row))
    unavailable = None
    if path is None:
        # Browsing scored rows only needs metadata. The player requests the WAV separately.
        note = '' if (row.get('_wav') or row.get('reference_audio_path') or row.get('utt_id')) else preview_interval(row)[2]
        if base == GENSHIN_WORK and not row.get('_wav') and sid not in ('reference','s11'):
            try:
                mounted_original(local_project_path(row.get('audio_path') or ''), base)
            except OriginalAudioMissing as error:
                unavailable = error.label
    else:
        try:
            note = source_audio(row,base,path)
            if path.stat().st_size<=80:
                if base != GENSHIN_WORK:
                    raise ValueError('没有可播放的音频采样')
                with wave.open(str(path), 'rb') as clip:
                    if len(clip.readframes(1)) < clip.getsampwidth() * clip.getnchannels():
                        raise ValueError('没有可播放的音频采样')
        except OriginalAudioMissing as error:
            path.unlink(missing_ok=True)
            unavailable = error.label
            note = ''
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,EOFError,wave.Error):
            path.unlink(missing_ok=True)
            note = '该记录的源音频不可解码或为空。'
    item = dict(id=item_id(row), speaker=row.get('speaker_id') or row.get('s10_voice_id') or row.get('voice_id'),
                metrics=metrics(sid,row), reasons=reasons, note=note, audio=None)
    if unavailable:
        item['audio_unavailable_reason']=unavailable
    if batch in SPANISH_STAGE_BATCHES:
        item['id']=public_sample_id(batch,item['id'])
        item.pop('speaker',None)
        # Expose measurements and decisions without transcripts or source identifiers.
        item['metrics']=[[k,v] for k,v in item['metrics']
                         if not re.search(r'原录音|编号|重[复切]的保留片段|转写$|文本|去重分组|标签|声纹组|原片段|台词|读音| ID',k)]
        if sid=='s2' and stage.get('min_speech')==4:
            item['reasons']=[reason.replace('不足5秒','不足4秒') for reason in reasons]
        if sid in ('s0','s12'):
            item['metrics']=[['来源','清单原始录音' if sid=='s0' else '已标注音色的参考音频']]
        if peer:
            peer['id']=public_sample_id(batch,peer['id'])
    if peer:
        item['peer']=peer
    return item


def build_groups(batch, stage, base, work, version, live=None, scored=None):
    sid = stage['id']
    counts, pools = stage_sources(batch,stage,base,live,scored)
    groups = {}
    for tag,count in counts.items():
        if tag=='review' and not count:
            continue
        items, unavailable = [], []
        rows = pools[tag]
        # Keep the existing curated WAVs first; otherwise prefer different reasons and speakers.
        covered, speakers, original_outcomes = set(), set(), set()
        while rows and len(items)<SAMPLE_LIMIT:
            def priority(row):
                reasons = row.get(sid+'_reasons') or []
                outcome = original_check_outcome(sid,row) if measured_release_policy(stage) else None
                return (bool(outcome and outcome not in original_outcomes), bool(row.get('_wav')),
                        bool(set(reasons)-covered), row.get('speaker_id') not in speakers)
            best = max(range(len(rows)),key=lambda i:priority(rows[i]))
            row = rows.pop(best)
            reasons = row.get(sid+'_reasons') or []
            filename = f'{tag}-{len(items)+1}.wav'
            path = work/filename
            item = prepare_example(base,stage,tag,row,path,batch)
            if path.is_file():
                item['audio'] = f'/api/stage-audio/{batch}/{sid}/{version}/{filename}'
            if item['audio']:
                items.append(item)
                covered.update(reasons)
                speakers.add(row.get('speaker_id') or item.get('speaker'))
                original_outcomes.add(original_check_outcome(sid,row))
            else:
                unavailable.append(item)
        groups[tag] = dict(count=count,items=(items+unavailable)[:min(count,SAMPLE_LIMIT)])
    return groups


def catalog(dataset, stage):
    batch = dataset['id']
    sid = stage['id']
    if stage.get('feature_progress') or stage.get('assembly_running') or stage.get('mode') in ('manifest','annotation') or stage.get('status') in ('pending','skipped','no_input'):
        return {}
    base = ROOT/'work'/dataset['work_directory']
    directory = base/stage['directory']
    live = running_results(directory,sid) if running_local_stage(batch,stage) else None
    sources = [Path(__file__),directory/'summary.json',directory/'passed.jsonl',directory/'rejected.jsonl',
               directory/'listening_examples/catalog.json',directory/'listening_examples/frame-verification.json',
               directory/'review.jsonl',directory/'clips_results.jsonl',directory/'lane-0-of-1.json']
    if live is not None:
        sources = [Path(__file__),directory/'run_config.json']
    if batch=='yodas3-th':
        sources.append(base/'progress.sqlite3')
    scored = None
    if sid=='s11':
        sources.append(reference_manifest(directory,batch))
        if stage.get('score_checkpoints'):
            eligible = {v['id'] for v in dataset['voices'] if v['retained']}
            scored = checkpoint_outcomes(directory,eligible)
    if stage.get('sample_file'):
        sources.append(directory/stage['sample_file'])
    signature = [(p.name,s.st_size,s.st_mtime_ns) for p in sources if p.is_file() for s in [p.stat()]]
    run=audition_run(batch,sid)
    if run:
        signature.append(('project_originals' if base == GENSHIN_WORK else 's8_results',run))
    if sid=='s5' and stage.get('pending_proposals'):
        signature.append(('review',stage.get('review')))
    policy=measured_release_policy(stage)
    if policy:
        signature.append((policy,'accept_all'))
    if sid in ('s4','s11'):
        signature.append(('directory',stage['directory']))
    if sid=='s4':
        signature.append(('quality_thresholds',stage.get('min_sig'),stage.get('min_bak'),stage.get('min_ovrl')))
    if scored is not None:
        signature.append(('scored',[(tag,rows[:12]) for tag,rows in scored.items()]))
    if live is not None:
        # The initial examples come from the first twelve records in each outcome.
        # Appends after that change the totals without requiring six new WAVs.
        signature.append(('running',live[1],[(tag,list(entries[:12])) for tag,entries in live[2].items()]))
    version = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:16]
    parent = CACHE/batch/sid/run
    parent.mkdir(parents=True,exist_ok=True)
    final = parent/version
    examples = final/'examples.json'
    if not examples.is_file():
        with (parent/'build.lock').open('a') as lock:
            while not examples.is_file():
                try:
                    lock_file(lock)
                    break
                except BlockingIOError:
                    time.sleep(.1)
            if not examples.is_file():
                with tempfile.TemporaryDirectory(dir=parent) as tmp:
                    work = Path(tmp)/'ready'
                    work.mkdir()
                    groups = build_groups(batch,stage,base,work,version,live,scored)
                    (work/'examples.json').write_text(json.dumps(groups,ensure_ascii=False,allow_nan=False))
                    os.rename(work,final)
    groups = read(examples)
    if live is not None:
        for tag,group in groups.items():
            group['count'] = len(live[2][tag])
    if scored is not None:
        for tag,group in groups.items():
            group['count'] = len(scored[tag])
    return groups


if __name__=='__main__':
    from dashboard.snapshot import snapshot
    jobs = [(d,s) for lang in snapshot()['languages'] for d in lang['datasets']
            for s in d['stage_progress'] if s['status'] not in ('pending','skipped','no_input')]
    def prepare(job):
        dataset, stage = job
        groups = catalog(dataset,stage)
        print(dataset['id'],stage['id'],{k:(v['count'],sum(bool(i['audio']) for i in v['items']))
                                 for k,v in groups.items()},flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare,jobs))

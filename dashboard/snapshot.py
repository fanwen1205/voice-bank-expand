"""从每阶段真实产物和综合说明生成网页数据；不修改筛选结果。"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from dashboard.s11_progress import (
    _cv_reference_run as common_voice_reference_run,
    _cv_s11_dir as common_voice_s11_directory, checkpoint_scores, evaluation_plan,
)
REFERENCE_ALIGNED_RUN = "reference-aligned"
DUPLEXCHAT_EXECUTION_ROUTE = ("s1", "s2", "s3", "s4", "s7", "s9", "reference", "s11")
from dashboard.japanese_audio import GENSHIN_DATA, workspace_path
from pipeline.src.shared.common import (
    DEFAULT_BOUNDARY_MARGIN_S, DEFAULT_JA_MORA_RANGE, DEFAULT_RUN,
    REFERENCE_MAX_SECONDS, REFERENCE_MIN_SECONDS, ROOT, local_project_path, read_jsonl,
)
from pipeline.src.shared.voice_ids import PUBLIC_ID, prefix_for

WEB=Path(__file__).parent/'web'
STEPS=[('s1_basic','基础音频检查','ffmpeg / ffprobe'),
       ('s2_vad','VAD与音量突变','Silero VAD'),('s3_yamnet','音乐与特殊发声','YAMNet'),
       ('s4_dnsmos','人声与背景音质','DNSMOS P.835'),('s5_diarize','单说话人与重叠','pyannote community-1'),
       ('s6_asr','ASR与原文一致性','Qwen3-ASR-1.7B'),('s7_boundaries','首尾边界余量','VAD / 词级对齐'),
       ('s8_speech_rate','语速筛选','ASR 文本 / VAD 有效人声时长'),('s9_text_dedup','同人文本去重','词或字符编辑距离'),
       ('s10_consistency','同人音色一致性','WeSpeaker SimAMResNet100')]
CHIPS=[['采样率 ≥24kHz','整数位深 ≥16bit','峰值 ≥−60dBFS'],
       ['人声 ≥5s','人声占比 ≥70%','内部停顿 ≤1s','音量突变 ≤6dB'],
       ['单窗分数 <0.50','相邻两窗不能均 ≥0.30'],['SIG ≥3.5','BAK ≥4.0','OVRL ≥3.5'],
       ['说话人数 =1','重叠时长 =0'],['单条 WER / CER ≤5%','独立转写无原文提示','无可靠原文待双ASR'],
       [f'首尾各 ≥{DEFAULT_BOUNDARY_MARGIN_S*1000:g} 毫秒','豁免须逐批授权'],
       ['英语 120–250 词/有效人声分钟',f'日语 {DEFAULT_JA_MORA_RANGE[0]:g}–{DEFAULT_JA_MORA_RANGE[1]:g} 拍/有效人声秒'],
       ['完全重复去重','近似相似度 ≥0.90','不足10词／字符仅完全去重'],
       ['每窗 ≥3s','逐对余弦 ≥校准阈值','一致组 ≥2条']]
REASONS={'short_speech':'有效人声不足5秒','level_jump':'音量突变超过6dB',
         'long_internal_silence':'内部停顿超过1秒','low_speech_ratio':'人声占比不足70%',
         'no_speech':'未检出人声','special_vocalization_single':'特殊发声单窗分数 ≥0.50',
         'low_ovrl':'整体音质 OVRL <3.5','low_sig':'人声质量 SIG <3.5','low_bak':'背景质量 BAK <4.0',
         'overlapping_speech':'多人语音重叠','multiple_speakers_needs_alignment':'检出多说话人',
         'high_wer':'单条WER超过5%','too_fast':'语速超过250','too_slow':'语速低于120',
         'not_in_selected_consistent_group':'未进入同人一致组','insufficient_group_evidence':'缺少多条同人证据',
         'needs_dual_asr_no_reference':'缺少可靠原文，待双ASR','near_duplicate':'同人文本近似重复','exact_duplicate':'同人文本完全重复',
         'silent':'全静音或峰值低于 −60 dBFS','probe_error':'音频读取失败','music_single':'音乐单窗分数 ≥0.50',
         'music_consecutive':'音乐相邻两窗分数均 ≥0.30','special_vocalization_consecutive':'特殊发声相邻两窗分数均 ≥0.30'}
REASONS.update({
    'low_sample_rate':'原始采样率低于 24 kHz', 'low_bit_depth':'原始整数位深低于 16 位',
    'incomplete_source_interval':'解码时长比标注区间短超过 2 毫秒',
    'decode_error':'音频解码失败', 'empty_audio':'截取后音频为空',
    'insufficient_head_margin':'句首余量不足', 'insufficient_tail_margin':'句尾余量不足',
    'zero_duration_alignment_token':'至少一个对齐词的起止时间相同，待复核',
    'extension_requires_revalidation':'可从原音频扩边，扩边后需重新筛选',
    'invalid_alignment':'词级时间戳无效或顺序异常，待复核',
    'invalid_alignment_timestamps':'词级时间戳异常，待复核',
    'no_detected_speaker':'未检测到说话人',
    'missing_cut_transcript':'切片缺少可用的对应文本，待复核',
    'source_duration_unconfirmed':'原录音时长待确认',
    'missing_asr_text':'缺少可用于边界对齐的 ASR 文本',
    'high_cer':'单句字符错误率 CER 超过 5%', 'empty_transcript':'识别文本为空',
    'empty_normalized_reference':'交付文本规范化后为空，待复核','no_speaker_detected':'未检测到说话人',
    'source_head_unavailable':'原录音开头无法提供足够余量',
    'source_tail_unavailable':'原录音结尾无法提供足够余量',
    'singleton_needs_peer':'同一标签只有一段，等待补样',
    'pair_needs_listening':'同一标签仅有两段，两段未能共同通过',
    'no_consistent_pair':'同一标签内尚未找到能互相印证的两段',
    'outside_consistent_group':'与标签内已通过的部分录音对不上',
    'label_has_competing_groups':'同一标签内有两组数量相当的不同声音',
    'internal_window_inconsistency':'这段录音前后声音的一致性不足',
    'duplicate_text_within_voice_group':'同一声纹组内台词重复',
    'insufficient_distinct_text_peers':'组内去重后只剩一个片段',
    'unknown_character':'缺少可核验的角色标签',
    'shared_character_label':'原始角色标签包含多人',
    'multiple_speakers_in_lab':'原文标注了多位说话人',
})

COMMON_VOICE_JA_ID='common-voice-ja-27'
SPANISH_YODAS_0201_ID='yodas3-es-0201-0420'
OPENSLR_ES_ID='openslr-es'
SPANISH_YODAS_BATCHES=('yodas3-es-0000-0100','yodas3-es-0101-0200',SPANISH_YODAS_0201_ID)
SPANISH_STAGE_BATCHES = ('cml-tts-es', *SPANISH_YODAS_BATCHES, OPENSLR_ES_ID)
# 只列明可审阅的正式批次。音频接口复用此表，不接收客户端提供的路径。
AUDIO_BATCHES={
    'libritts-clean-100':DEFAULT_RUN,
    'libritts-clean-360':DEFAULT_RUN/'train-clean-360',
    'cml-tts-es':ROOT/'work/spanish/CML-TTS',
    'yodas3-es':ROOT/'work/spanish/YODAS3/shards-0000-0199',
    'yodas3-es-0000-0100':ROOT/'work/spanish/YODAS3/shards-0000-0100',
    'yodas3-es-0101-0200':ROOT/'work/spanish/YODAS3/shards-0101-0200',
    SPANISH_YODAS_0201_ID:ROOT/'work/spanish/YODAS3/shards-0201-0420',
    'duplexchat-ja':ROOT/'work/japanese/DuplexChat',
    'ja-50000h':ROOT/'work/japanese/ja_50000h',
    'genshin-ja':ROOT/'work/japanese/Genshin',
    'genshin-ja-ovrl35':ROOT/'work/japanese/Genshin',
    'genshin-ja-ovrl30':ROOT/'work/japanese/Genshin',
    COMMON_VOICE_JA_ID:ROOT/'work/japanese/Common-Voice/27.0',
}
LANGUAGES = [
    ('en', '英语', 'english'), ('ja', '日语', 'japanese'),
    ('ko', '韩语', 'korean'), ('id', '印尼语', 'indonesian'),
    ('pt', '葡萄牙语', 'portuguese'), ('es', '西班牙语', 'spanish'),
    ('vi', '越南语', 'vietnamese'), ('th', '泰语', 'thai'),
]


def read(path):return json.loads(Path(path).read_text())


def reason_label(key,margin=None):
    label=REASONS.get(key,key)
    if margin is not None and key in ('insufficient_head_margin','insufficient_tail_margin'):
        return f'{label} {margin*1000:g} 毫秒'
    return label


def quality_reason_label(key,stage):
    thresholds={'low_sig':('min_sig','人声质量 SIG'),'low_bak':('min_bak','背景质量 BAK'),
                'low_ovrl':('min_ovrl','整体音质 OVRL')}
    if key in thresholds:
        field,label=thresholds[key]
        if stage.get(field) is not None:
            return f'{label} <{float(stage[field])}'
    return reason_label(key)


def audio_language_label(language):
    labels={'Japanese':'日语','English':'英语','Chinese':'中文','Cantonese':'粤语','Korean':'韩语',
            'Spanish':'西班牙语','French':'法语','German':'德语','Thai':'泰语','Portuguese':'葡萄牙语'}
    return '、'.join(labels.get(item.strip(),item.strip()) for item in language.split(',') if item.strip()) or '未识别'


def rate_reason_label(key,stage,language=None):
    if key=='foreign_language_audio':
        return f'外语音频（{audio_language_label(language)}）' if language else '外语音频'
    if key=='audio_language_unresolved':
        return '音频语种待确认'
    if key=='rate_calculation_error':
        return '有效语速无法计算'
    if 'syllable_limits' in stage and key in ('syllables_too_slow','syllables_too_fast'):
        low,high=stage['syllable_limits']
        limit=f'低于 {low:g}' if key=='syllables_too_slow' else f'高于 {high:g}'
        return f'音节速率{limit} 音节/有效人声秒'
    if 'rate_limits' in stage and key in ('too_slow','too_fast'):
        low,high=stage['rate_limits']
        limit=f'低于 {low:g}' if key=='too_slow' else f'高于 {high:g}'
        return f"语速{limit} {stage['rate_display_unit']}"
    return REASONS.get(key,key)


def measured_release_policy(stage):
    key={'s7':'boundary_filter_policy','s8':'rate_filter_policy'}.get(stage['id'])
    return key if key and stage.get(key)=='accept_all' else None


@lru_cache(maxsize=64)
def _outcome_reasons(stage, path, mtime, size):
    counts=Counter()
    for row in read_jsonl(path):
        if row.get(stage+'_pass') is not True:
            counts.update(row.get(stage+'_reasons') or [])
    return dict(counts)


def voice_quotas():
    """按每个年龄/性别单元格抵扣已有音色，超额不能挪用到其他格。"""
    path = ROOT / 'work/voice_targets.json'
    configured = read(path)['languages'] if path.is_file() else {}
    quotas = {}
    for code, _, _ in LANGUAGES:
        rows = configured.get(code, [])
        groups=[]
        for row in rows:
            group=dict(code=row['code'],name=row['name'])
            for gender in ('male','female'):
                existing,target=(row[gender][key] for key in ('existing','target'))
                if any(type(value) is not int or value<0 for value in (existing,target)):
                    raise ValueError(f'无效的音色配额：{code}/{row["code"]}/{gender}')
                covered=min(existing,target)
                group[gender]=dict(existing=existing,target=target,covered=covered,
                                   remaining=target-covered,met=existing>=target,
                                   progress=covered/target if target else 1.)
            for key in ('target','existing','covered','remaining'):
                group[key]=sum(group[gender][key] for gender in ('male','female'))
            group['progress']=group['covered']/group['target'] if group['target'] else 1.
            groups.append(group)
        quota={key:sum(group[key] for group in groups)
               for key in ('target','existing','covered','remaining')}
        quota.update(progress=quota['covered']/quota['target'] if quota['target'] else None,groups=groups,
                     new_admissions=0,new_progress=0.)
        quotas[code]=quota
    return quotas


RULES_PATH = ROOT / 'docs/01-pipeline-overview.md'


def rules():
    """Share the operational stage definitions with the pipeline guide."""
    text = RULES_PATH.read_text(encoding='utf-8-sig')
    headings = list(re.finditer(r'^### (S[0-9]+|REF)\b.*$', text, re.M))
    out = {}
    for i, heading in enumerate(headings):
        label = heading.group(1)
        key = 'reference' if label == 'REF' else int(label[1:])
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[heading.end():end].strip().removesuffix('---').strip()
        if not body or key in out:
            raise ValueError(f'筛选规范中的阶段缺失内容或重复出现：{label}')
        out[key] = body
    if not {'reference', *range(1, 13)}.issubset(out):
        raise ValueError('筛选规范需包含 S1–S12 和 REF')
    return out


def _legacy_snapshot(live=False):
    base=DEFAULT_RUN;r=rules();stages=[]
    for i,(directory,title,model) in enumerate(STEPS,1):
        d=read(base/directory/'summary.json');group=next(iter(d.get('by_dataset_language',{}).values()),{})
        total=d.get('total',d.get('candidates',0));passed=d['passed'];review=d.get('review_required',group.get('review_required',0))
        rejected=d.get('rejected',total-passed-review);reasons=d.get('reasons',group.get('reasons',{}))
        if i==2:reasons=group.get('reasons',{})
        stage=dict(id=f's{i}',number=f'S{i:02}',directory=directory,title=title,model=model,total=total,
                   passed=passed,rejected=rejected,review=review,rate=passed/total if total else None,
                   rate_label='通过率',unit='候选片段' if i>1 else '源录音',mode='strict',
                   chips=CHIPS[i-1],rules=r[i],reasons=[dict(name=REASONS.get(k,k),count=v) for k,v in reasons.items()],note='')
        if i==2:
            stage['note']='本步通过率按切分后的候选片段计算。'
        if i==5:
            stage['note']='重切片段须重新验证，不计入父候选的通过率。'
        if i==7 and (d.get('boundary_filter_policy')=='accept_all' or d.get('user_overridden')):
            stage.update(mode='waived',rate_label='人工放行率',note='按本批次的放行策略统计。')
        if i==10:
            stage['note']='仅有一条候选的说话人进入复核。'
        stages.append(stage)
    duration=read(base/'s10_reference_duration/summary.json');history=read(base/'s11_clone/summary.json')
    voices=[]
    for row in read_jsonl(base/'s10_reference_duration/results.jsonl'):
        e=row['evaluation']
        voices.append(dict(id=row['voice_id'],speaker=row['speaker_id'],gender=row['gender'],
                           duration=row['reference_duration_s'],retained=row['duration_pass'],
                           wer=e['corpus_error_rate'],errors=e['total_errors'],words=e['reference_units'],
                           scored=e['scored'],clips=len(row['source_audio_ids']),
                           audio_url='/api/audio/'+row['voice_id'] if live else None))
    stages.append(dict(id='reference',number='REF',title='组装与一分钟门槛',model='同人完整片段组装',
                       directory='s10_reference_duration',total=duration['total'],passed=duration['passed'],
                       rejected=duration['rejected'],review=0,rate=duration['pass_rate'],rate_label='保留率',
                       unit='音色组',mode='strict',chips=['实际WAV时长 ≥60s','完整保留最后一句','间隔75ms'],
                       rules=r['reference'],reasons=[dict(name='参考音频不足60秒',count=duration['rejected'])],
                       note='按音色组统计，时长取组装后 WAV 的实际采样数除以采样率。'))
    selected=[v for v in voices if v['retained']]
    stages.append(dict(id='s11',number='S11',title='克隆生成与可懂度评测',model='Qwen3-TTS + Qwen3-ASR',
                       directory='s11_clone',total=len(selected),passed=None,rejected=0,review=0,
                       evaluated=len(selected),rate=1. if selected else None,rate_label='评测完成率',
                       unit='音色组',mode='evaluation',chips=['每音色50句','汇总WER按总编辑数计算','仅评估不自动判定音色通过'],
                       rules=r[11],reasons=[],note=f'当前{len(selected)}组共{duration["selected_evaluation_clips"]:,}句已评测。本步没有音色级WER淘汰门槛。'))
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    s11=history['by_language']['en']
    source=read(base/'s0_manifest/summary.json')
    return dict(generated_at=now,mode='live' if live else 'snapshot',language='英语',dataset='LibriTTS',subset='train-clean-100',
                source_recordings=source['total'],source_speakers=source.get('speaker_count'),
                retained=duration['passed'],duration_rejected=duration['rejected'],reference_total=duration['total'],
                duration_rate=duration['pass_rate'],min_reference_seconds=duration['config']['min_reference_duration_s'],
                retained_source_candidates=duration['retained_source_candidates'],selected_clips=duration['selected_evaluation_clips'],
                selected_wer=duration['selected_corpus_wer'],selected_errors=duration['selected_word_errors'],
                selected_words=duration['selected_reference_words'],historical_voices=history['voices'],
                historical_clips=history['scored_clips'],historical_wer=s11['corpus_error_rate'],
                voice_verdict='仅筛选参考时长；WER只作评测，尚未自动判定音色入库',
                rules_source='docs/01-pipeline-overview.md',stages=stages,voices=voices,
                pending=[dict(name=s['title'],count=s['review'],unit=s['unit'])
                         for s in stages if s.get('review')])


REVIEW_CONDITIONS = {
    's5': '检测到多人轮流说话或说话重叠时，可单独切出的无重叠单人部分进入重切复核。需确认句子完整，并重新通过 S02 人声、S03 音乐与特殊发声、S04 音质检查。',
    's6': '原文缺失、规范化后为空或来源不可靠时，候选等待两套独立 ASR 转写核对。如果评分尚不支持该语言，也需复核。有可靠原文且实测错误率超出本批阈值的片段直接筛除。',
    's7': '句首或句尾余量不足，但同一源录音还有足够上下文时，先提出扩边，再重新筛选。对齐词起止时间相同、缺少对齐文本或该语种尚无对齐支持，也会触发复核。若确认源录音本身无法补足余量，则直接筛除。',
    's10': '同一说话人只有一条可用片段，或选出的候选缺少第二条相互匹配的片段时，须补充同人录音才能核验声纹。声纹阈值尚未校准时，也需等待校准。',
}


def pipeline_rules(rule_text):
    """统一规则与批次结果分开，S7的历史豁免不改变默认规则。"""
    out=[dict(id=f's{i}',number=f'S{i:02}',title=title,model=model,
              chips=CHIPS[i-1],rules=rule_text[i],review_condition=REVIEW_CONDITIONS.get(f's{i}'))
         for i,(_,title,model) in enumerate(STEPS,1)]
    out.append(dict(id='reference',number='REF',title='参考音频组装与时长',
                    model='同人完整片段组装',
                    chips=[f'实际 WAV 时长 {REFERENCE_MIN_SECONDS}–{REFERENCE_MAX_SECONDS} 秒','使用完整句','间隔75ms'],
                    rules=rule_text['reference']))
    out.append(dict(id='s11',number='S11',title='克隆生成与可懂度评测',
                    model='按语种选用TTS + Qwen3-ASR',
                    chips=['每音色50句','按音色汇总总编辑数 / 总参考词或字符数','按语种配置最终门槛'],
                    rules=rule_text[11]))
    out.append(dict(id='s12',number='S12',title='听感年龄与声音类型',
                    model='按批次选用 Qwen3-Omni 或 Wav2Vec2',
                    chips=['使用最终参考 WAV','标注听感年龄与声音类型','各批次标注字段见详情'],
                    rules=rule_text.get(12,'对完成 S11 的最终参考音频按 voice_id 标注听感年龄与声音类型。')))
    return out


# Match the shared rules displayed above, and compare only settings saved by this run.
NUMERIC_RULES = {
    1: [('min_sr',24000,'采样率 ≥{:g} Hz'),('min_bits',16,'整数位深 ≥{:g} bit'),
        ('silence_peak_dbfs',-60,'峰值 ≥{:g} dBFS')],
    2: [('min_speech',5,'有效人声 ≥{:g} 秒'),('min_ratio',0.7,'人声占比 ≥{:.0%}'),
        ('max_internal_silence',1,'内部停顿 ≤{:g} 秒'),('max_level_jump',6,'音量跳变 ≤{:g} dB')],
    3: [('single_threshold',0.5,'单窗分数 <{:.2f}'),('pair_threshold',0.3,'相邻两窗不能同时 ≥{:.2f}')],
    4: [('min_sig',3.5,'人声 SIG ≥{}'),('min_bak',4.0,'背景 BAK ≥{}'),('min_ovrl',3.5,'整体 OVRL ≥{}')],
    6: [('max_error_rate',0.05,'单句 WER / CER ≤{:.0%}')],
    7: [('min_margin_s',DEFAULT_BOUNDARY_MARGIN_S,'首尾余量各 ≥{:g} 秒')],
    8: [('min_wpm',120,'最低 {:g} 词/有效人声分钟'),('max_wpm',250,'最高 {:g} 词/有效人声分钟')],
    9: [('similarity_threshold',0.9,'近似去重相似度 ≥{:g}'),('min_near_units',10,'近似去重最少 {:g} 词或字符')],
}


def _stage_json(path):
    try:
        return read(path)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        # A shared worker's in-progress file can be temporarily unavailable during publication.
        return None


CHECKPOINT_STATES = {'running':'进行中', 'paused':'已暂停', 'interrupted':'已中断', 'failed':'执行失败'}


def _stage_checkpoint(directory, stage_id):
    progress = _stage_json(directory/'progress.json')
    if not isinstance(progress, dict) or progress.get('stage') != stage_id or progress.get('state') not in CHECKPOINT_STATES:
        return None
    for key in ('sources_processed', 'source_total', 'candidates'):
        if type(progress.get(key)) is not int or progress[key] < 0:
            return None
    if progress['sources_processed'] > progress['source_total']:
        return None
    return progress


@lru_cache(maxsize=4096)
def _committed_counts(path, revision):
    return read(path)


def _incremental_counts(stage_dir, history):
    counts=Counter(read(history/'summary.json')['counts'])
    for part in stage_dir.glob('[0-9][0-9][0-9][0-9]/counts.json'):
        prior=history/part.parent.name/'counts.json'
        counts.subtract(_committed_counts(prior,prior.stat().st_mtime_ns))
        counts.update(_committed_counts(part,part.stat().st_mtime_ns))
    return counts


def _stage(base,number,rule_text,*,include_progress=False):
    directory,title,model=STEPS[number-1]
    stage_dir=base/directory
    data=_stage_json(stage_dir/'summary.json')
    checkpoint=None
    lane=_stage_json(stage_dir/'lane-0-of-1.json') if include_progress else None
    if lane and lane.get('stage')==f's{number}' and 'rules' in lane.get('config',{}):
        prefix=f's{number}_'
        counts=lane['counts']
        if lane.get('state')!='complete' and lane['config'].get('history_directory'):
            counts=_incremental_counts(stage_dir,local_project_path(lane['config']['history_directory']))
        total=counts.get(prefix+('candidates' if number==2 else 'input'),0)
        data=dict(total=total,passed=counts.get(prefix+'pass',0),review_required=counts.get('review',0),
                  review_candidates=counts.get('review_proposals',0),config=lane['config']['rules'],
                  reasons={k[len(prefix):]:v for k,v in counts.items()
                           if k.startswith(prefix) and k[len(prefix):] not in ('candidates','input','pass')})
    else:
        lane=None
    if data is None:
        checkpoint=_stage_checkpoint(stage_dir,f's{number}') if include_progress else None
        if checkpoint is None:return None
        data=dict(checkpoint,total=checkpoint['candidates'],review_required=checkpoint.get('review'))
    group=next(iter(data.get('by_dataset_language',{}).values()),{})
    total=data.get('total',data.get('candidates'));passed=data.get('passed')
    review=data.get('review_required',group.get('review_required',0))
    rejected=data.get('rejected')
    # S6历史summary的rejected包含待复核，展示时拆为互斥口径。
    raw_rejected=rejected
    if checkpoint is None:
        if rejected is not None and review and passed+rejected==total:rejected-=review
        if rejected is None and total is not None and passed is not None:rejected=total-passed-review
    reasons=data.get('reasons',group.get('reasons',{})) or {}
    if checkpoint is None and not reasons and ((rejected or 0)+(review or 0)) and (stage_dir/'results.jsonl').is_file():
        # Count each adjudicated record once; some older rejected files include review records.
        file=base/directory/'results.jsonl'
        stat=file.stat()
        reasons=_outcome_reasons(f's{number}',file,stat.st_mtime_ns,stat.st_size)
    stage=dict(id=f's{number}',number=f'S{number:02}',directory=directory,title=title,model=model,
               total=total,passed=passed,rejected=rejected,review=review,
               rate=passed/total if total and passed is not None else None,rate_label='通过率',
               unit='源录音' if number==1 else '候选片段',mode='strict',
               chips=CHIPS[number-1],rules=rule_text[number],
               reasons=[dict(name=REASONS.get(k,k),count=v) for k,v in reasons.items()],note='')
    config=dict(data.get('config') or {})
    if lane:
        stage.update(shard_results='results.jsonl.gz',completed_batches=lane['completed_batches'],
                     total_batches=lane['total_batches'],shard_state=lane['state'])
        if lane['state']!='complete':
            stage.update(status=lane['state'],rate_label='已判定通过率')
        if number==2:
            stage['note']=f"已处理 {counts.get('s2_input',0):,} 条源录音，切分后按候选片段计算通过率。"
        if number==6:
            stage.update(reference_policy='dataset_lab',
                         review_condition='缺少与切片对应的 .lab 原文，或原文规范化后为空时，保留待复核。')
            stage['reasons']=[dict(name='切片缺少对应原文，待复核' if k=='needs_dual_asr_no_reference' else reason_label(k),count=v)
                              for k,v in reasons.items()]
    if checkpoint is not None:
        stage.update(status=checkpoint['state'],source_total=checkpoint['source_total'],
                     sources_processed=checkpoint['sources_processed'],candidates=total,
                     upstream_open=bool(checkpoint.get('upstream_open')),
                     errors=checkpoint.get('errors'),rate_label='已判定通过率',
                     unit='已判定源录音' if number==1 else '已判定候选片段')
        if checkpoint.get('input'):
            config['input']=checkpoint['input']
    config.update(_stage_json(stage_dir/'run_config.json') or {})
    if number==4:
        thresholds=config.get('thresholds')
        if isinstance(thresholds,dict):
            config={**thresholds,**config}
        stage.update({k:config[k] for k in ('min_sig','min_bak','min_ovrl') if k in config})
        stage['reasons']=[dict(name=quality_reason_label(k,stage),count=v) for k,v in reasons.items()]
    if config.get('input'):
        stage['input_stage_directory']=Path(config['input']).parent.name
    if number==7 and 'min_margin_s' in config:
        stage['min_margin_s']=config['min_margin_s']
        stage['reasons']=[dict(name=reason_label(k,stage['min_margin_s']),count=v) for k,v in reasons.items()]
    spanish_rate=number==8 and config.get('language')=='es' and 'min_wpm' in config and 'max_wpm' in config
    rate_released=number==8 and data.get('rate_filter_policy')=='accept_all'
    if number==8:
        if 'min_mora_per_s' in config and not spanish_rate:
            stage.update(rate_limits=[config['min_mora_per_s'],config['max_mora_per_s']],
                         rate_display_unit='拍/有效人声秒',
                         review_condition='切片转写缺失、读音无法计拍或有效人声时长无法计算时，待复核。')
        elif 'min_wpm' in config:
            stage.update(rate_limits=[config['min_wpm'],config['max_wpm']],rate_display_unit='词/有效人声分钟')
            if spanish_rate and config.get('gate')=='both_rates_inclusive':
                stage.update(syllable_limits=[config['min_syllables_per_second'],config['max_syllables_per_second']],
                             review_condition='转写、读音或有效人声时长无法计算时，待复核。')
                if all(type(data.get(key)) is int for key in ('wpm_passed','syllable_passed')):
                    stage['rate_counts']={key:data[key] for key in ('wpm_passed','syllable_passed')}
        if config.get('audio_language_check'):
            stage['audio_language_check']=True
            stage['review_condition']='音频语种无法确认，或日语读音与有效语速无法计算时，待复核。确认的外语直接筛除。'
        foreign=group.get('foreign_audio_languages',{})
        stage['reasons']=[dict(name=rate_reason_label(k,stage),count=v) for k,v in reasons.items()
                          if k!='foreign_language_audio' or not foreign]
        stage['reasons'] += [dict(name=rate_reason_label('foreign_language_audio',stage,lang),count=n)
                             for lang,n in sorted(foreign.items(),key=lambda item:-item[1])]
        if review:
            stage['review_reasons']=[dict(name=rate_reason_label(k,stage),count=n) for k,n in reasons.items()
                                     if k in ('audio_language_unresolved','rate_calculation_error')]
    recorded,changes=[],[]
    # The shared WPM baseline in NUMERIC_RULES is the English range.
    for key,baseline,fmt in ([] if spanish_rate else NUMERIC_RULES.get(number,[])):
        if key in config and isinstance(config[key],(int,float)):
            recorded.append(fmt.format(config[key]))
            if config[key]!=baseline and not (number==7 and config.get('boundary_filter_policy')=='record_only_user_requested'):
                changes.append(dict(stages=[stage['id']],baseline=fmt.format(baseline),
                                    actual=fmt.format(config[key]),kind='本批阈值调整'))
    if number==2 and config.get('enforce_margin'):
        actual=f'本步同时筛选首尾余量，各需 {config["min_margin"]:g} 秒。'
        recorded.append(actual)
        changes.append(dict(stages=['s2'],baseline='S02 记录余量，S07 检查边界。',actual=actual,kind='本批调整'))
    if number==4 and recorded:
        stage['chips']=recorded
    if number==9 and recorded:
        recorded.append('完全重复文本直接去重')
        grouping=data.get('grouping_field',config.get('grouping_field'))
        if (data.get('language',config.get('language'))=='es' and
                grouping in ('speaker_id','candidate_local') and
                data.get('similarity_unit',config.get('similarity_unit'))=='word'):
            recorded=[criterion.replace('词或字符','词') for criterion in recorded]
            if grouping=='candidate_local':
                recorded[-1]='组内规范化文本完全相同即去重'
                recorded.insert(0,'缺少跨片段说话人编号，S05 的标签仅在单段内有效')
                groups=data.get('candidate_local_groups')
                pairs=data.get('comparable_pairs')
                if groups is not None and pairs is not None:
                    recorded.insert(1,f'{groups:,} 个单段分组，可比较的同人片段共 {pairs:,} 对')
                    stage.update(candidate_local_groups=groups,comparable_pairs=pairs)
            else:
                recorded.insert(0,'按数据集说话人编号分组，用 S06 转写的西班牙语词比较')
            stage.update(chips=recorded,grouping_field=grouping,similarity_unit='word')
    if lane and number==6:
        recorded=['Qwen3-ASR 独立转写，无原文提示','与配套 .lab 原文比较，日语 CER ≤5%','缺少切片原文待复核']
    if number==6 and config.get('reference_policy')=='dual_asr':
        limit=config['max_error_rate']
        recorded=['Whisper large-v3 和 Qwen3-ASR 独立转写',f'词编辑距离 ÷ 较长转写词数 ≤{limit:.0%}','两份转写均须非空']
        stage.update(chips=recorded,model='Whisper large-v3 + Qwen3-ASR-1.7B',
                     review_condition=None,reference_policy='dual_asr',max_error_rate=limit)
        labels={'high_wer':f'两份转写词差异率 >{limit:.0%}','empty_transcript':'至少一份转写为空'}
        stage['reasons']=[dict(name=labels.get(k,reason_label(k)),count=v) for k,v in reasons.items()]
    if spanish_rate:
        low,high=stage['rate_limits']
        interval=f'西班牙语 {low:g}–{high:g} 词/有效人声分钟，含上下限'
        recorded=[interval]
        if 'syllable_limits' in stage:
            slow,fast=stage['syllable_limits']
            syllables=f'{slow:g}–{fast:g} 估计音节/有效人声秒，含上下限'
            recorded.extend([syllables,'词速与音节速率均须达标'])
            interval=f'{low:g}–{high:g} 词/有效人声分钟，且 {syllables}'
        if config.get('text_source')=='s6_asr_text':
            recorded.append('按 S06 独立 ASR 转写计词')
        if config.get('denominator')=='union_of_vad_speech_intervals':
            recorded.append('合并 VAD 人声区间计时，扣除停顿')
        stage['chips']=recorded
        if not rate_released:
            source=f'S07 通过的 {total:,} 段进入本步。' if stage.get('input_stage_directory')=='s7_boundaries' and total is not None else ''
            changes.append(dict(stages=['s8'],kind='本批西语语速范围',
                                baseline='按语种设定语速范围，用有效人声时长计算。',
                                actual=source+'。'.join(recorded)+'。',summary=interval))
    elif number==8 and 'min_mora_per_s' in config:
        low,high=stage['rate_limits']
        recorded=[f'日语 {low:g}–{high:g} 拍/有效人声秒','含上下限','S06 转写计拍，VAD 人声区间合并计时']
        if stage.get('audio_language_check'):recorded.append('按音频识别语种，外语直接筛除')
    if recorded:stage['recorded_criteria']=recorded
    if changes:stage['config_changes']=changes
    if raw_rejected!=rejected:stage['source_rejected_including_review']=raw_rejected
    if number==2:
        sources=group.get('sources')
        if sources is not None:stage['note']=f'{sources:,}条源录音切分为{total:,}个候选；通过率按候选片段计算。'
    if number==5 and data.get('review_candidates'):
        stage['pending_proposals']=data['review_candidates']
        stage['note']=f'另有{data["review_candidates"]}个重切提案待复核，不计入本步父候选分母。'
    if number==7 and config.get('boundary_policy')=='accept_all_s6_passed':
        stage.update(mode='waived',rate_label='本批放行率',review_condition=None,
                     chips=['S06 通过片段全部放行','本轮免做词级对齐','已有 S02 VAD 余量可查'])
    elif number==7 and data.get('boundary_filter_policy')=='accept_all':
        checked=data['boundary_check']
        overridden=data['user_overridden']
        measured=(f'原边界检查共 {checked["total"]:,} 段，通过 {checked["passed"]:,} 段，'
                  f'筛除 {checked["rejected"]:,} 段，待复核 {checked["review_required"]:,} 段。')
        decision=f'按本轮要求全部放行 {passed:,} 段，其中 {overridden:,} 段由原筛除或原待复核改为放行。'
        stage.update(mode='waived',boundary_filter_policy='accept_all',boundary_check=checked,
                     user_overridden=overridden,rate_label='本轮放行率',review_condition=None,
                     chips=['保留逐段边界实测结果','本轮全部放行'],reasons=[],note=measured+decision)
        margin=stage.get('min_margin_s')
        baseline='检查 VAD 人声边界及词级对齐，异常对齐或可扩边的片段交给复核。'
        if margin is not None:
            stage['chips'].insert(0,f'原句首、句尾余量各 ≥{margin*1000:g} 毫秒')
            baseline+=f'句首和句尾各需 {margin*1000:g} 毫秒。'
        margin_text=f'首尾各需 {margin*1000:g} 毫秒，' if margin is not None else ''
        stage.setdefault('config_changes',[]).append(
            dict(stages=['s7'],kind='本轮全部放行',baseline=baseline,actual=measured+decision,
                 summary=f'{margin_text}原检查 {checked["passed"]:,} 段达标。本批 {passed:,} 段全部放行。'))
    elif number==7 and data.get('config',{}).get('boundary_filter_policy')=='record_only_user_requested':
        stage.update(mode='waived',rate_label='人工放行率',
                     chips=['本批独立授权豁免','原始边界检测保留'],
                     note=f'本批{data.get("user_overridden",passed):,}条经独立授权人工放行；原严格边界检测保留，后续批次仍适用默认规则。')
    if rate_released:
        checked=data['rate_check']
        measured=(f'原语速检查共 {checked["total"]:,} 段，达标 {checked["passed"]:,} 段，'
                  f'偏慢 {checked["too_slow"]:,} 段，偏快 {checked["too_fast"]:,} 段。')
        if checked.get('unmeasured'):
            measured+=f'另有 {checked["unmeasured"]:,} 段未测得语速。'
        decision=f'本轮全部放行 {passed:,} 段，其中 {data["user_overridden"]:,} 段由原未通过改为放行。'
        criteria=list(stage.get('recorded_criteria') or [])
        if criteria:
            criteria[0]='原语速范围 · '+criteria[0]
        stage.update(mode='waived',rate_filter_policy='accept_all',rate_check=checked,
                     user_overridden=data['user_overridden'],rate_label='本轮放行率',review_condition=None,
                     recorded_criteria=criteria,chips=criteria+['本轮全部放行'],reasons=[],note=measured+decision)
        rate_rule=f'每分钟有效人声 {low:g}–{high:g} 词' if spanish_rate else '按原语速范围检查'
        stage.setdefault('config_changes',[]).append(dict(stages=['s8'],kind='本轮全部放行',
            baseline='。'.join(criteria)+'。',actual=measured+decision,
            summary=f'{rate_rule}，{checked["passed"]:,} 段达标。本批 {passed:,} 段全部放行。'))
    if number==10:
        threshold=data.get('threshold',config.get('threshold'))
        if threshold is not None:stage['threshold']=threshold
        stage['note']=f'{review}条缺少同人一致性证据待复核。' if review else ''
        if config.get('mismatch_policy')=='review':
            single=reasons.get('singleton_needs_peer',0)
            stage.update(recorded_criteria=['按交付的说话人标签分组','至少两段，片段内和片段间所有声纹比较都达标'],
                         review_condition='只有一段时，保留标签和录音，等同标签有第二段再比。只有两段且无法共同通过时，两段一起听。较大组中和已通过声音对不上的片段也留给人工听。',
                         review_reasons=stage['reasons'],
                         note=f'有 {review-single:,} 段需要对照试听，另有 {single:,} 段等待同标签的第二段录音。')
            calibration=(f"门槛用日语配音录音校准。另换说话人验证时，{config['validation_pairs']:,} 对不同人的录音里有 {config['validation_false_accepts']:,} 对达到门槛。"
                         if config.get('threshold_source')=='ja_credited_actors' else '')
            stage['config_changes']=[dict(stages=['s10'],kind='本批标签与复核规则',
                baseline='按声纹核对同人的片段，一致组至少两段。',
                actual=f'沿用交付的说话人标签，在标签内用 {threshold:.6f} 核对声音。单段候选等补样，有分歧的录音保留待听。'+calibration,
                summary=f'同标签至少两段，声纹相似度须达 {threshold:.6f}。只有一段的待补样，声音不一致的待试听。')]
            if config.get('threshold_source')=='cml_es_mls_verified_labels':
                report = _stage_json(stage_dir/'calibration/calibration_report.json') or {}
                if report.get('max_far')==0 and report.get('threshold')==threshold:
                    note=stage['config_changes'][0]
                    note['summary']=f'同标签至少两段，声纹须达 {threshold:.6f}。校准和独立验证均要求零对异人过线，存疑片段留待复核。'
                    note['actual']+=f"校准中 {report['false_accepts']:,}/{report['negative_pairs']:,} 对异人过线，独立验证中 {config['validation_false_accepts']:,}/{config['validation_pairs']:,} 对异人过线。"
    return stage


@lru_cache(maxsize=8)
def _manifest_age_fields(path,mtime_ns,size,audio_ids):
    """缓存本轮候选对应的元数据；mtime/size变化后重新核实。"""
    needed=set(audio_ids);fields={}
    for row in read_jsonl(path):
        if row['audio_id'] in needed:fields[row['audio_id']]=(row.get('age'),row.get('age_group'))
    return fields


def _candidate_age_evidence(base,source_groups):
    groups=[{re.sub(r'_s\d+$','',audio_id) for audio_id in group} for group in source_groups]
    audio_ids=set().union(*groups) if groups else set()
    manifest=base/'s0_manifest/manifest.jsonl'
    if manifest.exists() and audio_ids:
        stat=manifest.stat()
        fields=_manifest_age_fields(str(manifest),stat.st_mtime_ns,stat.st_size,tuple(sorted(audio_ids)))
    else:fields={}
    def known(audio_id):
        age,group=fields.get(audio_id,(None,None))
        return age is not None or group not in (None,'','unknown')
    known_candidates=sum(bool(group) and all(known(audio_id) for audio_id in group) for group in groups)
    return dict(checked_candidates=len(groups),checked_source_records=len(fields),
                missing_source_records=len(audio_ids)-len(fields),known_candidates=known_candidates,
                unknown_candidates=len(groups)-known_candidates)


def _openslr_es(rule_text):
    # Only the verified trial replaces the stage data shown for this batch.
    base=ROOT/'work/spanish/OpenSLR'
    source=_stage_json(base/'s0_manifest/verification.json')
    if not source or not source.get('total') or source.get('audio_sha256_verified')!=source['total']:
        return None
    total=source['total']
    trial=Path('screening_runs/min-speech-4s')
    complete=_stage_json(base/trial/'s09-screening-summary.json')
    use_trial=bool(complete and complete['source']['manifest_sha256']==source['manifest_sha256']
                   and complete['stop_after']=='s9' and len(complete['stages'])==9)
    s9=_stage_json(base/trial/'s9_text_dedup/verification.json') if use_trial else None
    s10=_stage_json(base/trial/'s10_consistency/verification.json') if s9 else None
    verified=bool(s10 and s10['source_sha256']==s9['passed_sha256'] and s10['input']==s9['passed'])
    last=10 if verified else 9
    active=dict(run_directory=str(trial),reuse_stages=['s1'],stage_route=[f's{i}' for i in range(1,last+1)],
                stop_after=f's{last}') if use_trial else None
    subset='SLR61、71–75' + (' · 4 秒版' if use_trial else '')
    dataset=_dataset(OPENSLR_ES_ID,'OpenSLR',base,rule_text,subset=subset,speakers=source['speaker_ids'],active=active)
    if not use_trial and (base/trial/'s2_vad/summary.json').is_file():
        for number,(folder,_,_) in reversed(list(enumerate(STEPS[:9],1))):
            progress=_stage_json(base/trial/folder/'progress.json') or {}
            if (base/trial/folder/'summary.json').exists() or progress:
                state='已完成' if (base/trial/folder/'summary.json').exists() else CHECKPOINT_STATES.get(progress.get('state'),'核验中')
                dataset['status']=f'5 秒版已完成 · 4 秒试跑 S{number:02} {state}'
                break
    dataset.update(default_tab='progress',private_review=True,listening_available=False,
                   source_hours=source['duration_s']/3600,
                   stage_listening_available=False,voices=[],delivery=None,
                   planned_rate_criteria=['110–200 词/有效人声分钟','4.5–8.5 音节/有效人声秒','含上下限'])
    dataset['stages'].insert(0,dict(
        id='s0',number='S00',title='录音清单核验',model='归档与原文索引核对',
        directory='s0_manifest',unit='源录音',mode='manifest',status='completed',status_label='已核验',
        total=total,processed=total,passed=total,rejected=0,review=0,evaluated=None,
        rate=1.,rate_label='核验通过率',progress_rate=1.,reasons=[],
        chips=[f"{len(source['releases'])} 套数据", '音频与原文逐条匹配', 'SHA-256 校验'],
        note=f"普通朗读 {source['subsets']['read']:,} 条，天气播报 {source['subsets']['weather']:,} 条，共 {source['duration_s']/3600:.2f} 小时。"))
    for stage in dataset['stages']:
        if stage['id']=='s2' and use_trial:
            stage['min_speech']=4
            stage['chips']=stage.get('recorded_criteria',['人声 ≥4s',*CHIPS[1][1:]])
            stage['note']='有效人声时长至少 4 秒，含端点。'
            for entry in stage['reasons']:
                if entry['name']==REASONS['short_speech']:
                    entry['name']='有效人声不足4秒'
        if stage['id']=='s4':
            stage.update(min_sig=3.5,min_bak=4.,min_ovrl=3.4,chips=['SIG ≥3.5','BAK ≥4.0','OVRL ≥3.4'])
        if stage['id']=='s6':
            stage.update(chips=['单条词错误率 ≤5%','独立转写无原文提示','比对官方原文'])
        if stage['id']=='s9':
            stage.update(grouping_field='speaker_id',similarity_unit='word',
                         chips=['按数据集说话人编号分组','完全重复去重','两段均 ≥10 词时，相似度 ≥0.90 去重'])
            stage_proof=_stage_json(base/stage['directory']/'verification.json')
            if stage_proof and (stage_proof['total'],stage_proof['passed'])==(stage['total'],stage['passed']):
                count=stage_proof['speaker_ids']
                minutes=stage_proof['duration_s']/60
                dataset['selection_summary']=dict(clips=stage['passed'],groups=count,hours=round(minutes/60,3))
                stage['note']=f"保留 {stage['passed']:,} 条，共 {minutes:.2f} 分钟，涉及 {count:,} 个数据集说话人编号。" + ('' if verified else '尚未进行声纹一致性核验。')
        if stage['id']=='s10' and verified:
            stage['note']+=f"同一编号下逐对核验，共通过 {s10['verified_groups']} 组。阈值沿用西语 CML-TTS，未在本批独立校准。"
    if verified:
        relative=trial/'s10_reference_duration'
        ref=_stage_json(base/relative/'verification.json')
        if (ref and ref['input_sha256']==s10['sha256'] and ref['groups']==s10['verified_groups']
                and ref.get('reference_loudness_policy')=='segment_mean'):
            definition=next(r for r in pipeline_rules(rule_text) if r['id']=='reference')
            if _japanese_references(dataset,base,relative,definition,False):
                dataset.update(aligned_references=True,stop_after='reference',
                               recorded_route=[*dataset['recorded_route'],'reference'],
                               status='已完成至 REF',status_code='screening_complete',
                               s10_summary=dict(verified_groups=s10['verified_groups'],passed=s10['passed'],review=s10['review']))
                dataset['stages'][-1].update(input_total=ref['input_segments'],input_unit='候选片段',
                    note=f"按完整句拼接，句间隔 75 毫秒。{ref['passed']} 组达到 58–65 秒，另有 {ref['rejected']} 组未达标。")
                evaluation=trial/'s11_clone_minimax'
                audit=_stage_json(base/evaluation/'verification.json')
                if (audit and audit['ref_passed_sha256']==ref['passed_sha256']
                        and audit['complete_voices']==ref['passed'] and audit['scored']==50*ref['passed']):
                    dataset.update(stop_after='s12',planned_s12_backend='qwen3_omni',
                                   recorded_route=[*dataset['recorded_route'],'s11','s12'])
                    rule=next(r for r in pipeline_rules(rule_text) if r['id']=='s11')
                    _planned_s11(dataset,base,evaluation,rule,language='es')
    return dataset


def _dataset(batch_id,name,base,rule_text,live=False,subset=None,speakers=None,active=None):
    """显示正式汇总或阶段最近一次发布的进度。"""
    manifest=base/'s0_manifest/summary.json'
    source=read(manifest).get('total') if manifest.exists() else None
    run=Path(active['run_directory']) if active else Path()
    if run.is_absolute() or not (base/run).resolve().is_relative_to(base.resolve()):
        raise ValueError('筛选批次目录超出数据集')
    route=active['stage_route'] if active else None
    plan=dict(stages=route,stop_after=active['stop_after']) if active else _stage_json(base/'execution_order.json') or {}
    stop_at_s4=batch_id in SPANISH_YODAS_BATCHES and plan.get('stop_after')=='s4' and plan.get('stages')==['s1','s2','s3','s4']
    if stop_at_s4:
        route=plan['stages']
    reuse=set(active['reuse_stages']) if active else set()
    incremental=bool(active and active.get('incremental_base')=='.' and batch_id=='genshin-ja')
    stages=[]
    for i in range(1,11):
        sid=f's{i}'
        if route is not None and sid not in route:
            continue
        relative=Path() if sid in reuse else run
        stage=_stage(base/relative,i,rule_text,include_progress=True)
        if incremental and i>=4:
            prior=_stage(base,i,rule_text,include_progress=True)
            if stage is None:
                relative=Path()
                stage=dict(prior,baseline_only=True)
            stage['prior_retained']=prior['passed']
        if stage:
            stage['directory']=str(relative/stage['directory'])
            stages.append(stage)
    dataset=dict(id=batch_id,name=name,subset=subset,label=' · '.join(x for x in (name,subset) if x),
                 source_recordings=source,source_speakers=speakers,
                 retained=None,reference_total=None,duration_rejected=None,
                 selected_clips=None,selected_errors=None,selected_words=None,selected_wer=None,
                 status='基础检查完成' if stages else '待开始',
                 status_code='s1_complete' if stages else 'not_started',stages=stages,voices=[])
    if active:
        dataset.update(screening_run=active['run_directory'],reuse_stages=list(active['reuse_stages']))
    if live and batch_id=='genshin-ja':
        try:
            published=workspace_path(GENSHIN_DATA.parent/'.extract_done',GENSHIN_DATA.parent).is_file()
            ready=published and workspace_path(GENSHIN_DATA,GENSHIN_DATA).is_dir()
        except FileNotFoundError:
            ready=False
        dataset['original_audio']=dict(ready=ready,issues_url='/api/stage-examples/genshin-ja/s1?missing_sources=csv')
    stop_after=plan.get('stop_after')
    if stop_after and stop_after in plan.get('stages',[]) and re.fullmatch(r's(?:[1-9]|1[0-2])|reference',stop_after):
        dataset.update(stop_after=stop_after,recorded_route=plan['stages'])
    updated=[s for s in stages if not s.get('baseline_only')]
    checkpoint=next((s for s in reversed(updated) if s.get('status') in CHECKPOINT_STATES),None)
    if checkpoint:
        state=checkpoint['status']
        dataset.update(status=f'{checkpoint["number"]} {CHECKPOINT_STATES[state]}',
                       status_code='in_progress' if state=='running' else state)
    elif stages and stages[-1]['id']==dataset.get('stop_after') and set(dataset['recorded_route'])<={s['id'] for s in stages}:
        dataset.update(status=f'已完成至 {stages[-1]["number"]}',status_code='screening_complete')
    elif updated and updated[-1]['id']!='s1':
        dataset.update(status=f'{updated[-1]["number"]}已完成',status_code='in_progress')
    if stop_at_s4:
        complete=dataset['status_code']=='screening_complete'
        dataset['schedule_note']='本轮已完成至 S04，后续步骤暂停。' if complete else '本轮处理至 S04，S05 及以后未排期。'
        if complete:
            dataset['status']='本轮已完成至 S04'
        return dataset
    if batch_id in ('genshin-ja','genshin-ja-ovrl35',COMMON_VOICE_JA_ID):
        dataset['default_tab']='progress'
        definitions={rule['id']:rule for rule in pipeline_rules(rule_text)}
        ref_run=common_voice_reference_run(run,active or {}) if batch_id==COMMON_VOICE_JA_ID else run
        reference=ref_run/'reference_duration'
        evaluation=ref_run/(common_voice_s11_directory(active or {}) if batch_id==COMMON_VOICE_JA_ID else 's11_clone')
        aligned_genshin = (batch_id=='genshin-ja' and active and
                           active.get('reference_run_directory')==REFERENCE_ALIGNED_RUN and
                           active.get('s11_backend')=='minimax')
        if aligned_genshin:
            reference=run/REFERENCE_ALIGNED_RUN/'reference_duration'
            evaluation=reference.parent/'s11_clone_minimax'
            # The new plan re-evaluates every retained voice, including the first seven.
            incremental=False
            dataset.update(aligned_references=True,private_review=True,listening_available=live,
                           stage_listening_available=True,planned_s12_backend=active.get('s12_backend'))
        if incremental:
            if not (base/reference/'summary.json').is_file():
                reference=Path('reference_duration')
            if not (base/evaluation/'plan.json').is_file():
                evaluation=Path('s11_clone')
        if (route is None or 'reference' in route) and _japanese_references(dataset,base,reference,definitions['reference'],live):
            stage=dataset['stages'][-1]
            if incremental:
                stage['baseline_only']=reference.parent==Path()
                stage['prior_retained']=read(base/'reference_duration/summary.json')['passed']
            if not stage.get('baseline_only'):
                dataset.update(status='REF 已完成',status_code='screening_complete')
            if route is None or 's11' in route:
                status=dataset['status'],dataset['status_code']
                _planned_s11(dataset,base,evaluation,definitions['s11'],language='ja',incremental=incremental)
                if aligned_genshin:
                    dataset.pop('manual_admission',None)
                    dataset['sentence_results_available']=bool(dataset.get('selected_clips'))
                if incremental and evaluation.parent==Path():
                    dataset['status'],dataset['status_code']=status
        if incremental:
            downstream=_stage_json(base/run/'downstream_status.json') or {}
            step={'s07':'s7','s08_language_and_rate':'s8','s09':'s9','s10':'s10','reference':'reference'}.get(downstream.get('state'))
            for stage in dataset['stages']:
                if stage['id']==step and stage.get('baseline_only'):
                    stage['increment_running']=True
                    dataset.update(status=f'{stage["number"]} 增量处理中',status_code='in_progress')
        if batch_id==COMMON_VOICE_JA_ID:
            durations=[voice['duration'] for voice in dataset['voices'] if voice['retained']]
            if ref_run.name == REFERENCE_ALIGNED_RUN:
                dataset['aligned_references'] = True
                dataset['sentence_results_available'] = bool(
                    any(stage['id'] == 's11' and stage.get('evaluation_finalized') and stage.get('scored_clips')
                        for stage in dataset['stages']))
            dataset.update(private_review=True,listening_available=live,stage_listening_available=True,
                           reference_min_duration_s=min(durations,default=None),
                           reference_max_duration_s=max(durations,default=None))
            if not live:
                dataset['voices']=[]
            if durations:
                ref=next(stage for stage in stages if stage['id']=='reference')
                reused_above = ref.get('retained_above_new_max', 0)
                if reused_above:
                    limit = ref['new_reference_max_seconds']
                    population = f'{len(durations):,} 组保留，含 {reused_above:,} 组已有参考音频超过 {limit:g} 秒。'
                else:
                    population = f'{len(durations):,} 组达标。'
                ref['note'] = f'{population}实际时长为 {min(durations):.3f} 至 {max(durations):.3f} 秒。'
        return dataset
    if batch_id in ('cml-tts-es', *SPANISH_YODAS_BATCHES):
        aligned=Path('reference-aligned')
        if (base/aligned/'s10_reference_duration/verification.json').is_file():
            defs={d['id']:d for d in pipeline_rules(rule_text)}
            dataset.update(aligned_references=True,private_review=True,listening_available=False,
                           stage_listening_available=False,planned_s12_backend='qwen3_omni',
                           stop_after='s12',recorded_route=[*(f's{i}' for i in range(1,11)),'reference','s11','s12'],
                           status='REF 已完成，等待 MiniMax 合成',status_code='in_progress')
            _japanese_references(dataset,base,aligned/'s10_reference_duration',defs['reference'],False)
            _planned_s11(dataset,base,aligned/'s11_clone_minimax',defs['s11'],language='es')
            return dataset
    duration_path=base/'s10_reference_duration/summary.json'
    if not duration_path.exists():return dataset
    duration=read(duration_path)
    minimum=duration['config']['min_reference_duration_s']
    maximum=duration['config'].get('max_reference_duration_s')
    criteria,reasons=_reference_details(duration,minimum,maximum)
    evaluations=base/'s11_clone/voices_evaluated.jsonl'
    scores={r['voice_id']:r for r in read_jsonl(evaluations)} if evaluations.exists() else {}
    age_source_groups=[]
    for row in read_jsonl(base/'s10_reference_duration/results.jsonl'):
        if row['duration_pass']:age_source_groups.append(row.get('source_audio_ids',[]))
        e=scores.get(row['voice_id']) or row.get('evaluation') or {}
        dataset['voices'].append(dict(id=row['voice_id'],speaker=row['speaker_id'],
                  gender=row.get('gender','unknown'),duration=row['reference_duration_s'],
                  retained=row['duration_pass'],wer=e.get('corpus_error_rate'),
                  errors=e.get('total_errors'),words=e.get('reference_units'),scored=e.get('scored'),
                  clips=len(row.get('source_audio_ids',[])),batch_id=batch_id,
                  batch_name=dataset['label'],voice_verdict=None,
                  audio_url=f'/api/audio/{batch_id}/{row["voice_id"]}' if live else None))
    selected=[v for v in dataset['voices'] if v['retained']]
    dataset['age_evidence']=_candidate_age_evidence(base,age_source_groups)
    scored=[v for v in selected if v['scored'] is not None]
    dataset.update(retained=duration['passed'],reference_total=duration['total'],
                   duration_rejected=duration['rejected'],duration_rate=duration['pass_rate'],
                   retained_source_candidates=duration.get('retained_source_candidates'),
                   min_reference_seconds=minimum,max_reference_seconds=maximum)
    # 时长summary可能早于S11；最新评测按保留voice_id联接，不能继承旧summary中的0。
    if scored:
        dataset.update(selected_clips=sum(v['scored'] for v in scored),
                       selected_errors=sum(v['errors'] for v in scored),
                       selected_words=sum(v['words'] for v in scored))
        words=dataset['selected_words']
        dataset['selected_wer']=dataset['selected_errors']/words if words else None
    dataset['stages'].append(dict(id='reference',number='REF',title='参考音频组装与时长',
             model='同人完整片段组装',directory='s10_reference_duration',
             total=duration['total'],passed=duration['passed'],rejected=duration['rejected'],
             review=0,rate=duration['pass_rate'],rate_label='保留率',unit='音色组',mode='strict',
             chips=criteria,recorded_criteria=criteria,rules=rule_text['reference'],reasons=reasons,
             min_reference_seconds=minimum,max_reference_seconds=maximum,
             input_stage_directory=Path(duration['config'].get('source_stage','')).name,
             note='从片段改按音色组计数；原参考WAV及来源映射保留。'))
    if stop_after=='reference':
        dataset.update(status='REF 已完成',status_code='screening_complete')
    if batch_id in ('cml-tts-es',*SPANISH_YODAS_BATCHES) and stop_after in ('s11','s12') and (base/'s11_clone/plan.json').is_file():
        definition=next(rule for rule in pipeline_rules(rule_text) if rule['id']=='s11')
        _planned_s11(dataset,base,Path('s11_clone'),definition,language='es')
        return dataset
    history_path=base/'s11_clone/summary.json'
    if history_path.exists():
        history=read(history_path)
        complete=bool(selected) and len(scored)==len(selected) and all(v['scored']==50 for v in selected)
        dataset.update(status='已完成评测' if complete else '评测中',
                       status_code='evaluation_complete' if complete else 'evaluating',
                       historical_voices=history.get('voices'),historical_clips=history.get('scored_clips'))
        dataset['stages'].append(dict(id='s11',number='S11',title='克隆生成与可懂度评测',
                  model='Qwen3-TTS + Qwen3-ASR',directory='s11_clone',total=len(selected),
                  input_stage_directory=Path(history.get('config',{}).get('input','')).parent.name,
                  has_evaluation_output=bool(history.get('scored_clips')),
                  passed=None,rejected=None,review=0,evaluated=sum(v['scored']==50 for v in scored),
                  rate=sum(v['scored']==50 for v in scored)/len(selected) if selected else None,
                  rate_label='评测完成率',unit='音色组',mode='evaluation',
                  clip_threshold=history.get('config',{}).get('max_error_rate'),
                  chips=['每音色50句','按总编辑数汇总WER','仅评测，尚未自动判定入库'],
                  rules=rule_text[11],reasons=[],
                  note=f'{len(scored)}组、{dataset["selected_clips"] or 0:,}句已评分；尚未自动判定音色入库。'))
    return dataset


def _pending_dataset(dataset_id,name,status='待开始',source=None,**extra):
    return dict(id=dataset_id,name=name,label=name,subset=None,source_recordings=source,
                source_speakers=None,retained=None,reference_total=None,duration_rejected=None,
                selected_clips=None,selected_errors=None,selected_words=None,selected_wer=None,
                status=status,status_code='not_started',stages=[],voices=[],**extra)


def _common_voice_ja(rule_text, *, review=False):
    batch=COMMON_VOICE_JA_ID
    base=AUDIO_BATCHES[batch]
    manifest=_stage_json(base/'s0_manifest/summary.json')
    if manifest is None:
        return None
    speakers,total=manifest['speakers'],manifest['total']
    active=_stage_json(base/'active_screening.json')
    dataset=_dataset(batch,'Common Voice',base,rule_text,live=review,subset=manifest['release'],speakers=speakers,active=active)
    dataset['recorded_route']=[rule['id'] for rule in pipeline_rules(rule_text)]
    dataset['stages'].insert(0,dict(
        id='s0',number='S00',title='社区验证录音清单',model='Common Voice',directory='s0_manifest',
        unit='源录音',mode='manifest',status='completed',status_label='已完成',
        total=total,processed=total,passed=total,rejected=0,review=0,evaluated=None,
        rate=1. if total else None,rate_label='纳入比例',progress_rate=1.,reasons=[],
        chips=['日语社区验证集',f'{speakers:,} 个匿名说话人编号'],
        note=f'社区已验证的 {total:,} 条日语录音全部进入筛选，覆盖 {speakers:,} 个匿名说话人编号。'))
    run=base/dataset.get('screening_run','.')
    if active and not any(stage['id']=='s5' for stage in dataset['stages']):
        quality=next((stage for stage in dataset['stages'] if stage['id']=='s4'),None)
        if quality and quality.get('passed') is not None:
            dataset['s5_preparation']=dict(total=quality['passed'],label='待处理')
    completion=_stage_json(run/'downstream_status.json') or {}
    if completion.get('state')=='complete' and completion.get('through_stage') in (11,12):
        dataset['completed_at']=completion['updated_utc']
        if dataset['retained']==0 and dataset['status_code']=='screening_complete':
            dataset['status']='筛选完成 · 0 个达标音色'
    return dataset


@lru_cache(maxsize=2)
def _ja_50000h_prescreen(path, revision):
    report = read(path)
    metadata = report['metadata_prescreen']
    return {key: value for key, value in metadata.items() if key != 'candidates'}, report['audio_screening']


def _ja_50000h_full_progress(dataset, report, rule_text):
    if not isinstance(report, dict) or report.get('dataset') != 'ja_50000h' or report.get('server') != 'L40s1':
        return
    manifest = report.get('stage_s00')
    records = report.get('stages')
    if not isinstance(manifest, dict) or not isinstance(records, list) or len(records) != 9:
        return
    completed, batches, indexed = (manifest.get(key) for key in
                                   ('completed_batches', 'total_batches', 'indexed_segments'))
    expected_segments = dataset['source_segments']
    if (any(type(value) is not int for value in (completed, batches, indexed))
            or not 0 <= completed <= batches or not batches or not 0 <= indexed <= expected_segments
            or (completed == batches and indexed != expected_segments)):
        return
    stage0_done = completed == batches and manifest.get('state') == 'complete'
    stages = [dict(
        id='s0', number='S00', title='全量清洗清单导入', model='切片与来源索引', directory='s00',
        unit='清洗片段', mode='manifest', total=expected_segments, passed=indexed, rejected=0, review=0,
        processed=indexed, rate=indexed/expected_segments if expected_segments else None,
        rate_label='已导入比例', progress_rate=completed/batches,
        status='completed' if stage0_done else 'running',
        status_label=f'已提交 {completed:,}/{batches:,} 个分片',
        reasons=[], chips=[], note='记录已校验并导入的清洗片段。',
    )]
    for number, (definition, record) in enumerate(zip(pipeline_rules(rule_text), records), 1):
        if (not isinstance(record, dict) or record.get('stage') != definition['number']
                or record.get('path') != STEPS[number-1][0]):
            return
        count, expected = record.get('completed_units'), record.get('total_units')
        if (type(count) is not int or type(expected) is not int or expected != (1 if number == 9 else batches)
                or not 0 <= count <= expected):
            return
        total, passed, review = (record.get('total'), record.get('passed'), record.get('review', 0))
        if count and (any(type(value) is not int for value in (total, passed, review))
                      or review < 0 or not 0 <= passed <= total - review):
            return
        finished = count == expected and record.get('state') == 'complete'
        status = 'completed' if finished else 'running' if count else 'pending'
        label = (f'已提交 {count:,}/{expected:,} 个分片' if count else '待提交分片')
        if number == 9:
            label = '全集去重已完成' if finished else '待全集去重'
        stage = dict(
            definition, directory=record['path'], unit='清洗片段' if number == 1 else '候选片段',
            mode='strict', status=status, status_label=label, formal_commit=True,
            total=total if count else None, passed=passed if count else None,
            rejected=total-passed-review if count else None, review=review if count else None,
            rate=passed/total if count and total else None, rate_label='已提交片段留存率',
            progress_rate=count/expected, reasons=[],
        )
        counts = record.get('reasons')
        labels = {'high_cer': '两份独立转写的字符差异率超过 5%',
                  'empty_independent_transcript': '至少一份独立转写为空'} if number == 6 else {}
        if isinstance(counts, dict):
            stage['reasons'] = [dict(name=labels.get(reason) or quality_reason_label(reason, {}), count=hits)
                                for reason, hits in counts.items()
                                if isinstance(reason, str) and type(hits) is int and hits > 0]
        if number == 6:
            stage.update(title='双模型转写一致性', model='Qwen3-ASR-1.7B / Whisper large-v3',
                         chips=['两份日语独立转写均非空', '字符差异率 ≤5%'],
                         rules='规范化后计算字符编辑距离，分母取两份转写中较长一份的字符数。',
                         review_condition=None)
        if number == 7 and record.get('policy') == 'accept_all_s6_passed':
            stage.update(model='批次放行', status_label='全量放行',
                         chips=['沿用 S06 原切点', '不以首尾余量筛除'],
                         rules='本批 S06 通过的原切片全部进入 S08，保留原切点。',
                         note='本轮跳过首尾边界余量判定。', review_condition=None)
        if number == 8:
            stage.update(chips=[CHIPS[7][1], '含上下限'])
        stages.append(stage)
    finished_steps = sum(stage['status'] == 'completed' for stage in stages[1:])
    complete = stage0_done and finished_steps == 9
    dataset.update(stages=stages, recorded_route=[stage['id'] for stage in stages[1:]], stop_after='s9',
                   status='全量已完成至 S09' if complete else f'全量 · {finished_steps}/9 步已完成',
                   status_code='screening_complete' if complete else 'in_progress',
                   full_run_progress=dict(total_batches=batches, finished_steps=finished_steps, complete=complete))


YODAS_JA_ID = 'yodas3-ja-spk080'
EMILIA_YODAS_JA_ID = 'emilia-yodas-ja'


JVS_JA_ID = 'jvs-ja'
JA_SCREENING = {
    YODAS_JA_ID: ('YODAS3', 'spk080', 9, 'global_groups'),
    EMILIA_YODAS_JA_ID: ('Emilia-YODAS', 'cleaned-ja', 9, 'video_groups'),
    JVS_JA_ID: ('JVS', 'reading-ovrl34', 8, 'groups'),
}


def _ja_screening(rule_text, dataset_id):
    """Expose committed counts only, up to each dataset's last requested stage."""
    name, version, last, group_key = JA_SCREENING[dataset_id]
    emilia, jvs = dataset_id==EMILIA_YODAS_JA_ID, dataset_id==JVS_JA_ID
    run = Path('screening_runs')/version
    folder = ROOT/'work/japanese'/name/run
    report = _stage_json(folder/'screening-status.json')
    manifest = folder.parent/'reading' if jvs else folder
    meta = _stage_json(manifest/'s00_manifest/summary.json')
    if jvs:
        replay = _stage_json(folder/'s04-replay.json')
        if not replay or replay.get('config') != dict(min_sig=3.5, min_bak=4., min_ovrl=3.4):
            return None
    if not (report and meta and report.get('s00') == meta and meta.get('state')=='complete'
            and meta.get('dataset')==report.get('dataset')==name and meta.get('version')==manifest.name and meta.get('language')=='ja'
            and meta['source_sha256']==report['source_sha256']):
        return None
    stages = report['stages']
    batches = meta['total_batches']
    audit = _stage_json(folder/'screening-audit.json')
    done = bool(audit and audit.get('checks')=='ok' and audit['stages']==stages and len(stages)==last
                and report.get('state')=='complete' and all(r['batches']==batches for r in stages)
                and audit['files_verified']==stages[-1]['passed'] and audit['input_rows']==meta['total'])
    if not 8<=len(stages)<=last or any(
            r['stage']!=f'S{i:02d}' or not 0<=r['batches']<=batches or not 0<=r['passed']<=r['total']
            for i,r in enumerate(stages,1)):
        return None
    summary = dict(video_scope=emilia,reading=jvs,steps=last+1,last=f'S{last:02d}', batches=batches, shards=meta['shards'], checked_at=report['checked_at'],
                   hours=round(meta['duration_s']/3600,2), complete=done, processed=stages[0]['total'],
                   late_batches=stages[7]['batches'], late_passed=stages[7]['passed'])
    if done:
        summary.update(clips=stages[-1]['passed'], groups=audit[group_key], ge58=audit['groups_ge58s'],
                       ge60=audit['groups_ge60s'], kept_hours=round(stages[-1]['passed_duration_s']/3600,2))
    label = f'已完成至 S{last:02d}' if done else (f'S{last:02d} 核验中' if len(stages)==last and stages[-1]['batches']==batches else f"S08 已提交 {stages[7]['batches']}/{batches} 批")
    ds = _pending_dataset(dataset_id,name,label,source=meta['source_files'],source_segments=meta['total'],
                          default_tab='progress',stop_after=f's{last}',recorded_route=[f's{i}' for i in range(1,last+1)],
                          private_review=True,listening_available=False,stage_listening_available=False,
                          yodas_ja_summary=summary)
    ds.update(label='YODAS3 · spk080' if dataset_id==YODAS_JA_ID else name,status_code='screening_complete' if done else 'screening_in_progress')
    ds['stages'].append(dict(id='s0',number='S00',title='筛选输入核验',model='已清洗的 MP3 清单' if emilia else 'spk080 清单',unit='输入片段',
        mode='manifest',directory=str(run/'s00_manifest'),status='completed',status_label='已核验',
        total=meta['total'],processed=meta['total'],passed=meta['total'],rejected=0,review=0,
        rate=1.,progress_rate=1.,rate_label='核验通过率',reasons=[],chips=['仅保留已通过清洗的片段','原始 MP3 定位' if emilia else '原始 WebM 定位'],
        note=f"共 {meta['source_videos']:,} 个源视频，保留视频内的说话人标签。" if emilia else '保留视频内和跨视频说话人标签，按清单中每句起止时间截取。'))
    if jvs:
        ds['stages'][0].update(model='JVS v1 原始朗读清单',chips=['普通朗读','原音与原文编号匹配'],
                               note='按原始说话人编号分批，仅选 parallel100 和 nonpara30，排除耳语和假声。')
    definitions={r['id']:r for r in pipeline_rules(rule_text)}
    for i,r in enumerate(stages,1):
        n=r['batches']
        if not n or (i==9 and not done):
            continue
        key=f's{i}'
        total,passed=r['total'],r['passed']
        review=audit['late_reasons'].get('s8_speech_rate',{}).get('rate_calculation_error',0) if done and i==8 else 0
        stage=dict(definitions[key],directory=str(run/STEPS[i-1][0]),mode='strict',unit='片段',formal_commit=True,
                   status='completed' if n==batches else 'running',status_label='已完成' if n==batches else f'已提交 {n}/{batches} 批',
                   total=total,passed=passed,rejected=total-passed-review,review=review,progress_rate=n/batches,
                   rate=passed/total if total else None,rate_label='已提交片段留存率',reasons=[])
        if i==2:
            stage.update(note='长片段可能拆成多句，S02 输入按拆分后判定的候选数计算。')
        elif i==4 and jvs:
            criteria = ['SIG ≥ 3.5', 'BAK ≥ 4.0', 'OVRL ≥ 3.4']
            stage.update(chips=criteria, recorded_criteria=criteria, rules='、'.join(criteria)+'，三项均达标才通过。',
                         note='复用原始 DNSMOS 评分，仅调整 JVS 的 OVRL 门槛。')
        elif i==6 and jvs:
            stage.update(title='转写与原文核对',model='Qwen3-ASR-1.7B',
                         chips=['独立日语转写','原文字符错误率 ≤5%'],review_condition=None,
                         rules='用独立转写与 JVS 朗读原文计算规范化字符错误率，逐句不超过 5%。')
        elif i==6:
            stage.update(title='双模型转写一致性',model='Qwen3-ASR-1.7B / Whisper large-v3',
                         chips=['独立日语转写','字符差异率 ≤5%'],review_condition=None,
                         rules='按规范化转写的字符编辑距离除以两份文本中较长一份的字符数。')
        elif i==7:
            stage.update(mode='waived',model='保留原切点',chips=['沿用 S02 切点','S06 通过后全部放行'],
                         rules='本批跳过首尾对齐。',review_condition=None)
        elif i==8:
            stage.update(chips=['日语语速 6.5–8.5 拍/秒','按有效人声时长计算'])
        elif i==9:
            stage.update(chips=['同一视频内按说话人标签去重' if emilia else '跨视频按 spk080 全局标签去重','至少 10 字，相似度 ≥90% 视为近似重复'],
                         note='仅为说话人标签，未进行 S10 声纹核验。')
        if i not in (6,7):
            stage['rules']='，'.join(stage['chips'])+'。'
        ds['stages'].append(stage)
    return ds


CASTBOX_JA_ID = 'castbox-ja-3ghwt0ke'
CASTBOX_EXTRA = 'castbox-ja-3ghwt0ke-20261218'
CASTBOX_WHOLE = 'castbox-ja-3ghwt0ke-whole'
CASTBOX_RUNS = {CASTBOX_JA_ID: 'voice-selection', CASTBOX_EXTRA: 'increment-20261218',
                CASTBOX_WHOLE: 'whole-sentence-20261218'}
CASTBOX_NAME = '3GHWT0KE(清洗后6000h)'
# Only issued WAVs from these batches are available to project reviewers.
JA_FINAL_LISTENING = {**dict.fromkeys(CASTBOX_RUNS, CASTBOX_NAME),
                      YODAS_JA_ID: 'YODAS3', EMILIA_YODAS_JA_ID: 'Emilia-YODAS'}
CASTBOX_EXTRA_PIN = 'b724f7d4b34b598552339478bfdfee11f4e1948dd22177de45ab93fd658cb3a9'


def _castbox_live(name, run, folder, manifest, rule_text):
    live = _stage_json(folder/'screening-status.json')
    if not (manifest and manifest.get('state')=='complete' and manifest.get('source_sha256')==CASTBOX_EXTRA_PIN
            and type(manifest.get('total')) is int and manifest['total'] > 0
            and type(manifest.get('total_batches')) is int and manifest['total_batches'] > 0
            and live and live.get('s00')==manifest and live.get('source_sha256')==CASTBOX_EXTRA_PIN
            and live.get('total_batches')==manifest['total_batches']):
        return None
    results = live['stages'][:8]
    count = manifest['total_batches']
    if (len(results)!=8 or results[0]['total'] > manifest['total']
            or any(r['stage']!=f'S{i:02}' or not 0<=r['batches']<=count or
            not 0<=r['passed']<=r['total'] for i,r in enumerate(results,1))):
        return None
    done = results[-1]['batches']
    dataset = _pending_dataset(CASTBOX_EXTRA, name, f'筛选中 · S08 已完成 {done}/{count} 批',
        source=manifest['source_files'], source_segments=manifest['total'], default_tab='progress',
        stop_after='s9', recorded_route=[f's{i}' for i in range(1,10)], private_review=True,
        listening_available=False, stage_listening_available=False)
    dataset.update(status_code='screening_in_progress', subset='增量',
        castbox_progress=dict(checked_at=live['checked_at'], batches=count, late_batches=done,
                              input_segments=manifest['total'], processed=results[0]['total']))
    if done==count:
        dataset['status']='S09 去重及核验中'
    dataset['stages'].append(_castbox_manifest(run,manifest['total']))
    defs = {r['id']:r for r in pipeline_rules(rule_text)}
    for i,r in enumerate(results,1):
        n=r['batches']
        if not n:
            continue
        key=f's{i}'
        s=dict(defs[key],directory=str(run/STEPS[i-1][0]),unit='候选片段',mode='strict',
               formal_commit=True,status='completed' if n==count else 'running',
               status_label=f'{n} / {count} 批',progress_rate=n/count,total=r['total'],passed=r['passed'],
               rejected=r['total']-r['passed'],review=0,rate=r['passed']/r['total'] if r['total'] else None,
               rate_label='已处理片段保留率',reasons=[],note='仅统计已完成批次，待最终核验后单列复核原因。')
        if i==6:
            s.update(title='双模型转写一致性',model='Qwen3-ASR-1.7B / Whisper large-v3',
                     chips=['独立日语转写','字符差异率 ≤5%'],rules='按两份转写中较长文本的字符数计算差异率。')
        elif i==7:
            s.update(mode='waived',model='沿用原切点',chips=['跳过首尾对齐'],rules='本批保留所有通过 S06 的片段。')
        elif i==8:
            s.update(chips=['日语语速 6.5–8.5 拍/秒','按有效人声时长计算'])
        dataset['stages'].append(s)
    return dataset


def _castbox_manifest(run,total):
    return dict(id='s0',number='S00',title='筛选输入核验',model='成品清单与来源映射',
                directory=str(run/'s00_manifest'),unit='输入片段',mode='manifest',status='completed',
                status_label='已核验',total=total,processed=total,passed=total,rejected=0,review=0,
                rate=1.,progress_rate=1.,rate_label='核验通过率',reasons=[],
                chips=['校验清单哈希','核对音频映射和片段边界'],
                note='按分片区分样本编号，保留源录音和局部说话人标签。')


def _castbox_whole(rule_text, run, folder):
    # Reuse the initial S10 and count no new source recordings.
    s10=folder/'s10_consistency'
    data=_stage_json(s10/'verification.json')
    parent=folder.parent/'voice-selection/s10_consistency/verification.json'
    ledger=s10/'passed.jsonl'
    comparison_file=s10/'prior-comparisons.json'
    if not (data and parent.is_file() and ledger.is_file() and comparison_file.is_file()
            and data.get('mode')=='verified_subset' and data.get('checks')=='ok'
            and data.get('parent_sha256')==hashlib.sha256(parent.read_bytes()).hexdigest()
            and data.get('sha256')==hashlib.sha256(ledger.read_bytes()).hexdigest()
            and data.get('files',{}).get('prior-comparisons.json')==hashlib.sha256(comparison_file.read_bytes()).hexdigest()):
        return None
    groups,clips,prior=(data.get(k) for k in ('verified_groups','passed','prior_voices'))
    if not all(type(value) is int and value>0 for value in (groups,clips,prior)):
        return None
    matches=_stage_json(comparison_file)
    if (groups!=data.get('feasible') or clips<groups*2 or clips!=sum(1 for _ in read_jsonl(ledger))
            or data.get('prior_comparisons')!=groups*prior or not isinstance(matches,dict) or len(matches)!=groups
            or any(not isinstance(r,dict) or r.get('hits') not in ([], 0)
                   or r.get('count')!=prior for r in matches.values())):
        return None
    dataset=_pending_dataset(CASTBOX_WHOLE,CASTBOX_NAME,'已核对首批声纹',private_review=True,
        listening_available=False,stage_listening_available=False,default_tab='progress',whole_sentence=True,
        recorded_route=['s10'],stop_after='s10')
    rule=next(d for d in pipeline_rules(rule_text) if d['id']=='s10')
    dataset.update(status_code='screening_complete',subset=f'整句补评 · {groups:,} 组',
        s10_summary={k:data[k] for k in ('verified_groups','passed','feasible','ge58','ge60','checked_at')})
    dataset['stages'].append(dict(rule, directory=str(run/'s10_consistency'), formal_commit=True, unit='片段',
        status='completed',status_label='已核验',mode='strict',progress_rate=1.,total=clips,passed=clips,rejected=0,
        review=0,rate=1.,rate_label='核验通过率',reasons=[],chips=['已通过 S10',f'{groups:,} 组共 {clips:,} 段',f'{groups*prior:,} 次声纹比较'],
        rules=f'复用已核验的分组，逐组与先前的 {prior:,} 个音色比较。',
        note='未发现超过复核阈值的相似组，源录音不重复计数。'))
    return dataset


def _castbox_ja(rule_text, batch=CASTBOX_JA_ID):
    # Stage samples remain private. Final listening is joined after the S12 audit.
    name = CASTBOX_NAME
    run = Path('screening_runs')/CASTBOX_RUNS[batch]
    folder = ROOT/'work/japanese'/name/run
    if batch == CASTBOX_WHOLE:
        return _castbox_whole(rule_text,run,folder)
    audit = _stage_json(folder/'screening-audit.json')
    manifest = _stage_json(folder/'s00_manifest/summary.json')
    if batch == CASTBOX_EXTRA:
        if not manifest or manifest.get('source_sha256')!=CASTBOX_EXTRA_PIN:
            return None
        if not audit:
            return _castbox_live(name,run,folder,manifest,rule_text)
    if not (audit and manifest and audit.get('dataset') == manifest.get('dataset') == name
            and audit.get('checks') == 'ok' and manifest.get('state') == 'complete'
            and audit.get('input_rows') == manifest.get('total')):
        return None
    results = audit['stages']
    if ([r['stage'] for r in results] != [f'S{i:02}' for i in range(1,10)]
            or any(r['batches'] != manifest['total_batches'] or not 0 <= r['passed'] <= r['total'] for r in results)
            or results[0]['total'] != audit['input_rows'] or results[-1]['passed'] != audit['files_verified']
            or any(a['passed'] != b['total'] for a,b in zip(results[1:],results[2:]))):
        return None
    final = results[-1]
    selection = dict(clips=final['passed'], hours=round(final['passed_duration_s']/3600,2),
                     groups=audit['local_groups'], multiple=audit['multi_clip_groups'],
                     ge58=audit['groups_ge58s'], ge60=audit['groups_ge60s'])
    dataset = _pending_dataset(batch, name, '已完成至 S09', source=manifest['source_files'],
                               source_segments=audit['input_rows'], default_tab='progress', stop_after='s9',
                               private_review=True, listening_available=False, stage_listening_available=False,
                               selection_summary=selection, recorded_route=[f's{i}' for i in range(1,10)])
    dataset['status_code']='screening_complete'
    dataset['subset']='增量' if batch==CASTBOX_EXTRA else '首批'
    stages=dataset['stages']
    stages.append(_castbox_manifest(run,audit['input_rows']))
    definitions={r['id']:r for r in pipeline_rules(rule_text)}
    labels={'too_slow':'语速过慢','too_fast':'语速过快','rate_calculation_error':'语速无法计算，待复核',
            'high_cer':'双模型转写差异率超过 5%','overlapping_speech':'人声重叠',
            'multiple_speakers_needs_alignment':'出现多位说话人','exact_duplicate':'局部组内转写相同'}
    for i,r in enumerate(results,1):
        key=f's{i}'
        directory=STEPS[i-1][0]
        reasons=audit['duplicate_reasons'] if i==9 else audit['late_reasons'].get(directory,{})
        review=reasons.get('rate_calculation_error',0)
        stage=dict(definitions[key],directory=str(run/directory),unit='候选片段',mode='strict',
                   formal_commit=True,status='completed',status_label='已完成',progress_rate=1.,
                   total=r['total'],passed=r['passed'],rejected=r['total']-r['passed']-review,review=review,
                   rate=r['passed']/r['total'] if r['total'] else None,rate_label='保留率',
                   reasons=[dict(name=labels.get(k,k),count=v) for k,v in reasons.items()])
        if i==2:
            stage.update(input_total=results[0]['passed'],input_unit='输入片段',
                         note='长录音经人声活动检测后可能拆成多个候选片段，保留率按拆分后的判定数计算。')
        elif i==6:
            stage.update(title='双模型转写一致性',model='Qwen3-ASR-1.7B / Whisper large-v3',
                         chips=['独立日语转写','字符差异率 ≤5%'],review_condition=None,
                         rules='比较两份规范化的转写，以较长文本的字符数为分母。')
        elif i==7:
            stage.update(mode='waived',model='沿用原切点',status_label='全部放行',review_condition=None,
                         chips=['保留原切点','跳过首尾对齐'],rules='本批保留所有通过 S06 的片段。')
        elif i==8:
            stage.update(chips=['日语语速 6.5–8.5 拍/秒','按有效人声时长计算'])
        elif i==9:
            stage.update(note='S09 仅在同一分片、同一源录音和同一局部说话人标签内去重。',
                         chips=['局部说话人组内去重','相同文本','至少 10 字且相似度 ≥90%'])
        stages.append(stage)
    trial = _stage_json(folder/'s10_trial/verification.json')
    if not (trial and trial.get('state') == 'complete' and trial.get('mode') == 'trial'
            and trial.get('formally_accepted') is False and trial.get('input_sha256') == final['passed_sha256']
            and trial.get('total') == final['passed'] and trial.get('pairs') == final['passed']*(final['passed']-1)//2):
        return dataset
    counts = trial['clip_counts']
    review_labels = {'similar_group_review':'与其他组声纹相近', 'short':'组内时长不足 58 秒',
                     'no_second_clip':'缺少第二段不同文本', 'internal_low':'片段内部声纹差异较大'}
    review = sum(counts.get(k,0) for k in review_labels)
    passed, rejected = counts['candidate'], counts.get('duplicate_text',0)
    if (passed != trial['candidate_clips'] or passed+review+rejected != final['passed']
            or not 0 <= trial['ge60'] <= trial['candidate_groups'] <= trial['ge58_before_centroid_review']):
        return dataset
    selection['trial'] = dict(groups=trial['candidate_groups'], clips=passed, ge60=trial['ge60'],
                              before_review=trial['ge58_before_centroid_review'], across=trial['multiple_episodes'])
    dataset.update(status='S10 试跑完成，待复核', stop_after='s10')
    dataset['recorded_route'].append('s10')
    stages.append(dict(id='s10', number='S10', title='声纹分组试跑', model='WeSpeaker SimAMResNet100',
                       directory=str(run/'s10_trial'), unit='候选片段', mode='trial', trial=True,
                       status='awaiting_review', status_label='试跑完成，待复核', progress_rate=1.,
                       total=trial['total'], processed=trial['total'], passed=passed, rejected=rejected, review=review,
                       rate=passed/trial['total'], rate_label='试跑候选占比', threshold=trial['threshold'],
                       chips=['逐窗核对声纹','合组后文本去重','预计时长 ≥58 秒','相近组单列复核'],
                       reasons=[dict(name='合组后文本重复',count=rejected)],
                       review_condition='相近组和片内声纹差异较大的片段需复核，证据或时长不足的组暂留。',
                       review_reasons=[dict(name=v,count=counts.get(k,0)) for k,v in review_labels.items()],
                       note=f"比较 {trial['windows']:,} 个声纹窗口，覆盖 {trial['pairs']:,} 对片段。"
                            "先按局部标签和源录音核验，再跨录音匹配。文件名前缀只用于查找候选。"
                            "跨前缀须双向最佳匹配，组间最低余弦至少 0.80。沿用的日语阈值尚未在本批校准。"))
    return dataset


def _attach_ja_s10(dataset, rule_text):
    """Publish committed screening aggregates without exposing stage recordings."""
    key = dataset['id']
    if key == CASTBOX_WHOLE:
        return
    version = CASTBOX_RUNS[key] if key in CASTBOX_RUNS else JA_SCREENING[key][1]
    run = Path('screening_runs')/version
    root = ROOT/'work/japanese'/dataset['name']/run
    result = _stage_json(root/'s10_consistency/verification.json')
    source = _stage_json(root/'s9_text_dedup/verification.json')
    previous = {s['id']:s for s in dataset['stages'] if s['id'] != 's10'}
    if not (source and result and result.get('checks') == 'ok' and result.get('state') == 'complete'
            and result.get('mode') == 'pipeline' and result.get('run') == version
            and result['dataset'] == source['dataset'] == dataset['name']
            and result['input_sha256'] == source['passed_sha256']
            and result['sha256'] == result['files']['passed.jsonl']
            and result['total'] == source['passed'] == result['passed'] + result['review'] + result['rejected']
            and result['total'] == sum(result['clip_counts'].values())
            and result['pairs'] == result['total']*(result['total']-1)//2
            and 0 <= result['feasible'] <= result['ge58'] <= result['verified_groups'] <= result['passed']//2):
        return
    definitions = {r['id']:r for r in pipeline_rules(rule_text)}
    if key == JVS_JA_ID:
        audit = _stage_json(root/'screening-audit.json')
        if not (audit and audit['passed_sha256'] == source['input_sha256'] and source.get('checks') == 'ok'
                and previous.get('s8',{}).get('passed') == source['total']):
            return
        previous['s9'] = dict(definitions['s9'], directory=str(run/'s9_text_dedup'), unit='片段',
            mode='strict', formal_commit=True, status='completed', status_label='已完成', progress_rate=1.,
            total=source['total'], passed=source['passed'], rejected=source['total']-source['passed'], review=0,
            rate=source['passed']/source['total'], rate_label='保留率', reasons=[],
            note='按 JVS 官方说话人编号，在同一编号内对独立转写去重。')
    elif previous.get('s9',{}).get('passed') != source['passed']:
        return
    elif key not in CASTBOX_RUNS:
        previous['s9']['note']='S09 按原说话人标签去重，声纹一致性在 S10 单独核验。'
    scope = {
        CASTBOX_JA_ID:'先核验录音内标签，再跨录音聚类。跨前缀须双向最佳匹配，最低分至少 0.80，领先次选至少 0.02，且双方各有至少两段。',
        YODAS_JA_ID:'按 spk080 全局编号跨视频比对。同一编号内拆出的冲突片段和跨编号相似组单列复核。',
        EMILIA_YODAS_JA_ID:'先核验视频内标签，再跨视频比对。与日语 YODAS3 逐段比对，疑似重合的组单列复核。',
        JVS_JA_ID:'按 JVS 官方说话人编号核验，不跨编号合并。',
    }[CASTBOX_JA_ID if key in CASTBOX_RUNS else key]
    if key == CASTBOX_EXTRA:
        prior = result.get('prior_voices')
        if (type(prior) is not int or prior <= 0
                or result.get('prior_comparisons') != prior*(result['verified_groups']+result['review_groups'])):
            return
        scope += f'再与先前的 {prior:,} 个音色逐组比较，组中心余弦相似度达到同一阈值的组单列复核。'
    counts=result['clip_counts']
    reasons={'internal_low':'片段内声纹不一致','duplicate_text':'合组后文本重复'}
    review={'no_second_clip':'缺少第二段不同文本','label_conflict':'同标签内声纹冲突',
            'similar_group_review':'与其他组的声纹相近','yodas3_overlap':'与 YODAS3 声纹相近',
            'prior_castbox_overlap':'与首批已交付音色声纹相近'}
    def reason_list(names):
        return [dict(name=v,count=counts[k]) for k,v in names.items() if counts.get(k)]
    stage=dict(definitions['s10'], directory=str(run/'s10_consistency'), formal_commit=True, unit='片段',
        mode='strict', status='completed', status_label='已完成', progress_rate=1.,
        total=result['total'], passed=result['passed'], rejected=result['rejected'], review=result['review'],
        rate=result['passed']/result['total'], rate_label='声纹核验保留率', threshold=result['threshold'],
        chips=['至少两段不同文本', '逐窗两两比对', f"最低余弦 ≥ {result['threshold']:.5f}"],
        rules=scope+'每组至少两段不同文本，所有片段内和片段间的窗口对都须达到日语基线。',
        reasons=reason_list(reasons), review_reasons=reason_list(review),
        review_condition='证据不足或疑似重复的片段不计入通过组。',
        note=f"核验 {result['windows']:,} 个窗口，比较 {result['pairs']:,} 对片段。沿用日语校准阈值，未在本批单独校准。")
    dataset.update(status='已完成至 S10',status_code='screening_complete',stop_after='s10',
        recorded_route=[f's{i}' for i in range(1,11)],stages=[*previous.values(),stage],
        s10_summary={k:result[k] for k in ('passed','verified_groups','ge58','ge60','feasible','review','review_groups',
            'priority_groups','similar_ge58','yodas3_pairs','prior_voices','prior_hits','prior_new_holds','checked_at') if k in result})
    if 'selection_summary' in dataset:
        dataset['selection_summary'].pop('trial',None)
    if 'yodas_ja_summary' in dataset:
        dataset['yodas_ja_summary'].update(steps=11,last='S10',clips=result['passed'],groups=result['verified_groups'],
            ge58=result['ge58'],ge60=result['ge60'],kept_hours=round(result['passed_duration_s']/3600,2),
            checked_at=result['checked_at'])



def _attach_ja_ref_and_eval(dataset, base, rule_text):
    if not dataset.get('s10_summary'):
        return
    run=Path(dataset['stages'][-1]['directory']).parent
    ledger=base/run/'reference_duration'
    audit=_stage_json(ledger/'verification.json')
    if not (audit and audit.get('input_sha256')==_stage_json(base/run/'s10_consistency/verification.json')['sha256']
            and audit.get('reference_loudness_policy')=='segment_mean'
            and audit['s10_groups']==dataset['s10_summary']['verified_groups']
            and audit['passed']==audit['loudness_aligned_references']==dataset['s10_summary']['feasible']
            and audit['passed_sha256']==hashlib.sha256((ledger/'passed.jsonl').read_bytes()).hexdigest()):
        return
    definitions={s['id']:s for s in pipeline_rules(rule_text)}
    if not _japanese_references(dataset,base,run/'reference_duration',definitions['reference'],False):
        return
    total,kept=audit['s10_groups'],audit['passed']
    excluded=total-kept
    dataset['stages'][-1].update(total=total,rejected=excluded,rate=kept/total,
        reasons=[dict(name='完整句无法组合至 58–65 秒',count=excluded)] if excluded else [],
        note=f"按原音取回 {audit['selected_passed_segments']:,} 段，逐段核对分析波形。{kept:,} 份参考音频通过响度和采样数检查。")
    if dataset.get('whole_sentence'):
        stage=dataset['stages'][-1]
        stage['recorded_criteria'].append('优先接近 65 秒，可超过 65 秒')
        stage.update(rules='至少 58 秒，按完整句组合，优先接近 65 秒。保留超过 65 秒的完整句。',
            note='按组内平均响度对齐，保留完整句。')
    elif dataset['id']==JVS_JA_ID:
        stage=dataset['stages'][-1]
        stage['recorded_criteria'].append('优先接近 65 秒，可超过 65 秒')
        stage.update(rules='至少 58 秒，优先选取接近 65 秒的完整句组合，保留句尾。',
                     chips=['至少 58 秒', '优先接近 65 秒，可超过', '完整句间隔 75 毫秒'],
                     reasons=[dict(name='全部片段合计不足 58 秒',count=excluded)] if excluded else [])
    elif dataset['id'] in (CASTBOX_JA_ID, CASTBOX_EXTRA):
        short=total-dataset['s10_summary']['ge58']
        dataset['stages'][-1]['reasons']=[dict(name='全部片段合计不足 58 秒',count=short)] if short else []
        if excluded>short:
            dataset['stages'][-1]['reasons'].append(dict(name='当时超出 65 秒，另列首批补评',count=excluded-short))
    dataset.update(aligned_references=True,reference_total=total,duration_rejected=excluded,
                   status='REF 已核验' if kept else 'REF 无达标组合',stop_after='reference',
                   planned_s12_backend='qwen3_omni')
    dataset['recorded_route'].append('reference')
    if not kept:
        return
    s11=run/'s11_clone_minimax'
    verified=_stage_json(base/s11/'inputs-verified.json')
    if not (verified and verified['ref_passed_sha256']==audit['passed_sha256']
            and verified['requested_clips']==kept*50 and verified['reference_wavs_verified']==kept):
        return
    _planned_s11(dataset,base,s11,definitions['s11'],language='ja')
    if dataset['stages'][-1]['id']!='s11':
        return
    dataset.update(stop_after='s12')
    dataset['recorded_route'].extend(['s11','s12'])
    stage=dataset['stages'][-1]
    if not stage['evaluation_finalized']:
        # Read committed generation receipts; raw test WAVs stay on the synthesis host.
        _,targets=evaluation_plan(base/s11)
        generated=0
        for vid,expected in targets.items():
            path=base/s11/'generated'/vid/'results.csv'
            if path.is_file():
                with path.open(encoding='utf-8',newline='') as stream:
                    generated+=len({r['utt_id'] for r in csv.DictReader(stream)
                                    if r.get('status')=='ok' and r.get('utt_id') in expected and r.get('audio_sha256')})
        stage['generated_clips']=max(generated,stage['scored_clips'])
        stage['has_evaluation_output']=bool(stage['generated_clips'])
        dataset.update(status='S11 评测中' if generated else 'REF 已核验，待合成')



def _ja_50000h(rule_text, live=False):
    base = ROOT / 'work/japanese/ja_50000h'
    path = base / 'screening-results.json'
    try:
        metadata, screening = _ja_50000h_prescreen(path, path.stat().st_mtime_ns)
        total, valid = metadata['total_segments'], metadata['valid_metadata_segments']
        prescreen = dict(
            target_seconds=metadata['reference_target_seconds'],
            labels=metadata['speaker_labels_capable_of_60_seconds_including_join_gaps'],
            min_cut_seconds=metadata['existing_duplexchat_frontend_diagnostic_min_input_seconds'],
            labels_with_min_cut=metadata['speaker_labels_capable_of_60_seconds_from_inputs_at_least_5_seconds'],
        )
    except (FileNotFoundError, PermissionError, json.JSONDecodeError, KeyError):
        return None
    dataset = _pending_dataset(
        'ja-50000h', 'ja_50000h', '清洗清单已核验 · 全量待提交', source=metadata.get('source_files_indexed'),
        source_segments=total, source_hours=metadata.get('valid_cleaned_hours'),
        source_speaker_labels=metadata.get('speaker_labels_in_delivery'),
        metadata_prescreen=prescreen, default_tab='progress', listening_available=False,
    )
    dataset['stages'].append(dict(
        id='s0', number='S00', title='清洗清单核验', model='切片与来源索引', directory='.',
        unit='清洗片段', mode='manifest', status='completed', status_label='清单核验完成',
        total=total, processed=total, passed=valid, rejected=total-valid, review=0,
        rate=valid/total if total else None, rate_label='核验通过率', progress_rate=1.,
        reasons=[], chips=[f"参考时长目标 {prescreen['target_seconds']:g} 秒"],
        note='按清洗切片的累计时长和拼接间隔估算各说话人标签的可组装时长。',
    ))
    _ja_50000h_full_progress(dataset, _stage_json(base / 'full-run-progress.json'), rule_text)

    active = _stage_json(base / 'active_screening.json')
    if (active and dataset.get('full_run_progress', {}).get('complete')
            and active.get('run_directory') == 'screening_runs/full-s00-s09-s07-pass-20261210'
            and active.get('s11_backend') == 'minimax'):
        run = Path(active['run_directory'])
        summary = _stage_json(base/run/'s10_consistency/summary.json')
        if not summary or summary['total'] != dataset['stages'][-1]['passed']:
            return dataset
        defs = {stage['id']:stage for stage in pipeline_rules(rule_text)}
        reasons = {'within_clip_inconsistent':'片段内声纹不一致', 'await_second_clip':'仅有一个片段',
                   'no_consistent_pair':'未找到一致片段', 'secondary_cluster_too_short':'次组时长不足',
                   'possible_duplicate_voice':'跨组声纹相近，待复核'}
        dataset['stages'].append(dict(defs['s10'], directory=str(run/'s10_consistency'),
            total=summary['total'], passed=summary['passed'], rejected=summary['rejected'],
            review=summary['review'], rate=summary['passed']/summary['total'], mode='strict',
            unit='候选片段', rate_label='保留率', model='WeSpeaker · 日语校准',
            chips=['按 speaker_global 初分组', f"余弦相似度 ≥ {summary['threshold']:.6f}", '跨组相似待复核'],
            rules='按全局标签初分组，逐段和组内两两核对声纹。相似度不足时拆组，跨组声纹相近的候选另留复核。',
            note=f"{summary['total_labels']:,} 个原始标签中，保留 {summary['verified_groups']} 个一致组进入 REF。",
            reasons=[dict(name=reasons.get(k,k),count=v) for k,v in summary['reason_counts'].items()]))
        dataset.update(private_review=True, aligned_references=True, listening_available=live,
                       stage_listening_available=True, planned_s12_backend=active['s12_backend'],
                       recorded_route=active['stage_route'], screening_run=str(run), stop_after=active['stop_after'])
        if _japanese_references(dataset, base, run/'reference_duration', defs['reference'], live):
            _planned_s11(dataset, base, run/'s11_clone_minimax', defs['s11'], language='ja')
            dataset['sentence_results_available'] = bool(dataset.get('selected_clips'))
        return dataset
    relative = screening.get('pilot_report')
    if not relative:
        return dataset
    pilot_path = (ROOT / relative).resolve()
    if not pilot_path.is_relative_to((base / 'screening_runs').resolve()):
        return dataset
    pilot = _stage_json(pilot_path) or {}
    if pilot.get('status') != 'pilot_complete_s01_to_s04':
        return dataset

    sample_count = pilot['sample']['sample_count']
    handoff = pilot['s04_handoff']
    device = pilot['execution']['device']
    dataset['screening_pilot'] = dict(sample_count=sample_count, passed=handoff['passed_candidates'],
                                      passed_seconds=handoff['candidate_duration_seconds'])
    if dataset.get('full_run_progress'):
        return dataset
    dataset.update(status='试跑完成 · 全量待提交', status_code='pilot_complete',
                   recorded_route=['s1', 's2', 's3', 's4'])
    run_directory = str(pilot_path.parent.relative_to(base.resolve()))
    for index, definition in enumerate(pipeline_rules(rule_text)[:4], 1):
        result = pilot['stages'][f's{index:02}']
        config = result['pipeline_summary']['config']
        count, passed = result['evaluated'], result['passed']
        criteria = [label.format(config[key]) for key, _, label in NUMERIC_RULES[index] if key in config]
        dataset['stages'].append(dict(
            definition, directory=run_directory, mode='strict', trial=True,
            unit='试跑片段', input_total=result['upstream'], input_unit='试跑片段',
            total=count, passed=passed, rejected=result['rejected'], review=0,
            rate=passed/count if count else None, rate_label='试跑留存率', recorded_criteria=criteria,
            backend=device, reasons=[dict(name=quality_reason_label(key, config), count=value)
                                     for key, value in result['reasons'].items()],
            note=f"远端试跑判定 {count:,} 段，保留 {passed:,} 段。本步耗时 {result['wall_seconds']:g} 秒。",
        ))
    return dataset


def yodas_formal_pair_directory(base):
    config = (_stage_json(base/'execution_order.json') or {}).get('s10', {})
    stage_config=_stage_json(base/'s10_consistency/run_config.json') or {}
    score_path=stage_config.get('score_dir') or config.get('pair_score_directory')
    if not score_path:
        return None
    folder = (base/score_path/'listening_examples').resolve()
    if folder.is_relative_to((base/'screening_runs').resolve()):
        return folder
    return None


@lru_cache(maxsize=16)
def _s6_coordinator_events(path, revision):
    """Read dispatch events from the S05–S09 coordinator on the primary host."""
    failed=False
    restarted=False
    dispatched={}
    first_dispatch=None
    with path.open(encoding='utf-8',errors='replace') as events:
        for line in events:
            if not line.endswith('\n'):
                continue
            if line.startswith('RuntimeError: s6 lane ') and ' repeatedly failed on ' in line:
                failed=True
                restarted=False
                dispatched.clear()
                first_dispatch=None
            if not failed:
                continue
            if line.startswith('Waiting for sealed S04'):
                restarted=True
            fields=line.split()
            if len(fields)<4 or fields[1]!='s6':
                continue
            if fields[2:4]==['started','lane'] and len(fields)>=5:
                restarted=True
                dispatched[fields[4]]=True
                if first_dispatch is None:
                    first_dispatch=fields[0]
            elif fields[2:4] in (['worker','exit'],['contention','or']):
                dispatched.pop(fields[-1],None)
            elif fields[2:4]==['finished','lane'] and len(fields)>=5:
                dispatched.pop(fields[4],None)
    return failed,restarted,bool(dispatched),first_dispatch


@lru_cache(maxsize=16)
def _s6_recovery_baseline(base,dispatch):
    """The publishing host and GPU workers can have different clocks."""
    progress=_stage_json(base/'s6_asr/progress.json') or {}
    return progress.get('sources_processed')


def _attach_yodas_s6_health(dataset,base):
    stage=next((s for s in dataset['stages'] if s['id']=='s6' and s.get('status')=='running'),None)
    if stage is None:
        return
    journal=base/'.scratch/middle/logs/coordinator.log'
    try:
        stat=journal.stat()
        failed,restarted,active,start=_s6_coordinator_events(journal,(stat.st_ino,stat.st_mtime_ns,stat.st_size))
    except (FileNotFoundError,PermissionError):
        return
    if not failed:
        return
    if not restarted:
        stage['status']='failed'
        label='执行中断'
        note='转写任务反复退出，协调器已停止。'
    elif not active:
        label='已重启，等待调度'
        note='协调器已重新启动，等待转写任务或分区汇总。'
    else:
        baseline=_s6_recovery_baseline(base,start)
        if baseline is not None and stage['sources_processed']>baseline:
            label='转写已恢复'
            note='重新派发后，转写进程已写入新的判定。'
        else:
            label='已重新派发，等待新判定'
            note='转写任务已重新派发，等待新的结果写入。'
    stage.update(runtime_label=label,note=note)
    dataset.update(status=f'S06 {label}',status_code='failed' if stage['status']=='failed' else 'in_progress')



YODAS335_ID='yodas3-es-ovrl335'
YODAS335_PATH=ROOT/'work/spanish/YODAS3/increment-ovrl335'


def _yodas335(rule_text,live):
    base=YODAS335_PATH
    replay=_stage_json(base/'s4_dnsmos/verification.json')
    carry=_stage_json(base/'carryover/verification.json')
    if not replay or not carry:
        return None
    dataset=_dataset(YODAS335_ID,'YODAS3',base,rule_text,live,subset='OVRL 3.35 增量')
    dataset.update(default_tab='progress',private_review=True,listening_available=False,
                   stage_listening_available=False,planned_s12_backend='qwen3_omni',
                   increment_count=replay['passed'],carryover_count=carry['available'],
                   planned_rate_criteria=['每分钟 110–200 词','每秒 4.5–8.5 个音节'])
    first=next(stage for stage in dataset['stages'] if stage['id']=='s4')
    first.update(note=f"仅复核原三批 S04 未通过的片段。此前通过的 {replay['previous_passed_untouched']:,} 段均保留。",input_stage_directory=None)
    join=_stage_json(base/'joint/s9_text_dedup/verification.json')
    if join:
        dataset['joint_count']=join['passed']
        stage=next((stage for stage in dataset['stages'] if stage['id']=='s10'),None)
        if stage:
            stage.update(input_total=join['passed'],input_unit='合并后片段',
                         note=f"新增 {join['new']:,} 段，原三批待配对或时长不足 {join['carryover']:,} 段。仅在同一原录音内配对。")
        else:
            dataset.update(status='S10 声纹核验中',status_code='in_progress')
            current=_stage_json(base/'s10_feature_progress.json') or {}
            if current.get('source_total')==join['new']:
                done=join['carryover']+current['sources_processed']
                definition=next(r for r in pipeline_rules(rule_text) if r['id']=='s10')
                dataset['stages'].append(dict(definition,directory='joint/s10_consistency',mode='strict',status='running',
                    feature_progress=True,sources_processed=done,source_total=join['passed'],total=join['passed'],
                    passed=None,rejected=None,review=None,rate=None,rate_label='保留率',unit='候选片段',reasons=[],
                    note=f"已复用 {join['carryover']:,} 段经核验的历史声纹。新增片段提取后会在各自原录音内重新分组。"))
    allow=_stage_json(base/'reference-aligned/s10_consistency/verification.json')
    if allow:
        dataset.update(status='REF 参考音频组装中',status_code='in_progress',held_groups=allow['held_for_review'])
    ref=Path('reference-aligned/s10_reference_duration')
    if allow and not (base/ref/'source-pcm-verification.json').is_file():
        definition=next(r for r in pipeline_rules(rule_text) if r['id']=='reference')
        dataset['stages'].append(dict(definition,directory=str(ref),mode='strict',status='running',
            assembly_running=True,total=allow['verified_groups'],unit='音色组',passed=None,rejected=None,review=None,
            rate=None,rate_label='保留率',reasons=[],note='仅组装未与既有参考音色匹配的声纹组，逐段对齐响度，最低 58 秒。'))
    if (base/ref/'source-pcm-verification.json').is_file() and (base/ref/'verification.json').is_file():
        defs={d['id']:d for d in pipeline_rules(rule_text)}
        _japanese_references(dataset,base,ref,defs['reference'],False)
        dataset.update(aligned_references=True,status='REF 已完成',status_code='screening_complete')
        _planned_s11(dataset,base,ref.parent/'s11_clone_minimax',defs['s11'],language='es')
        stage=dataset['stages'][-1]
        if stage['id']=='s11' and stage['requested_clips'] and not stage['evaluation_finalized']:
            _yodas335_s11_status(dataset,stage,(base/stage['directory']/'generation.lock').is_file())
    return dataset


def _yodas335_s11_status(dataset,stage,started):
    # A prepared MiniMax plan can wait for approval before the first request.
    total,generated,scored=stage['requested_clips'],stage['generated_clips'],stage['scored_clips']
    if not (started or generated or scored):
        dataset.update(status='REF 已完成 · S11 待启动',status_code='in_progress')
        stage['plan_only']=True
    elif generated<total:
        dataset['status']=f'S11 已合成 {generated:,}/{total:,} 句'
    elif scored<total:
        dataset['status']=f'S11 已评分 {scored:,}/{total:,} 句'
    else:
        dataset['status']='S11 已评分 · 待汇总'


def _spanish_yodas(batch_id, rule_text, live):
    base = AUDIO_BATCHES[batch_id]
    span = base.name.removeprefix('shards-').replace('-', '–')
    dataset = _dataset(batch_id, 'YODAS3', base, rule_text, live, subset=f'分片 {span}')
    dataset['default_tab'] = 'progress'
    if live and batch_id in SPANISH_YODAS_BATCHES and dataset.get('stop_after')!='s4':
        stage = next((s for s in dataset['stages'] if s['id']=='s10'), None)
        if stage is None:
            progress=_stage_json(base/'s10_feature_progress.json') or {}
            upstream=next((s['passed'] for s in dataset['stages'] if s['id']=='s9'),None)
            done,expected=progress.get('sources_processed'),progress.get('source_total')
            if (progress.get('stage')=='s10' and progress.get('state') in {*CHECKPOINT_STATES,'complete'}
                    and type(done) is int and type(expected) is int and 0<=done<=expected==upstream):
                definition=next(r for r in pipeline_rules(rule_text) if r['id']=='s10')
                planned=(_stage_json(base/'execution_order.json') or {}).get('s10',{})
                chips=['仅在同一原录音内比对','同组至少两个不同台词的片段']
                if planned.get('threshold') is not None:
                    chips.insert(0,f"片内与片段间最低余弦 ≥ {planned['threshold']:g}")
                dataset['stages'].append(dict(definition,directory='s10_consistency',mode='strict',
                    status='running' if progress['state']=='complete' else progress['state'],
                    feature_progress=True,sources_processed=done,source_total=expected,total=expected,
                    passed=None,rejected=None,review=None,rate=None,rate_label='保留率',unit='候选片段',
                    input_stage_directory='s9_text_dedup',reasons=[],recorded_criteria=chips,
                    note=f'已提取 {done:,}/{expected:,} 段声纹。片内和同一原录音内的片段比对结束后发布判定。'))
        if stage and stage.get('threshold') is not None:
            threshold = stage['threshold']
            stage.update(recorded_criteria=[f'片内与同录音片段间最低余弦 ≥ {threshold:g}',
                                            '同组至少两个片段，组内按文本去重'],
                         chips=[f'最低余弦 ≥ {threshold:g}', '同一原录音内比较', '匿名声纹组'],
                         review_condition='缺少第二个可配对的片段时，保留录音供复核。')
            directory = yodas_formal_pair_directory(base)
            pairs = _stage_json(directory/'catalog.json') if directory else None
            if pairs and pairs.get('threshold')==threshold and pairs.get('examples'):
                dataset['s10_pair_threshold'] = threshold
        activity=_stage_json(base/'late_progress.json') or {}
        if (activity.get('stage')=='reference' and activity.get('state')=='running'
                and not any(s['id']=='reference' for s in dataset['stages'])):
            verified=_stage_json(base/'s10_consistency/verification.json') or {}
            groups=activity.get('groups')
            if type(groups) is int and groups==verified.get('verified_groups'):
                definition=next(r for r in pipeline_rules(rule_text) if r['id']=='reference')
                dataset['stages'].append(dict(definition,directory='s10_reference_duration',mode='strict',status='running',
                    assembly_running=True,total=groups,unit='音色组',passed=None,rejected=None,review=None,
                    rate=None,rate_label='保留率',reasons=[],input_stage_directory='s10_consistency',
                    note=f'按已验证的 {groups:,} 个声纹组组装参考音频，使用实际 WAV 时长检查一分钟门槛。'))
    _attach_yodas_manifest(dataset, base)
    if live:
        _attach_yodas_s6_health(dataset,base)
    if not any(stage['id']=='s0' for stage in dataset['stages']):
        activity=_stage_json(base/'s00_progress.json') or {}
        done,total=activity.get('sources_processed'),activity.get('source_total')
        parts,count=activity.get('completed_shards'),activity.get('shard_pairs')
        if (activity.get('stage')=='s0' and activity.get('state') in {*CHECKPOINT_STATES,'complete'}
                and all(type(v) is int for v in (done,total,parts,count)) and 0<=done<=total and 0<=parts<=count):
            state=activity['state'] if activity['state'] in CHECKPOINT_STATES else 'running'
            label=f"核验{CHECKPOINT_STATES[state]} · {parts:,}/{count:,} 片"
            dataset['stages'].insert(0,dict(id='s0',number='S00',title='录音清单核验',model='归档与元数据核对',
                directory='s0_manifest',unit='源录音',mode='manifest',status=state,status_label=label,
                total=total,processed=done,passed=None,rejected=None,review=None,evaluated=None,rate=None,
                rate_label='核验通过率',progress_rate=done/total if total else None,reasons=[],
                chips=['校验分片 SHA-256','匹配元数据、TAR 头和 WebM 签名'],
                note=f'已核对 {parts:,}/{count:,} 个分片，覆盖 {done:,}/{total:,} 条录音。整批核验完成后发布正式清单。'))
            dataset.update(status=f'S00 {label}',status_code='in_progress' if state=='running' else state)
    coverage = _stage_json(base / 'historical_coverage.json')
    if coverage:
        _attach_yodas_history(dataset, coverage, rule_text)
    if batch_id==SPANISH_YODAS_0201_ID:
        dataset.update(listening_available=False,stage_listening_available=False)
    if dataset.get('stop_after') in ('s9','s11'):
        dataset['schedule_note']=('本轮处理至 S09 文本去重，后续阶段未排期。'
                                  if dataset['stop_after']=='s9' else '本轮处理至 S11。S12 标注及正式交付未排期。')
        if not any(stage['id']=='s5' for stage in dataset['stages']):
            audit=_stage_json(base/'s4_dnsmos/verification.json') or {}
            cache=base/'.scratch/middle/candidate-cache'
            config=_stage_json(cache/'pcm_config.json') or {}
            native=_stage_json(base/'s5_diarize/run_config.json') or {}
            digest=audit.get('passed_sha256')
            count=audit.get('passed')
            if digest and type(count) is int and any(source.get('input_sha256')==digest for source in (config,native)):
                ready=_stage_json(cache/'pcm_complete.json') or {}
                if native.get('input_sha256')==digest:
                    label='模型筛选已初始化，等待首批判定'
                elif ready.get('input_sha256')==digest and ready.get('candidates')==count:
                    label='输入音频已就绪，等待模型筛选'
                else:
                    label='准备输入音频'
                dataset['s5_preparation']=dict(label=label,total=count)
                dataset.update(status=f'S05 {label}',status_code='in_progress')
        plan=_stage_json(base/'execution_order.json') or {}
        rate=plan.get('s8',{})
        if all(isinstance(rate.get(key),(float,int)) for key in ('min_wpm','max_wpm','min_syllables_per_second','max_syllables_per_second')):
            dataset['planned_rate_criteria']=[
                f"{rate['min_wpm']:g}–{rate['max_wpm']:g} 词/有效人声分钟",
                f"{rate['min_syllables_per_second']:g}–{rate['max_syllables_per_second']:g} 音节/有效人声秒"]
            if rate.get('inclusive_bounds'):
                dataset['planned_rate_criteria'].append('两项均含上下限')
    if batch_id==SPANISH_YODAS_0201_ID:
        dataset.update(private_review=True,stop_after='s12',planned_s12_backend='qwen3_omni',
                       recorded_route=[*(f's{i}' for i in range(1,11)),'reference','s11','s12'],
                       schedule_note='S09 核验后继续 S10，逐段对齐响度并组装 REF，再做 MiniMax 克隆评测和 S12 标注。')
    return dataset


def _attach_yodas_history(dataset, coverage, rule_text):
    """按实际分片回显旧批结果。每个阶段有独立批次结果时优先显示该结果。"""
    current = {row['id'] for row in dataset['stages']}
    dataset['history_baseline']=coverage
    if {'s0', 's1'} <= current:
        return
    total = coverage['metadata_recordings']
    active=any(stage.get('status') in CHECKPOINT_STATES for stage in dataset['stages'])
    if not active:
        dataset['historical_coverage'] = coverage
    if dataset['source_recordings'] is None:
        dataset['source_recordings'] = total
    if not active and current <= {'s0'}:
        dataset.update(status='已有历史判定，待接续', status_code='historical_partial',
                       stage_listening_available=False)

    def row(definition, directory, mode, passed, rejected, review, note, reasons):
        processed = passed + rejected + review
        return dict(definition, directory=directory, unit='源录音', mode=mode, status='historical_partial',
                    status_label='历史部分完成', total=total, processed=processed, passed=passed,
                    rejected=rejected, review=review, evaluated=None, rate=passed/processed if processed else None,
                    rate_label='已核验通过率' if mode=='manifest' else '已判定保留率',
                    progress_rate=processed/total if total else None, reasons=reasons, note=note)

    if 's1' not in current:
        processed = coverage['legacy_s01_processed']
        passed, rejected, review = (coverage['legacy_s01_'+key] for key in ('passed', 'rejected', 'review'))
        if processed != passed + rejected + review:
            raise ValueError('S01 历史判定总数与通过、筛除、待复核数不符')
        reasons = [dict(name=reason_label(key), count=count) for key, count in coverage.get('legacy_s01_reasons', {}).items()]
        note = (f'按本批分片编号回查历史判定：{processed:,} 条已检查，{passed:,} 条通过，'
                f'{rejected:,} 条筛除，{review:,} 条待复核。全批还有 {total-processed:,} 条待检查。')
        definition = next(step for step in pipeline_rules(rule_text) if step['id']=='s1')
        dataset['stages'].insert(1 if 's0' in current else 0,
                                 row(definition, 's1_basic', 'strict', passed, rejected, review, note, reasons))
    if 's0' not in current:
        checked = coverage['legacy_s00_recordings']
        shards = coverage['legacy_s00_shards']
        missing = '、'.join(coverage.get('legacy_s00_missing_shards', []))
        remainder = f'分片 {missing} 的' if missing else '其余'
        note = (f'旧批已核验本范围内 {shards} 个分片、{checked:,} 条录音。'
                f'{remainder} {total-checked:,} 条录音待核验。')
        definition = dict(id='s0', number='S00', title='录音清单核验', model='归档与元数据核对',
                          chips=[f"{coverage['shard_pairs']} 个分片", f'{shards} 个已有核验记录'])
        dataset['stages'].insert(0, row(definition, 's0_manifest', 'manifest', checked, 0, 0, note, []))


def _attach_yodas_manifest(dataset, base):
    directory = base / 's0_manifest'
    manifest = _stage_json(directory / 'summary.json')
    verification = _stage_json(directory / 'verification.json')
    if not manifest:
        return
    dataset.update(source_recordings=manifest['recordings'], source_hours=manifest['metadata_hours'])
    if not dataset['stages']:
        dataset.update(status='S00 待核验', status_code='manifest_pending')
    if (not verification or verification.get('stage') != 'S00'
            or verification['manifest_sha256'] != manifest['manifest_sha256']
            or verification['shard_table_sha256'] != manifest['shard_table_sha256']):
        return
    total = manifest['recordings']
    checked = verification['matched_tar_headers_and_webm_signatures']
    if not (checked == verification['matching_metadata_rows'] == verification['manifest_rows'] == total
            and verification['distinct_recording_ids'] == total and verification['duplicate_ids'] == 0
            and verification['unmatched_records'] == 0 and verification['shards'] == manifest['verified_shard_pairs']):
        return
    if not dataset['stages']:
        dataset.update(status='S00 已核验，S01 待开始', status_code='manifest_complete')
    running = [s['number'] for s in dataset['stages'] if s.get('status')=='running']
    paused = [s['number'] for s in dataset['stages'] if s.get('status')=='paused']
    if running:
        label = ' 并行筛选中' if len(running)>1 else ' 筛选中'
        dataset.update(status='、'.join(running)+label,status_code='in_progress')
    elif paused and not running:
        dataset.update(status='、'.join(paused)+' 已暂停',status_code='paused')
    for stage in dataset['stages']:
        progress = _stage_json(base / stage['directory'] / 'progress.json') or {}
        execution = progress.get('execution') or {}
        cards = execution.get('physical_gpus') or []
        if stage.get('status')=='running' and execution.get('backend')=='cuda' and cards and all(str(card).isdigit() for card in cards):
            stage['physical_gpus'] = [str(card) for card in cards]
        if stage.get('status')=='running' and execution.get('backend')=='cpu':
            stage['backend'] = 'cpu'
        gpu_candidates = (progress.get('candidates_by_backend') or {}).get('cuda', 0)
        if (stage['id'] == 's2' and execution.get('backend') == 'cpu'
                and type(gpu_candidates) is int and gpu_candidates > 0):
            stage.update(backend='cpu+cuda', gpu_candidates=gpu_candidates)
    shard_count = verification['shards']
    dataset['stages'].insert(0, dict(
        id='s0', number='S00', title='录音清单核验', model='归档与元数据核对',
        directory=directory.name, unit='源录音', mode='manifest', status='completed', status_label='已核验',
        total=total, processed=checked, passed=checked, rejected=total-checked, review=0, evaluated=None,
        rate=checked/total if total else None, rate_label='核验通过率', progress_rate=1., reasons=[],
        chips=[f'{shard_count:,} 个分片', f"{verification['distinct_recording_ids']:,} 个唯一录音编号",
               f"重复编号 {verification['duplicate_ids']:,} 个", f"缺失匹配 {verification['unmatched_records']:,} 条"],
        note=f"输入 {total:,} 条录音，核对音频归档位置和字幕索引后保留 {checked:,} 条。"
             f"元数据总时长 {manifest['metadata_hours']:,.2f} 小时。"
             f"另用 ffprobe 抽查了 {verification['ffprobe_sample_count']:,} 条录音。"))


@lru_cache(maxsize=4)
def _archived_duplex_margin(directory,revision):
    for path in sorted(directory.glob('[0-9][0-9][0-9][0-9]/results.jsonl.gz')):
        with gzip.open(path,'rt') as stream:
            for line in stream:
                value=json.loads(line).get('s7_min_margin_s')
                if value is not None:return value
    return None


def _reference_details(reference, minimum, maximum):
    span = f'≥{minimum:g}' if maximum is None else f'{minimum:g}–{maximum:g}'
    gap = reference.get('gap_seconds', .075)
    criteria=[f'参考音频实际时长 {span} 秒（含端点）','使用完整句',f'片段间隔 {gap*1000:g} 毫秒']
    reasons = [dict(name=f'参考音频不足 {minimum:g} 秒', count=reference['rejected'])]
    if maximum is not None:
        counts = reference['rejection_counts']
        names = dict(reference_shorter_than_minimum=f'参考音频不足 {minimum:g} 秒',
                     reference_longer_than_maximum=f'参考音频超过 {maximum:g} 秒，本轮暂缓',
                     reference_no_complete_clip='完整片段超过时长上限')
        reasons = [dict(name=names[key], count=counts[key]) for key in names if counts.get(key)]
    return criteria,reasons


def _japanese_references(dataset, base, relative, definition, live):
    directory=base/relative
    reference=_stage_json(directory/'summary.json')
    if reference is None:
        return False
    minimum=reference['min_seconds']
    maximum=reference.get('max_seconds')
    total,passed,rejected=(reference[k] for k in ('groups','passed','rejected'))
    criteria,reasons=_reference_details(reference,minimum,maximum)
    if reference.get('reference_loudness_policy')=='segment_mean':
        criteria.extend(['每组按入选片段的 LUFS 等权均值对齐','真峰值 ≤ −1 dBTP'])
    new_max = reference.get('new_reference_max_seconds')
    if new_max is not None:
        criteria.insert(1, f'已有参考音频超过 {new_max:g} 秒继续保留')
    dataset['stages'].append(dict(definition,directory=str(relative),total=total,passed=passed,
        rejected=rejected,review=0,unit='音色组',mode='strict',rate=passed/total if total else None,
        rate_label='保留率',reasons=reasons,
        min_reference_seconds=minimum,max_reference_seconds=maximum,recorded_criteria=criteria))
    if dataset['id'] in ('genshin-ja','duplexchat-ja','ja-50000h') and reference.get('input_segments') is not None:
        dataset['stages'][-1].update(input_total=reference['input_segments'],input_unit='候选片段')
    dataset.update(retained=passed,reference_total=total,min_reference_seconds=minimum,
                   max_reference_seconds=maximum,duration_rejected=rejected)
    if new_max is not None:
        dataset['new_reference_max_seconds'] = new_max
        dataset['stages'][-1].update(new_reference_max_seconds=new_max,
                                     retained_above_new_max=reference['retained_above_new_max'])
    batch=dataset['id']
    if batch=='genshin-ja' and relative==Path('screening_runs/ovrl30/reference_duration'):
        batch='genshin-ja-ovrl30'
    for name in ('passed.jsonl','rejected.jsonl'):
        for row in read_jsonl(directory/name):
            dataset['voices'].append(dict(id=row['voice_id'],speaker=row.get('character') or row['speaker_id'],
                gender=row.get('gender','unknown'),duration=row['duration_s'],retained=row['duration_pass'],
                clips=len(row['source_audio_ids']),
                audio_url=f'/api/audio/{batch}/{row["voice_id"]}' if live and row.get('reference_audio_path') else None))
    return True


def _planned_s11(dataset, base, relative, definition, *, language, incremental=False):
    from pipeline.src.stages.s11_clone_intelligibility import voice_statistics

    directory = base/relative
    plan = evaluation_plan(directory)
    if plan is None:
        return
    config, targets = plan
    language_label,metric,unit = {'ja':('日语','cer','字符'),'es':('西语','wer','词')}[language]
    eligible = {v['id']:v for v in dataset['voices'] if v['retained']}
    total = len(eligible)
    requested = config['count']*total if incremental else sum(len(targets.get(vid,())) for vid in eligible)
    summary = _stage_json(directory/'summary.json') or {}
    published = (targets.keys()==eligible.keys()
                 and summary.get('complete_voices')==total and summary.get('scored_clips')==requested
                 and (directory/'voices_evaluated.jsonl').is_file() and (directory/'clips_results.jsonl').is_file())
    if published:
        scores = {r['voice_id']:r for r in read_jsonl(directory/'voices_evaluated.jsonl') if r['voice_id'] in eligible}
    else:
        checkpoints = checkpoint_scores(directory, eligible)
        scores = {vid:voice_statistics(rows,len(targets[vid])) for vid,rows in checkpoints.items()}
    if incremental:
        previous={row['voice_id']: row for row in read_jsonl(base/'s11_clone/voices_evaluated.jsonl')}
        if not published:
            for vid in eligible.keys() & previous.keys():
                if not scores.get(vid,{}).get('evaluation_complete'):
                    scores[vid]=previous[vid]

    generated = 0
    for vid, voice in eligible.items():
        result = scores.get(vid,{})
        expected = targets.get(vid,())
        voice.update(wer=result.get('corpus_error_rate'),errors=result.get('total_errors'),
                     words=result.get('reference_units'),scored=result.get('scored',0),
                     requested=config['count'] if incremental else len(expected))
        if result.get('evaluation_complete'):
            generated += result['scored']
        else:
            generated += sum(wav.stem in expected and wav.stat().st_size>44
                             for wav in (directory/'generated'/vid).glob('*.wav'))
    evaluated = sum(bool(r['evaluation_complete']) for r in scores.values())
    scored = sum(v['scored'] for v in eligible.values())
    errors = sum(v['errors'] or 0 for v in eligible.values())
    units = sum(v['words'] or 0 for v in eligible.values())
    complete = published and evaluated==total and scored==requested
    if dataset['id'] in ('genshin-ja','duplexchat-ja'):
        dataset['sentence_results_available']=published and scored>0
        verdicts=Counter(scores.get(vid,{}).get('voice_verdict') for vid in eligible)
        admitted,rejected=verdicts['admitted'],verdicts['rejected']
        dataset['manual_admission']=dict(total=total,admitted=admitted,rejected=rejected,pending=total-admitted-rejected)
    dataset.update(selected_clips=scored,selected_errors=errors,selected_words=units,
                   selected_wer=errors/units if units else None,
                   status='S11 无入选音色' if complete and not total else '已完成评测' if complete else 'S11 评测中',
                   status_code='screening_complete' if complete and not total else 'evaluation_complete' if complete else 'evaluating')
    minimax = config.get('generation_adapters', {}).get('minimax')
    model = f"MiniMax {minimax['model']} + Qwen3-ASR" if minimax else 'Qwen3-TTS + Qwen3-ASR'
    model_criteria = model if minimax else '独立 ASR 转写'
    dataset['stages'].append(dict(definition, directory=str(relative), mode='evaluation', unit='音色组',
        model=model,total=total,evaluated=evaluated,passed=None,rejected=None,review=None,
        rate=evaluated/total if total else None,rate_label='音色评测完成率',reasons=[],
        metric=metric,clip_threshold=config['max_error_rate'],requested_clips=requested,generated_clips=generated,
        scored_clips=scored,passed_clips=sum(r['passed_clips'] for r in scores.values()),
        failed_intelligibility=sum(r['failed_intelligibility'] for r in scores.values()),
        corpus_error_rate=dataset['selected_wer'],reference_units=units,total_errors=errors,
        batch_progress=scored/requested if requested else None,evaluation_finalized=complete,
        score_checkpoints=not published,has_evaluation_output=bool(generated or scored),
        recorded_criteria=[f"每个音色 {config['count']} 句{language_label}测试文本",model_criteria,
                           f'汇总 {metric.upper()} 按总编辑数 ÷ 总参考{unit}数计算','音色入库由人工判定']))
    if incremental:
        dataset['stages'][-1].update(prior_retained=len(previous),baseline_only=relative.parent==Path())


def _duplexchat(rule_text, live):
    base = AUDIO_BATCHES['duplexchat-ja']
    dataset = _pending_dataset('duplexchat-ja', 'DuplexChat', default_tab='progress')
    if not (base/'progress.json').is_file():
        return dataset
    manifest = _stage_json(base/'s0_manifest/summary.json')
    if manifest is None:
        dataset['status']='接收机待同步清单'
        return dataset
    progress = read(base/'progress.json')
    active_path=base/'active_screening.json'
    active=read(active_path) if active_path.is_file() else None
    complete = progress['state'] == 'complete'
    dataset.update(source_recordings=manifest['sources'], source_segments=manifest['total'],
                   recorded_route=progress.get('stage_route',DUPLEXCHAT_EXECUTION_ROUTE),
                   skipped_stages=progress['skipped_stages'],
                   status='筛选完成' if complete else '筛选中',
                   status_code='screening_complete' if complete else 'in_progress')
    definitions = {rule['id']: rule for rule in pipeline_rules(rule_text)}
    if active:
        dataset.update(recorded_route=active['stage_route'],skipped_stages=[],stop_after=active['stop_after'],
                       screening_run=active['run_directory'],reuse_stages=list(active['reuse_stages']),
                       s7_policy=active.get('s7_policy'),status='筛选中',status_code='in_progress')

    def add_stage(stage_id, directory, total, passed, reasons, *, review=0, unit='候选片段', expected=None, **fields):
        dataset['stages'].append(dict(definitions[stage_id], directory=directory, total=total,
            passed=passed, rejected=total-passed-review, review=review, unit=unit,
            mode='strict', rate=passed/total if total else None, rate_label='通过率',
            reasons=[dict(name=reason_label(key,fields.get('min_margin_s')), count=count)
                     for key, count in sorted(reasons.items(), key=lambda item: -item[1])], **fields))
        if expected is not None:
            dataset['stages'][-1]['total']=expected
            if total<expected:dataset['stages'][-1]['rate_label']='已处理通过率'

    for number, lane, directory in ((1,'s12','s1_s2'), (2,'s12','s1_s2'), (3,'s3','s3_yamnet'),
                                    (4,'s4','s4_dnsmos'), (5,'s5','s5_diarize'), (6,'s6','s6_asr'), (7,'s7','s7_boundaries')):
        checkpoint = progress['stages'].get(lane, {})
        if active and f's{number}' not in active['reuse_stages']:
            directory=str(Path(active['run_directory'])/directory)
            path=base/directory/'lane-0-of-1.json'
            checkpoint=read(path) if path.is_file() else {}
        if not checkpoint:
            continue
        cfg=checkpoint.get('config',{})
        counts = checkpoint['counts']
        prefix = f's{number}_'
        total = counts.get(prefix + ('candidates' if number == 2 else 'input'), 0)
        reasons = {key[len(prefix):]: value for key, value in counts.items()
                   if key.startswith(prefix) and key[len(prefix):] not in ('input','candidates','pass')}
        review_counts = {}
        fields = {}
        if number == 1:
            reasons.setdefault('low_bit_depth', 0)
        if number==4 and 'min_bak' in cfg:
            bak=cfg['min_bak']
            fields['min_bak']=bak
            fields['recorded_criteria']=[f"人声 SIG ≥{cfg['min_sig']:g}",f'背景 BAK ≥{bak:g}',f"整体 OVRL ≥{cfg['min_ovrl']:g}"]
            if 'low_bak' in reasons:reasons[f'背景质量 BAK <{bak:g}']=reasons.pop('low_bak')
            fields['config_changes']=[dict(stages=['s4'],baseline='背景 BAK ≥4.0。',
                actual='，'.join(fields['recorded_criteria'])+'。',kind='本批阈值调整')]
        if number==5:
            fields['pending_proposals']=counts.get('review_proposals',0)
        if number==6:
            fields['reference_policy']=cfg.get('reference')
            if cfg.get('reference')=='duplexchat_transcript' and 'needs_dual_asr_no_reference' in reasons:
                reasons['切片缺少对应交付文本，待复核']=reasons.pop('needs_dual_asr_no_reference')
            fields['recorded_criteria']=['Qwen3-ASR 独立转写，无原文提示','与交付文本逐句比较，日语 CER ≤5%','缺少切片文本待复核']
            fields['review_condition']='切片缺少对应交付文本，或文本规范化后为空时，保留待复核。'
        if number == 7:
            margin=cfg.get('min_margin_s',checkpoint.get('min_margin_s'))
            if margin is None:
                margin=_archived_duplex_margin(base/directory,checkpoint.get('updated_unix'))
            fields['min_margin_s']=margin
            threshold=f'首尾各 ≥{margin*1000:g} 毫秒' if margin is not None else '本批余量门槛待确认'
            fields['recorded_criteria']=[threshold,'VAD 与词级对齐共同检查','对齐词须有有效时长']
            # These review outcomes are disjoint in the DuplexChat aligner. Margin flags can overlap them.
            review_counts = {key: reasons[key] for key in ('zero_duration_alignment_token','extension_requires_revalidation',
                            'invalid_alignment','missing_cut_transcript','missing_asr_text','source_duration_unconfirmed') if reasons.get(key)}
            fields['review_reasons'] = [dict(name=REASONS[key],count=count) for key,count in review_counts.items()]
            revalidate='S02 至 S07' if active else 'S02、S03、S04 和 S07'
            fields['review_condition'] = ('对齐词起止时间相同、词级时间戳无效或顺序异常、切片缺少对应文本，或源录音时长无法确认时，'
                f'片段进入复核。能用同一录音补足余量的片段须扩边后重跑 {revalidate}。'
                '若确认源录音本身无法补足余量，则直接筛除。')
        expected=checkpoint.get('expected_input')
        fraction=(total/expected if expected else checkpoint['completed_batches']/max(1,checkpoint['total_batches']))
        add_stage(f's{number}', directory, total, counts.get(prefix+'pass', 0), reasons,
                  review=counts.get('review',sum(review_counts.values())),expected=expected,
                  unit='标注片段' if number == 1 else '候选片段',
                  batch_progress=fraction, **fields)
        if number==7 and cfg.get('boundary_policy')=='accept_all_s6_passed':
            dataset['stages'][-1].update(mode='waived',rate_label='本批放行率',review_condition=None,
                chips=['S06 通过片段全部放行','本轮免做词级对齐','已有 S02 VAD 余量可查'])
        if active and f's{number}'==active['stop_after'] and checkpoint['state']=='complete':
            dataset.update(status=f'已完成至 S{number:02}',status_code='screening_complete')

    if active:
        for number in (8,9,10):
            if f's{number}' not in active['stage_route']:
                continue
            stage=_stage(base/active['run_directory'],number,rule_text)
            if stage is None:
                continue
            stage['directory']=str(Path(active['run_directory'])/stage['directory'])
            if number==9:
                stage['model']='日语字符编辑距离'
                stage.setdefault('recorded_criteria',list(stage['chips'])).append('同一 speaker_global 标签内，按 S06 转写比较日语字符')
            dataset['stages'].append(stage)
            if active['stop_after']==stage['id']:
                dataset.update(status=f'已完成至 S{number:02}',status_code='screening_complete')
        if 'reference' not in active['stage_route']:
            return dataset
    if not active and (base/'s9_text_dedup/summary.json').is_file():
        dedup = read(base/'s9_text_dedup/summary.json')
        add_stage('s9', 's9_text_dedup', dedup['input'], dedup['passed'], {'同一说话人的文本重复':dedup['duplicates']})
    aligned=bool(active and active.get('reference_run_directory')==REFERENCE_ALIGNED_RUN and active.get('s11_backend')=='minimax')
    ref_run=Path(active['run_directory']) if active else Path()
    if aligned:
        ref_run=ref_run/REFERENCE_ALIGNED_RUN
    ref_dir=ref_run/'reference_duration'
    if _japanese_references(dataset,base,ref_dir,definitions['reference'],live):
        if active and active['stop_after']=='reference':
            dataset.update(status='已完成至 REF',status_code='screening_complete')
    if active:
        if 's11' in active['stage_route']:
            evaluation='s11_clone_minimax' if aligned else 's11_clone'
            _planned_s11(dataset,base,ref_dir.parent/evaluation,definitions['s11'],language='ja')
            if aligned:
                dataset.pop('manual_admission',None)
                dataset.update(aligned_references=True,private_review=True,listening_available=live,stage_listening_available=True,
                               planned_s12_backend=active.get('s12_backend'))
                dataset['sentence_results_available']=bool(dataset.get('selected_clips'))
        return dataset
    if (base/'s11_clone/summary.json').is_file():
        evaluation = read(base/'s11_clone/summary.json')
        total, evaluated = evaluation['voices'], evaluation['complete_voices']
        dataset.update(selected_clips=evaluation['scored_clips'])
        dataset['stages'].append(dict(definitions['s11'], directory='s11_clone', total=total,
            evaluated=evaluated, passed=None, review=None, rejected=None, mode='evaluation', unit='音色组',
            rate=evaluated/total if total else None, rate_label='评测完成率',
            clip_threshold=evaluation.get('config',{}).get('max_error_rate'), reasons=[]))
    return dataset


def _thai(rule_text):
    """使用停机时导出的可核验统计，不打开或写入旧持续任务数据库。"""
    path=ROOT/'work/thai/YODAS3/reports/summary.json'
    if not path.exists():return _pending_dataset('yodas3-th','YODAS3')
    data=read(path);dataset=_pending_dataset('yodas3-th','YODAS3',
                                          status='待双 ASR',source=data['source_recordings'])
    # The Thai queue enqueues stage + 1 only after a passed decision.
    dataset.update(status_code='awaiting_dual_asr',service_state=data.get('service_state'),
                   recorded_route=[f's{n}' for n in range(1,7)],
                   updated_at=data.get('updated_at'),final_voices=data.get('final_voices'),
                   summary_source=str(path.relative_to(ROOT)),
                   note='按本地队列的阶段记录统计双识别复核进度。')
    for i in range(1,7):
        counts={r['outcome']:r['count'] for r in data['stage_counts'] if r['stage']==i}
        if not counts:continue
        # summary列出该步已发生的各类结果；缺失类别在完整导出中表示零。
        total=sum(counts.values());passed=counts.get('passed',0);directory,title,model=STEPS[i-1]
        dataset['stages'].append(dict(id=f's{i}',number=f'S{i:02}',title=title,model=model,
                 directory=directory,total=total,passed=passed,rejected=counts.get('rejected',0),
                 review=counts.get('review',0),rate=passed/total if total else None,
                 rate_label='通过率',unit='源录音' if i==1 else '候选片段',mode='review' if i==6 else 'strict',
                 chips=CHIPS[i-1],rules=rule_text[i],
                 reasons=[dict(name=REASONS.get(r['reason'],r['reason']),count=r['count'])
                          for r in data.get('reason_counts',[]) if r['stage']==i],
                 note='尚未执行实际 ASR，等待双识别复核。' if i==6 and not data.get('s6_actual_asr_executed') else ('通过率按切分后候选计算。' if i==2 else '')))
        if i==6:dataset['stages'][-1]['actual_executed']=data.get('s6_actual_asr_executed')
    return dataset


def _nonoverlapping(datasets, key):
    available = {dataset['id'] for dataset in datasets if dataset.get(key) is not None}
    return [dataset for dataset in datasets if dataset.get(key) is not None and dataset.get('subset_of') not in available]


def _known_sum(datasets,key):
    values=[dataset[key] for dataset in _nonoverlapping(datasets,key)]
    return sum(values) if values else None


def _final_passed(dataset, code):
    """Count only published, complete S11 decisions for the active run."""
    gate=dataset.get('final_asr_gate')
    if not gate or not gate['finalized']:
        return None
    # Exclude superseded Japanese runs during reference alignment.
    if code=='ja' and (not dataset.get('aligned_references') or gate['metric']!='cer'):
        return None
    return gate['passed']


def s12_catalog_bytes(directory, digest):
    if not digest:
        return None
    try:
        content=(directory/'性别与年龄.csv').read_bytes()
    except FileNotFoundError:
        return None
    return content if hashlib.sha256(content).hexdigest()==digest else None


def _attach_asr_gate(dataset,base,code,policies):
    from pipeline.src.stages.final_asr_gate import POLICY, digest, passes, resolve_policy

    stage=next((s for s in dataset['stages'] if s['id']=='s11'),None)
    directory=base/stage['directory'] if stage else None
    policy,policy_path=resolve_policy(code,directory,defaults=policies)
    if not policy:
        active_japanese=dataset['id'] in ('genshin-ja','duplexchat-ja') and stage and (
            dataset.get('screening_run')==str(Path(stage['directory']).parent))
        if code=='ja' and stage and (active_japanese or dataset['id']==COMMON_VOICE_JA_ID):
            label='整音色 CER 门槛待定'
            stage['pending_asr_threshold']=label
            stage['recorded_criteria']=[*stage.get('recorded_criteria',[]),label]
            if stage.get('evaluation_finalized'):
                dataset['status']=f'S11 已完成评测 · {label}'
        return
    metric,limit=policy['metric'],policy['max_error_rate']
    dataset['asr_policy']=dict(metric=metric,max_error_rate=limit)
    batch_policy=policy_path!=POLICY
    if batch_policy:
        dataset['asr_policy']['scope']='batch'
    if stage is None:
        return
    voices={v['id']:v for v in dataset['voices'] if v['retained']}
    saved=_stage_json(directory/'final_asr_gate.json') or {}
    decisions={}
    verified=False
    table=directory/'final_asr_voices.csv'
    if (saved.get('metric')==metric and saved.get('max_error_rate')==limit
            and (not batch_policy or saved.get('policy_sha256')==digest(policy_path))
            and saved.get('voices')==len(voices) and table.is_file()):
        content=table.read_bytes()
        if hashlib.sha256(content).hexdigest()==saved.get('decisions_sha256'):
            seen=set()
            for row in csv.DictReader(io.StringIO(content.decode('utf-8-sig'),newline='')):
                key=row['source_voice_id']
                if key not in voices or key in seen or row['metric']!=metric or row['decision'] not in ('passed','rejected','pending'):
                    break
                seen.add(key)
                if row['decision']!='pending':
                    decisions[key]=row['decision']
            else:
                passed=sum(tag=='passed' for tag in decisions.values())
                verified=(saved.get('evaluated')==len(decisions) and saved.get('pending')==len(voices)-len(decisions)
                          and saved.get('passed')==passed and saved.get('rejected')==len(decisions)-passed)
    if not verified:
        decisions.clear()
        history=_stage_json(directory/'summary.json') or {}
        current_metric=stage.get('metric') or history.get('by_language',{}).get(code,{}).get('metric')
        if metric==current_metric:
            for key,voice in voices.items():
                expected=voice.get('requested') or history.get('config',{}).get('count')
                if expected and voice.get('scored')==expected and voice.get('words') and voice.get('errors') is not None:
                    decisions[key]='passed' if passes(voice['errors'],voice['words'],limit) else 'rejected'
    for key,voice in voices.items():
        voice['asr_decision']=decisions.get(key,'pending')
    passed=sum(tag=='passed' for tag in decisions.values())
    gate=dict(metric=metric,max_error_rate=limit,voices=len(voices),evaluated=len(decisions),passed=passed,
              rejected=len(decisions)-passed,pending=len(voices)-len(decisions),finalized=verified and len(decisions)==len(voices))
    dataset['final_asr_gate']=gate
    if gate['finalized']:
        dataset.update(status=f'S11 已判定 · {passed:,}/{len(voices):,} 组达标',status_code='evaluation_complete')
    criterion=f'每音色全部测试句的汇总 {metric.upper()} ≤ {limit:.2%}'
    criteria=[chip for chip in (stage.get('recorded_criteria') or stage.get('chips',[]))
              if not any(word in chip for word in ('人工','仅评测','尚未','入库'))]
    stage.update(final_asr_gate=gate,passed=passed,rejected=gate['rejected'],
                 rate=passed/gate['evaluated'] if gate['evaluated'] else None,rate_label='已判定音色通过率',
                 chips=[*criteria,criterion],recorded_criteria=[*criteria,criterion],
                 rules=criterion+'。单句错误率用于试听诊断。',
                 note='逐句试听按单句评分分组。最终门槛按每个音色所有测试句的总编辑数和参考单位数计算。')


def _public_delivery(directory, mapping, assigned, eligible, rows, live):
    """Join this batch's screening IDs to the public IDs issued by the exporter."""
    transcript_file=ROOT/directory/'转写.txt'
    if not transcript_file.is_file():
        return None
    if len(assigned)!=len(eligible) or {row.get('source_voice_id') for row in assigned}!=eligible:
        return None
    try:
        prefix=prefix_for(directory.parts[-2:])
    except (KeyError,ValueError):
        return None
    public_ids={row.get('voice_id') for row in assigned}
    if len(public_ids)!=len(eligible):
        return None
    transcripts={}
    for line in transcript_file.read_text(encoding='utf-8-sig').splitlines():
        key,sep,words=line.partition('\t')
        if not sep or not words.strip() or key in transcripts:
            return None
        transcripts[key]=words
    keys=[row.get('voice_id') for row in rows]
    if (len(set(keys))!=len(rows) or set(keys)!=transcripts.keys() or not public_ids.issubset(transcripts)
            or any(not PUBLIC_ID.fullmatch(key or '') or not key.startswith(prefix) or key.endswith('_0000') for key in keys)):
        return None
    other_ids=set(keys)-public_ids
    if other_ids:
        siblings = dict(AUDIO_BATCHES)
        siblings[YODAS335_ID]=YODAS335_PATH/'reference-aligned'
        if directory == Path('final/japanese')/CASTBOX_NAME:
            siblings.update({k: ROOT/'work/japanese'/CASTBOX_NAME/'screening_runs'/v
                             for k,v in CASTBOX_RUNS.items()})
        for batch,sibling_base in siblings.items():
            if batch=='yodas3-es' or Path('final',*sibling_base.relative_to(ROOT/'work').parts[:2])!=directory:
                continue
            if batch in SPANISH_YODAS_BATCHES and (sibling_base/'reference-aligned/s10_reference_duration/verification.json').is_file():
                sibling_base=sibling_base/'reference-aligned'
            sibling=sibling_base/'s12_age_gender/final_voice_ids.csv'
            if sibling==mapping or not sibling.is_file():
                continue
            summary=_stage_json(sibling.parent/'summary.json') or {}
            if summary.get('state')!='complete':
                continue
            with sibling.open(encoding='utf-8-sig',newline='') as stream:
                additional={row['voice_id'] for row in csv.DictReader(stream)}
            if public_ids&additional:
                return None
            other_ids-=additional
        if other_ids:
            return None
    voices=[]
    for row in rows:
        key=row['voice_id']
        if key not in public_ids:
            continue
        wave=f'audio/{key}.wav'
        if not (ROOT/directory/wave).is_file():
            return None
        voices.append(dict(row,wave=wave,transcript=transcripts[key]))
    return dict(directory=str(directory),voices=voices,total=len(rows),live=live,transcript_file=transcript_file.name)


def _s12_comparison(base, mapping, catalog):
    """Return full-reference Qwen labels for the same issued recordings as S12."""
    run=base/'screening_runs/qwen3-omni-s12'
    config=_stage_json(run/'run-config.json') or {}
    if config.get('model')!='Qwen/Qwen3-Omni-30B-A3B-Instruct':
        return {}
    labels={row['voice_id']:row for row in catalog}
    try:
        content=(run/'comparison.csv').read_bytes()
        if hashlib.sha256(content).hexdigest()!=config['file_sha256']['comparison.csv']:
            return {}
        with mapping.open(encoding='utf-8-sig',newline='') as stream:
            issued={row['source_voice_id']:(row['voice_id'],row['reference_sha256']) for row in csv.DictReader(stream)}
        profiles={}
        for row in csv.DictReader(io.StringIO(content.decode('utf-8-sig'),newline='')):
            source=row['源音色编号']
            baseline=labels.get(source)
            if not baseline or issued.get(source)!=(row['交付编号'],row['WAV SHA-256']):
                continue
            if (row['原模型性别'],row['原模型听感年龄（岁）'],row['原模型年龄段'])!=(
                    baseline['性别'],baseline['听感年龄（岁）'],baseline['年龄段']):
                continue
            if source in profiles:
                return {}
            years=row['Qwen听感年龄（岁）']
            profiles[source]=dict(public_id=row['交付编号'],gender=row['Qwen性别'],age_years=int(years) if years else None,
                                  age_band=row['Qwen年龄段'],timbre=row['音色特质'],pitch=row['音高感'],
                                  pace=row['语速感'],emotion=row['情绪'],environment=row['录音环境'])
        return profiles
    except (OSError,UnicodeError,csv.Error,KeyError,ValueError):
        return {}


def _attach_s12(dataset, base, definition, live):
    if dataset['id'] in SPANISH_YODAS_BATCHES and 's12' not in dataset.get('recorded_route',['s12']):
        return
    evaluation=next((stage for stage in dataset['stages'] if stage['id']=='s11'),None)
    if evaluation is None:
        return
    relative=Path(evaluation['directory']).with_name('s12_age_gender')
    outputs=base/relative
    summary=_stage_json(outputs/'summary.json')
    if summary is None or not (outputs/'results.jsonl').is_file():
        if dataset.get('planned_s12_backend')=='qwen3_omni' and dataset.get('final_asr_gate',{}).get('finalized'):
            # Show actual progress while the raw responses are still being validated.
            raw=outputs.parent/'screening_runs/qwen3-omni-s12'
            progress=_stage_json(raw/'progress.json')
            if progress and progress.get('state') in ('running','checking','paused'):
                count=progress['completed']
                total=dataset['final_asr_gate']['passed']
                if progress['total']==total and 0<=count<=total and total:
                    label={'running':'标注中','checking':'核验中','paused':'待复核'}[progress['state']]
                    dataset.update(status=f'S12 {label} · {count}/{total}',status_code='in_progress')
                    dataset['stages'].append(dict(definition,directory=str(relative),total=total,annotated=count,
                        annotation_finalized=False,passed=None,rejected=None,review=None,mode='annotation',unit='音色组',
                        title='千问音色标注',model='Qwen3-Omni-30B-A3B-Instruct',rate=count/total,
                        input_stage_directory=evaluation['directory'],rate_label='标注完成率',reasons=[],
                        chips=['Qwen3-Omni-30B-A3B-Instruct','完整参考录音','仅听音频'],
                        rules='听取整段参考录音，估计声音类型与听感年龄，并标注音色等特征。',
                        note=f'千问{label}，已得到 {count} / {total} 份有效标注。'))
        return
    eligible={v['id'] for v in dataset['voices'] if v['retained']}
    annotations={row['voice_id']:row for row in read_jsonl(outputs/'results.jsonl')}
    total=summary['voices']
    gate=dataset.get('final_asr_gate')
    if gate:
        if not gate['finalized']:
            return
        eligible={v['id'] for v in dataset['voices'] if v.get('asr_decision')=='passed'}
        if total!=len(eligible) or not annotations.keys()<=eligible:
            return
    completed=min(summary['completed_voices'],len(annotations))
    finalized=summary.get('state')=='complete' and completed==len(annotations)==total
    stage=dict(definition,directory=str(relative),total=total,annotated=completed,annotation_finalized=finalized,passed=None,rejected=None,
               review=None,mode='annotation',unit='音色组',rate=completed/total if total else None,
               input_stage_directory=evaluation['directory'],rate_label='标注完成率',reasons=[],
               note=f'本批已标注 {completed:,} / {total:,} 个音色。')
    compact=dataset['id'] in SPANISH_YODAS_BATCHES and summary.get('output_profile')=='gender_age_only'
    if summary.get('output_profile')=='qwen3_omni':
        from pipeline.src.stages.s12_qwen_omni import MODEL,CATALOG,COLUMNS,catalog_row
        spanish=dataset['id'] in (*SPANISH_STAGE_BATCHES,YODAS335_ID)
        if (not (spanish or dataset['id'] in (COMMON_VOICE_JA_ID,'duplexchat-ja','genshin-ja','ja-50000h',*CASTBOX_RUNS,*JA_SCREENING)) or not gate or not finalized or set(annotations)!=eligible
                or summary.get('policy',{}).get('model')!='Qwen/'+MODEL or summary.get('catalog')!=CATALOG):
            return
        try:
            data=(outputs/CATALOG).read_bytes()
            if (hashlib.sha256(data).hexdigest()!=summary['catalog_sha256']
                    or hashlib.sha256((outputs/'results.jsonl').read_bytes()).hexdigest()!=summary['results_sha256']):
                return
            ledger='s10_reference_duration' if spanish else 'reference_duration'
            refs={r['voice_id']:r['reference_sha256'] for r in read_jsonl(outputs.parent/ledger/'passed.jsonl')}
            if any(refs.get(k)!=r['reference_sha256'] or r['run_id']!=summary['policy']['run_id'] for k,r in annotations.items()):
                return
            reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline=''))
            labels=list(reader)
            expected=[[str(x) if x is not None else '' for x in catalog_row(annotations[k],i)]
                      for i,k in enumerate(sorted(annotations),1)]
            if reader.fieldnames!=COLUMNS or [list(row.values()) for row in labels]!=expected:
                return
        except (OSError,KeyError,TypeError,ValueError,csv.Error):
            return
        # Keep per-voice results inside the existing private review boundary.
        by_id={row['voice_id']:row for row in labels}
        for voice in dataset['voices']:
            if voice['id'] in by_id:
                voice['qwen_annotation']=by_id[voice['id']]
        dataset['s12_backend']='qwen3_omni'
        stage.update(title='千问音色标注',model=MODEL,
                     chips=['Qwen3-Omni-30B-A3B-Instruct','整段 REF · 16 kHz 单声道','仅听音频','按听感年龄分档'],
                     rules='声音类型和年龄为模型听感估计。年龄段按幼年 4–12 岁、少年 13–18 岁、青年 19–35 岁、中年 36–55 岁、老年 56 岁及以上划分。',
                     note=f'千问已标注 {completed} / {total} 个音色。逐条记录听感性别与年龄、音高、音色、语速、情绪和录音环境。')
    elif not compact:
        stage.update(model='wav2vec2-large-robust-24-ft-age-gender')
    if compact:
        bands=[f'{label} {low}–{high} 岁' if high is not None else f'{label} {low} 岁及以上'
               for low,high,_,label in summary['age_bands']]
        stage.update(title='性别与听感年龄',model='wav2vec2-large-robust-24-ft-age-gender',chips=['男生 / 女生',*bands],
                     rules='根据每组的参考录音估计性别和听感年龄，并按岁数划分年龄段。')
    dataset['stages'].append(stage)
    if total:
        if finalized:
            dataset.update(status='S12 已标注',status_code='annotation_complete')
        else:
            dataset.update(status=f'S12 标注中 · {completed:,}/{total:,}',status_code='in_progress')
    if not finalized:
        return
    if compact:
        digest=summary.get('catalog_sha256')
        content=s12_catalog_bytes(outputs,digest)
        if content is None or set(annotations)!=eligible:
            return
        reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig'),newline=''))
        if reader.fieldnames!=['voice_id','性别','听感年龄（岁）','年龄段']:
            return
        rows=list(reader)
        if len(rows)!=total or {row['voice_id'] for row in rows}!=eligible:
            return
        dataset['s12_catalog']=dict(rows=rows,sha256=digest)
    directory=Path('final',*base.relative_to(ROOT/'work').parts[:2])
    manifest=ROOT/directory/'音色清单.csv'
    if not manifest.is_file():
        return
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        rows=list(reader)
        fields=reader.fieldnames
    if gate and not compact:
        rejected={v['id'] for v in dataset['voices'] if v.get('asr_decision')=='rejected'}
        if any(row['voice_id'] in rejected for row in rows):
            return
    if fields==['名称','性别','音色特质','语种','voice_id','昵称','优先级','demowave']:
        mapping=outputs/'final_voice_ids.csv'
        if not mapping.is_file():
            return
        with mapping.open(encoding='utf-8-sig',newline='') as stream:
            assigned=list(csv.DictReader(stream))
        delivery=_public_delivery(directory,mapping,assigned,eligible,rows,live)
        if delivery is not None:
            dataset.update(delivery=delivery,status='最终音色已交付' if total else '最终清单已交付 · 0 个音色',status_code='delivered')
            if (live and dataset['id'] in JA_FINAL_LISTENING and gate and gate['finalized']
                    and directory==Path('final/japanese')/JA_FINAL_LISTENING[dataset['id']]
                    and all(a.get('reference_sha256')==annotations[a['source_voice_id']]['reference_sha256'] for a in assigned)):
                issued={a['source_voice_id']:a['voice_id'] for a in assigned}
                for voice in dataset['voices']:
                    if voice.get('asr_decision')=='passed' and voice['id'] in issued:
                        voice['final_id']=issued[voice['id']]
            if live and compact:
                profiles=_s12_comparison(base,mapping,dataset['s12_catalog']['rows'])
                if profiles:
                    dataset['s12_comparison']=profiles
        return
    if compact or summary.get('output_profile')=='qwen3_omni':
        return
    voices=[]
    for row in rows:
        key=row['voice_id']
        if key not in eligible or key not in annotations or Path(key).name!=key or row['wave']!=f'audio/{key}.wav':
            continue
        annotation=annotations[key]
        voices.append(dict(row,age=annotation['estimated_age_years'],age_label=annotation['perceived_age_label'],
                           model_type=annotation['model_voice_type'],probabilities=annotation['probabilities']))
    if voices or (not total and not rows):
        dataset['delivery']=dict(directory=str(directory),voices=voices,total=len(rows),live=live)
        if len(voices)==total:
            dataset.update(status='最终音色已交付' if total else '最终清单已交付 · 0 个音色',status_code='delivered')


def _final_listening(dataset, review):
    """Keep aggregate progress public. Join only finalized, issued voices for private listening."""
    delivery=dataset.get('delivery')
    candidates=dataset['voices']
    dataset.update(voices=[],delivery=None,listening_available=False)
    if not delivery:
        if dataset.get('aligned_references') and dataset.get('retained')==0:
            dataset['final_listening_count']=0
        return
    issued={v['voice_id']:v for v in delivery['voices']}
    voices=[v for v in candidates if v.get('final_id') in issued]
    if len(voices)!=len(issued) or len(voices)!=dataset.get('cer_passed'):
        return
    dataset['final_listening_count']=len(voices)
    if not review:
        return
    for voice in voices:
        key=voice.pop('final_id')
        row=issued[key]
        voice.update(id=key,speaker=row.get('昵称') or row['名称'],
                     audio_url=f"/api/audio/{dataset['id']}/{key}")
        if voice.get('qwen_annotation'):
            voice['qwen_annotation']=dict(voice['qwen_annotation'],voice_id=key)
    dataset.update(voices=voices,listening_available=bool(voices))


def batch_rule_notes(dataset):
    notes = [change for stage in dataset['stages'] for change in stage.get('config_changes',[])]
    def note(stages, baseline, actual, kind='本批调整', *, summary=None):
        entry = dict(stages=stages, baseline=baseline, actual=actual, kind=kind)
        if summary:
            entry['summary'] = summary
        notes.append(entry)
    batch = dataset['id']
    gate=dataset.get('final_asr_gate')
    if gate:
        result='即达标。' if dataset.get('stop_after')=='s11' else '才能进入 S12。'
        note(['s11'],'按单句错误率分组试听。',f"每音色所有测试句的汇总 {gate['metric'].upper()} ≤ {gate['max_error_rate']:.2%} {result}",'整音色门槛')
    if batch in ('genshin-ja','genshin-ja-ovrl35') and dataset.get('stop_after') in ('s11','s12'):
        note(['s6'],'与可靠原文比较独立转写。','用配套台词核对转写，字错误率 ≤5% 通过，缺原文的待复核。')
        note(['s7'],'依据 VAD 和词级对齐，句首、句尾各需 50 毫秒。','S06 通过的片段在本批全部放行，保留 S02 的 VAD 余量。','本批全部放行',
             summary='S06 通过的片段全部放行，跳过首尾对齐。')
        note(['s9'],'在同一说话人内去重。','按角色标签去除重复台词。')
        note(['s10'],'在同一说话人内核验声纹。','按角色标签分组，同一演员可对应多个角色。',summary='同一演员可对应多个角色标签。')
        note(['reference'],'组装后的参考音频至少 60 秒。','同一角色的片段按平均响度逐段对齐，间隔 75 毫秒，目标 60 秒，满 58 秒可通过。' if dataset.get('aligned_references') else '拼接同一角色的完整片段，目标 60 秒，满 58 秒可通过。')
        note(['s11'],'逐句评测并汇总每个音色的错误率。','每个音色合成相同的 50 句日语文本，汇总 CER 按总编辑数除以总参考字符数。','评测口径',
             summary=f"每个音色测 50 句，汇总 CER ≤ {gate['max_error_rate']:.2%} 可进入 S12。" if gate else '每个音色测 50 句，汇总字错误率供人工入库时参考。')
    elif batch == 'duplexchat-ja' and dataset['stages']:
        skipped = [f's{n}' for n in dataset['skipped_stages']]
        if skipped:
            note(skipped, '流程包含说话人分段、ASR 原文核验、语速和声纹一致性检查。',
                 '该次运行跳过这四项，当时尚未设定日语语速门槛。', summary='本批跳过。')
        note(['s2'], '用 VAD 统计有效人声，最低 5 秒。', '整段不足 5 秒直接筛除，其余检测有效人声。')
        if dataset.get('screening_run'):
            note(['s6'],'用可靠原文核对独立转写。','用交付文本核对转写，字错误率 ≤5% 通过，缺原文的待复核。')
            if dataset.get('s7_policy')=='accept_all_s6_passed':
                note(['s7'],'依据 VAD 和词级对齐，句首、句尾各需 50 毫秒。','按本批授权，S06 通过的片段在 S07 全部放行。已有 S02 VAD 余量可查。','本批全部放行',
                     summary='S06 通过的片段全部放行，跳过首尾对齐。')
            else:
                note(['s7'],'用 VAD 和词级对齐检查首尾余量。','用 S06 实际识别文本对齐，句首和句尾各需 50 毫秒。')
            rate=next((s for s in dataset['stages'] if s['id']=='s8'),None)
            if rate:
                low,high=rate['rate_limits']
                actual=f'每秒有效人声 {low:g}–{high:g} 拍（含端点）。'
                if rate.get('audio_language_check'):actual+='筛除外语片段。'
                note(['s8'],'此前日语尚未设定语速范围。',actual,'日语阈值')
            minimum=dataset.get('min_reference_seconds')
            if minimum is not None and minimum!=60:
                note(['reference'],'组装后的参考音频至少 60 秒。',f'拼接同标签通过声纹核验的完整片段，目标 60 秒，满 {minimum:g} 秒可通过。','本批时长门槛')
            return notes
        boundary=next((s for s in dataset['stages'] if s['id']=='s7'),{})
        margin=boundary.get('min_margin_s')
        margin_note=f'本批实用门槛为首尾各 {margin*1000:g} 毫秒。' if margin is not None else ''
        note(['s7'], f'使用上游 ASR 文本对齐，首尾各留 {DEFAULT_BOUNDARY_MARGIN_S*1000:g} 毫秒。',
             f'使用 DuplexChat 自带的日语文本做词级对齐。{margin_note}扩边提案待复核。')
        note(['s9'], '在同一说话人内去重。','按数据集的说话人标签去重。')
        note(['reference'], '使用 S10 验证过的音色组组装参考音频。','同标签片段去重后直接组装，每组至少 60 秒。')
    elif batch.startswith('libritts-clean-'):
        base = AUDIO_BATCHES[batch]
        boundary = next((s for s in dataset['stages'] if s['id']=='s7' and s['mode']=='waived'), None)
        if boundary:
            margin=boundary.get('min_margin_s')
            historical=f'当时按首尾各 {margin*1000:g} 毫秒检测。' if margin is not None else ''
            note(['s7'], f'现行门槛为首尾各 {DEFAULT_BOUNDARY_MARGIN_S*1000:g} 毫秒。',
                 f'{historical}本批 {boundary["passed"]:,} 段全部放行。')
        adjustment = base/'s8_speech_rate/threshold_adjustment.json'
        if adjustment.is_file():
            cfg = read(adjustment)
            note(['s8'], f'此前该批使用 {cfg["previous_min_wpm"]:g}–{cfg["previous_max_wpm"]:g} 词/有效人声分钟。',
                 f'每分钟有效人声 {cfg["min_wpm"]:g}–{cfg["max_wpm"]:g} 词。','历史阈值调整')
        if batch=='libritts-clean-360' and (base/'s10_consistency/compatibility_check.json').is_file():
            cfg=read(base/'s10_consistency/run_config.json')
            note(['s10'],'使用校准阈值验证同人音色一致性。',
                 f'同一说话人跨章节比对，沿用 train-clean-100 的声纹阈值 {cfg["threshold"]:.6f}。','校准来源')
        if not gate and (base/'s11_clone/evaluation_policy.json').is_file():
            note(['s11'], '按单句错误率评测可懂度。', '按单句词错误率 5% 分组试听。每个音色汇总词错误率，入库由人工判定。','评测口径',
                 summary='按单句词错误率 5% 分组试听，入库由人工判定。')
    elif batch == 'yodas3-th' and dataset['stages']:
        note(['s6'], '缺少可靠原文时需要双 ASR 一致性核验。',
             '自动字幕待两套语音识别模型复核，转写尚未开始。','执行进度')
    return notes


def stage_progress(dataset,rule_text,language=None):
    """完整流程含未运行阶段；留存率与处理进度分别记录。"""
    existing={stage['id']:stage for stage in dataset['stages']}
    directories={f's{i}':directory for i,(directory,_,_) in enumerate(STEPS,1)}
    directories.update(reference='s10_reference_duration',s11='s11_clone',s12='s12_age_gender')
    output=[dict(existing['s0'])] if 's0' in existing else []
    for definition in pipeline_rules(rule_text):
        stage=existing.get(definition['id'])
        if stage is None:
            policy=dataset.get('asr_policy') if definition['id']=='s11' else None
            if policy:
                label=f"每音色全部测试句的汇总 {policy['metric'].upper()} ≤ {policy['max_error_rate']:.2%}"
                definition=dict(definition,chips=['每音色 50 句','按音色累加总编辑数与参考单位数',label])
            if definition['id']=='s8':
                chips={'ja':[CHIPS[7][1],'含上下限'],'en':[CHIPS[7][0],'含上下限']}
                definition=dict(definition,chips=dataset.get('planned_rate_criteria') or chips.get(language,['本语种语速阈值待配置']))
            skipped=definition['id'] in {f's{number}' for number in dataset.get('skipped_stages', ())}
            outside=bool(dataset.get('stop_after')) and definition['id'] not in dataset['recorded_route']
            if definition['id']=='s12' and dataset.get('stop_after')=='s11' and dataset['id'] not in ('genshin-ja','duplexchat-ja',*SPANISH_YODAS_BATCHES):
                outside=False
            if outside:
                stop=dataset['stop_after']
                stop_label='REF' if stop=='reference' else f'S{int(stop[1:]):02}'
            output.append(dict(definition,directory=directories[definition['id']],
                               total=None,passed=None,rejected=None,review=None,evaluated=None,
                               processed=None,rate=None,progress_rate=None,status='skipped' if skipped or outside else 'pending',
                               status_label=('本轮未排期' if dataset.get('schedule_note') else f'本轮止于 {stop_label}') if outside else '本轮跳过' if skipped else '未开始',rate_label={'s11':'评测完成率','s12':'标注完成率'}.get(definition['id'],'保留率'),
                               unit='音色组' if definition['id'] in ('reference','s11','s12') else
                                    ('源录音' if definition['id']=='s1' else '候选片段'),
                               mode={'s11':'evaluation','s12':'annotation'}.get(definition['id'],'strict'),
                               reasons=[],note=''))
            if definition['id']=='s5' and dataset.get('s5_preparation'):
                preparation=dataset['s5_preparation']
                output[-1].update(status_label=preparation['label'],total=preparation['total'],
                    input_preparation=f"S04 共移交 {preparation['total']:,} 个片段。{preparation['label']}。正式判定发布后显示通过和筛除数量。")
            continue
        stage=dict(stage)
        if dataset.get('screening_run') and dataset['id'] in ('genshin-ja','duplexchat-ja'):
            stage['reused']=stage['id'] in dataset.get('reuse_stages',[])
            if stage['id']=='s2' and 's1' in existing:
                stage.update(input_total=existing['s1']['passed'],input_unit=existing['s1']['unit'])
        stage.setdefault('review_condition',definition.get('review_condition'))
        if stage.get('formal_commit'):
            stage['processed'] = stage['total']
            output.append(stage)
            continue
        total=stage.get('total')
        if stage.get('mode')=='evaluation':
            processed=stage.get('evaluated')
        elif stage.get('mode')=='annotation':
            processed=stage['annotated']
        else:
            counts=[stage.get(key) for key in ('passed','rejected','review')]
            processed=sum(counts) if all(value is not None for value in counts) else None
        progress=min(processed/total,1.) if total and processed is not None else (1. if total==0 else None)
        if 'batch_progress' in stage:
            progress=stage['batch_progress']
        if stage.get('plan_only'):
            status,label,progress='pending','清单已就绪 · 待启动',0.
        elif stage.get('status')=='historical_partial':
            status,label='historical_partial',stage['status_label']
        elif stage.get('increment_running'):
            status,label,progress='running','原结果已保留，新增处理中',None
        elif stage.get('baseline_only'):
            status,label,progress='baseline_retained','原结果已保留，新增待处理',None
        elif stage.get('shard_state') in CHECKPOINT_STATES:
            status=stage['shard_state']
            done,expected=stage['completed_batches'],stage['total_batches']
            progress=done/expected if expected else None
            label=f'{CHECKPOINT_STATES[status]} · {done:,}/{expected:,} 批'
        elif stage.get('feature_progress'):
            status=stage['status']
            done,expected=stage['sources_processed'],stage['source_total']
            progress=done/expected if expected else None
            label=f'声纹提取 · {done:,}/{expected:,} 段' if status=='running' else f'声纹提取{CHECKPOINT_STATES[status]} · {done:,}/{expected:,} 段'
        elif stage.get('assembly_running'):
            status,label='running',f"参考音频组装中 · {total:,} 组"
        elif stage.get('status') in CHECKPOINT_STATES:
            status=stage['status']
            processed=stage['sources_processed']
            expected=stage['source_total']
            progress=processed/expected if expected else None
            source_unit='条源录音' if stage['id'] in ('s1','s2') else '条输入'
            runtime=stage.get('runtime_label',CHECKPOINT_STATES[status])
            label=(f'{runtime} · 已处理 {processed:,} / 上游已送入 {expected:,} {source_unit}'
                   if stage.get('upstream_open') else f'{runtime} · {processed:,}/{expected:,} {source_unit}')
        elif stage.get('mode')=='annotation' and stage.get('annotation_finalized') and total==0:
            progress=None
            status,label='completed','标注完成 · 0 个音色'
        elif stage.get('mode')=='evaluation' and total==0:
            progress=None
            status,label='no_input','无入选音色'
        elif stage.get('evaluation_finalized') and stage.get('pending_asr_threshold'):
            status,label='awaiting_review','评测完成 · '+stage['pending_asr_threshold']
        elif 'evaluation_finalized' in stage:
            if stage['evaluation_finalized']:
                status,label=(('completed','整音色门槛已判定') if stage.get('final_asr_gate',{}).get('finalized') else
                              ('completed','已完成评测') if 's12' in existing else ('awaiting_review','评测完成，待入库判定'))
            elif stage['scored_clips']==stage['requested_clips']:
                status,label='running','已评分，正在汇总'
            else:
                status='running'
                label=f"生成 {stage['generated_clips']:,} 句 · 已评 {stage['scored_clips']:,}/{stage['requested_clips']:,} 句"
        elif stage.get('actual_executed') is False:
            # 挂起双ASR的review记录不是已经执行完的ASR结果。
            processed,progress=0,0. if total else None
            stage.update(passed=None,rejected=None,rate=None)
            status,label='awaiting_review','待双 ASR'
        elif progress is not None and progress<1.:
            status,label='running','进行中'
        elif stage.get('mode')=='evaluation':
            status,label=(('completed','整音色门槛已判定') if stage.get('final_asr_gate',{}).get('finalized') else
                          ('completed','已完成评测') if 's12' in existing else ('awaiting_review','评测完成，待入库判定'))
        elif stage.get('pending_proposals') and not stage.get('review'):
            status,label='awaiting_review',f'{stage["pending_proposals"]:,} 个重切提案待复核'
        elif stage.get('review') or stage.get('pending_proposals'):
            status,label='awaiting_review','待复核'
        elif stage.get('trial'):
            status,label='completed','试跑完成'
        else:
            status,label='completed','已完成'
        stage.update(processed=processed,progress_rate=progress,status=status,status_label=label)
        output.append(stage)
    return output


@lru_cache(maxsize=8)
def _assembly_input(path,revision):
    return Path(read(path).get('config',{}).get('input','')).parent.name


def execution_order(dataset,base):
    stages=dataset['stage_progress']
    performed={s['id']:s for s in stages if s.get('has_evaluation_output') or
               (s.get('processed') and s.get('actual_executed') is not False and s['status'] not in ('skipped','pending','no_input'))}
    if len(performed)<2:return list(performed)
    # A run can explicitly retain its route even if it executes checkpoints out of numeric order.
    path=base/'execution_order.json'
    route=dataset.get('recorded_route') or (read(path)['stages'] if path.is_file() else None)
    if route is not None:
        if 's0' in performed:route=['s0',*route]
        if 's12' in performed and 's11' in route and 's12' not in route:
            route=[*route,'s12']
        return list(dict.fromkeys(sid for sid in route if sid in performed))
    dirs={s['directory']:s['id'] for s in stages}
    parents={}
    for sid,s in performed.items():
        parent=s.get('input_stage_directory')
        if parent=='s10_reference_assembly':
            plan=base/parent/'plan.json'
            if plan.is_file():parent=_assembly_input(plan,plan.stat().st_mtime_ns)
        if parent in dirs:
            parents[sid]=dirs[parent]
        elif sid=='s0':
            parents[sid]=None
        elif sid=='s1':
            parents[sid]='s0' if 's0' in performed else None
        elif sid=='s2' and not parent:
            results=base/s['directory']/'results.jsonl'
            try:
                first=next(iter(read_jsonl(results)),{})
            except (FileNotFoundError,json.JSONDecodeError):
                continue
            if first.get('s1_pass') is True:
                parents[sid]='s1'
    # With partial evidence, show only the unambiguous sequence.
    order=[]
    while parents:
        ready=[sid for sid,parent in parents.items() if parent is None or parent in order]
        if len(ready)!=1:break
        sid=ready[0]
        order.append(sid)
        del parents[sid]
    return order


def snapshot(live=False, *, review=False):
    """v2多语种数据；旧顶层字段继续描述train-clean-100，兼容已有导出。"""
    if os.getenv("VOICE_BANK_LEGACY_DASHBOARD") != "1":
        from dashboard.portable import snapshot as run_snapshot
        return run_snapshot(ROOT / "work", LANGUAGES)
    legacy=_legacy_snapshot(live);rule_text=rules();quotas=voice_quotas()
    audit_path=ROOT/'work/dataset_integrity/report.json'
    audit=read(audit_path).get('datasets',{}) if audit_path.exists() else {}
    libri=audit.get('LibriTTS',{}).get('subsets',{})
    datasets={code:[] for code,_,_ in LANGUAGES}
    datasets['en']=[_dataset(batch_id,'LibriTTS',base,rule_text,live,
                            subset=subset,speakers=libri.get(subset,{}).get('speaker_ids'))
                    for batch_id,base,subset in (
                       ('libritts-clean-100',AUDIO_BATCHES['libritts-clean-100'],'train-clean-100'),
                       ('libritts-clean-360',AUDIO_BATCHES['libritts-clean-360'],'train-clean-360'))]
    datasets['en'].append(_dataset('vctk','VCTK',ROOT/'work/english/VCTK',rule_text,live,
                                   subset='mic1',speakers=audit.get('VCTK',{}).get('speaker_counts',{}).get('mic1')))
    for code,folder in [('en','english'),('ja','japanese'),('ko','korean')]:
        base=ROOT/'work'/folder/'Genshin'
        active=_stage_json(base/'active_screening.json') if code=='ja' else None
        current=_dataset(f'genshin-{code}','Genshin',base,rule_text,live,active=active)
        datasets[code].append(current)
    for code,folder,audit_id in [('pt','portuguese','CML-portuguese'),('es','spanish','CML-spanish')]:
        datasets[code].append(_dataset(f'cml-tts-{code}','CML-TTS',ROOT/'work'/folder/'CML-TTS',rule_text,live,
                                      speakers=audit.get(audit_id,{}).get('speaker_ids')))
    spanish_runs=[_spanish_yodas(batch,rule_text,live) for batch in SPANISH_YODAS_BATCHES]
    increment=_yodas335(rule_text,live)
    if increment:
        spanish_runs.append(increment)
    datasets['es'].extend(spanish_runs)
    openslr=_openslr_es(rule_text)
    if openslr:
        datasets['es'].append(openslr)
    # 未跑正式S0的数据单独列来源状态；不把元数据录音数冒充筛选结果。
    vi=audit.get('YODAS3-vi',{})
    datasets['ja'].insert(0,_duplexchat(rule_text,live))
    common_voice=_common_voice_ja(rule_text,review=True)
    if common_voice:
        datasets['ja'].insert(0,common_voice)
    ja_50000h = _ja_50000h(rule_text, live)
    if ja_50000h is not None:
        datasets['ja'].append(ja_50000h)
    for batch in CASTBOX_RUNS:
        castbox = _castbox_ja(rule_text,batch)
        if castbox is not None:
            datasets['ja'].append(castbox)
    for dataset_id in JA_SCREENING:
        batch = _ja_screening(rule_text, dataset_id)
        if batch is not None:
            datasets['ja'].append(batch)
    datasets['ko'].insert(0,_pending_dataset('yodas3-ko','YODAS3','待接入'))
    datasets['id'].append(_pending_dataset('yodas3-id','YODAS3','待接入'))
    datasets['vi'].append(_pending_dataset('yodas3-vi','YODAS3','已下载，待筛选' if vi.get('recorded_download_state')=='complete' else '待接入',
                            source=vi.get('metadata_recordings') if vi.get('recorded_download_state')=='complete' else None))
    datasets['th'].append(_thai(rule_text))
    languages=[]
    s12_definition=next(rule for rule in pipeline_rules(rule_text) if rule['id']=='s12')
    asr_policies=_stage_json(ROOT/'pipeline/resources/final-asr-thresholds.json') or {}
    for code,name,folder in LANGUAGES:
        rows=datasets[code]
        delivered_ids=set()
        for index,dataset in enumerate(rows):
            base=YODAS335_PATH if dataset['id']==YODAS335_ID else AUDIO_BATCHES.get(dataset['id'],ROOT/'work'/folder/dataset['name'])
            if dataset['status_code']=='not_started' and (base/'s0_manifest/summary.json').is_file() and dataset['id']!='duplexchat-ja':
                dataset=_dataset(dataset['id'],dataset['name'],base,rule_text,live)
                rows[index]=dataset
            dataset['work_directory']=str(base.relative_to(ROOT/'work'))
            if dataset['id'] in SPANISH_STAGE_BATCHES:
                dataset.update(stage_listening_available=live,public_stage_examples=live)
            if dataset['id'] in (*CASTBOX_RUNS,*JA_SCREENING):
                _attach_ja_s10(dataset,rule_text)
                _attach_ja_ref_and_eval(dataset,base,rule_text)
            _attach_asr_gate(dataset,base,code,asr_policies)
            _attach_s12(dataset,base,s12_definition,live)
            dataset['stage_progress']=stage_progress(dataset,rule_text,code)
            if dataset['id'] in (*CASTBOX_RUNS,*JA_SCREENING):
                # The UI supplies placeholders beyond the last audited stage.
                dataset['stage_progress']=[s for s in dataset['stage_progress'] if s.get('status') not in ('skipped','pending')]
            if dataset['id']==YODAS335_ID:
                dataset['stage_progress']=[r for r in dataset['stage_progress'] if r['id'] in dataset['recorded_route']]
            order=execution_order(dataset,base)
            dataset['execution_order']=order
            for stage in dataset['stage_progress']:
                stage['execution_position']=order.index(stage['id'])+1 if stage['id'] in order else None
            dataset['rule_notes']=batch_rule_notes(dataset)
            # Count verified deliveries before per-voice details are removed from anonymous snapshots.
            if dataset.get('delivery'):
                delivery=dataset['delivery']
                delivered_ids.update((delivery['directory'],v['voice_id']) for v in delivery['voices'])
            dataset['final_passed']=_final_passed(dataset,code)
            if code=='ja' and dataset['final_passed'] is not None:
                dataset['cer_passed']=dataset['final_passed']
            if live and dataset['id'] in JA_FINAL_LISTENING:
                _final_listening(dataset,review)
            elif dataset.get('private_review') and (dataset['id'] in (*CASTBOX_RUNS,*JA_SCREENING) or not (live and review)):
                dataset.update(voices=[],delivery=None,listening_available=False)
        quota=quotas[code]
        language=dict(code=code,name=name,target=quota['target'],remaining_target=quota['remaining'],
                      quota=quota,datasets=rows)
        for key in ('source_recordings','reference_total','duration_rejected',
                    'selected_clips','selected_errors','selected_words'):
            language[key]=_known_sum(rows,key)
        words=language['selected_words']
        language['selected_wer']=language['selected_errors']/words if words else None
        language['status']=next((d['status'] for d in rows if d['status_code']=='evaluation_complete'),
                                next((d['status'] for d in rows if d['stages']),rows[0]['status']))
        language['status_code']=next((d['status_code'] for d in rows if d['status_code']=='evaluation_complete'),
                                     next((d['status_code'] for d in rows if d['stages']),rows[0]['status_code']))
        if code=='es' and spanish_runs[0]['stages']:
            focus=next((d for d in reversed(spanish_runs) if d['status_code'] in ('in_progress','evaluating')),spanish_runs[0])
            language.update(status=f"{focus['label']} · {focus['status']}",status_code=focus['status_code'],default_dataset=focus['id'])
        if code=='ja' and common_voice:
            language.update(default_dataset=common_voice['id'],
                            status=f"{common_voice['label']} · {common_voice['status']}",
                            status_code=common_voice['status_code'])
        # Keep dataset.retained as REF input. Language.retained is the count
        # used by existing navigation clients, including the live dashboard.
        accepted=_known_sum(rows,'final_passed')
        references=_known_sum(rows,'retained') or 0
        language.update(final_passed=accepted or 0,retained=accepted or 0,ref_retained=references)
        quota.update(delivered=len(delivered_ids),final_passed=accepted or 0,
                     unallocated_candidates=references)
        if code=='ja':
            language['cer_passed']=quota['cer_passed']=accepted or 0
        if accepted is not None:
            language['status']=f'最终评测通过 {accepted:,} 个 · 已交付 {len(delivered_ids):,} 个'
            if accepted and accepted==len(delivered_ids):
                language['status_code']='delivered'
        evidence=[dataset['age_evidence'] for dataset in _nonoverlapping(rows,'age_evidence')]
        quota['age_evidence']={key:sum(row[key] for row in evidence) for key in
                              ('checked_candidates','checked_source_records','missing_source_records',
                               'known_candidates','unknown_candidates')}
        languages.append(language)
    # 旧音频路由和旧顶层数据仍可用，新增的层级使用显式批次URL。
    legacy['voices']=datasets['en'][0]['voices']
    quota_summary={key:sum(language['quota'][key] for language in languages)
                   for key in ('target','existing','covered','remaining')}
    quota_summary.update(progress=quota_summary['covered']/quota_summary['target'] if quota_summary['target'] else None,
                         delivered=sum(language['quota']['delivered'] for language in languages),
                         new_admissions=0,new_progress=0.,
                         final_passed=sum(language['final_passed'] for language in languages),
                         unallocated_candidates=sum(language['ref_retained'] for language in languages))
    quota_summary['age_evidence']={key:sum(language['quota']['age_evidence'][key] for language in languages)
                                  for key in ('checked_candidates','checked_source_records','missing_source_records',
                                              'known_candidates','unknown_candidates')}
    legacy.update(schema_version=2,languages=languages,pipeline_rules=pipeline_rules(rule_text),
                  quota_summary=quota_summary)
    return legacy


def export(directory):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    data = snapshot()
    payload=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
    with TemporaryDirectory(dir=directory.parent,prefix='.dashboard-export-') as staging:
        pending=Path(staging)
        if data.get("portable"):
            page = (WEB / "portable.html").read_text(encoding="utf-8").replace(
                'data-source="/api/snapshot"', 'data-source="dashboard-data.json"')
            (pending / "index.html").write_text(page, encoding="utf-8")
            (pending / "index.html").replace(directory / "index.html")
        assets = (WEB / "portable.js", WEB / "portable.css") if data.get("portable") else WEB.iterdir()
        for asset in assets:
            if not asset.is_file():
                continue
            target=directory/asset.name
            if target.is_file() and target.read_bytes()==asset.read_bytes():
                continue
            shutil.copy2(asset,pending/asset.name)
            (pending/asset.name).replace(target)
        name='dashboard-data.json'
        target=directory/name
        (pending/name).write_text(payload,encoding='utf-8')
        if target.exists():
            shutil.copymode(target,pending/name)
        (pending/name).replace(target)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--export',type=Path);args=ap.parse_args()
    if args.export:export(args.export);print('已导出进度网页及快照：',args.export)
    else:print(json.dumps(snapshot(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

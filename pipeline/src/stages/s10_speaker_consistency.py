#!/usr/bin/env python3
"""S10 SimAMResNet100 音色一致性：GPU embedding、分窗比较、严格逐对一致。

未提供合格校准报告时只提取和比较，不生成正式通过结论。
诊断模式永远保留上游失败状态；单片段组不声称已验证跨片段一致性。
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm
from pipeline.src.shared.eligibility import eligible

from pipeline.src.shared.common import ROOT,DEFAULT_RUN,build_tasks,ffmpeg_decode,iter_task_audio,read_jsonl,write_jsonl
from pipeline.src.shared.common import stage_output
from pipeline.src.stages.s9_text_dedup import validate_record as validate_s8_record,quality_key,select_representatives,speaker_scope
from pipeline.src.stages.s10_calibrate_threshold import PROTOCOL_ID,PAIR_FIELDS,file_hash,load_report

SR=16000
MIN_SPEECH=3.
TARGET_WINDOW=6.


def validate_record(rec,diagnostic=False):
    validate_s8_record(rec,diagnostic)
    if diagnostic:
        if rec.get('s9_unique') is not True or not isinstance(rec.get('s9_pass'),bool):
            raise ValueError('诊断须为 S9 去重单项保留的候选，并保留真实 s9_pass')
    elif rec.get('s9_pass') is not True:
        raise ValueError('正式 S10 只接受 S1~S9 全通过候选')


def resolve_group_by(rows, group_by):
    """auto 模式按数据字段自动选择分组策略：speaker -> source -> cluster。"""
    if group_by != 'auto':
        return group_by
    labelled = sum(speaker_scope(r)[1] != "candidate_local" for r in rows)
    if 0 < labelled < len(rows):
        return "mixed"
    if labelled:
        return "speaker"
    counts = defaultdict(int)
    for r in rows:
        src = r.get('source_audio_id')
        if src:
            counts[(r['language'], src)] += 1
    if any(n >= 2 for n in counts.values()):
        return 'source'
    return 'cluster'


def partitions(rows, mode):
    if mode != "mixed":
        yield mode, rows
        return
    labelled, unlabelled = [], []
    for row in rows:
        (unlabelled if speaker_scope(row)[1] == "candidate_local" else labelled).append(row)
    yield "speaker", labelled
    yield resolve_group_by(unlabelled, "auto"), unlabelled


def within_window_pairs(rows, max_pairs):
    """A long, uninterrupted recording also produces quadratic within-clip comparisons."""
    total = 0
    for row in rows:
        samples = sum(max(0,round(b*SR)-round(a*SR)) for a,b in row["vad_segments"])
        count = math.ceil(samples / (TARGET_WINDOW * SR))
        total += count * (count - 1) // 2
        if total > max_pairs:
            raise ValueError(f"S10 片段内分窗对超过 {max_pairs:,}，请检查过长录音或缩小批次")
    return total


def pair_budget(rows, mode, include_cross_group, max_pairs):
    pairs = 0
    for kind, part in partitions(rows, mode):
        counts = defaultdict(int)
        for row in part:
            key = None if include_cross_group and kind not in ("source", "cluster") else consistency_group(row, kind)
            pairs += counts[key]
            counts[key] += 1
    if pairs > max_pairs:
        raise ValueError(f"S10 预计 {pairs:,} 个候选对，超过上限 {max_pairs:,}，请按可信身份或原录音分桶")
    return pairs


def effective_limit(mode, threshold, cluster_threshold):
    if mode == "cluster" and threshold is not None:
        return max(threshold, cluster_threshold if cluster_threshold is not None else .80)
    return threshold


def consistency_group(rec,group_by='session'):
    if group_by == 'source':
        return rec['language'], 'source_audio_id', rec.get('source_audio_id') or rec['audio_id']
    if group_by == 'cluster':
        return rec['language'], 'global_cluster', rec['language']
    language,scope,key=speaker_scope(rec)
    if group_by=='speaker':return language,scope,key
    if group_by!='session':raise ValueError('group_by 须为 auto、session、speaker、source 或 cluster')
    # 文件推定的 session_id 不是已知录音场次；此时仍须通过跨片段 embedding 验证。
    session=(rec.get('session_id') if rec.get('session_source') not in (None,'file_inferred') else None)
    return language,scope,key,session if session is not None else 'unknown_session'


def unit_vector(vector):
    x=np.asarray(vector,dtype=np.float64)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all():raise ValueError('无效 embedding')
    norm=float(np.linalg.norm(x))
    if norm<=1e-12:raise ValueError('零 embedding')
    return x/norm


def cosine(a,b):
    return float(np.clip(np.dot(unit_vector(a),unit_vector(b)),-1.,1.))


def balanced_windows(rec,source,*,source_offset_sample=0):
    """VAD 人声拼成内存序列；均衡分窗，每窗有效人声 3~6 秒，不补短窗。"""
    spans=[]
    for start,end in sorted(rec['vad_segments']):
        a=max(0,round(max(start,rec['start_s'])*SR)-source_offset_sample)
        b=min(len(source),round(min(end,rec['end_s'])*SR)-source_offset_sample)
        if b<=a:continue
        if spans and a<=spans[-1][1]:spans[-1]=(spans[-1][0],max(spans[-1][1],b))
        else:spans.append((a,b))
    total=sum(b-a for a,b in spans)
    if total<round(MIN_SPEECH*SR):raise ValueError('有效人声不足 3 秒，不能提取合格 embedding')
    active=np.concatenate([source[a:b] for a,b in spans])
    if not np.isfinite(active).all():raise ValueError('非法音频采样')
    count=max(1,math.ceil(total/(TARGET_WINDOW*SR)))
    cuts=np.linspace(0,total,count+1,dtype=np.int64)
    windows=[]
    for index,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        selected=[];cursor=0
        for a,b in spans:
            left=max(int(lo),cursor);right=min(int(hi),cursor+b-a)
            if right>left:selected.append(dict(start_s=(source_offset_sample+a+left-cursor)/SR,end_s=(source_offset_sample+a+right-cursor)/SR))
            cursor+=b-a
        seconds=(hi-lo)/SR
        if not 3<=seconds<=8:raise ValueError('分窗长度不满足 3~8 秒')
        windows.append((np.array(active[lo:hi],dtype=np.float32,copy=True),
                        dict(window_index=index,speech_duration_s=float(seconds),source_segments=selected)))
    return windows


class WeSpeakerEmbedder:
    def __init__(self,model_dir,device):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        import yaml
        from wespeaker.models.samresnet import SimAM_ResNet100_ASP
        self.torch,self.kaldi=torch,kaldi
        self.device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if self.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('无法访问请求的 CUDA 设备')
        torch.set_num_threads(4)
        torch.manual_seed(0)
        cfg=yaml.safe_load((model_dir/'config.yaml').read_text())
        if cfg['model']!='SimAM_ResNet100_ASP':raise ValueError('权重配置不是指定的 SimAMResNet100')
        self.model=SimAM_ResNet100_ASP(**cfg['model_args'])
        state=torch.load(model_dir/'avg_model.pt',map_location='cpu',weights_only=True)
        if isinstance(state,dict) and 'state_dict' in state:state=state['state_dict']
        self.model.load_state_dict(state,strict=True)
        self.model.eval().to(self.device)
        print(f'SimAMResNet100 推理设备：{self.device}；严格加载官方权重',flush=True)

    def __call__(self,waveform):
        torch=self.torch
        # 与官方 wavform_norm=False 一致：float32 PCM 使用 int16 的幅度尺度。
        pcm=torch.from_numpy(waveform.copy()).unsqueeze(0)*32768.
        features=self.kaldi.fbank(pcm,num_mel_bins=80,frame_length=25,frame_shift=10,
                                  sample_frequency=SR,window_type='hamming',dither=0.)
        features=features-features.mean(dim=0,keepdim=True)
        with torch.inference_mode():
            out=self.model(features.unsqueeze(0).to(self.device))
            if isinstance(out,tuple):out=out[-1]
        return unit_vector(out[0].detach().cpu().numpy())


def save_array(path,array):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,array)
    tmp.replace(path)


def extract_record(rec,data,model,out,diagnostic,*,candidate_wave=None):
    result=dict(rec,s10_mode='diagnostic' if diagnostic else 'pipeline',s10_pass=False,
                s10_embedding_extracted=False,s10_consistency_pass=None,s10_reasons=[],s10_error=None,
                s10_windows=[],s10_internal_min_cosine=None,s10_embedding_path=None)
    try:
        if candidate_wave is None:
            x,err=ffmpeg_decode(rec['audio_path'],1,data,out_sr=SR)
            if x is None:raise ValueError(err)
            windows=balanced_windows(rec,x[:,0])
        else:
            windows=balanced_windows(rec,candidate_wave,source_offset_sample=round(rec['start_s']*SR))
    except Exception as exc:
        result.update(s10_error=str(exc)[:500],s10_reasons=['decode_or_speech_duration_error'])
        return result,None
    try:
        vectors=np.stack([model(w) for w,meta in windows])
        representative=unit_vector(vectors.mean(axis=0))
        stem=hashlib.sha256(rec['audio_id'].encode()).hexdigest()[:24]
        window_path=(out/'embeddings'/f'{stem}_windows.npy').resolve()
        representative_path=(out/'embeddings'/f'{stem}_representative.npy').resolve()
        save_array(window_path,vectors);save_array(representative_path,representative)
        internal=[cosine(vectors[i],vectors[j]) for i in range(len(vectors)) for j in range(i+1,len(vectors))]
        result.update(s10_embedding_extracted=True,s10_windows=[meta for w,meta in windows],
                      s10_window_embeddings_path=str(window_path),s10_embedding_path=str(representative_path),
                      s10_window_embeddings_sha256=file_hash(window_path),
                      s10_internal_pair_count=len(internal),s10_internal_min_cosine=min(internal) if internal else None,
                      s10_window_count=len(vectors),s10_embedding_dim=len(representative))
        return result,vectors
    except Exception as exc:
        result.update(s10_error=str(exc)[:500],s10_reasons=['embedding_error'])
        return result,None


def minimum_cross_cosine(a,b):
    return min(cosine(x,y) for x in a for y in b)


def _positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class ConsistencyGraph:
    """Use one bit per compatible peer and retain the original multi-seed greedy order."""

    def __init__(self, records, vectors, threshold):
        self.threshold = threshold
        eligible_rows = [r for r in records if r["audio_id"] in vectors and threshold is not None
                         and (r["s10_internal_min_cosine"] is None or r["s10_internal_min_cosine"] >= threshold)]
        self.ids = [r["audio_id"] for r in sorted(eligible_rows, key=quality_key)]
        self.positions = {aid: i for i, aid in enumerate(self.ids)}
        self.links = [0] * len(self.ids)

    def add(self, left, right, similarity):
        if left not in self.positions or right not in self.positions or not similarity >= self.threshold:
            return
        i, j = self.positions[left], self.positions[right]
        if i == j:
            raise ValueError("同一片段不能作为两个身份候选")
        self.links[i] |= 1 << j
        self.links[j] |= 1 << i

    def selected(self, *, multiple):
        remaining = (1 << len(self.ids)) - 1
        while remaining:
            best = ()
            for seed in _positions(remaining):
                chosen = 1 << seed
                compatible = self.links[seed] & remaining
                while compatible:
                    bit = compatible & -compatible  # highest-quality remaining candidate
                    chosen |= bit
                    compatible &= self.links[bit.bit_length()-1]
                candidate = tuple(_positions(chosen))
                # A lower position means a better quality_key. Prefer larger groups first.
                if (-len(candidate), candidate) < (-len(best), best):
                    best = candidate
                if chosen == remaining:
                    break
            if multiple and len(best) < 2:
                return
            yield [self.ids[i] for i in best]
            if not multiple:
                return
            for i in best:
                remaining ^= 1 << i


def _graph(records, vectors, threshold):
    graph = ConsistencyGraph(records, vectors, threshold)
    for i, left in enumerate(graph.ids):
        for right in graph.ids[i+1:]:
            graph.add(left, right, minimum_cross_cosine(vectors[left], vectors[right]))
    return graph


def select_consistent_group(records, vectors, threshold):
    return next(_graph(records, vectors, threshold).selected(multiple=False), [])


def extract_consistent_cliques(records, vectors, threshold):
    return list(_graph(records, vectors, threshold).selected(multiple=True))


def compare_and_classify(rows,vectors,threshold,diagnostic,group_by='session',include_cross_group=True,
                         *,cluster_threshold=None,dedup_similarity=0.90,dedup_min_units=10):
    effective_group_by = resolve_group_by(rows, group_by)
    if effective_group_by == "mixed":
        all_pairs, all_groups = [], []
        for mode, part in partitions(rows, effective_group_by):
            _, pairs, groups = compare_and_classify(
                part, vectors, threshold, diagnostic, mode, include_cross_group,
                cluster_threshold=cluster_threshold, dedup_similarity=dedup_similarity,
                dedup_min_units=dedup_min_units)
            all_pairs.extend(pairs)
            all_groups.extend(groups)
        return rows, all_pairs, all_groups
    effective_threshold = effective_limit(effective_group_by, threshold, cluster_threshold)
    multi_clique_mode = effective_group_by in ('source', 'cluster')

    groups=defaultdict(list);pairs=[];group_results=[]
    valid=[r for r in rows if r['audio_id'] in vectors]
    for rec in valid:groups[consistency_group(rec,effective_group_by)].append(rec)
    for rec in valid:
        v=vectors[rec['audio_id']]
        for i in range(len(v)):
            for j in range(i+1,len(v)):
                pairs.append(dict(audio_id_a=rec['audio_id'],audio_id_b=rec['audio_id'],
                                  window_a=i,window_b=j,relation='within_candidate',raw_cosine=cosine(v[i],v[j])))
    graphs = {key: ConsistencyGraph(group, vectors, effective_threshold) for key, group in groups.items()}
    comparison_groups=[valid] if (include_cross_group and not multi_clique_mode) else list(groups.values())
    for bucket in comparison_groups:
        for i,a in enumerate(bucket):
            for b in bucket[i+1:]:
                left, right = a["audio_id"], b["audio_id"]
                key = consistency_group(a, effective_group_by)
                same = key == consistency_group(b, effective_group_by)
                if same:
                    similarity = minimum_cross_cosine(vectors[left], vectors[right])
                    graphs[key].add(left, right, similarity)
                else:
                    similarity = cosine(vectors[left].mean(axis=0), vectors[right].mean(axis=0))
                pairs.append(dict(audio_id_a=left, audio_id_b=right, window_a=None, window_b=None,
                                  relation="same_group_window_min" if same else "cross_group_unverified_diagnostic",
                                  raw_cosine=similarity))
    for key,group in groups.items():
        if not multi_clique_mode:
            selected = next(graphs[key].selected(multiple=False), [])
            group_results.append(dict(group=list(key),member_ids=[r['audio_id'] for r in group],
                                      selected_ids=selected,threshold=effective_threshold,
                                      selected_duration_s=sum(r['end_s']-r['start_s'] for r in group if r['audio_id'] in selected),
                                      target_duration_s=60.,
                                      status='calibration_required' if effective_threshold is None else
                                             ('verified_multi_candidate' if len(selected)>=2 else 'insufficient_consistent_peers')))
            for rec in group:
                rec.update(s10_group=list(key),s10_group_member_count=len(group),s10_threshold=effective_threshold)
                reasons=[]
                if effective_threshold is None:
                    reasons.append('threshold_not_calibrated')
                elif rec['s10_internal_min_cosine'] is not None and rec['s10_internal_min_cosine']<effective_threshold:
                    rec['s10_consistency_pass']=False;reasons.append('internal_window_inconsistency')
                elif rec['audio_id'] not in selected:
                    rec['s10_consistency_pass']=False;reasons.append('not_in_selected_consistent_group')
                elif len(selected)<2:
                    reasons.append('insufficient_group_evidence')
                else:
                    rec['s10_consistency_pass']=True
                if len(group)<2 and 'insufficient_group_evidence' not in reasons:
                    reasons.append('insufficient_group_evidence')
                if diagnostic:reasons.append('diagnostic_only')
                upstream=eligible(rec, 9)
                rec.update(s10_reasons=reasons,s10_upstream_pass=upstream,
                           s10_pass=rec['s10_consistency_pass'] is True and upstream and not diagnostic)
            continue

        # 无全局说话人标签模式（source / cluster）：多团聚类 + 组内补做 S9 文本去重
        by_id = {r['audio_id']: r for r in group}
        cliques = graphs[key].selected(multiple=True)
        assigned = {}
        dup_rejected = {}
        for member_ids in cliques:
            suffix = hashlib.sha256(json.dumps(sorted(member_ids)).encode()).hexdigest()[:16]
            label = f"{key[2]}_g{suffix}" if effective_group_by == 'source' else f"{key[0]}_c{suffix}"
            cluster_key = [key[0], f"{effective_group_by}_cluster", label]
            tagged = [dict(by_id[aid], speaker_group_id=label, speaker_scope="global") for aid in member_ids]
            decisions = select_representatives(
                tagged, dedup_similarity, dedup_min_units, text_field='s6_asr_text', order_key=quality_key,
            )
            unique_ids = [d['audio_id'] for d in decisions if d['s9_unique']]
            dup_ids = {d['audio_id']: d.get('s9_duplicate_of') for d in decisions if not d['s9_unique']}
            selected = unique_ids if len(unique_ids) >= 2 else []
            group_results.append(dict(
                group=cluster_key, member_ids=member_ids, unique_ids=unique_ids,
                selected_ids=selected, duplicate_ids=sorted(dup_ids), threshold=effective_threshold,
                selected_duration_s=sum(by_id[aid]['end_s'] - by_id[aid]['start_s'] for aid in selected),
                target_duration_s=60.,
                status='verified_multi_candidate' if len(selected) >= 2 else 'insufficient_unique_peers',
            ))
            for aid in member_ids:
                if aid in dup_ids:
                    dup_rejected[aid] = (cluster_key, len(member_ids))
                elif aid in selected:
                    assigned[aid] = (cluster_key, len(selected), True)
                else:
                    assigned[aid] = (cluster_key, len(member_ids), False)

        for rec in group:
            aid = rec['audio_id']
            reasons = []
            if effective_threshold is None:
                rec.update(s10_group=list(key), s10_group_member_count=len(group), s10_threshold=None)
                reasons.append('threshold_not_calibrated')
            elif rec['s10_internal_min_cosine'] is not None and rec['s10_internal_min_cosine'] < effective_threshold:
                rec.update(s10_group=list(key), s10_group_member_count=len(group), s10_threshold=effective_threshold)
                rec['s10_consistency_pass'] = False
                reasons.append('internal_window_inconsistency')
            elif aid in dup_rejected:
                ckey, csize = dup_rejected[aid]
                rec.update(s10_group=ckey, s10_group_member_count=csize, s10_threshold=effective_threshold)
                rec['s10_consistency_pass'] = False
                reasons.append('post_cluster_text_duplicate')
            elif aid in assigned:
                ckey, csize, ok = assigned[aid]
                rec.update(s10_group=ckey, s10_group_member_count=csize, s10_threshold=effective_threshold)
                if ok:
                    rec['speaker_group_id'] = ckey[2]
                    rec['s10_consistency_pass'] = True
                else:
                    reasons.append('insufficient_unique_peers')
            else:
                rec.update(s10_group=list(key), s10_group_member_count=len(group), s10_threshold=effective_threshold)
                reasons.append('insufficient_group_evidence')
            if diagnostic:
                reasons.append('diagnostic_only')
            upstream = eligible(rec, 9)
            rec.update(s10_reasons=reasons, s10_upstream_pass=upstream,
                       s10_pass=rec['s10_consistency_pass'] is True and upstream and not diagnostic)
    return rows,pairs,group_results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default=str(DEFAULT_RUN/'s9_text_dedup/passed.jsonl'))
    ap.add_argument('--out',default=None)
    ap.add_argument('--model',default=str(ROOT/'model/wespeaker_simamresnet100_ft'))
    ap.add_argument('--device',default='auto')
    ap.add_argument('--calibration',help='用确认异人对生成的、可复算的校准报告')
    ap.add_argument('--threshold',type=float,default=None,help='直接指定余弦相似度阈值（未提供 --calibration 时生效）')
    ap.add_argument('--cluster-threshold',type=float,default=None,help='cluster 无标签跨文件聚类阈值（默认 max(threshold, 0.80)）')
    ap.add_argument('--group-by',choices=('auto','session','speaker','source','cluster'),default='auto',
                    help='分组模式：auto 自动按字段选择；speaker/session 按已知标签；source 同原录音聚类；cluster 无标签全库聚类')
    ap.add_argument('--within-groups-only',action='store_true',help='只导出组内比较，不计算与筛选无关的跨组诊断对')
    ap.add_argument('--max-pairs', type=int, default=1000000, help='候选比较对数上限，防止全库二次方内存占用')
    ap.add_argument('--dedup-similarity',type=float,default=0.90,help='无标签成组后补做文本去重的近似阈值')
    ap.add_argument('--dedup-min-units',type=int,default=10,help='无标签成组后补做近似去重的最少词/字符数')
    ap.add_argument('--diagnostic',action='store_true')
    args=ap.parse_args()
    try:
        args.out = str(stage_output(args.input, args.out, 's10_consistency' + ('_diagnostic' if args.diagnostic else '')))
    except ValueError as error:
        ap.error(str(error))
    inp=Path(args.input).resolve();model_dir=Path(args.model).resolve()
    out=Path(args.out or DEFAULT_RUN/('s10_consistency_diagnostic' if args.diagnostic else 's10_consistency')).resolve()
    outputs=['results.jsonl','passed.jsonl','rejected.jsonl','diagnostic.jsonl','review.jsonl']
    if inp in [out/n for n in outputs]:ap.error('输出不能覆盖输入')
    config_path=out/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()).get('diagnostic')!=args.diagnostic:
        ap.error('正式/诊断结果须使用不同目录')
    recs=list(read_jsonl(inp));seen=set()
    for r in recs:
        validate_record(r,args.diagnostic)
        if r['audio_id'] in seen:ap.error('重复 audio_id')
        seen.add(r['audio_id'])
    model_hash=file_hash(model_dir/'avg_model.pt')
    calibration=load_report(args.calibration,model_hash) if args.calibration else None
    threshold=calibration['threshold'] if calibration else args.threshold
    resolved_group_by=resolve_group_by(recs,args.group_by)
    if any(x is not None and not -1 <= x <= 1 for x in (threshold, args.cluster_threshold)):
        ap.error("余弦阈值须在 [-1,1]")
    if args.max_pairs < 1 or args.dedup_min_units < 1 or not 0 < args.dedup_similarity <= 1:
        ap.error("检查 max-pairs、dedup-min-units 和 dedup-similarity")
    if args.group_by in ("speaker", "session") and any(speaker_scope(r)[1]=="candidate_local" for r in recs):
        ap.error("存在无全局身份的片段，请选择 auto、source、cluster 或先拆批")
    pair_count = pair_budget(recs, resolved_group_by, not args.within_groups_only, args.max_pairs)
    within_count = within_window_pairs(recs, args.max_pairs)
    effective_threshold = effective_limit(resolved_group_by, threshold, args.cluster_threshold)
    cfg=dict(input=str(inp),input_sha256=file_hash(inp),diagnostic=args.diagnostic,model=str(model_dir),
             model_sha256=model_hash,model_config_sha256=file_hash(model_dir/'config.yaml'),protocol_id=PROTOCOL_ID,
             calibration_report=str(Path(args.calibration).resolve()) if args.calibration else None,
             threshold=effective_threshold,requested_threshold=threshold,device=args.device,
             partition_thresholds={m:effective_limit(m, threshold, args.cluster_threshold)
                                   for m, part in partitions(recs, resolved_group_by) if part},
             candidate_pairs=pair_count, within_window_pairs_estimate=within_count, max_pairs=args.max_pairs, cluster_threshold=args.cluster_threshold,
             dedup_similarity=args.dedup_similarity, dedup_min_units=args.dedup_min_units,
             min_speech_s=3.,target_window_s=6.,max_window_s=8.,
             pair_comparison='minimum raw cosine across every window pair',
             singleton_policy='insufficient_group_evidence',
             selection='iterative_pairwise_cliques_with_post_dedup' if resolved_group_by in ('source','cluster') else 'multi_seed_greedy_pairwise_clique',
             group_by=args.group_by,resolved_group_by=resolved_group_by,include_cross_group=not args.within_groups_only)
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:
        ap.error('已有输入、模型或配置不同；请使用新输出目录')
    out.mkdir(parents=True,exist_ok=True)
    model=WeSpeakerEmbedder(model_dir,args.device) if recs else None
    results=[];vectors={}
    for task in build_tasks(recs,16):
        for rec,data,err in tqdm(iter_task_audio(task),total=len(recs),unit='条'):
            if err:
                r=dict(rec,s10_mode='diagnostic' if args.diagnostic else 'pipeline',s10_pass=False,
                       s10_embedding_extracted=False,s10_consistency_pass=None,s10_error=err,
                       s10_reasons=['decode_error'],s10_windows=[],s10_internal_min_cosine=None,s10_embedding_path=None)
                v=None
            else:r,v=extract_record(rec,data,model,out,args.diagnostic)
            results.append(r)
            if v is not None:vectors[r['audio_id']]=v
    results,pairs,groups=compare_and_classify(results,vectors,threshold,args.diagnostic,
                                            group_by=resolved_group_by,include_cross_group=not args.within_groups_only,
                                            cluster_threshold=args.cluster_threshold,
                                            dedup_similarity=args.dedup_similarity,dedup_min_units=args.dedup_min_units)
    write_jsonl(out/'results.jsonl',results)
    write_jsonl(out/'passed.jsonl',(r for r in results if r['s10_pass']))
    write_jsonl(out/'rejected.jsonl',(r for r in results if r.get('s10_consistency_pass') is False and not args.diagnostic))
    write_jsonl(out/'errors.jsonl',(r for r in results if r.get('s10_error')))
    write_jsonl(out/'diagnostic.jsonl',results if args.diagnostic else [])
    write_jsonl(out/'review.jsonl',(r for r in results if r['s10_embedding_extracted'] and r['s10_consistency_pass'] is None))
    write_jsonl(out/'similarities.jsonl',pairs)
    with (out/'similarities.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['audio_id_a','audio_id_b','window_a','window_b','relation','raw_cosine'])
        writer.writeheader();writer.writerows(pairs)
    with (out/'calibration_pairs_template.csv').open('w',encoding='utf-8',newline='') as f:
        csv.writer(f).writerow(PAIR_FIELDS)
    with (out/'speaker_labels_template.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["audio_id", "speaker_id", "verification_source"])
        writer.writerows((r["audio_id"], "", "") for r in results if r["s10_embedding_extracted"])
    (out/'groups.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2),encoding='utf-8')
    config_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=dict(total=len(results),embeddings_extracted=sum(r['s10_embedding_extracted'] for r in results),
                 passed=sum(r['s10_pass'] for r in results),diagnostic_count=len(results) if args.diagnostic else 0,
                 comparison_pairs=len(pairs),group_count=len(groups),calibrated=calibration is not None,
                 consistency_verified=sum(r['s10_consistency_pass'] is True for r in results),
                 errors=sum(bool(r['s10_error']) for r in results),
                 rejected=sum(r.get('s10_consistency_pass') is False for r in results) if not args.diagnostic else 0,
                 review_required=sum(r['s10_embedding_extracted'] and r.get('s10_consistency_pass') is None for r in results),
                 inference_device_this_run=model.device if model else None,config=cfg)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

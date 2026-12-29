"""从单语种、单数据集的阶段结果导出可复现的试听样例，不改变筛选结果。"""
import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


REASONS = {
    "short_speech": "有效人声不足5秒", "low_speech_ratio": "人声占比不足70%",
    "long_internal_silence": "内部停顿超过1秒", "level_jump": "相邻有效窗口音量差超过6dB",
    "no_speech": "未检出人声", "short_margin": "首尾余量不足",
    "silent": "静音", "decode_error": "音频解码失败", "probe_error": "音频信息读取失败",
    "low_sample_rate": "采样率不足", "low_bit_depth": "位深不足",
    "file_missing": "原始音频不存在", "empty_audio": "音频为空",
    "music_single": "单窗口音乐分数超阈值",
    "music_consecutive": "连续两窗口音乐分数超阈值",
    "special_vocalization_single": "单窗口特殊发声分数超阈值",
    "special_vocalization_consecutive": "连续两窗口特殊发声分数超阈值",
    "inference_error": "模型推理失败",
    "low_sig": "人声质量SIG不达标",
    "low_bak": "背景质量BAK不达标",
    "low_ovrl": "整体音质OVRL不达标",
    "no_detected_speaker": "未检出说话人",
    "overlapping_speech": "多人语音重叠",
    "multiple_speakers_needs_alignment": "检出多说话人待重切复核",
    "sentence_boundary_unverified": "句子边界待核验",
    "high_wer": "文本词错误率WER不达标",
    "high_cer": "文本字符错误率CER不达标",
    "empty_transcript": "ASR转写为空",
    "needs_dual_asr_no_reference": "缺少原文待双ASR复核",
    "needs_dual_asr_unreliable_reference": "原文不可靠待双ASR复核",
    "insufficient_head_margin": "开头人声余量不足",
    "insufficient_tail_margin": "结尾人声余量不足",
    "source_head_unavailable": "源文件开头无足够上下文",
    "source_tail_unavailable": "源文件结尾无足够上下文",
    "extension_requires_revalidation": "扩展片段需重新筛选",
    "zero_duration_alignment_token": "对齐词时长为零",
    "invalid_alignment_timestamps": "词级时间戳异常",
    "alignment_error": "词级对齐失败",
    "alignment_language_unsupported": "尚不支持该语种对齐",
    "missing_asr_text": "缺少ASR文本",
    "too_slow": "语速低于下限",
    "too_fast": "语速高于上限",
    "rate_calculation_error": "语速计算失败",
}
def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def choose(rows, count, stage, seed):
    """固定seed，优先覆盖切分例子、不同筛除原因、说话人及性别；非随机统计样本。"""
    ordered = sorted(rows, key=lambda r: hashlib.sha256(
        f"{seed}|{r['audio_id']}".encode()).digest())
    chosen, ids, speakers, genders = [], set(), Counter(), Counter()

    def take(pool):
        options = [r for r in pool if r['audio_id'] not in ids]
        if not options or len(chosen) >= count:
            return
        r = min(options, key=lambda x: (speakers[x.get('speaker_id')], genders[x.get('gender')]))
        chosen.append(r)
        ids.add(r['audio_id'])
        speakers[r.get('speaker_id')] += 1
        genders[r.get('gender')] += 1

    split = [r for r in ordered if r.get('text_source') == 'dropped_by_split']
    for _ in range(min(2, len(split), max(1, count // 5))):
        take(split)
    reasons = sorted({v for r in ordered for v in r.get(f'{stage}_reasons', [])})
    for _ in range(2):
        for reason in reasons:
            take([r for r in ordered if reason in r.get(f'{stage}_reasons', [])])
    while len(chosen) < min(count, len(ordered)):
        take(ordered)
    return chosen


def export_audio(rec, output, start=None, end=None, *, env=None):
    data = None
    if rec.get('parquet_row') is not None:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(rec['audio_path'])
        index = rec['parquet_row']
        for group in range(pf.num_row_groups):
            n = pf.metadata.row_group(group).num_rows
            if index < n:
                audio = pf.read_row_group(group, columns=['audio']).column('audio')[index].as_py()
                data = audio['bytes']
                if not data:
                    raise ValueError('Parquet音频bytes为空')
                break
            index -= n
        else:
            raise ValueError('Parquet行号越界')
    subfile = data is None and str(rec['audio_path']).startswith('subfile,')
    native_interval = start is not None and end is not None and rec.get('dataset')=='YODAS3' and subfile
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-threads', '1']
    if subfile:
        cmd += ['-protocol_whitelist','file,subfile']
    cmd += ['-i', 'pipe:0' if data is not None else str(rec['audio_path']), '-map', '0:a:0']
    if native_interval:
        # The decoded WebM/Opus timeline starts at PCM sample zero. Container
        # timestamps can start seven milliseconds earlier because of Opus pre-skip.
        rate = rec['sample_rate']
        cmd += ['-af', f'atrim=start_sample={round(start*rate)}:end_sample={round(end*rate)},asetpts=PTS-STARTPTS']
    elif start is not None and end is not None:
        cmd += ['-ss', str(start), '-t', str(end - start)]
    # 不做音量归一化、变速、去噪或采样率/声道转换；>16bit保存在32bit PCM容器。
    codec = 'pcm_s32le' if (rec.get('source_bit_depth') or 16) > 16 else 'pcm_s16le'
    cmd += ['-filter_threads', '1', '-threads', '1', '-c:a', codec, str(output)]
    timeout = max(180, end / 50 + 60) if native_interval else 180
    result = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout, env=env)
    if result.returncode:
        output.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.decode(errors='replace')[-1500:])


def example_filename(rec, index, stage):
    stem = f"{index:02d}_{rec['audio_id']}"
    reasons = rec.get(f'{stage}_reasons', [])
    if reasons:
        stem += '__' + '+'.join(REASONS.get(v, v) for v in reasons[:2])
        if len(reasons) > 2:
            stem += '等'
    stem = re.sub(r'[^\w.+-]', '_', stem)
    return stem.encode('utf-8')[:240].decode('utf-8', errors='ignore') + '.wav'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage-dir', required=True, type=Path)
    ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.count < 1:
        ap.error('--count须大于0')
    stage_dir = args.stage_dir.expanduser().resolve()
    match = re.match(r'^(s\d+)_', stage_dir.name)
    if not match:
        ap.error('--stage-dir须为s1_basic、s2_vad等阶段目录')
    stage = match.group(1)
    selected, scope = {}, set()
    for outcome in ('passed', 'rejected'):
        path = stage_dir / f'{outcome}.jsonl'
        if not path.is_file():
            ap.error(f'阶段尚未完成：缺少{path.name}')
        rows = read_rows(path)
        scope.update((r['dataset'], r['language']) for r in rows)
        selected[outcome] = choose(rows, args.count, stage, args.seed)
    if len(scope) != 1:
        ap.error(f'必须是单语种、单数据集，当前范围：{sorted(scope)}')
    errors = 0
    for outcome, rows in selected.items():
        out = stage_dir / 'listening_examples' / outcome
        out.mkdir(parents=True, exist_ok=True)
        exported = 0
        for index, rec in enumerate(rows, 1):
            try:
                export_audio(rec, out / example_filename(rec, index, stage),
                             rec.get('start_s'), rec.get('end_s'))
                exported += 1
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                errors += 1
                print(f"导出失败 {rec['audio_id']}: {error}", flush=True)
        print(f'{out}: {exported}个WAV', flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

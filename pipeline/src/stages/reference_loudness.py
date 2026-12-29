"""Align selected reference clips while preserving their order and sample boundaries."""
import hashlib
import json
import math
import re
import subprocess

import numpy as np


SEGMENT_MEAN_LOUDNESS = 'segment_mean'
TRUE_PEAK_LIMIT_DBTP = -1.0
LIMITER_RATE = 192000
LIMITER_ATTACK_MS = 5


def measure_loudness(pcm, rate):
    """Read integrated LUFS and true peak dBTP from FFmpeg's EBU R128 meter."""
    result = subprocess.run(
        ['ffmpeg', '-hide_banner', '-nostdin', '-threads', '1', '-filter_threads', '1',
         '-f', 's16le', '-ar', str(rate), '-ac', '1', '-i', 'pipe:0',
         '-af', 'loudnorm=print_format=json', '-f', 'null', '-'],
        input=pcm.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=120,
    )
    report = re.search(rb'\{\s*"input_i".*?\}', result.stderr, re.DOTALL)
    if report is None:
        raise ValueError('无法读取参考音频响度统计')
    stats = json.loads(report.group())
    measured = [float(stats[key]) for key in ('input_i', 'input_tp')]
    return tuple(value if math.isfinite(value) else None for value in measured)


def _limit_peaks(audio, rate):
    # Pad and trim the lookahead delay explicitly for ffmpeg versions without latency compensation.
    delay = LIMITER_RATE * LIMITER_ATTACK_MS // 1000 - 1
    ceiling = 10 ** ((TRUE_PEAK_LIMIT_DBTP - .25) / 20)
    filters = (
        f'aresample={LIMITER_RATE},apad=pad_len={delay},'
        f'alimiter=limit={ceiling:.8f}:level=0:attack={LIMITER_ATTACK_MS}:release=50,'
        f'atrim=start_sample={delay},aresample={rate}'
    )
    result = subprocess.run(
        ['ffmpeg', '-hide_banner', '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
         '-f', 'f32le', '-ar', str(rate), '-ac', '1', '-i', 'pipe:0', '-af', filters,
         '-f', 'f32le', 'pipe:1'],
        input=audio.astype('<f4').tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, timeout=120,
    )
    limited = np.frombuffer(result.stdout, dtype='<f4')
    if len(limited) != len(audio):
        raise ValueError('峰值限制改变了片段采样数')
    return limited


def _adjust(pcm, gain_db, true_peak, rate):
    audio = pcm.astype(np.float64) * (10 ** (gain_db / 20) / 32768)
    limited = true_peak is not None and true_peak + gain_db > TRUE_PEAK_LIMIT_DBTP - .05
    if limited:
        audio = _limit_peaks(audio, rate)
    values = np.rint(audio * 32768)
    if not np.isfinite(values).all() or values.min() < -32768 or values.max() > 32767:
        raise ValueError('参考音频响度调整后出现超出 PCM16 范围的采样')
    return values.astype('<i2'), limited


def align_reference(pcm, segments, rate, target_lufs=SEGMENT_MEAN_LOUDNESS):
    """Match each selected clip to the equal-weight mean of those clips' LUFS."""
    segment_mean = target_lufs == SEGMENT_MEAN_LOUDNESS
    if (not segment_mean and not math.isfinite(target_lufs)) or not len(pcm) or not segments:
        raise ValueError('参考音频需包含可处理的片段及响度目标')
    bounds = []
    measurements = []
    hashes = []
    previous = 0
    for seg in segments:
        start, stop = (round(seg[key] * rate) for key in ('reference_start_s', 'reference_end_s'))
        if not previous <= start < stop <= len(pcm) or pcm[previous:start].any():
            raise ValueError('参考片段边界或静音间隔与采样不符')
        part = pcm[start:stop]
        digest = hashlib.sha256(part.tobytes()).hexdigest()
        if seg.get('pcm16_sha256', digest) != digest:
            raise ValueError('响度对齐输入片段的采样校验不符')
        bounds.append((start, stop))
        hashes.append(digest)
        measurements.append(measure_loudness(part, rate))
        previous = stop
    if bounds[0][0] or previous != len(pcm):
        raise ValueError('参考音频前后须与片段边界对齐')

    source_lufs, source_peak = measure_loudness(pcm, rate)
    if segment_mean:
        measured_lufs = [lufs for lufs, _ in measurements]
        if any(lufs is None for lufs in measured_lufs):
            raise ValueError('所选参考片段存在无法测量的响度')
        target_lufs = math.fsum(measured_lufs) / len(measured_lufs)
    gains = [target_lufs - lufs if lufs is not None else 0.0 for lufs, _ in measurements]
    aligned = pcm.copy()
    whole_gain = 0.0
    for attempt in range(3):
        limited_parts = []
        for (start, stop), (_, peak), gain in zip(bounds, measurements, gains):
            chunk, limited = _adjust(pcm[start:stop], gain + whole_gain, peak, rate)
            aligned[start:stop] = chunk
            limited_parts.append(limited)
        integrated, peak = measure_loudness(aligned, rate)
        if segment_mean or integrated is None or abs(target_lufs - integrated) <= .02 or attempt == 2:
            break
        whole_gain += target_lufs - integrated
    if peak is not None and peak > TRUE_PEAK_LIMIT_DBTP:
        headroom_gain = TRUE_PEAK_LIMIT_DBTP - .1 - peak
        aligned, _ = _adjust(aligned, headroom_gain, peak, rate)
        whole_gain += headroom_gain
        integrated, peak = measure_loudness(aligned, rate)
        if peak is not None and peak > TRUE_PEAK_LIMIT_DBTP:
            raise ValueError('参考音频的真峰值超出上限')

    details = []
    for index, (start, stop) in enumerate(bounds):
        part = aligned[start:stop]
        part_lufs, part_peak = measure_loudness(part, rate)
        details.append(dict(
            segments[index], source_pcm16_sha256=hashes[index],
            pcm16_sha256=hashlib.sha256(part.tobytes()).hexdigest(),
            source_loudness_lufs=measurements[index][0], loudness_lufs=part_lufs,
            true_peak_dbtp=part_peak, fixed_gain_db=round(gains[index] + whole_gain, 6),
            peak_limited=limited_parts[index],
        ))
    summary = dict(method='ebu-r128-segment-mean-v1' if segment_mean else 'ebu-r128-reference-v1',
                   target_lufs=target_lufs, true_peak_limit_dbtp=TRUE_PEAK_LIMIT_DBTP,
                   source_integrated_lufs=source_lufs, source_true_peak_dbtp=source_peak,
                   integrated_lufs=integrated, true_peak_dbtp=peak, whole_gain_db=round(whole_gain, 6))
    return aligned, details, summary

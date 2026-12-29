"""pipeline 公共工具：路径、jsonl 读写、ffprobe/ffmpeg 封装。"""
import gzip
import hashlib
import io
import json
import os
import subprocess
import wave
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
LEGACY_ROOT = Path(os.environ["VOICE_BANK_LEGACY_ROOT"]) if os.environ.get("VOICE_BANK_LEGACY_ROOT") else None
DATA = ROOT / "data"
WORK = ROOT / "work"


DEFAULT_BOUNDARY_MARGIN_S = 0.050
DEFAULT_JA_MORA_RANGE = (6.5, 8.5)
REFERENCE_MIN_SECONDS = 58
REFERENCE_TARGET_SECONDS = 60
REFERENCE_MAX_SECONDS = 65
PCM_RATE = 24000

LANG_CODE = {
    "english": "en", "japanese": "ja", "korean": "ko", "spanish": "es",
    "portuguese": "pt", "indonesian": "id", "vietnamese": "vi", "thai": "th",
}

DATASET_DIRECTORY = {
    "LibriTTS": "LibriTTS", "VCTK": "VCTK", "AI-Hobbyist/Genshin": "Genshin",
    "CML-TTS": "CML-TTS", "YODAS3": "YODAS3",
}


def local_project_path(value):
    """Locate a path recorded under an earlier project root after a transfer."""
    path = Path(value)
    if path.exists():
        return path
    legacy = os.environ.get("VOICE_BANK_LEGACY_ROOT")
    if legacy:
        legacy_root = Path(legacy)
        if path.is_relative_to(legacy_root):
            return ROOT / path.relative_to(legacy_root)
    parts = path.parts
    if ROOT.name in parts:
        idx = len(parts) - 1 - parts[::-1].index(ROOT.name)
        candidate = ROOT.joinpath(*parts[idx + 1:])
        if candidate.exists():
            return candidate
    return path


def dataset_work_dir(dataset, language):
    """每个语种/数据集单独保存结果，不创建跨语种的合并结果。"""
    languages = {code: name for name, code in LANG_CODE.items()}
    if language not in languages or dataset not in DATASET_DIRECTORY:
        raise ValueError(f"未知数据集或语种：{dataset}/{language}")
    return WORK / languages[language] / DATASET_DIRECTORY[dataset]


DEFAULT_RUN = dataset_work_dir("LibriTTS", "en")


def stage_output(input_path, explicit_output, stage):
    """默认与输入阶段放在同一个数据集目录；自定义输入须明确输出位置。"""
    if explicit_output:
        return Path(explicit_output).expanduser()
    parent = Path(input_path).expanduser().resolve().parent.parent
    try:
        parts = parent.relative_to(WORK.resolve()).parts
    except ValueError:
        parts = ()
    if (len(parts) != 2 or parts[0] not in LANG_CODE
            or parts[1] not in DATASET_DIRECTORY.values()):
        raise ValueError("输入须位于 work/<语种>/<数据集>/<阶段>/，自定义输入请显式指定 --out")
    return parent / stage


def read_jsonl(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256(path):
    """计算文件 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_pcm(path, rate=PCM_RATE):
    """校验单声道 16-bit PCM WAV 并返回 (帧数, SHA-256, 是否全静音)。"""
    path = Path(path)
    encoded = path.read_bytes()
    with wave.open(io.BytesIO(encoded), "rb") as stream:
        fmt = stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()
        if fmt != (rate, 1, 2, "NONE"):
            raise ValueError(f"{path}: unexpected WAV format {fmt}")
        frames = stream.getnframes()
        pcm = stream.readframes(frames)
        if frames <= 0 or len(pcm) != frames * 2:
            raise ValueError(f"{path}: empty or truncated PCM")
    return frames, hashlib.sha256(encoded).hexdigest(), not any(pcm)


def store_json(path, data):
    """原子写入格式化 JSON 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def dump_line(obj):
    return json.dumps(obj, ensure_ascii=False) + "\n"


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(dump_line(r))
            n += 1
    os.replace(tmp, path)
    return n


def age_to_group(age):
    """实际年龄 -> 年龄段。儿童 ≤12，少年 13–17，青年 18–39，中年 40–59，老年 ≥60。"""
    if age is None:
        return "unknown"
    if age <= 12:
        return "child"
    if age <= 17:
        return "teen"
    if age <= 39:
        return "young"
    if age <= 59:
        return "middle"
    return "elderly"


def ffprobe(src, data=None, timeout=60):
    """src 为文件路径；data 不为 None 时从 stdin 读字节。返回 (json, err)。"""
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_streams", "-show_format", "-i", "pipe:0" if data is not None else str(src)]
    try:
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "ffprobe_timeout"
    if p.returncode != 0:
        return None, p.stderr.decode("utf-8", "replace").strip()[:300] or "ffprobe_failed"
    try:
        return json.loads(p.stdout), None
    except json.JSONDecodeError:
        return None, "ffprobe_bad_json"


def ffmpeg_decode(src, channels, data=None, timeout=300, out_sr=None):
    """解码为 float32，返回 (ndarray[n, ch], err)。
    channels 为输出声道数（传原始声道数即保持不变，传 1 即合并为单声道）；out_sr 为 None 时保持原采样率。"""
    # 不限线程时 ffmpeg 会按机器核数（240）开线程，系统态开销远大于解码本身
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
           "-i", "pipe:0" if data is not None else str(src),
           "-map", "0:a:0", "-filter_threads", "1", "-threads", "1"]
    if channels == 1:
        cmd += ["-ac", "1"]
    if out_sr:
        cmd += ["-ar", str(out_sr)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
    try:
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "ffmpeg_timeout"
    if p.returncode != 0:
        return None, p.stderr.decode("utf-8", "replace").strip()[:300] or "ffmpeg_failed"
    import numpy as np
    x = np.frombuffer(p.stdout, dtype=np.float32)
    ch = max(int(channels or 1), 1)
    x = x[: len(x) // ch * ch].reshape(-1, ch)
    return x, None


def build_tasks(recs, chunk):
    """把记录分成任务：普通文件每 chunk 条一个任务；parquet 内的音频按行组一个任务。"""
    files, by_parquet = [], defaultdict(list)
    for r in recs:
        (by_parquet[r["audio_path"]] if r.get("parquet_row") is not None else files).append(r)
    tasks = [("files", files[i:i + chunk]) for i in range(0, len(files), chunk)]
    for path, rs in by_parquet.items():
        import pyarrow.parquet as pq
        md = pq.ParquetFile(path).metadata
        starts, s = [], 0
        for i in range(md.num_row_groups):
            starts.append(s)
            s += md.row_group(i).num_rows
        groups = defaultdict(list)
        for r in rs:
            if not 0 <= r["parquet_row"] < s:
                raise ValueError(f"{path}: parquet_row 超出范围")
            rg = max(i for i, st in enumerate(starts) if st <= r["parquet_row"])
            groups[rg].append(r)
        tasks += [("parquet", (path, rg, starts[rg], g)) for rg, g in sorted(groups.items())]
    return tasks


def iter_task_audio(task):
    """逐条产出 (rec, data, err)：普通文件 data=None（直接按路径读），parquet 内音频 data 为字节。"""
    kind, payload = task
    if kind == "files":
        for r in payload:
            yield r, None, None
        return
    path, rg, rg_start, recs = payload
    try:
        import pyarrow.parquet as pq
        col = pq.ParquetFile(path).read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
    except Exception as e:  # noqa: BLE001
        for r in recs:
            yield r, None, f"parquet: {e}"[:300]
        return
    for r in recs:
        audio = col[r["parquet_row"] - rg_start]
        blob = audio.get("bytes") if isinstance(audio, dict) else None
        yield r, blob, None if blob else "empty_parquet_blob"

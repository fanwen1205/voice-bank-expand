"""S0 field contracts. No ML framework or credentials required."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

LANGUAGES = ("en", "es", "ja", "ko", "pt", "th", "vi", "id")
SOURCES = {"dataset", "dataset_lab", "dataset_normalized", "manual", "human_verified"}
LOCAL_LABEL = re.compile(r"(?:speaker|spk)[_-]?\d{1,3}", re.I)
EMPTY = {"", "unknown", "none", "null"}


def present(value):
    return value is not None and str(value).strip().lower() not in EMPTY


def trusted_text(row):
    flag = row.get("reference_text_reliable")
    if flag is not None:
        return flag is True
    return row.get("text_source") in SOURCES or (
        row.get("dataset") == "Common-Voice"
        and row.get("text_source") == "dataset:validated.tsv"
        and (row.get("extra") or {}).get("subset") == "validated"
    )


def speaker_key(row):
    """Only explicit global identities may group clips across recordings."""
    scope = row.get("speaker_scope")
    if scope in ("unknown", "local"):
        return None
    for field in ("speaker_group_id", "speaker_id"):
        value = row.get(field)
        if present(value):
            label = str(value).strip()
            if scope != "global" and (
                LOCAL_LABEL.fullmatch(label) or label.lower().endswith(("_none", "_null", "_unknown"))
            ):
                return None
            return field, label
    return None


def source_path(row):
    raw = row["audio_path"]
    if raw.startswith("subfile,,"):
        extra = row.get("extra") or {}
        offset, size, tar = (extra.get(k) for k in ("tar_offset", "tar_bytes", "tar_path"))
        if (
            type(offset) is not int
            or offset < 0
            or type(size) is not int
            or size <= 0
            or not isinstance(tar, str)
            or not tar
            or row.get("parquet_row") is not None
            or raw != f"subfile,,start,{offset},end,{offset + size},,:{tar}"
        ):
            raise ValueError("tar 定位与 extra.tar_path/tar_offset/tar_bytes 不匹配")
        raw = tar
    if "://" in raw or "\0" in raw:
        raise ValueError("只接收本机文件路径")
    return Path(raw)


def validate(row, language=None, dataset=None):
    if not isinstance(row, dict):
        raise ValueError("清单每行必须是 JSON 对象")
    for key in ("audio_id", "audio_path", "dataset", "language"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} 必须为非空字符串")
    if row["language"] not in LANGUAGES or (language and row["language"] != language):
        raise ValueError(f"language 与批次不一致或未支持：{row['language']}")
    if dataset and row["dataset"] != dataset:
        raise ValueError(f"dataset 与批次不一致：{row['dataset']}，期望 {dataset}")
    for key in ("source_audio_id", "reference_text", "text_source", "session_source"):
        if row.get(key) is not None and not isinstance(row[key], str):
            raise ValueError(f"{key} 须为字符串或 null")
    for key in ("speaker_id", "speaker_group_id", "session_id"):
        if row.get(key) is not None and type(row[key]) not in (int, str):
            raise ValueError(f"{key} 须为字符串、整数或 null")
    if row.get("source_audio_id") is not None and not present(row["source_audio_id"]):
        raise ValueError("source_audio_id 不能为空或未知占位符")
    if row.get("speaker_scope") not in (None, "global", "local", "unknown"):
        raise ValueError("speaker_scope 须为 global、local 或 unknown")
    if row.get("speaker_scope") == "global" and not speaker_key(row):
        raise ValueError("global 身份必须提供有效 speaker_id 或 speaker_group_id")
    if row.get("reference_text_reliable") is not None and type(row["reference_text_reliable"]) is not bool:
        raise ValueError("reference_text_reliable 必须是 JSON 布尔值")
    if not isinstance(row.get("extra", {}), dict):
        raise ValueError("extra 须为对象")
    if any(
        re.match(r"^s\d+_", key) or key in {"start_s", "end_s", "voice_id", "analysis_pcm_path"}
        for key in row
    ):
        raise ValueError("请提供物理切片，将历史阶段字段、voice_id 和原时间坐标保存在 extra 内")
    index = row.get("parquet_row")
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("parquet_row 必须为非负整数或 null")
    path = source_path(row)
    if index is None and path.suffix.lower() == ".parquet":
        raise ValueError("Parquet 输入缺少 parquet_row")
    return path


def check_parquet(path, index, sizes):
    if path not in sizes:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet 清单需要为 S0 和 runner 安装 pyarrow") from exc
        with pq.ParquetFile(path) as data:
            schema = data.schema_arrow
            if "audio" not in schema.names:
                raise ValueError("Parquet 缺少 audio 列")
            kind = schema.field("audio").type
            if not pa.types.is_struct(kind) or kind.get_field_index("bytes") < 0:
                raise ValueError("Parquet 需要 audio.bytes 结构")
            binary = kind.field("bytes").type
            if not (pa.types.is_binary(binary) or pa.types.is_large_binary(binary)):
                raise ValueError("Parquet 的 audio.bytes 须为二进制")
            sizes[path] = data.metadata.num_rows
    if index >= sizes[path]:
        raise ValueError(f"parquet_row 超出文件范围 {index} >= {sizes[path]}")


def inspect_rows(rows, *, language=None, dataset=None, files=True, unique_source=True):
    """Streaming metadata summary; reject duplicate IDs even for custom manifests."""
    sizes = {}
    counts = Counter()
    seen, coordinates = set(), set()
    for n, row in enumerate(rows, 1):
        try:
            path = validate(row, language, dataset)
            dataset = dataset or row["dataset"]
            language = language or row["language"]
            if row["audio_id"] in seen:
                raise ValueError(f"重复 audio_id {row['audio_id']}")
            seen.add(row["audio_id"])
            coordinate = row["audio_path"], row.get("parquet_row")
            if unique_source and coordinate in coordinates:
                raise ValueError("重复文件或 Parquet/归档定位，请先核对重复音频")
            coordinates.add(coordinate)
            if files:
                if not path.is_file():
                    raise ValueError(f"源文件不存在：{path}")
                if row.get("parquet_row") is not None:
                    check_parquet(path, row["parquet_row"], sizes)
                if row["audio_path"].startswith("subfile,,"):
                    extra = row["extra"]
                    if extra["tar_offset"] + extra["tar_bytes"] > path.stat().st_size:
                        raise ValueError("归档定位超出文件")
            if row.get("parquet_row") is not None:
                counts["parquet"] += 1
            if not present(row.get("session_id")) or row.get("session_source") in (None, "", "file_inferred"):
                counts["no_explicit_session"] += 1
            counts["total"] += 1
            counts["global_speaker" if speaker_key(row) else "unlabelled_or_local"] += 1
            if trusted_text(row) and any(
                unicodedata.category(ch)[0] in "LNM" for ch in row.get("reference_text") or ""
            ):
                counts["trusted_text"] += 1
            else:
                counts["needs_dual_asr"] += 1
        except (OSError, ValueError) as exc:
            raise ValueError(f"S0 记录 {n}：{exc}") from exc
    return dict(counts, total=len(seen), dataset=dataset, language=language)


def import_rows(source, language, dataset, audio_root=None):
    """Convert CSV, TSV or JSONL. Relative paths are based on source.parent by default."""
    source = Path(source).resolve()
    root = Path(audio_root).resolve() if audio_root else source.parent
    with source.open(encoding="utf-8-sig", newline="") as stream:
        suffix = source.suffix.lower()
        if suffix in (".csv", ".tsv"):
            data = csv.DictReader(stream, delimiter="," if suffix == ".csv" else "\t")
            if not data.fieldnames or len(set(data.fieldnames)) != len(data.fieldnames):
                raise ValueError("输入表头为空或存在重复列")
        elif suffix == ".jsonl":
            data = (json.loads(line) for line in stream if line.strip())
        else:
            raise ValueError("输入支持 CSV、TSV 或 JSONL")
        for n, row in enumerate(data, 1):
            if not isinstance(row, dict) or None in row:
                raise ValueError(f"第 {n} 条记录列数或格式错误")
            row = {k: v for k, v in row.items() if v not in ("", None)}
            row.setdefault("language", language)
            row.setdefault("dataset", dataset)
            if isinstance(row.get("extra"), str):
                row["extra"] = json.loads(row["extra"])
            if isinstance(row.get("reference_text_reliable"), str):
                flag = row["reference_text_reliable"].strip().lower()
                if flag not in ("true", "false"):
                    raise ValueError(f"记录 {n}：reference_text_reliable 只用 true / false")
                row["reference_text_reliable"] = flag == "true"
            if isinstance(row.get("parquet_row"), str):
                row["parquet_row"] = int(row["parquet_row"])
            raw = row.get("audio_path")
            if not isinstance(raw, str) or not raw.strip() or "://" in raw:
                raise ValueError(f"记录 {n}：缺少本地 audio_path")
            if not raw.startswith("subfile,,"):
                row["audio_path"] = str((root / raw).resolve())
            elif not source_path(row).is_absolute():
                raise ValueError("归档定位须使用绝对 tar 路径")
            if "audio_id" not in row:
                key = [dataset, language, raw, row.get("parquet_row")]
                row["audio_id"] = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:32]
            validate(row, language, dataset)
            yield row

"""One audio file per reference. All recorded source paths are relative to the input root."""
import csv
import json
import os
from pathlib import Path

AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".webm"}


def scan(source):
    if not source.exists():
        raise FileNotFoundError(source)
    base = source if source.is_dir() else source.parent
    if source.is_dir():
        def fail(error):
            raise error
        names = []
        for root, dirs, files in os.walk(source, onerror=fail):
            if any((Path(root)/d).is_symlink() for d in dirs):
                raise ValueError(f"请将符号链接目录改为显式清单: {root}")
            names.extend(Path(root)/f for f in files if Path(f).suffix.lower() in AUDIO)
    elif source.suffix.lower() in AUDIO:
        names = [source]
    else:
        with source.open(encoding="utf-8-sig", newline="") as f:
            kind = source.suffix.lower()
            if kind == ".txt":
                names = [s.strip() for s in f if s.strip()]
            elif kind in (".csv", ".jsonl"):
                rows = csv.DictReader(f) if kind == ".csv" else (json.loads(s) for s in f if s.strip())
                names = [row["audio_path"] for row in rows]
            else:
                raise ValueError(f"不支持的输入: {source}")
    if not names or not all(names):
        raise ValueError(f"空目录或空路径: {source}")
    paths = [(base / name).resolve() for name in names]
    for path in paths:
        if path.suffix.lower() not in AUDIO:
            raise ValueError(f"清单中出现不支持的格式: {path}")
    if len(paths) != len(set(paths)):
        raise ValueError(f"同一路径重复出现: {source}")
    return sorted((Path(os.path.relpath(p, base)).as_posix(), p) for p in paths)

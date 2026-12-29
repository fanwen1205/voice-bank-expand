"""根据 S0 清单核对项目正式目录里的 Genshin 原音。"""
import csv
import io
import os
import stat
import threading
import time
from functools import lru_cache
from pathlib import PurePath

from dashboard.japanese_audio import GENSHIN_DATA, workspace_file, workspace_path
from pipeline.src.shared.common import LEGACY_ROOT, ROOT, read_jsonl


MANIFEST = ROOT / 'work/japanese/Genshin/s0_manifest/manifest.jsonl'
_report_lock = threading.Lock()


def _wav_sizes(directory):
    sizes = {}
    links = set()
    pending = [(directory, '')]
    while pending:
        folder, prefix = pending.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                relative = prefix + entry.name
                if entry.is_symlink():
                    links.add(relative)
                elif entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, relative + '/'))
                elif entry.name.lower().endswith('.wav') and entry.is_file(follow_symlinks=False):
                    sizes[relative] = entry.stat(follow_symlinks=False).st_size
    return sizes, links


@lru_cache(maxsize=1)
def _report(manifest, directory, manifest_version, directory_version):
    sizes, links = _wav_sizes(directory) if directory_version else ({}, set())
    project_path = directory.relative_to(ROOT)
    roots = [base for base in (LEGACY_ROOT / project_path if LEGACY_ROOT else None, directory, project_path) if base is not None]
    prefixes = tuple(str(base) + '/' for base in roots)
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('源录音ID', '相对日语原始目录的路径', '试听缺项'))
        for row in read_jsonl(manifest):
            path = row['audio_path']
            relative = next((path[len(prefix):] for prefix in prefixes if path.startswith(prefix)), '')
            if not relative or relative.startswith('/') or '..' in relative.split('/'):
                writer.writerow((row['audio_id'], '', '清单路径超出正式原音目录'))
                continue
            size = sizes.get(relative)
            if size is None and links and (relative in links or any(str(p) in links for p in PurePath(relative).parents)):
                try:
                    size = workspace_file(directory / relative, directory).stat().st_size
                except (FileNotFoundError, NotADirectoryError):
                    pass
            if size is None:
                writer.writerow((row['audio_id'], relative, '原始音频待接入'))
            elif size == 0:
                writer.writerow((row['audio_id'], relative, '原始 WAV 为空文件'))
        stream.flush()
        return buffer.getvalue()


def current_genshin_gaps(manifest=MANIFEST, directory=GENSHIN_DATA):
    with _report_lock:
        source = workspace_file(manifest, manifest.parent).stat()
        try:
            raw = workspace_path(directory, directory).stat()
        except (FileNotFoundError, NotADirectoryError):
            raw = None
        # The official transfer publishes the tree with a rename. Also refresh later
        # file repairs within a published subdirectory without scanning per request.
        revision = None
        if raw and stat.S_ISDIR(raw.st_mode):
            revision = (raw.st_dev, raw.st_ino, raw.st_mtime_ns, int(time.monotonic() // 300))
        return _report(manifest, directory, (source.st_ino, source.st_size, source.st_mtime_ns), revision)

"""Bind S1/S2 checkpoints to their exact ledger, source metadata and options."""

import hashlib
import json
from pathlib import Path

from pipeline.src.shared.common import read_jsonl, sha256, store_json, write_jsonl
from pipeline.src.shared.manifest import source_path


def source_fingerprint(rows):
    digest = hashlib.sha256()
    containers = set()
    for row in rows:
        path = source_path(row)
        if row.get("parquet_row") is not None or row["audio_path"].startswith("subfile,,"):
            if path in containers:
                continue
            containers.add(path)
        try:
            stat = path.stat()
            info = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
        except FileNotFoundError:
            info = None
        digest.update(json.dumps([str(path), info]).encode() + b"\n")
    return digest.hexdigest()


def model_files(folder):
    """Lightweight local weight metadata plus content hashes for configuration files."""
    root = Path(folder)
    return {
        str(path.relative_to(root)): (
            sha256(path)
            if path.suffix in (".json", ".yaml", ".csv")
            else [path.stat().st_size, path.stat().st_mtime_ns]
        )
        for path in sorted(root.rglob("*"))
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def checkpoint(out, source, options, restart, *, split=False):
    out, source = Path(out), Path(source).resolve()
    ledger, policy = out / "results.jsonl", out / "run_config.json"
    if source.parent == out.resolve():
        raise ValueError("阶段输出不能覆盖输入目录")
    current = dict(
        version=2,
        input=str(source),
        input_sha256=sha256(source),
        sources_stat_sha256=source_fingerprint(read_jsonl(source)),
        options=options,
    )
    if not restart and (policy.exists() or ledger.exists()):
        if not policy.is_file() or json.loads(policy.read_text(encoding="utf-8")) != current:
            raise ValueError("输入清单、源文件或筛选条件变化，禁止复用断点。请使用新批次目录")
    else:
        # Clear the old ledger before binding the new policy, never the reverse.
        ledger.write_bytes(b"")
        store_json(policy, current)
    ledger.touch(exist_ok=True)
    counts = {}
    expected = {}
    failed = set()
    id_field = "s2_input_audio_id" if split else "audio_id"
    error_field = "s2_error" if split else "s1_error"
    for r in read_jsonl(ledger):
        key = r[id_field]
        if r.get(error_field):
            failed.add(key)
        size = r["s2_source_count"] if split else 1
        if expected.setdefault(key, size) != size:
            raise ValueError(f"断点源条数冲突：{key}")
        counts[key] = counts.get(key, 0) + 1
    if counts != expected:
        raise ValueError("断点包含未写完的源或重复条目。请用独立目录重跑本阶段")
    if counts:
        expected.clear()
        unmatched = set(counts)
        unmatched.difference_update(r["audio_id"] for r in read_jsonl(source))
        if unmatched:
            raise ValueError("断点包含本次输入之外的记录")
    if failed:
        write_jsonl(out / "previous_errors.jsonl", (r for r in read_jsonl(ledger) if r[id_field] in failed))
        write_jsonl(ledger, (r for r in read_jsonl(ledger) if r[id_field] not in failed))
    return set(counts) - failed


def retry_errors(ledger, latest, stage):
    """Keep successful and rejected candidates. Retry only execution errors on restart."""
    failed = [key for key, value in latest.items() if value.get(f"{stage}_error")]
    if not failed:
        return
    write_jsonl(ledger.parent / "previous_errors.jsonl", (latest[key] for key in failed))
    for key in failed:
        del latest[key]
    write_jsonl(ledger, latest.values())

"""Portable snapshots. Changing a decision threshold never changes an embedding."""
from dataclasses import dataclass
import json
import os
import numpy as np

from pipeline.src.shared.common import read_jsonl, sha256, store_json, write_jsonl
from .config import overlap
from .scan import scan


@dataclass
class Index:
    rows: list
    vectors: np.ndarray
    key: str
    spec: dict

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder/"embeddings.tmp"
        with tmp.open("wb") as stream:
            np.save(stream, self.vectors, allow_pickle=False)
        os.replace(tmp, folder/"embeddings.npy")
        write_jsonl(folder/"metadata.jsonl", self.rows)
        store_json(folder/"index_info.json", dict(
            version=1, key=self.key, spec=self.spec, files=len(self.rows), indexed=len(self.vectors),
            matrix_sha256=sha256(folder/"embeddings.npy"), rows_sha256=sha256(folder/"metadata.jsonl")))

    @classmethod
    def load(cls, folder):
        info = json.loads((folder/"index_info.json").read_text("utf-8"))
        if (info["version"] != 1 or sha256(folder/"embeddings.npy") != info["matrix_sha256"]
                or sha256(folder/"metadata.jsonl") != info["rows_sha256"]):
            raise ValueError(f"索引不完整或已变化，请重建: {folder}")
        rows = list(read_jsonl(folder/"metadata.jsonl"))
        x = np.load(folder/"embeddings.npy", allow_pickle=False)
        if (len(rows) != info["files"] or x.shape != (info["indexed"], 256)
                or [r["index"] for r in rows if "index" in r] != list(range(len(x)))
                or not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5)):
            raise ValueError(f"索引行或向量异常: {folder}")
        return cls(rows, x, info["key"], info["spec"])


def build(kind, cfg, cache):
    source = getattr(cfg, kind)
    if not source:
        raise ValueError(f"未配置 {kind}_voices")
    entries = scan(source)
    if any(overlap(p, d) for _, p in entries for d in (cfg.work, cfg.model)):
        raise ValueError("输入清单不能引用输出或模型目录")
    rows, unique = [], {}
    for name, path in entries:
        row = dict(path=name, source=kind)
        try:
            st = path.stat()
            if not path.is_file():
                raise ValueError(f"需要普通文件: {name}")
            digest = sha256(path)
            row.update(sha256=digest, file_size=st.st_size, mtime_ns=st.st_mtime_ns)
            unique.setdefault(digest, path)
        except OSError as exc:
            row["error"] = str(exc)
        rows.append(row)
    # A transferred index remains usable even if per-file caches were not transferred.
    previous = cfg.work/"indexes"/kind
    extracted = {}
    if (previous/"index_info.json").exists():
        try:
            prior = Index.load(previous)
        except (OSError, ValueError, KeyError, EOFError):
            prior = None  # regenerate from the original inputs and the independent content cache
        if prior is not None and prior.key == cache.key:
            for old in prior.rows:
                if "index" in old and old["sha256"] in unique:
                    props = {k: old[k] for k in ("duration_s", "speech_s", "windows", "min_window_sim")}
                    extracted[old["sha256"]] = prior.vectors[old["index"]], props
    extracted.update(cache.extract({h: p for h, p in unique.items() if h not in extracted}))
    vectors = []
    for r in rows:
        if "error" in r:
            continue
        vec, props = extracted[r["sha256"]]
        r.update(props)
        if vec is not None:
            r["index"] = len(vectors)
            vectors.append(vec)
    return Index(rows, np.asarray(vectors, dtype="<f4").reshape(-1, 256), cache.key, cache.spec)


def resolve(cfg, row):
    kind = row["source"]
    if kind not in ("existing", "new"):
        raise ValueError("未知的音频来源")
    path = getattr(cfg, kind)
    if path is None:
        raise ValueError("未配置音频根路径")
    return (path if path.is_dir() else path.parent) / row["path"]


def flagged(row, cfg):
    return ("error" in row or (cfg.consistency is not None
            and row["min_window_sim"] < cfg.consistency))

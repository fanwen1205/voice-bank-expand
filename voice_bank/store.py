"""Append-only managed audio. An interrupted publication can be finished from its journal."""
import csv
import json
from pathlib import Path
import re
import shutil
import numpy as np

from pipeline.src.shared.common import sha256, store_json
from voice_dedup.index import Index, build, resolve
from voice_dedup.scan import AUDIO


def records(bank):
    if not bank.exists() or not any(p.name not in (".voice-bank.lock", ".staging") for p in bank.iterdir()):
        return []
    if (bank/"pending.json").exists():
        raise ValueError("入库尚未完成，请执行 recover")
    if not (bank/"bank.json").is_file():
        raise ValueError("voice_bank 必须是空目录或本工具建立的受管库")
    items = json.loads((bank/"bank.json").read_text("utf-8"))["items"]
    seen = set()
    for i, r in enumerate(items, 1):
        p = Path(r["path"])
        if (r["voice_id"] != f"VB{i:06d}" or p.parent != Path("audio")
                or p.stem != r["voice_id"] or p.suffix not in AUDIO or r["sha256"] in seen):
            raise ValueError("受管库记录异常")
        seen.add(r["sha256"])
    return items


def managed_index(cfg, cache, items):
    if items and (cfg.bank/"index_info.json").exists():
        old = Index.load(cfg.bank)
        if old.key == cache.key and [(r["path"], r["sha256"]) for r in old.rows] == [
                (r["path"], r["sha256"]) for r in items]:
            for r in items:
                if sha256(cfg.bank/r["path"]) != r["sha256"]:
                    raise ValueError(f"入库音频已被改动: {r['voice_id']}")
            return old
    current = build("managed", cfg, cache, [(r["path"], cfg.bank/r["path"]) for r in items])
    for item, row in zip(items, current.rows):
        if "error" in row or row["sha256"] != item["sha256"]:
            raise ValueError(f"无法验证受管音频: {item['voice_id']}")
    return current


def select(results, approvals, bootstrap):
    """Recheck manual decisions against the current inputs, policy and bank state."""
    allowed = set()
    if approvals:
        valid = {r["token"] for r in results if r["status"] in {"review", "suspected", "unrated"}}
        with approvals.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                decision = row["decision"].strip()
                if decision not in ("", "reject", "approve"):
                    raise ValueError("复核仅支持 approve、reject 或留空")
                if decision == "approve":
                    if row["token"] not in valid:
                        raise ValueError("复核记录过期或不可放行，请重新查重")
                    allowed.add(row["token"])
    chosen = []
    for r in results:
        if (r["status"] == "passed" or r["token"] in allowed
                or (bootstrap and r["status"] == "empty_bank")):
            chosen.append(r)
    return chosen


def publish(cfg, items, managed, new, chosen, run):
    """Prepare a validated batch before changing any managed file."""
    bank = cfg.bank
    if not chosen:
        return []
    added, rows, vectors = [], list(managed.rows), list(managed.vectors)
    hashes = {r["sha256"] for r in items}
    stage = bank/".staging"/run
    stage.mkdir(parents=True, exist_ok=False)
    for result in chosen:
        row = result["row"]
        if row["sha256"] in hashes:
            continue  # unique storage of identical bytes, no speaker matching within this batch
        src = resolve(cfg, row)
        if src.suffix.lower() not in AUDIO:
            raise ValueError(f"不支持的归档格式: {src}")
        vid = f"VB{len(rows)+1:06d}"
        name = vid + src.suffix.lower()
        dest = stage/name
        shutil.copyfile(src, dest)
        if sha256(dest) != row["sha256"]:
            raise ValueError(f"查重后音频已变化: {src}")
        rel = "audio/" + name
        added.append(dict(voice_id=vid, path=rel, sha256=row["sha256"],
                          original=row["path"], run=run, decision=result["status"]))
        rows.append(dict(row, index=len(vectors), source="managed", path=rel,
                         mtime_ns=dest.stat().st_mtime_ns))
        vectors.append(new.vectors[row["index"]])
        hashes.add(row["sha256"])
    if not added:
        return []
    Index(rows, np.stack(vectors), new.key, new.spec).save(stage)
    store_json(stage/"bank.json", dict(items=items + added))
    with (stage/"catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(added[0]))
        writer.writeheader()
        writer.writerows(items + added)
    store_json(bank/"pending.json", dict(run=run, start=len(items), manifest=sha256(stage/"bank.json")))
    recover(bank)
    return added


def recover(bank):
    journal = json.loads((bank/"pending.json").read_text("utf-8"))
    run = journal["run"]
    if not re.fullmatch("[0-9A-Za-z_-]+", run):
        raise ValueError("无效事务编号")
    stage = bank/".staging"/run
    if journal["manifest"] != sha256(stage/"bank.json"):
        raise ValueError("待提交清单已变化")
    Index.load(stage)
    items = json.loads((stage/"bank.json").read_text("utf-8"))["items"]
    (bank/"audio").mkdir(exist_ok=True)
    if (bank/"audio").is_symlink():
        raise ValueError("音频归档目录不能是符号链接")
    for r in items[journal["start"]:]:
        dest = bank/r["path"]
        src = stage/dest.name
        if dest.is_symlink() or dest.parent != bank/"audio":
            raise ValueError(f"归档目标冲突: {dest}")
        if not dest.exists() and sha256(src) == r["sha256"]:
            src.rename(dest)
        if sha256(dest) != r["sha256"]:
            raise ValueError(f"归档目标冲突: {dest}")
    for name in ("metadata.jsonl", "embeddings.npy", "index_info.json", "catalog.csv", "bank.json"):
        tmp = bank/("." + name + ".tmp")
        shutil.copyfile(stage/name, tmp)
        tmp.replace(bank/name)
    (bank/"pending.json").unlink()
    for name in ("metadata.jsonl", "embeddings.npy", "index_info.json", "catalog.csv", "bank.json"):
        (stage/name).unlink()
    stage.rmdir()

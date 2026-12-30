"""Portable command line for screening, reference search and managed import."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import uuid

from pipeline.src.shared.common import store_json
from pipeline.src.shared.locking import directory_lock
from voice_dedup.config import DEFAULT, load_config, set_devices


def show(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def check(cfg):
    from voice_dedup.scan import scan
    from voice_dedup.embedding import fingerprint
    from voice_dedup.models import FILES
    from voice_bank.store import records
    import torch
    import torchaudio
    import silero_vad
    if not shutil.which("ffmpeg"):
        raise ValueError("需要在 PATH 中安装 FFmpeg")
    if cfg.gpu_ids and torch.cuda.device_count() != len(cfg.gpu_ids):
        raise ValueError("指定的 GPU 不可见")
    key, spec = fingerprint(cfg.model)
    for dest in (cfg.work, cfg.bank):
        import tempfile
        parent = next(p for p in (dest, *dest.parents) if p.exists())
        with tempfile.TemporaryDirectory(dir=parent):
            pass
    show(dict(existing=len(scan(cfg.existing)) if cfg.existing else None,
              new=len(scan(cfg.new)) if cfg.new else None, managed=len(records(cfg.bank)),
              fingerprint=key, official_weights=(spec["weights"] == FILES["avg_model.pt"]
                                                 and spec["config"] == FILES["config.yaml"]),
              gpu_ids=cfg.gpu_ids, ffmpeg=spec["ffmpeg"]))


def execute(cfg, args):
    from voice_bank.store import records, managed_index, select, publish, recover
    from voice_dedup.embedding import Cache
    from voice_dedup.index import Index, build, verify_inputs
    from voice_dedup.report import write_report
    from voice_dedup.search import search
    cmd = args.command
    indexes = cfg.work/"indexes"
    if cmd == "stats":
        result = {"managed": len(records(cfg.bank))}
        for kind in ("existing", "new"):
            if (indexes/kind).is_dir():
                idx = Index.load(indexes/kind)
                result[kind] = dict(files=len(idx.rows), indexed=len(idx.vectors), key=idx.key)
        show(result)
        return
    cfg.work.mkdir(parents=True, exist_ok=True)
    write = cmd in ("import", "dedup-import")
    with ExitStack() as stack:
        stack.enter_context(directory_lock(cfg.work))
        if write:
            cfg.bank.mkdir(parents=True, exist_ok=True)
        if cfg.bank.is_dir():
            stack.enter_context(directory_lock(cfg.bank))
        if cmd == "recover":
            recover(cfg.bank)
            show({"recovered": len(records(cfg.bank))})
            return
        if cmd == "compare":
            new = Index.load(indexes/"new")
            banks = []
            if cfg.existing or (indexes/"existing").exists():
                banks.append(Index.load(indexes/"existing"))
            if records(cfg.bank):
                banks.append(Index.load(cfg.bank))
            if not banks:
                raise ValueError("没有已有库快照或受管声纹库，请先建库")
            extracted = 0
        else:
            cache = Cache(cfg)
            if cmd in ("index", "update"):
                kinds = [args.side] if args.side else [k for k in ("existing", "new") if getattr(cfg, k)]
                if not kinds:
                    raise ValueError("请先设置 existing_voices 或 new_voices")
                counts = {}
                for kind in kinds:
                    index = build(kind, cfg, cache)
                    index.save(indexes/kind)
                    counts[kind] = dict(files=len(index.rows), indexed=len(index.vectors))
                show(dict(indexes=counts, extracted=cache.extracted))
                return
            items = records(cfg.bank)
            if write and not cfg.existing and not items and not args.bootstrap:
                raise ValueError("没有已有库，仅初始化空库时可显式使用 --bootstrap")
            if write and args.bootstrap and (items or cfg.existing):
                raise ValueError("--bootstrap 仅适用于首次创建空库")
            banks = []
            if cfg.existing:
                old = build("existing", cfg, cache)
                old.save(indexes/"existing")
                banks.append(old)
            managed = managed_index(cfg, cache, items)
            if items:
                banks.append(managed)
            new = build("new", cfg, cache)
            new.save(indexes/"new")
            extracted = cache.extracted
        results = search(new, banks, cfg)
        run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:10]
        folder = cfg.work/"runs"/run
        summary = write_report(folder, cfg, new, banks, results, extracted)
        if write:
            chosen = select(results, args.approvals, args.bootstrap)
            if chosen:
                verify_inputs(cfg, [*banks, new])
            added = publish(cfg, items, managed, new, chosen, run)
            store_json(folder/"import.json", added)
            summary["imported"] = len(added)
        show(dict(summary, report=str(folder/"report.html")))


def main(argv):
    if argv[:1] == ["screen"]:
        from pipeline.src.runner import main as screen
        return screen(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in {
        "screen": "原有筛选流程，后接 runner 参数", "check": "检查环境和输入",
        "models": "下载并校验声纹模型", "index": "建库或增量刷新", "update": "增量刷新索引",
        "dedup": "扫描和查重，不入库", "compare": "只比较已有索引快照",
        "import": "重新查重并入库", "dedup-import": "重新查重并入库",
        "recover": "恢复中断的入库事务", "stats": "查看清单和索引统计",
        "dashboard": "打开最近一次本机查重报告",
    }.items():
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--config", type=Path, default=DEFAULT)
        if name == "models":
            p.add_argument("action", choices=["download"])
            p.add_argument("--module", choices=["dedup"], default="dedup")
        if name in ("index", "update"):
            p.add_argument("--side", choices=["existing", "new"])
        if name in ("import", "dedup-import"):
            p.add_argument("--bootstrap", action="store_true", help="首次导入空库")
            p.add_argument("--approvals", type=Path, help="已填写 decision 的 review.csv")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_devices(cfg.gpu_ids)
    if args.command == "check":
        check(cfg)
    elif args.command == "models":
        from voice_dedup.models import download
        download(cfg.model)
        print("模型已校验", cfg.model)
    elif args.command == "dashboard":
        import webbrowser
        reports = sorted((cfg.work/"runs").glob("*/report.html"), key=lambda p: p.stat().st_mtime_ns)
        if not reports:
            raise ValueError("暂无查重报告")
        print(reports[-1])
        webbrowser.open(reports[-1].as_uri())
    else:
        execute(cfg, args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        sys.exit(f"运行失败: {exc}")

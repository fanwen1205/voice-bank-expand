"""Build aggregate snapshots from local batch receipts or export a static dashboard."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dashboard.portable import snapshot as collect
from pipeline.src.shared.common import ROOT

WEB = Path(__file__).parent / "web"
LANGUAGES = (
    ("en", "英语"), ("ja", "日语"), ("ko", "韩语"), ("id", "印尼语"),
    ("pt", "葡萄牙语"), ("es", "西班牙语"), ("vi", "越南语"), ("th", "泰语"),
)


def snapshot():
    return collect(ROOT / "work", LANGUAGES)


def export(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    page = (WEB / "portable.html").read_text(encoding="utf-8").replace(
        'data-source="/api/snapshot"', 'data-source="dashboard-data.json"')
    files = {
        "index.html": page.encode("utf-8"),
        "portable.js": (WEB / "portable.js").read_bytes(),
        "portable.css": (WEB / "portable.css").read_bytes(),
        "dashboard-data.json": json.dumps(snapshot(), ensure_ascii=False, indent=2).encode("utf-8"),
    }
    with TemporaryDirectory(dir=directory.parent, prefix=".dashboard-export-") as staging:
        for name, data in files.items():
            temp = Path(staging) / name
            temp.write_bytes(data)
            temp.replace(directory / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        export(args.export)
        print("已导出进度网页及快照", args.export)
    else:
        print(json.dumps(snapshot(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

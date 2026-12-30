"""Fetch only the pinned public WeSpeaker checkpoint, never arbitrary zip paths."""
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from pipeline.src.shared.common import sha256

URL = "https://modelscope.cn/datasets/wenet/wespeaker_pretrained_models/resolve/master/voxblink2_samresnet100_ft.zip"
ARCHIVE = "ad0873d380acaa7f4256ff37d40217ee31e4955b26a45064a13a14998cc89d16"
FILES = {
    "config.yaml": "f57b7f3784c804d03ca8acd8d23471e85fe05fcf3e3fb1f0c984d461bfb7f589",
    "avg_model.pt": "5aeee438ca23c0ca6e341bab6c6bf7f465497e1dc323bb1bc1074d6a0c778b11",
}


def download(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        if (dest/name).exists() and sha256(dest/name) != expected:
            raise ValueError(f"不覆盖现有权重，请指定空目录: {dest/name}")
    if all((dest/n).exists() for n in FILES):
        return
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        archive = tmp/"weights.zip"
        with urllib.request.urlopen(URL, timeout=120) as stream, archive.open("wb") as out:
            shutil.copyfileobj(stream, out, 1024**2)
        if sha256(archive) != ARCHIVE:
            raise ValueError("下载包 SHA-256 不符，未安装")
        with zipfile.ZipFile(archive) as z:
            for name, expected in FILES.items():
                key, = [k for k in z.namelist() if Path(k).name == name]
                with z.open(key) as stream, (tmp/name).open("wb") as out:
                    shutil.copyfileobj(stream, out)
                if sha256(tmp/name) != expected:
                    raise ValueError(f"模型校验失败: {name}")
        for name in FILES:
            if not (dest/name).exists():
                (tmp/name).replace(dest/name)

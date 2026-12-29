#!/usr/bin/env python3
"""第 0 步：扫描各数据集，生成统一清单（文档"二、数据信息整理"中的筛选前字段）。

输入：
  data/english/LibriTTS/train-clean-100/<spk>/<chapter>/*.wav (+ .normalized.txt)，性别取自 SPEAKERS.txt
  data/english/VCTK 0.92/wav48_silence_trimmed/<spk>/*_micN.flac (+ txt/)，年龄/性别取自 speaker-info.txt
  data/{english,japanese,korean}/AI-Hobbyist/Genshin/<语言>/<角色>/[分类/]*.wav (+ 同名 .lab)
  data/{spanish,portuguese}/CML-TTS/*.parquet（音频字节嵌在 parquet 内）

输出：work/<语种>/<数据集>/s0_manifest/，每个数据集独立保存。
  manifest.jsonl  每行一条音频，字段：
      audio_id, dataset, language, audio_path, parquet_row, reference_text, text_source,
      speaker_id, session_id, session_source, gender, age, age_group, label_source, extra
  summary.json    各数据集条数、跳过的文件

duration_s / sample_rate / channels / source_bit_depth 由第 1 步用 ffprobe 补充。
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

from pipeline.src.shared.manifest import import_rows, inspect_rows

from pipeline.src.shared.common import DATA, LANG_CODE, dataset_work_dir, age_to_group, write_jsonl, sha256

DATASETS = ("libritts", "vctk", "genshin", "cml")


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            t = f.read().strip()
        return t or None
    except FileNotFoundError:
        return None


def base_record(**kw):
    rec = dict(audio_id=None, dataset=None, language=None, audio_path=None, parquet_row=None,
               reference_text=None, text_source=None, speaker_id=None, session_id=None,
               session_source=None, gender="unknown", age=None, age_group="unknown",
               label_source=None, extra={})
    rec.update(kw)
    if rec["session_id"] is None:
        rec["session_id"] = f"file:{rec['audio_id']}"
        rec["session_source"] = "file_inferred"
    return rec


def scan_libritts(limit=None, subsets=None, root=None):
    root = Path(root) if root else DATA / "english" / "LibriTTS"
    selected = sorted(subsets if subsets is not None else
                      (name for name in os.listdir(root) if (root / name).is_dir()))
    for subset in selected:
        if Path(subset).name != subset or not (root / subset).is_dir():
            raise ValueError(f"无效或不存在的LibriTTS子集：{subset}")
    speakers_txt = root / "SPEAKERS.txt"
    if not speakers_txt.exists() and selected:
        speakers_txt = (root / selected[0]).resolve().parent / "SPEAKERS.txt"
    gender = {}
    if speakers_txt.exists():
        for line in speakers_txt.read_text(encoding="utf-8").splitlines():
            if line.startswith(";") or "|" not in line:
                continue
            cols = [c.strip() for c in line.split("|")]
            gender[cols[0]] = {"F": "female", "M": "male"}.get(cols[1], "unknown")
    n = 0
    for subset in selected:
        for dirpath, dirs, files in os.walk(root / subset, followlinks=True):
            dirs.sort()
            for fn in sorted(files):
                if not fn.endswith(".wav"):
                    continue
                stem = fn[:-4]
                spk, chap = stem.split("_")[:2]
                g = gender.get(spk, "unknown")
                yield base_record(
                    audio_id=f"libritts_en_{stem}", dataset="LibriTTS", language="en",
                    audio_path=os.path.join(dirpath, fn),
                    reference_text=read_text(os.path.join(dirpath, stem + ".normalized.txt")),
                    text_source="dataset_normalized",
                    speaker_id=f"libritts_{spk}", session_id=f"libritts_{spk}_{chap}",
                    session_source="dataset_chapter", gender=g,
                    label_source="dataset:SPEAKERS.txt" if g != "unknown" else None,
                    extra={"subset": subset})
                n += 1
                if limit and n >= limit:
                    return


def scan_vctk(mics=("mic1",), limit=None):
    root = DATA / "english" / "VCTK 0.92"
    info = {}
    for line in (root / "speaker-info.txt").read_text(encoding="utf-8").splitlines()[1:]:
        tok = line.split()
        if len(tok) < 3:
            continue
        age = int(tok[1]) if tok[1].isdigit() else None
        info[tok[0]] = (age, {"F": "female", "M": "male"}.get(tok[2], "unknown"), " ".join(tok[3:]))
    pat = re.compile(r"^(?P<spk>[ps]\d+)_(?P<utt>\d+)_(?P<mic>mic\d)\.flac$")
    n = 0
    for spk in sorted(os.listdir(root / "wav48_silence_trimmed")):
        d = root / "wav48_silence_trimmed" / spk
        if not d.is_dir():
            continue
        age, g, accent = info.get(spk, (None, "unknown", None))
        for fn in sorted(os.listdir(d)):
            m = pat.match(fn)
            if not m or m["mic"] not in mics:
                continue
            yield base_record(
                audio_id=f"vctk_en_{spk}_{m['utt']}_{m['mic']}", dataset="VCTK", language="en",
                audio_path=str(d / fn),
                reference_text=read_text(root / "txt" / spk / f"{spk}_{m['utt']}.txt"),
                text_source="dataset",
                speaker_id=f"vctk_{spk}", session_id=f"vctk_{spk}_{m['mic']}",
                session_source="dataset_speaker_mic", gender=g, age=age, age_group=age_to_group(age),
                label_source="dataset:speaker-info.txt" if (g != "unknown" or age) else None,
                extra={"mic": m["mic"], "accent": accent})
            n += 1
            if limit and n >= limit:
                return


def scan_genshin(lang, limit=None):
    code = LANG_CODE[lang]
    root = DATA / lang / "AI-Hobbyist" / "Genshin"
    n = 0
    for lang_dir in sorted(os.listdir(root)):
        base = root / lang_dir
        if not base.is_dir():
            continue
        for dirpath, dirnames, files in os.walk(base):
            dirnames.sort()
            rel_parts = Path(dirpath).relative_to(base).parts
            if not rel_parts:
                continue
            character = rel_parts[0]
            category = "/".join(rel_parts[1:]) or None
            for fn in sorted(files):
                if not fn.endswith(".wav"):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, root)
                h = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
                unknown_spk = character.startswith("#Unknown")
                yield base_record(
                    audio_id=f"genshin_{code}_{h}", dataset="AI-Hobbyist/Genshin", language=code,
                    audio_path=path,
                    reference_text=read_text(path[:-4] + ".lab"), text_source="dataset_lab",
                    speaker_id=None if unknown_spk else f"genshin_{code}_{character}",
                    extra={"character": character, "category": category})
                n += 1
                if limit and n >= limit:
                    return


def scan_cml(lang, skipped, limit=None):
    import pyarrow.parquet as pq
    code = LANG_CODE[lang]
    root = DATA / lang / "CML-TTS"
    seen = set()
    n = 0
    for fn in sorted(os.listdir(root)):
        if not fn.endswith(".parquet"):
            continue
        path = root / fn
        try:
            tb = pq.read_table(path, columns=["audio.path", "text", "speaker_id", "duration", "levenshtein"])
        except Exception as e:  # noqa: BLE001
            skipped.append({"path": str(path), "error": str(e)[:200]})
            continue
        split = fn.split("-")[0]
        cols = tb.to_pydict()
        for i in range(tb.num_rows):
            stem = (cols["path"][i] or f"row{i}").rsplit(".", 1)[0]
            parts = stem.split("_")
            aid = f"cml_{code}_{stem}"
            if aid in seen:
                aid = f"cml_{code}_{split}_{stem}"
            seen.add(aid)
            spk = cols["speaker_id"][i]
            book = parts[1] if len(parts) >= 3 else None
            yield base_record(
                audio_id=aid, dataset="CML-TTS", language=code,
                audio_path=str(path), parquet_row=i,
                reference_text=(cols["text"][i] or "").strip() or None, text_source="dataset",
                speaker_id=f"cml_{code}_{spk}" if spk is not None and str(spk).strip() else None,
                session_id=f"cml_{code}_{spk}_{book}" if book else None,
                session_source="dataset_book" if book else None,
                extra={"split": split, "inner_name": cols["path"][i],
                       "meta_duration": cols["duration"][i], "wav2vec_levenshtein": cols["levenshtein"][i]})
            n += 1
            if limit and n >= limit:
                return


def main():
    ap = argparse.ArgumentParser(description="建立独立的语种/数据集清单，不输出合并清单")
    ap.add_argument("--datasets", default="libritts", help=f"逗号分隔，可选 {DATASETS}；多数据集自动分目录")
    ap.add_argument("--language", choices=tuple(LANG_CODE.values()), help="只扫描指定语种")
    ap.add_argument("--vctk-mics", default="mic1")
    ap.add_argument("--libritts-root", help="LibriTTS来源根目录；默认沿用工作数据目录")
    ap.add_argument("--subset", action="append", help="仅扫描指定LibriTTS子集，可重复；须显式指定独立--out")
    ap.add_argument("--limit", type=int, default=None, help="每个数据集/语种最多取前N条")
    ap.add_argument("--out", default=None, help="仅单数据集/单语种时可自定义输出目录")
    ap.add_argument("--source", type=Path, help="自有 CSV / TSV / JSONL，每行至少有 audio_path")
    ap.add_argument("--dataset-name", help="自有数据集的名称")
    ap.add_argument("--audio-root", type=Path, help="相对音频路径基准，默认与源清单同目录")
    args = ap.parse_args()
    if args.source:
        if not args.language or not args.dataset_name or not args.out:
            ap.error("--source 需要 --language、--dataset-name 和 --out")
        if args.limit or args.subset or args.libritts_root:
            ap.error("通用导入不支持内置数据集的筛选参数")
        out = Path(args.out)
        manifest = out / "manifest.jsonl"
        if manifest.exists() or (out.parent / "s1_basic/results.jsonl").exists():
            ap.error("目标已有清单或筛选结果，请使用全新批次目录")
        def records_from_file():
            for row in import_rows(args.source, args.language, args.dataset_name, args.audio_root):
                yield base_record(**row)
        from pipeline.src.shared.common import read_jsonl, store_json
        temp = out / "import.pending.jsonl"
        try:
            n = write_jsonl(temp, records_from_file())
            if not n:
                ap.error("清单没有记录")
            summary = inspect_rows(read_jsonl(temp), language=args.language, dataset=args.dataset_name)
            summary["manifest_sha256"] = sha256(temp)
            temp.replace(manifest)
            store_json(out / "summary.json", summary)
        finally:
            temp.unlink(missing_ok=True)
            temp.with_suffix(".jsonl.tmp").unlink(missing_ok=True)
        print(json.dumps(summary, ensure_ascii=False))
        return
    if args.dataset_name or args.audio_root:
        ap.error("--dataset-name 和 --audio-root 仅配合 --source 使用")
    wanted = set(args.datasets.split(","))
    if not wanted or wanted - set(DATASETS):
        ap.error(f"datasets只能选 {DATASETS}")
    if args.limit is not None and args.limit < 1:
        ap.error("limit须为正整数")
    if (args.subset or args.libritts_root) and (wanted != {"libritts"} or not args.out):
        ap.error("LibriTTS来源/子集选择须仅选libritts并显式指定独立--out")
    specifications = []
    if "libritts" in wanted:
        specifications.append(("libritts", "LibriTTS", "en", None))
    if "vctk" in wanted:
        specifications.append(("vctk", "VCTK", "en", None))
    if "genshin" in wanted:
        specifications += [("genshin", "AI-Hobbyist/Genshin", LANG_CODE[lang], lang)
                           for lang in ("english", "japanese", "korean")]
    if "cml" in wanted:
        specifications += [("cml", "CML-TTS", LANG_CODE[lang], lang)
                           for lang in ("spanish", "portuguese")]
    if args.language:
        specifications = [entry for entry in specifications if entry[2] == args.language]
    if not specifications:
        ap.error("所选数据集不包含指定语种")
    if args.out and len(specifications) != 1:
        ap.error("自定义--out只能对应一个语种/数据集；请加--language或省略--out自动分目录")
    ids = set()
    for selector, dataset, language, language_name in specifications:
        skipped = []
        if selector == "libritts":
            records = scan_libritts(args.limit, args.subset, args.libritts_root)
        elif selector == "vctk":
            records = scan_vctk(tuple(args.vctk_mics.split(",")), args.limit)
        elif selector == "genshin":
            records = scan_genshin(language_name, args.limit)
        else:
            records = scan_cml(language_name, skipped, args.limit)
        out = Path(args.out) if args.out else dataset_work_dir(dataset, language) / "s0_manifest"
        if (out / "manifest.jsonl").exists() or (out.parent / "s1_basic/results.jsonl").exists():
            ap.error(f"{out} 已有清单或结果，请指定独立批次")
        t0 = time.time()
        def checked_rows():
            for record in records:
                if record["audio_id"] in ids:
                    raise RuntimeError(f"audio_id重复: {record['audio_id']}")
                ids.add(record["audio_id"])
                yield record
        n = write_jsonl(out / "manifest.jsonl", checked_rows())
        summary = dict(total=n, manifest_sha256=sha256(out / "manifest.jsonl"), by_dataset_language={f"{dataset}|{language}": n},
                       skipped_files=skipped,
                       args=dict(vars(args), datasets=selector, language=language, out=str(out)),
                       elapsed_s=round(time.time()-t0, 1))
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if skipped or n == 0:
            ap.error(f"{dataset} 清单不完整，读取 {n} 条，跳过 {len(skipped)} 个文件。请核查 summary.json")


if __name__ == "__main__":
    main()

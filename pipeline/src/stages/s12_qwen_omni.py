"""Run and verify whole-reference Qwen3-Omni S12 annotations after the S11 gate."""
import argparse
import csv
from pipeline.src.shared.locking import directory_lock
import hashlib
import json
import os
import wave
from pathlib import Path
from types import SimpleNamespace

from pipeline.src.stages import qwen_omni_voice_profile as qwen
from pipeline.src.shared.common import sha256, store_json
from pipeline.src.shared.common import ROOT, read_jsonl, write_jsonl
from pipeline.src.stages.s12_age_gender import PERCEIVED_AGE_BANDS, by_voice, final_references

MODEL = "Qwen3-Omni-30B-A3B-Instruct"
PROFILE = "qwen3_omni"
CATALOG = "千问音色标注.csv"
COLUMNS = ["审听序号", "voice_id", "性别", "听感年龄（岁）", "年龄段", "音高感", "音色特质", "语速感", "情绪", "录音环境"]


def inputs(refs):
    return [dict(voice_id=r["voice_id"], audio_path=r["reference_audio_path"],
                 sha256=r["reference_sha256"]) for r in refs]


def annotation(ref, raw, run_id):
    vid = ref["voice_id"]
    if (raw["status"] != "ok" or raw["sha256"] != ref["reference_sha256"]
            or raw["run_id"] != run_id or qwen.interval(raw)):
        raise ValueError(f"{vid} 的标签未完成或与整段 REF 不符")
    with wave.open(ref["reference_audio_path"], "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    if abs(raw["audio_seconds"] - duration) > 1 / qwen.SAMPLE_RATE:
        raise ValueError(f"{vid} 的推理音频时长与 REF 不符")
    p = qwen.parse_profile(raw["raw_output"])
    if p != raw["profile"]:
        raise ValueError(f"{vid} 的标签与原始回答不符")
    group = next((key for _, _, key, label in PERCEIVED_AGE_BANDS if label == p["age_band"]), "unknown")
    reasons = [k for k, v in p.items() if v == qwen.UNKNOWN or v == [] or v is None]
    return dict(**ref, profile=p, run_id=run_id, audio_seconds=raw["audio_seconds"],
                generation_mode=raw.get("generation_mode", "prompt_retry" if "first_raw_output" in raw else "default"),
                estimated_age_years=p["age_years"], perceived_age_years=p["age_years"],
                perceived_age_group=group, perceived_age_label=p["age_band"], perceived_gender_label=p["gender"],
                model_voice_type={"男生": "male", "女生": "female"}.get(p["gender"], "unknown"),
                label_review_reasons=reasons)


def catalog_row(row, index):
    p = row["profile"]
    prefix = {"duplexchat": "DC", "genshin": "GS", "ja50000h": "J5", "jvs": "JV",
              "castbox": "CB", "yodas3": "YD"}.get(row["voice_id"].split("_ja_", 1)[0], "CV")
    if row["voice_id"].startswith(("yodas3_es_", "cml_es_")):
        prefix = "YD" if row["voice_id"].startswith("yodas3_es_") else "CM"
    if row["voice_id"].startswith("slr_es_"):
        prefix = "SL"
    return [f"{prefix}{index:02}", row["voice_id"], p["gender"], p["age_years"], p["age_band"],
            p["pitch"], "、".join(p["timbre"]), p["speed"], p["emotion"], p["environment"]]


def verify(batch, s11_directory, src, model_dir=ROOT / "model" / MODEL):
    refs = sorted(final_references(batch, s11_directory=s11_directory), key=lambda r: r["voice_id"])
    if list(read_jsonl(src / "inputs.jsonl")) != inputs(refs):
        raise ValueError("输入清单与 S11 通过的 REF 不一致")
    if not refs:
        if (src / "results.jsonl").exists() and list(read_jsonl(src / "results.jsonl")):
            raise ValueError("当前通过集为空，但存在历史标注")
        return [], "empty"
    cfg = json.loads((src / "results.run.json").read_text(encoding="utf-8"))
    run_id = cfg.pop("run_id")
    if (hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != run_id
            or cfg["prompt"] != qwen.PROMPT or cfg["system"] != qwen.SYSTEM
            or cfg["sample_rate"] != qwen.SAMPLE_RATE or cfg["script_sha256"] != sha256(Path(qwen.__file__))
            or cfg["age_band_rule"] != qwen.BAND_RULE or cfg["backend"] != "transformers-thinker"
            or cfg["model_files_sha256"]["config.json"] != sha256(model_dir / "config.json")):
        raise ValueError("千问推理配置或标签定义发生变化")
    raw = by_voice(read_jsonl(src / "results.jsonl"))
    if raw.keys() != {ref["voice_id"] for ref in refs}:
        raise ValueError("S12 结果未精确覆盖 S11 通过清单")
    if (src / "repaired.jsonl").is_file():
        from pipeline.src.stages import qwen_omni_profile_repair as repair
        fixes = by_voice(read_jsonl(src / "repaired.jsonl"))
        if fixes.keys() != {k for k, row in raw.items() if row["status"] == "error"}:
            raise ValueError("重听清单与首轮失败记录不一致")
        for key, fix in fixes.items():
            original = raw[key]
            if (fix["repair_script_sha256"] != sha256(Path(repair.__file__))
                    or fix["generation_mode"] != "fixed_vocabulary_repair"
                    or fix["unconstrained_output"] != original["raw_output"]
                    or fix["unconstrained_error"] != original["error"]
                    or any(fix[k] != original[k] for k in ("sha256", "run_id", "audio_seconds"))):
                raise ValueError(f"{key} 的重听结果与原始记录不一致")
            raw[key] = fix
    rows = [annotation(ref, raw[ref["voice_id"]], run_id) for ref in refs]
    return rows, run_id


def publish(batch, s11_directory, src, out, model_dir=ROOT / "model" / MODEL):
    rows, run_id = verify(batch, s11_directory, src, model_dir)
    out.mkdir(parents=True, exist_ok=True)
    with directory_lock(out, wait=False):
        summary = out / "summary.json"
        if summary.exists():
            previous = json.loads(summary.read_text())
            if previous.get("output_profile") != PROFILE or previous["policy"].get("run_id") != run_id:
                raise ValueError("已有其他 S12 模型或配置的结果，请使用独立批次")
        target = out / "results.jsonl"
        write_jsonl(target, rows)
        catalog = out / CATALOG
        tmp = catalog.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows(catalog_row(row, i) for i, row in enumerate(rows, 1))
        tmp.replace(catalog)
        store_json(summary, dict(stage="S12", state="complete", voices=len(rows), completed_voices=len(rows),
                                 output_profile=PROFILE, label_source="acoustic_model_estimate",
                                 age_bands=PERCEIVED_AGE_BANDS, label_review_count=sum(bool(r["label_review_reasons"]) for r in rows),
                                 policy=dict(model="Qwen/" + MODEL, run_id=run_id, s11_directory=s11_directory,
                                             input="full_reference_wav", sample_rate=qwen.SAMPLE_RATE),
                                 raw_directory=str(src.relative_to(batch)), raw_sha256=sha256(src / "results.jsonl"),
                                 repaired_sha256=sha256(src / "repaired.jsonl") if (src / "repaired.jsonl").is_file() else None,
                                 results_sha256=sha256(target), catalog=CATALOG, catalog_sha256=sha256(catalog)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--s11-directory", required=True, choices=("s11_clone", "s11_clone_minimax"))
    parser.add_argument("--model", type=Path, default=ROOT / "model" / MODEL)
    parser.add_argument("--infer", action="store_true", help="用已指定的可见 GPU 补跑缺失行")
    args = parser.parse_args()
    batch = args.batch.resolve()
    src = batch / "screening_runs/qwen3-omni-s12"
    src.mkdir(parents=True, exist_ok=True)
    with directory_lock(src, wait=False):
        if args.infer and not (src / "repaired.jsonl").is_file():
            if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
                parser.error("请明确指定一张已确认的 GPU")
            # Like S6/S7, avoid native Triton compilation on hosts without Python.h.
            # Set this before qwen.evaluate imports torch. Respect explicit overrides.
            os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
            refs = sorted(final_references(batch, s11_directory=args.s11_directory), key=lambda r: r["voice_id"])
            path = src / "inputs.jsonl"
            if path.exists() and list(read_jsonl(path)) != inputs(refs):
                raise ValueError("已保存的输入与当前 REF 不符")
            write_jsonl(path, inputs(refs))
            params = SimpleNamespace(input=path, output=src / "results.jsonl", model=args.model.resolve(),
                                     device_map="cuda:0", attention="sdpa")
            if not refs:
                (src / "results.jsonl").touch(exist_ok=True)
            elif qwen.evaluate(params):
                raise ValueError("部分千问回答未通过校验，请检查原始输出")
        publish(batch, args.s11_directory, src, batch / "s12_age_gender", args.model.resolve())


if __name__ == "__main__":
    main()

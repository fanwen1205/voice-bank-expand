"""S12 对同一批次 REF 入选且已完成 S11 的参考 WAV 做听感年龄和声音类型标注。"""
import argparse
import csv
from pipeline.src.shared.locking import directory_lock
import hashlib
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pipeline.src.shared.common import sha256, store_json
from pipeline.src.stages.final_asr_gate import evaluate as evaluate_final_asr, managed_batch
from pipeline.src.shared.common import ROOT, WORK, age_to_group, ffmpeg_decode, local_project_path, read_jsonl, write_jsonl


MODEL_DIR = ROOT / "model/wav2vec2-large-robust-24-ft-age-gender"
AGE_LABELS = {"child": "儿童", "teen": "少年", "young": "青年", "middle": "中年", "elderly": "老年"}
CLASSES = ("female", "male", "child")
GENDER_AGE_PROFILE = "gender_age_only"
GENDER_AGE_CATALOG = "性别与年龄.csv"
PERCEIVED_AGE_BANDS = (
    (4, 12, "child", "幼年"), (13, 18, "teen", "少年"), (19, 35, "young", "青年"),
    (36, 55, "middle", "中年"), (56, None, "elderly", "老年"),
)
_model = None
_extractor = None
_device = None


def by_voice(rows):
    indexed = {}
    for row in rows:
        voice_id = row["voice_id"]
        if not voice_id or voice_id in indexed:
            raise ValueError(f"缺失或重复的 voice_id：{voice_id}")
        indexed[voice_id] = row
    return indexed


def final_references(batch, *, s11_directory="s11_clone"):
    sources = [p for p in (batch / "reference_duration/passed.jsonl",
                           batch / "s10_reference_duration/passed.jsonl") if p.is_file()]
    if len(sources) != 1:
        raise ValueError(f"{batch} 应有一份 REF 通过清单，找到 {sources}")
    refs = by_voice(read_jsonl(sources[0]))
    ref_summary = json.loads((sources[0].parent / "summary.json").read_text())
    stage = batch / s11_directory
    summary = json.loads((stage / "summary.json").read_text())
    evaluated = by_voice(read_jsonl(stage / "voices_evaluated.jsonl"))
    if ref_summary["passed"] != len(refs) or summary["voices"] != len(evaluated) or summary.get("diagnostic"):
        raise ValueError(f"{batch} 的 REF 或 S11 清单与正式汇总不符")
    strict = summary.get("config", {}).get("backend") == "minimax" or managed_batch(batch) is not None
    gate = evaluate_final_asr(stage) if refs or strict else None
    accepted = set()
    if refs and gate is None:
        raise ValueError("缺少有效的整音色门禁，禁止默认放行")
    if gate is not None:
        policy, decisions = gate
        if policy["pending"] or policy["voices"] != len(refs):
            raise ValueError(f"{batch} 的最终 ASR 判定尚未覆盖全部 REF 音色")
        if strict:
            receipt = json.loads((stage/"final_asr_gate.json").read_text(encoding="utf-8"))
            decisions_hash = receipt.pop("decisions_sha256")
            if receipt != policy or sha256(stage/"final_asr_voices.csv") != decisions_hash:
                raise ValueError("最终判定发生变化，请重新执行 s11_gate")
        accepted = {r["source_voice_id"] for r in decisions if r["decision"] == "passed"}
    selected = []
    for voice_id, ref in refs.items():
        score = evaluated.get(voice_id, {})
        if (score.get("evaluation_complete") is not True or score.get("diagnostic")
            or not score.get("requested") or score["requested"] != score["scored"]):
            raise ValueError(f"{voice_id} 尚无完整的正式 S11 评分")
        path = local_project_path(ref["reference_audio_path"])
        if not path.is_absolute():
            path = ROOT / path
        scored_path = local_project_path(score["reference_audio_path"])
        if (ROOT / scored_path).resolve() != path.resolve() or sha256(path) != ref["reference_sha256"]:
            raise ValueError(f"{voice_id} 的 REF、S11 路径或参考 WAV 哈希不符")
        if voice_id in accepted:
            selected.append(dict(voice_id=voice_id, reference_audio_path=str(path),
                                 reference_sha256=ref["reference_sha256"]))
    return selected


def load_worker(device, threads):
    import torch
    from pipeline.src.stages.age_gender import load_model

    global _model, _extractor, _device
    torch.set_num_threads(threads)
    _extractor, model = load_model()
    _model = model.to(device)
    _device = device


def predict(reference):
    import torch
    from pipeline.src.stages.age_gender import SAMPLE_RATE

    raw = Path(reference["reference_audio_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["reference_sha256"]:
        raise ValueError(f"推理前参考 WAV 已变更：{reference['voice_id']}")
    audio, error = ffmpeg_decode(None, 1, data=raw, out_sr=SAMPLE_RATE)
    if error or not len(audio):
        raise ValueError(f"{reference['voice_id']} 参考 WAV 解码失败：{error}")
    inputs = _extractor(audio[:, 0], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.inference_mode():
        age, probabilities = _model(inputs.input_values.to(_device))
    years = age.item() * 100
    probs = dict(zip(CLASSES, probabilities[0].tolist()))
    if not math.isfinite(years) or not all(0 <= p <= 1 for p in probs.values()) or not math.isclose(sum(probs.values()), 1, abs_tol=1e-5):
        raise ValueError(f"{reference['voice_id']} 的模型输出无效")
    voice_type = max(probs, key=probs.get)
    group = "child" if voice_type == "child" else age_to_group(math.floor(years))
    return dict(**reference, estimated_age_years=years, probabilities=probs, model_voice_type=voice_type,
                perceived_age_group=group, perceived_age_label="童声" if voice_type == "child" else AGE_LABELS[group])


def gender_age_labels(row):
    """按估计周岁分档，在女生、男生两种听感中选取得分较高的一项。"""
    years = math.floor(row["estimated_age_years"])
    group, label = next(((group, label) for low, high, group, label in PERCEIVED_AGE_BANDS
                         if years >= low and (high is None or years <= high)), ("unknown", "待复核"))
    female, male = (row["probabilities"][key] for key in ("female", "male"))
    gender = None if female == male else ("女生" if female > male else "男生")
    review = []
    if group == "unknown":
        review.append("age_outside_defined_bands")
    if gender is None:
        review.append("tied_female_male_scores")
    if row["probabilities"]["child"] >= max(female, male):
        review.append("child_highest_voice_type_score")
    return dict(row, perceived_age_years=years, perceived_age_group=group, perceived_age_label=label,
                perceived_gender_label=gender, label_review_reasons=review)


def write_gender_age_catalog(out, rows):
    target = out / GENDER_AGE_CATALOG
    tmp = target.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["voice_id", "性别", "听感年龄（岁）", "年龄段"])
        for row in rows:
            writer.writerow([row["voice_id"], row["perceived_gender_label"] or "待复核",
                             row["perceived_age_years"], row["perceived_age_label"]])
    tmp.replace(target)
    return sha256(target)


def run(batch, out, device="cpu", threads=4, workers=1, *, s11_directory="s11_clone", reuse_from=None):
    """以整份参考音频推理。同批次只允许一个发布者，已完成行用音频及模型哈希校验后复用。"""
    refs = final_references(batch, s11_directory=s11_directory)
    route = batch / "execution_order.json"
    settings = json.loads(route.read_text()).get("s12", {}) if route.is_file() else {}
    profile = settings.get("output_profile")
    if profile not in (None, GENDER_AGE_PROFILE):
        raise ValueError(f"未知 S12 输出格式：{profile}")
    out.mkdir(parents=True, exist_ok=True)
    # Lock the directory inode so overlapping writers cannot interleave checkpoints.
    with directory_lock(out):
        summary_path = out / "summary.json"
        if summary_path.exists() and json.loads(summary_path.read_text()).get("output_profile") == "qwen3_omni":
            raise ValueError("该批次已有千问标注，请使用 s12_qwen_omni 校验或补跑")
        results_path = out / "results.jsonl"
        info = json.loads((MODEL_DIR / "download_info.json").read_text())
        if refs and sha256(MODEL_DIR / "model.safetensors") != info["sha256"]:
            raise ValueError("本地权重与部署记录的 SHA-256 不符")
        policy = dict(model=info["repository"], model_revision=info["revision"], model_sha256=info["sha256"],
                      config_sha256=sha256(MODEL_DIR / "config.json"),
                      preprocessor_sha256=sha256(MODEL_DIR / "preprocessor_config.json"),
                      method="whole-reference-16khz-mono-v1")
        previous = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        cache = {}
        compatible_labels = profile == GENDER_AGE_PROFILE or previous.get("output_profile") == profile
        if (compatible_labels and previous.get("policy") == policy and results_path.is_file()
                and previous.get("results_sha256") == sha256(results_path)):
            cache = by_voice(read_jsonl(results_path))
        results = {r["voice_id"]: cache[r["voice_id"]] for r in refs if r["voice_id"] in cache
                   and all(cache[r["voice_id"]].get(key) == value for key, value in r.items())}
        if reuse_from is not None:
            prior_results = reuse_from / "results.jsonl"
            prior = json.loads((reuse_from / "summary.json").read_text())
            if (prior.get("state") == "complete" and prior.get("policy") == policy
                    and prior.get("output_profile") == profile
                    and prior.get("results_sha256") == sha256(prior_results)):
                prior_by_voice = by_voice(read_jsonl(prior_results))
                for ref in refs:
                    vid = ref["voice_id"]
                    row = prior_by_voice.get(vid)
                    if vid not in results and row is not None and row.get("reference_sha256") == ref["reference_sha256"]:
                        results[vid] = dict(row, **ref)
        if profile == GENDER_AGE_PROFILE:
            results = {voice: gender_age_labels(row) for voice, row in results.items()}
        pending = [r for r in refs if r["voice_id"] not in results]

        def publish(error=None):
            ordered = [results[r["voice_id"]] for r in refs if r["voice_id"] in results]
            write_jsonl(results_path, ordered)
            summary = dict(stage="S12", voices=len(refs), completed_voices=len(results),
                           state="complete" if len(refs) == len(results) else "running",
                           policy=policy, results_sha256=sha256(results_path))
            if error is not None:
                summary.update(state="failed", error=str(error))
            if profile == GENDER_AGE_PROFILE:
                summary.update(output_profile=profile, label_source="acoustic_model_estimate",
                               age_bands=PERCEIVED_AGE_BANDS,
                               age_rule="floor model age in years; below 4 requires review",
                               gender_rule="compare female and male voice scores; ties require review",
                               child_score_review_rule="review when child has or shares the highest voice score",
                               label_review_count=sum(bool(row["label_review_reasons"]) for row in ordered))
                if summary["state"] == "complete":
                    summary.update(catalog=GENDER_AGE_CATALOG,
                                   catalog_sha256=write_gender_age_catalog(out, ordered))
            store_json(summary_path, summary)
            return summary

        if not pending:
            return publish()
        publish()

        def checkpoint(rows):
            for row in rows:
                if profile == GENDER_AGE_PROFILE:
                    row = gender_age_labels(row)
                results[row["voice_id"]] = row
                publish()
                print(f'{batch.name}: {len(results)}/{len(refs)} {row["voice_id"]}', flush=True)

        try:
            if workers == 1:
                load_worker(device, threads)
                checkpoint(map(predict, pending))
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(pending)), mp_context=multiprocessing.get_context("spawn"),
                                         initializer=load_worker, initargs=(device, threads)) as pool:
                    checkpoint(pool.map(predict, pending))
        except Exception as exc:
            publish(error=exc)
            raise
        return json.loads(summary_path.read_text())


def extend_route(batch):
    """正式批次完成后，推进本批已有的执行计划及指向本批的活动路由。"""
    routes = [(batch / "execution_order.json", "stages")]
    for parent in batch.parents:
        if not parent.is_relative_to(WORK):
            break
        active = parent / "active_screening.json"
        if active.is_file():
            selected = json.loads(active.read_text())["run_directory"]
            if (parent / local_project_path(selected)).resolve() == batch:
                routes.append((active, "stage_route"))
    for path, key in routes:
        if not path.is_file():
            continue
        policy = json.loads(path.read_text())
        stages = policy[key]
        if stages[-2:] == ["s11", "s12"] and policy["stop_after"] == "s12":
            continue
        if stages[-1:] != ["s11"] or policy["stop_after"] != "s11":
            raise ValueError(f"现有执行顺序与 S11 → S12 不符：{path}")
        stages.append("s12")
        policy["stop_after"] = "s12"
        store_json(path, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--s11-directory", choices=("s11_clone", "s11_clone_minimax"), default="s11_clone")
    parser.add_argument("--reuse-from", type=Path, help="复用已核验模型及参考 WAV 哈希一致的标注")
    parser.add_argument("--out", type=Path, help="默认写入同批次 s12_age_gender/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="每个模型进程的 CPU 线程数")
    parser.add_argument("--workers", type=int, default=1, help="CPU 推理进程数")
    parser.add_argument("--check-only", action="store_true", help="只读核对 REF、S11、参考 WAV 哈希及音色数")
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1 or (args.workers > 1 and args.device != "cpu"):
        parser.error("线程数和进程数须为正，仅 CPU 可使用多个模型进程")
    batch = args.batch.resolve()
    if args.check_only:
        refs = final_references(batch, s11_directory=args.s11_directory)
        print(json.dumps(dict(batch=str(batch), voices=len(refs)), ensure_ascii=False))
        return
    out = (args.out or batch / "s12_age_gender").resolve()
    summary = run(batch, out, args.device, args.threads, args.workers,
                  s11_directory=args.s11_directory, reuse_from=args.reuse_from)
    if out == batch / "s12_age_gender":
        extend_route(batch)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

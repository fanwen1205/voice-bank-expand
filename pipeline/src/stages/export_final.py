"""Export verified S12 reference WAVs, ordered transcripts and a UTF-8 catalog per dataset."""
import argparse
import csv
from pipeline.src.shared.locking import directory_lock
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import tempfile
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

from pipeline.src.stages.final_asr_gate import managed_batch, resolve_policy
from pipeline.src.shared.common import LANG_CODE, ROOT, WORK, local_project_path, read_jsonl, sha256
from pipeline.src.shared.voice_ids import PUBLIC_ID, PREVIOUS_ID, canonical_id, prefix_for
from pipeline.src.stages.s12_age_gender import PERCEIVED_AGE_BANDS, by_voice, final_references


FIELDS = ["名称", "性别", "音色特质", "语种", "voice_id", "昵称", "优先级", "demowave"]
CATALOG = "音色清单.csv"
LANGUAGES = dict(en="英语", es="西班牙语", ja="日语", ko="韩语", pt="葡萄牙语",
                 th="泰语", vi="越南语", id="印尼语")
AGE_CODES = {"幼年": "C", "儿童": "C", "童声": "C", "少年": "T", "青年": "Y", "中年": "M", "老年": "E"}
GENDERS = {"male": "男", "female": "女", "男": "男", "女": "女", "男声": "男", "女声": "女", "男生": "男", "女生": "女"}
# Localized aliases are drawn without replacement when a source receives its first final ID.
GIVEN_NAMES = {
    "en": {"女": "Alice Clara Daisy Elise Evelyn Iris Julia Lily Maya Nora Ruby Sophie",
           "男": "Adrian Arthur Colin Daniel Elliott Felix Henry Isaac Jonah Miles Owen Simon",
           "未知": "Alex Avery Cameron Casey Ellis Jamie Jordan Morgan Quinn Riley Robin Taylor"},
    "es": {"女": "Alba Alicia Carmen Clara Elena Inés Irene Laura Lucía Marta Nora Sofía",
           "男": "Adrián Bruno Carlos Diego Emilio Felipe Hugo Iván Javier Luis Marcos Pablo",
           "未知": "Ariel Álex Dani Eli Gael Noa"},
}
SURNAMES = {
    "en": "Archer Bell Brooks Clarke Dawson Ellis Finch Ford Foster Hale Harper Hayes Lane Moore Parker Reed Rhodes Scott Shaw Stone Ward West Wilde Wood",
    "es": "Acosta Aguilar Alba Campos Costa Díaz Fuentes Gil León Marín Molina Navarro Ortega Peña Pérez Reyes Ríos Rojas Romero Rubio Salas Silva Soto Vega",
}
HISTORICAL = [
    "Minimax/minimax_add_wav_11_10/Minimax_add_sum324_20261120/Minimax_add_sum324_20261120.csv",
    "Minimax/final/最终通过音色总表.csv", "Minimax/total_wav_11_04.csv",
    "Minimax/inputs/final_name_lines_passed_0903_20260909_200906.csv",
    "Minimax/remain_20261009_135339.csv", "oline/timbre_feature_voiceid.csv",
]


MAPPING = "final_voice_ids.csv"
MAP_FIELDS = ["source_voice_id", "voice_id", "名称", "昵称", "reference_sha256"]
TRANSCRIPTS = "转写.txt"
DISPLAY_NAME = re.compile(r"([CTYME])([1-9][0-9]*)")
GIVEN_NAMES.update({
    "ja": {"女": "葵 明里 結衣 彩花 美咲 遥 菜月 花 響 真央", "男": "蓮 翔 大輝 隼人 悠真 健太 亮 陸 智也 悠人", "未知": "光 空 優 渚 晴 千秋"},
    "ko": {"女": "서연 지우 하은 민서 수아 소윤 예진 다은 유나", "男": "민준 서준 도윤 지훈 현우 준호 민재 태윤", "未知": "서우 하람 지민 수현"},
    "pt": {"女": "Ana Beatriz Camila Clara Inês Joana Laura Luísa Marta Sofia", "男": "André Bruno Diogo Duarte João Luís Miguel Pedro Tiago Tomás", "未知": "Ariel Cris Dani"},
    "th": {"女": "มาลี วาริน สุภา ลลิตา กานดา รัตนา นารี", "男": "สมชาย อนันต์ ธนา วิชัย ชัยวัฒน์ สุชาติ นิรันดร์", "未知": "ตะวัน น้ำฝน"},
    "vi": {"女": "Lan Hương Linh Thảo Yến Ngọc Mai", "男": "Hùng Dũng Tuấn Minh Nam Sơn Khang", "未知": "An Bình Hà"},
    "id": {"女": "Ayu Dian Intan Kartika Maya Putri Rina Sari", "男": "Agus Arif Bima Dimas Fajar Rizki Surya Yoga", "未知": "Cahya Dwi Eka"},
})
SURNAMES.update({
    "ja": ("佐藤 鈴木 高橋 田中 伊藤 渡辺 中村 小林 加藤 山本 吉田 山田 佐々木 松本 井上 清水 林 斎藤 森 池田 橋本 "
           "前田 藤田 後藤 岡田 長谷川 村上 近藤 石井 坂本 遠藤 青木 藤井 西村 福田 太田 三浦 岡本 松田 原田 中川"),
    "ko": "김 이 박 최 정 강 조 윤 장 임 한 오 서 신 권",
    "pt": "Almeida Alves Azevedo Barbosa Castro Correia Costa Dias Duarte Fernandes Ferreira Gomes Lima Lopes Martins Mendes Pires Reis Rocha Santos Silva Sousa",
    "th": "แสงทอง ศรีสุข รัตนชัย อินทร์แก้ว มณีวงศ์ สุขใจ บุญมา ใจดี สีทอง",
    "vi": "Nguyễn Trần Lê Phạm Hoàng Phan Vũ Võ Đặng Bùi Đỗ Hồ Ngô Dương Lý",
    "id": "Pratama Saputra Wijaya Santoso Hidayat Wibowo Setiawan Mahendra Kusuma Nugraha",
})


def read_csv(path, fields=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"{path} 的列与交付规范不符")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} 有缺列或多列的记录")
            rows.append(row if fields is not None else {k.strip(): v.strip() for k, v in row.items()})
        return rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def nickname_key(value):
    return unicodedata.normalize("NFKC", value).casefold().strip()


def mapping_paths():
    # Search batch roots and their named rerun/archive folders without walking audio or model caches.
    for dataset in WORK.glob("*/*"):
        if not dataset.is_dir():
            continue
        for run in (dataset, *(p for p in dataset.iterdir() if p.is_dir() and
                               not re.match(r"(?:s\d+_|\.|archive$|screening_runs$|boundary_runs$)", p.name))):
            for folder in (run, *run.glob("archive/*"), *run.glob("screening_runs/*"), *run.glob("boundary_runs/*")):
                path = folder / "s12_age_gender" / MAPPING
                if path.is_file():
                    yield path
            for reference in (*run.glob("screening_runs/*/reference-*"), *run.glob("reference-aligned")):
                for version in (reference, *reference.glob("archive/*")):
                    path = version / "s12_age_gender" / MAPPING
                    if path.is_file():
                        yield path


class Names:
    def __init__(self, output, batches):
        self.history = {}
        self.nicknames = set()
        self.public = {}
        self.digests = defaultdict(set)
        self.owners = {}
        self.by_source = {}
        self.numbers = {}
        self.nick_owners = {}
        self.last_number = 3999
        self.last_voice = defaultdict(int)
        for path in (ROOT / name for name in HISTORICAL):
            if path.is_file():
                for row in read_csv(path):
                    self.history.setdefault((row["语种"], row["voice_id"]), row)
                    self.nicknames.add(nickname_key(row.get("昵称", "")))
        for path in sorted(output.glob(f"*/*/{CATALOG}")):
            key = path.relative_to(output).parts[:2]
            for row in read_csv(path):
                if PREVIOUS_ID.fullmatch(row["voice_id"]):
                    self.reserve(dict(row, voice_id=canonical_id(row["voice_id"], key)), prefix_for(key))
                else:
                    self.nicknames.add(nickname_key(row["昵称"]))
        for batch in batches:
            lang, dataset = batch.relative_to(WORK).parts[:2]
            for path in (batch / "archive").glob(f"*/final/{lang}/{dataset}/{CATALOG}"):
                self.nicknames.update(nickname_key(r["昵称"]) for r in read_csv(path))
        self.migrations = defaultdict(dict)
        paths = set(mapping_paths()) | {batch / "s12_age_gender" / MAPPING for batch in batches}
        for path in sorted(p for p in paths if p.is_file()):
            key = path.relative_to(WORK).parts[:2]
            prefix = prefix_for(key)
            originals = read_csv(path, MAP_FIELDS)
            converted = [dict(row, voice_id=canonical_id(row["voice_id"], key)) for row in originals]
            if originals != converted and "archive" not in path.relative_to(WORK).parts:
                self.migrations[key][path] = converted
            # Keep the original serial and nickname when a new S12 estimate changes the age band.
            newer = path.parents[1] / "reference-aligned" / "s12_age_gender" / MAPPING
            aligned = {}
            jvs = key == ("japanese", "JVS") and path.parents[1].name == "reading"
            if jvs:
                newer = path.parents[2] / "reading-ovrl34" / "s12_age_gender" / MAPPING
            if (key[0] == "spanish" or jvs) and newer.is_file():
                aligned = {r["source_voice_id"]: r for r in read_csv(newer, MAP_FIELDS)}
            for row in converted:
                sid, vid = row["source_voice_id"], row["voice_id"]
                updated = aligned.get(sid)
                if updated and (updated["voice_id"], updated["名称"][1:], updated["昵称"]) == (vid, row["名称"][1:], row["昵称"]):
                    self.reserve(updated, prefix)
                else:
                    self.reserve(row, prefix)
                registered = self.by_source.setdefault((prefix, sid), row)
                if (registered["voice_id"] != vid or self.owners.setdefault(vid, sid) != sid
                        or not re.fullmatch("[0-9a-f]{64}", row["reference_sha256"])):
                    raise ValueError(f"{path} 的源音色或 WAV 摘要冲突：{vid}")
                self.digests[vid].add(row["reference_sha256"])

    def reserve(self, row, prefix):
        vid, name, nick = (row[k] for k in ("voice_id", "名称", "昵称"))
        number = DISPLAY_NAME.fullmatch(name)
        match = PUBLIC_ID.fullmatch(vid)
        norm_nick = nickname_key(nick)
        if not match or not vid.startswith(prefix) or int(match[3]) < 1 or not number or int(number[2]) < 4000 or not norm_nick:
            raise ValueError(f"音色登记无效：{vid}, {name}, {nick}")
        numeric = int(number[2])
        if (self.public.setdefault(vid, (name, nick)) != (name, nick)
                or self.numbers.setdefault(numeric, vid) != vid or self.nick_owners.setdefault(norm_nick, vid) != vid):
            raise ValueError(f"编号或昵称与已有音色登记冲突：{vid}")
        self.nicknames.add(norm_nick)
        self.last_number = max(self.last_number, numeric)
        self.last_voice[prefix] = max(self.last_voice[prefix], int(match[3]))

    def nickname(self, lang, gender):
        firsts = GIVEN_NAMES[lang][gender].split()
        lasts = SURNAMES[lang].split()
        if lang in ("ja", "ko"):
            candidates = [last + first for first in firsts for last in lasts]
        elif lang == "vi":
            candidates = [f"{last} {first}" for first in firsts for last in lasts]
        else:
            candidates = [f"{first} {last}" for first in firsts for last in lasts]
        available = [n for n in candidates if nickname_key(n) not in self.nicknames]
        if not available and lang == "es":
            available = [f"{first} {a} {b}" for first in firsts for a in lasts for b in lasts
                         if a != b and nickname_key(f"{first} {a} {b}") not in self.nicknames]
        if not available:
            # Large new corpora can exhaust the base list. Keep the first free suffix.
            for suffix in range(2, len(self.nicknames) + 3):
                candidate = f"{candidates[0]} {suffix}"
                if nickname_key(candidate) not in self.nicknames:
                    return candidate
            raise ValueError(f"{lang} 的本地化唯一昵称已经分配完毕")
        return secrets.choice(available)

    def allocate(self, ref, age, gender, prefix):
        seq = self.last_voice[prefix] + 1
        if seq > 9999:
            raise ValueError(f"{prefix} 的四位序号已满")
        row = dict(source_voice_id=ref["voice_id"], voice_id=f"{prefix}{seq:04d}", 名称=f"{AGE_CODES[age]}{self.last_number + 1}",
                   昵称=self.nickname(ref["language"], gender), reference_sha256=ref["reference_sha256"])
        self.reserve(row, prefix)
        return row


def transcript(reference, plan):
    details = reference if reference.get("selected_segments") else plan
    if not details or details["reference_sha256"] != reference["reference_sha256"]:
        raise ValueError(f"{reference['voice_id']} 缺少同版本参考片段清单")
    segments = sorted(details["selected_segments"], key=lambda s: s["reference_start_s"])
    originals = {s["audio_id"]: (s.get("s6_asr_text") if s.get("s6_mode") == "dual_asr"
                                  or s.get("reference_text_reliable") is False else
                                  s.get("reference_text") or s.get("s6_asr_text"))
                 for s in details.get("source_records", [])}
    end = 0
    lines = []
    for segment in segments:
        start, stop = segment["reference_start_s"], segment["reference_end_s"]
        if not end <= start < stop:
            raise ValueError(f"{reference['voice_id']} 拼接时间戳重叠或无效")
        end = stop
        raw = segment.get("text") or originals.get(segment["audio_id"])
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{reference['voice_id']} 的 {segment['audio_id']} 缺少原文")
        lines.append(" ".join(raw.split()))
    joined = " ".join(lines)
    if not lines or " ".join(joined.split()) != " ".join(details["reference_text"].split()):
        raise ValueError(f"{reference['voice_id']} 逐段转写与完整参考原文不符")
    return joined


def evaluation_dir(batch):
    cfg = managed_batch(batch)
    if cfg is not None:
        directory = cfg["stages"]["s11"]["directory"]
        if directory not in ("s11_clone_minimax", "s11_clone"):
            raise ValueError("不支持的 S11 目录")
        return batch / directory
    stage = batch / "s11_clone"
    if batch in {WORK / "japanese" / name / "screening_runs" / version for name,version in (
            ("JVS","reading"), ("JVS","reading-ovrl34"), ("YODAS3","spk080"), ("3GHWT0KE(清洗后6000h)","voice-selection"),
            ("3GHWT0KE(清洗后6000h)","increment-20261218"), ("3GHWT0KE(清洗后6000h)","whole-sentence-20261218"))}:
        stage = batch / "s11_clone_minimax"
        audit = json.loads((stage / "verification.json").read_text())
        gate = json.loads((stage / "final_asr_gate.json").read_text())
        policy, path = resolve_policy("ja", stage)
        if (policy != dict(language="ja",metric="cer",max_error_rate=.03)
                or gate["status"] != "complete" or gate["pending"] or gate["max_error_rate"] != .03
                or gate["metric"] != "cer" or gate["policy_sha256"] != sha256(path)
                or gate["decisions_sha256"] != sha256(stage / "final_asr_voices.csv")
                or audit["summary_sha256"] != sha256(stage / "summary.json")
                or audit["scores_sha256"] != sha256(stage / "clips_results.jsonl")
                or audit["plan_sha256"] != sha256(stage / "plan.json")
                or audit["ref_passed_sha256"] != sha256(batch / "reference_duration/passed.jsonl")
                or audit["complete_voices"] != gate["voices"] or audit["scored"] != 50 * gate["voices"]
                or audit["decoded_generated_wavs"] != audit["scored"] or audit["silent_generated_wavs"]):
            raise ValueError(f"{batch} 的 MiniMax 评测或 CER 判定与核验记录不符")
    if ((batch.is_relative_to(WORK / "spanish") and batch.name == "reference-aligned")
            or batch == WORK / "spanish/OpenSLR/screening_runs/min-speech-4s"):
        stage = batch / "s11_clone_minimax"
        check = json.loads((stage / "verification.json").read_text())
        gate = json.loads((stage / "final_asr_gate.json").read_text())
        if (check["summary_sha256"] != sha256(stage / "summary.json")
                or gate["metric"] != "wer" or gate["max_error_rate"] != 0.0155
                or gate["status"] != "complete" or check["complete_voices"] != gate["voices"]):
            raise ValueError("西语入库前必须完整核验 MiniMax 合成结果与逐音色 WER")
    ja50 = ROOT / "work/japanese/ja_50000h"
    if batch.is_relative_to(ja50) and (ja50 / "active_screening.json").is_file():
        settings = json.loads((ja50 / "active_screening.json").read_text())
        if settings.get("s11_backend") == "minimax" and batch == ja50 / settings["run_directory"]:
            stage = batch / "s11_clone_minimax"
    for base in (ROOT / "work/japanese/DuplexChat", ROOT / "work/japanese/Genshin"):
        if not batch.is_relative_to(base):
            continue
        settings = json.loads((base / "active_screening.json").read_text())
        if (settings.get("reference_run_directory") == "reference-aligned"
                and settings.get("s11_backend") == "minimax"
                and batch == base / settings["run_directory"] / "reference-aligned"):
            stage = batch / "s11_clone_minimax"
    cv_root = WORK / "japanese/Common-Voice/27.0"
    if batch.is_relative_to(cv_root):
        pointer = cv_root / "active_screening.json"
        if pointer.is_file():
            settings = json.loads(pointer.read_text(encoding="utf-8"))
            run_dir = (cv_root / Path(settings["run_directory"])).resolve()
            sub = settings.get("reference_run_directory")
            active = run_dir / sub if sub else run_dir
            if batch == active:
                backend = settings.get("s11_backend", "qwen")
                stage = batch / ("s11_clone_minimax" if backend == "minimax" else "s11_clone")
        policy, _ = resolve_policy("ja", stage)
        if policy is None or policy["metric"] != "cer":
            raise ValueError(f"{batch} 的正式交付需要已配置的整音色 CER 门槛")
    if not stage.exists() and (batch / "s11_clone_minimax" / "summary.json").exists():
        return batch / "s11_clone_minimax"
    return stage


def load_batch(batch):
    evaluation = evaluation_dir(batch)
    selected = by_voice(final_references(batch, s11_directory=evaluation.name))
    path = next(batch.glob("*reference_duration/passed.jsonl"))
    all_refs = by_voice(read_jsonl(path))
    refs = {v: all_refs[v] for v in selected}
    stage = batch / "s12_age_gender"
    summary = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
    results = stage / "results.jsonl"
    if (summary["state"] != "complete" or summary["voices"] != len(refs)
            or summary["completed_voices"] != len(refs)
            or summary["results_sha256"] != sha256(results)):
        raise ValueError(f"{batch} 的 S12 标注未完整提交")
    annotations = by_voice(read_jsonl(results))
    if annotations.keys() != selected.keys():
        raise ValueError(f"{batch} 的 S12 与 REF、S11 音色集合不一致")
    plans = {}
    if any(not row.get("selected_segments") for row in refs.values()):
        plan = json.loads((evaluation / "plan.json").read_text(encoding="utf-8"))
        plans = by_voice(plan["voices"])
    reviews = {}
    for path in sorted((batch / "voice_annotations").glob("*.csv")):
        reviews.update({r["音色ID"]: r for r in read_csv(path)})
    voices = {}
    for voice, ref in refs.items():
        if not re.fullmatch(r"[\w.-]+", voice) or voice in (".", ".."):
            raise ValueError(f"非法音色 ID {voice!r}")
        annotation = annotations[voice]
        source = Path(selected[voice]["reference_audio_path"])
        if (annotation["reference_sha256"] != ref["reference_sha256"] or
                (ROOT / local_project_path(annotation["reference_audio_path"])).resolve() != source.resolve()):
            raise ValueError(f"{voice} 的 S12 使用了不同版本的音频")
        voices[voice] = ref, annotation, reviews.get(voice, {}), transcript(ref, plans.get(voice)), source
    return voices


def age_and_gender(ref, annotation, review, names):
    old = names.history.get((LANGUAGES[ref["language"]], ref["voice_id"]), {})
    voice_type = review.get("确认声音类型")
    age = review.get("确认听感年龄段")
    if age in (None, "", "未知", "unknown"):
        years = annotation.get("perceived_age_years", annotation.get("estimated_age_years"))
        if years is None:
            age = annotation["perceived_age_label"]
        else:
            years = math.floor(years)
            age = next((label for low, high, _, label in PERCEIVED_AGE_BANDS
                        if years >= low and (high is None or years <= high)), None)
    if age not in AGE_CODES:
        raise ValueError(f"{ref['voice_id']} 缺少可用于编号的听感年龄段")
    trusted = (voice_type, review.get("资料性别"), ref.get("gender"), ref.get("性别"), old.get("性别"))
    model = None
    if annotation["model_voice_type"] not in ("童声", "child"):
        model = annotation.get("perceived_gender_label") or annotation["model_voice_type"]
    gender = next((GENDERS[v] for v in trusted if v in GENDERS), GENDERS.get(model, "未知"))
    return age, gender


def transcript_table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 2 or not fields[1].strip() or fields[0] in rows:
            raise ValueError(f"{path} 转写行不完整或音色重复")
        rows[fields[0]] = fields[1]
    return rows


def existing_dataset(target, prefix, migration_key=None):
    if not target.exists():
        return {}, {}
    if target.is_symlink() or {p.name for p in target.iterdir()} != {"audio", CATALOG, TRANSCRIPTS}:
        raise ValueError(f"{target} 为旧版交付或含其他文件，请保留并归档后再发布")
    audio = target / "audio"
    if not audio.is_dir() or any((target / name).is_symlink() for name in ("audio", CATALOG, TRANSCRIPTS)):
        raise ValueError(f"{target} 的交付路径不正确")
    rows = by_voice(read_csv(target / CATALOG, FIELDS))
    texts = transcript_table(target / TRANSCRIPTS)
    files = list(audio.iterdir())
    if (set(rows) != set(texts) or {p.name for p in files} != {v+".wav" for v in rows}
            or any(p.is_symlink() or not p.is_file() for p in files)):
        raise ValueError(f"{target} 的清单、转写和音频文件无法逐一对应")
    for v, row in rows.items():
        public = canonical_id(v, migration_key) if migration_key else v
        if not public.startswith(prefix) or not PUBLIC_ID.fullmatch(public) or row["音色特质"] or (row["优先级"],row["demowave"]) != ("待定","待定"):
            raise ValueError(f"{target} 清单记录不符合当前格式：{v}")
    return rows, texts


def verify_dataset(target, prefix, rows, waves, texts):
    actual_rows, actual_texts = existing_dataset(target, prefix)
    if not target.exists() or list(actual_rows.values()) != list(rows.values()) or list(actual_texts.items()) != list(texts.items()):
        raise ValueError(f"{target} 的清单或整批转写与入选记录不符")
    for vid in rows:
        wav = target / "audio" / (vid + ".wav")
        if sha256(wav) != waves[vid][1]:
            raise ValueError(f"{vid} 交付 WAV 与参考 WAV 哈希不符")
        with wave.open(str(wav), "rb") as reader:
            frames = reader.getnframes()
            if frames <= 0 or len(reader.readframes(frames)) != frames * reader.getsampwidth() * reader.getnchannels():
                raise ValueError(f"{vid} WAV 数据不完整")


def write_mapping(path, rows):
    if path.exists() and read_csv(path, MAP_FIELDS) == rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".final-voice-ids-", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        write_csv(tmp, MAP_FIELDS, rows)
        if read_csv(tmp, MAP_FIELDS) != rows:
            raise ValueError(f"{path} 音色映射表写入不完整")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def publish_dataset(target, scratch, key, rows, waves, texts, mappings):
    stage = scratch.joinpath("new", *key)
    backup = scratch.joinpath("previous", *key)
    (stage / "audio").mkdir(parents=True)
    for vid, (source, _) in waves.items():
        shutil.copyfile(source, stage / "audio" / (vid + ".wav"))
    write_csv(stage / CATALOG, FIELDS, rows.values())
    with (stage / TRANSCRIPTS).open("w", encoding="utf-8", newline="\n") as stream:
        for vid, text in texts.items():
            stream.write(f"{vid}\t{text}\n")
    verify_dataset(stage, prefix_for(key), rows, waves, texts)
    # Reserve identities before exposing the WAVs. Interrupted allocations are reused on retry.
    for path, entries in mappings.items():
        write_mapping(path, entries)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.rename(backup)
    try:
        stage.rename(target)
    except BaseException:
        if backup.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def export(batches, output, verify_only=False):
    groups = defaultdict(dict)
    for batch in sorted(set(batches)):
        key = batch.relative_to(WORK).parts[:2]
        if len(key) != 2 or key[0] not in LANG_CODE:
            raise ValueError(f"{batch} 需要位于 work/<语言>/<数据集>/ 下")
        groups[key][batch] = load_batch(batch)
    if not verify_only:
        output.mkdir(parents=True, exist_ok=True)
    # One workspace lock covers allocations, even when two commands select different output roots.
    with directory_lock(WORK, shared=verify_only):
        export_locked(groups, batches, output, verify_only)


def export_locked(groups, batches, output, verify_only):
    digest = hashlib.sha256(os.fsencode(output.resolve())).hexdigest()[:16]
    scratch = output.parent / ".scratch" / f"publish-voices-{digest}"
    if scratch.exists() and not verify_only:
        for backup in scratch.glob("previous/*/*"):
            target = output / backup.relative_to(scratch / "previous")
            if not target.exists():
                backup.rename(target)
        shutil.rmtree(scratch)
    names = Names(output, batches)
    try:
        for key, batch_data in sorted(groups.items()):
            prefix = prefix_for(key)
            target = output.joinpath(*key)
            existing, old_texts = existing_dataset(target, prefix, migration_key=None if verify_only else key)
            original_ids = {canonical_id(old, key): old for old in existing}
            if len(original_ids) != len(existing):
                raise ValueError(f"{target} 有重复的音色流水号")
            rows = {vid: dict(existing[old], voice_id=vid) for vid, old in original_ids.items()}
            texts = {vid: old_texts[old] for vid, old in original_ids.items()}
            waves = {}
            mappings = dict(names.migrations[key])
            if verify_only and mappings:
                raise ValueError(f"{target} 的批次映射仍使用旧编号")
            included = set()
            for batch, voices in sorted(batch_data.items()):
                path = batch / "s12_age_gender" / MAPPING
                previous = mappings.get(path)
                if previous is None:
                    previous = read_csv(path, MAP_FIELDS) if path.is_file() else []
                by_source = {r["source_voice_id"]: r for r in previous}
                if len(previous) != len(by_source) or len({r["voice_id"] for r in previous}) != len(previous):
                    raise ValueError(f"{path} 中的源或最终音色 ID 重复")
                if verify_only and not path.is_file():
                    raise ValueError(f"缺少正式交付音色映射：{path}")
                retired = by_source.keys() - voices.keys()
                if retired:
                    # Preserve the former assignments for audit and future serial allocation.
                    archive = batch / "archive" / ("final-ids-" + sha256(path)[:16]) / "s12_age_gender" / MAPPING
                    mappings[archive] = previous
                    for source in retired:
                        vid = by_source.pop(source)["voice_id"]
                        rows.pop(vid, None)
                        texts.pop(vid, None)
                for source_id, (ref, annotation, review, content, source) in sorted(voices.items()):
                    if source_id in included or ref["language"] != LANG_CODE[key[0]]:
                        raise ValueError(f"{key} 有重复的源音色或语种不符：{source_id}")
                    included.add(source_id)
                    age, gender = age_and_gender(ref, annotation, review, names)
                    identity = by_source.get(source_id)
                    # A verified gain-only rebuild retains its historical public ID, number and nickname.
                    historical = names.by_source.get((prefix, source_id))
                    rebuilt = (batch.name == "reference-aligned" and key[0] == "spanish"
                               and historical is not None and ref.get("unaligned_sha256") in names.digests[historical["voice_id"]]
                               and ref.get("reference_loudness", {}).get("method") == "ebu-r128-segment-mean-v1")
                    # The JVS rerun regroups complete sentences under the same official speaker ID.
                    if key == ("japanese", "JVS") and batch.name == "reading-ovrl34" and historical:
                        prior = batch.parent / "reading" / "s12_age_gender" / MAPPING
                        rebuilt = (source_id == "jvs_ja_" + ref["speaker_id"]
                                   and ref.get("reference_loudness", {}).get("method") == "ebu-r128-segment-mean-v1"
                                   and any(r["source_voice_id"] == source_id and r["voice_id"] == historical["voice_id"]
                                           for r in read_csv(prior, MAP_FIELDS)))
                    if rebuilt and not verify_only and identity is None:
                        identity = historical
                    if identity is None:
                        if verify_only:
                            raise ValueError(f"{source_id} 缺少正式分配的音色 ID")
                        identity = names.by_source.get((prefix, source_id))
                        if identity and ref["reference_sha256"] not in names.digests[identity["voice_id"]]:
                            raise ValueError(f"{source_id} 在其他批次已登记，参考 WAV 不同")
                        if identity is None:
                            identity = names.allocate(ref, age, gender, prefix)
                    if rebuilt and not verify_only:
                        identity = dict(identity, 名称=AGE_CODES[age] + identity["名称"][1:])
                    if not identity["名称"].startswith(AGE_CODES[age]):
                        raise ValueError(f"{source_id} 的已分配名称与本次听感年龄不一致")
                    identity = dict(identity, reference_sha256=ref["reference_sha256"])
                    by_source[source_id] = identity
                    vid = identity["voice_id"]
                    rows[vid] = {"名称": identity["名称"], "性别": {"男":"男生","女":"女生"}.get(gender,gender),
                                 "音色特质":"", "语种":LANGUAGES[ref["language"]], "voice_id":vid, "昵称":identity["昵称"],
                                 "优先级":"待定", "demowave":"待定"}
                    waves[vid] = (source, ref["reference_sha256"])
                    texts[vid] = content
                mapping_rows = sorted(by_source.values(), key=lambda r: r["voice_id"])
                if verify_only and previous != mapping_rows:
                    raise ValueError(f"{path} 与本轮参考音频不一致")
                mappings[path] = mapping_rows
            # When appending another shard, retain already delivered voices and verify their original checksum.
            for vid in rows.keys() - waves.keys():
                source = target / "audio" / (original_ids[vid] + ".wav")
                checksum = sha256(source)
                if checksum not in names.digests.get(vid, set()):
                    raise ValueError(f"{vid} 现有音频与已登记的批次映射不符")
                waves[vid] = (source, checksum)
            rows = {v: rows[v] for v in sorted(rows)}
            texts = {v: texts[v] for v in rows}
            if verify_only:
                verify_dataset(target, prefix, rows, waves, texts)
            else:
                publish_dataset(target, scratch, key, rows, waves, texts, mappings)
            print(f"{target}\t{len(rows)}")
    finally:
        if not verify_only and scratch.exists() and not any(scratch.glob("previous/*/*")):
            shutil.rmtree(scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, action="append", type=Path,
                        help="完整的批次目录，可重复以合并同一数据集的多个批次")
    parser.add_argument("--output", type=Path, default=ROOT / "final")
    parser.add_argument("--verify-only", action="store_true", help="逐行复核已有交付")
    args = parser.parse_args()
    export([p.resolve() for p in args.batch], args.output.resolve(), args.verify_only)


if __name__ == "__main__":
    main()

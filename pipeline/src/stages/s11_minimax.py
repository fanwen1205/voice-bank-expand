"""Generate S11 test WAVs with MiniMax quick voice cloning and synchronous TTS."""
import argparse
import csv
import hashlib
import json
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pipeline.src.stages.s11_contract import qualified_voices
from pipeline.src.shared.locking import directory_lock
from pipeline.src.shared.common import PCM_RATE as RATE, decode_pcm, sha256, store_json


API_ORIGIN = "https://api.minimax.cn"
MODEL = "speech-2.8-hd"
SPEED = 1.0
VOL = 1.0
PITCH = 0
BITRATE = 128000
RETRY_STATUS = {1000, 1001, 1002, 1039}
LANG_BOOST = {
    "泰语": "Thai",
    "英语": "English",
    "越南语": "Vietnamese",
    "韩语": "Korean",
    "葡萄牙语": "Portuguese",
    "西班牙语": "Spanish",
    "印尼语": "Indonesian",
    "日语": "Japanese",
}
CODE_TO_BOOST = {
    "en": "English",
    "ja": "Japanese",
    "es": "Spanish",
    "ko": "Korean",
    "pt": "Portuguese",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "th": "Thai",
}
LANGUAGE = LANG_BOOST["日语"]


def synthesis_payload(voice_id, boost, text, *, sample_rate=RATE, audio_format="wav"):
    return {
        "model": MODEL,
        "text": text,
        "stream": False,
        "output_format": "hex",
        "language_boost": boost,
        "voice_setting": {"voice_id": voice_id, "speed": SPEED, "vol": VOL, "pitch": PITCH},
        "audio_setting": {"sample_rate": sample_rate, "bitrate": BITRATE, "format": audio_format, "channel": 1},
    }


def synthesis_audio(body):
    base = body.get("base_resp") or {}
    code = base.get("status_code")
    if code != 0:
        raise RuntimeError(f"{code}: {base.get('status_msg')}")
    audio_hex = (body.get("data") or {}).get("audio") or ""
    if not audio_hex:
        raise RuntimeError("响应里没有 data.audio")
    extra = body.get("extra_info") or {}
    return {
        "audio": bytes.fromhex(audio_hex),
        "trace_id": body.get("trace_id"),
        "usage_characters": extra.get("usage_characters"),
        "audio_length_ms": extra.get("audio_length"),
    }


def language_boost(lang=None):
    if not lang:
        return LANGUAGE
    if lang in CODE_TO_BOOST:
        return CODE_TO_BOOST[lang]
    if lang in LANG_BOOST:
        return LANG_BOOST[lang]
    return lang


def clone_prefix(lang=None):
    code = (lang or "ja").lower()
    return f"mm{code}" if code in CODE_TO_BOOST else "mmja"
RESULT_FIELDS = (
    "utt_id", "speaker_id", "target_text", "ref_audio", "language", "status", "error",
    "output_path", "sample_rate", "audio_duration", "audio_sha256",
    "remote_voice_id", "model", "trace_id", "usage_characters",
)


def adapter(lang=None):
    script = Path(__file__).resolve()
    return dict(script=str(script), script_sha256=sha256(script),
                api_origin=API_ORIGIN, model=MODEL,
                language_boost=language_boost(lang), sample_rate=RATE, format="wav", channel=1,
                model_settings=dict(speed=SPEED, vol=VOL, pitch=PITCH))


def clone_id(voice, lang=None):
    identifier = f"{voice['voice_id']}:{voice['reference_sha256']}"
    return clone_prefix(lang) + hashlib.sha256(identifier.encode()).hexdigest()[:28]


class RateLimit:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_send = 0.0

    def wait(self):
        with self.lock:
            time.sleep(max(0.0, 0.5 - (time.monotonic() - self.last_send)))
            self.last_send = time.monotonic()


def call(session, limiter, log, endpoint, request_id, *, retries=3, **kwargs):
    import requests
    for attempt in range(1, retries + 2):
        limiter.wait()
        start = datetime.now(timezone.utc)
        clock = time.perf_counter()
        receipt = dict(endpoint=endpoint, request_id=request_id, attempt=attempt,
                       started_utc=start.isoformat(timespec="milliseconds"))
        status_code = None
        http_status = None
        try:
            with session.post(API_ORIGIN + endpoint, timeout=(15, 120),
                              allow_redirects=False, **kwargs) as response:
                http_status = response.status_code
                if http_status != 200:
                    raise ValueError(f"HTTP {http_status}")
                body = response.json()
            status_code = body.get("base_resp", {}).get("status_code")
            receipt.update(trace_id=body.get("trace_id"),
                           usage_characters=(body.get("extra_info") or {}).get("usage_characters"))
            if status_code != 0:
                message = str(body.get("base_resp", {}).get("status_msg") or "")
                key = session.headers["Authorization"].removeprefix("Bearer ")
                raise ValueError(f"API {status_code} {message.replace(key, '[redacted]')[:240]}")
        except (requests.RequestException, ValueError) as exc:
            receipt["error"] = type(exc).__name__ if isinstance(exc, requests.RequestException) else str(exc)
            retryable = (http_status in {429, 500, 502, 503, 504} or status_code in RETRY_STATUS
                         or isinstance(exc, (requests.ConnectionError, requests.Timeout)))
        else:
            receipt["error"] = None
            retryable = False
        receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                       elapsed_seconds=round(time.perf_counter() - clock, 6),
                       http_status=http_status, api_status=status_code)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
        if receipt["error"] is None:
            return body
        if attempt > retries or not retryable:
            raise RuntimeError(f"MiniMax {endpoint} {request_id}: {receipt['error']}")
        time.sleep(2 ** attempt)


def register(session, limiter, log, output, voice, lang=None):
    path = output / "clone.json"
    vid = clone_id(voice, lang=lang)
    boost = language_boost(lang)
    state = dict(remote_voice_id=vid, reference_sha256=voice["reference_sha256"], api_origin=API_ORIGIN)
    if path.is_file():
        saved = json.loads(path.read_text())
        if any(saved.get(key) != value for key, value in state.items()):
            raise ValueError(f"MiniMax clone provenance differs for {voice['voice_id']}")
        state = saved
    if "file_id" not in state:
        audio = Path(voice["reference_audio_path"]).read_bytes()
        if hashlib.sha256(audio).hexdigest() != state["reference_sha256"]:
            raise ValueError(f"REF WAV hash differs for {voice['voice_id']}")
        reply = call(session, limiter, log, "/v1/files/upload", vid, data={"purpose": "voice_clone"},
                     files={"file": ("reference.wav", audio, "audio/wav")})
        state["file_id"] = int(reply["file"]["file_id"])
        store_json(path, state)
    if not state.get("registered"):
        call(session, limiter, log, "/v1/voice_clone", vid,
             json=dict(file_id=state["file_id"], voice_id=vid, language_boost=boost))
        state["registered"] = True
        store_json(path, state)
    return vid


def matching_wav(path, row):
    if not path.is_file() or not row:
        return False
    try:
        frames, digest, silent = decode_pcm(path)
    except (EOFError, ValueError, OSError, wave.Error):
        return False
    return frames > 0 and not silent and digest == row.get("audio_sha256")


def save_results(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    temp.replace(path)


def _load_dotenv_key(name="MINIMAX_API_KEY"):
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = Path(__file__).resolve().parents[3] / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                if v:
                    return v
    return ""


def generate_voice(out, voice, limiter, lang=None):
    voice_id = voice["voice_id"]
    boost = language_boost(lang or voice.get("language"))
    vid = clone_id(voice, lang=lang or voice.get("language"))
    output = out / "generated" / voice_id
    output.mkdir(parents=True, exist_ok=True)
    results = output / "results.csv"
    rows = {}
    if results.is_file():
        with results.open(encoding="utf-8", newline="") as stream:
            rows = {row["utt_id"]: row for row in csv.DictReader(stream)}
    pending = []
    for raw_item in voice["utterances"]:
        # csv.DictReader always returns strings, including "" for a missing speaker.
        speaker = raw_item.get("speaker_id")
        item = dict(raw_item, speaker_id="" if speaker is None else str(speaker))
        path = output / (item["utt_id"] + ".wav")
        row = rows.get(item["utt_id"], {})
        if (row.get("status") == "ok" and row.get("remote_voice_id") == vid and row.get("model") == MODEL
                and str(path) == row.get("output_path")
                and all(row.get(key) == item[key] for key in ("speaker_id", "target_text", "ref_audio", "language"))):
            if not path.is_file() and matching_wav(path.with_suffix(".pending"), row):
                path.with_suffix(".pending").replace(path)
            if matching_wav(path, row):
                continue
        pending.append((item, path))
    if not pending:
        return

    key = _load_dotenv_key("MINIMAX_API_KEY")
    if not key:
        raise RuntimeError("MINIMAX_API_KEY is required (set in .env or environment) for pending S11 synthesis")
    log = output / "api_calls.jsonl"
    import requests
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {key}"
        remote_id = register(session, limiter, log, output, voice, lang=lang or voice.get("language"))
        for index, (item, path) in enumerate(pending, start=1):
            uid = item["utt_id"]
            payload = synthesis_payload(remote_id, boost, item["target_text"],
                                        sample_rate=RATE, audio_format="wav")
            reply = call(session, limiter, log, "/v1/t2a_v2", uid, json=payload)
            generated = synthesis_audio(reply)
            temp = path.with_suffix(".pending")
            temp.write_bytes(generated["audio"])
            frames, digest, silent = decode_pcm(temp)
            if silent:
                raise ValueError(f"MiniMax generated silent PCM for {uid}")
            rows[uid] = dict({name: item[name] for name in RESULT_FIELDS[:5]}, status="ok", error="",
                             output_path=str(path), sample_rate=RATE, audio_duration=frames / RATE,
                             audio_sha256=digest, remote_voice_id=remote_id, model=MODEL,
                             trace_id=generated["trace_id"], usage_characters=generated["usage_characters"])
            save_results(results, rows)
            temp.replace(path)
            if index == 1 or index == len(pending) or index % 10 == 0:
                print(f"[MiniMax:{boost}] {voice_id}: {index}/{len(pending)} new WAVs", flush=True)


def generate(out, voices, lang=None, max_workers=4):
    limiter = RateLimit()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(generate_voice, out, voice, limiter, lang) for voice in voices]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description="使用 MiniMax speech-2.8-hd 批量合成 S11 测试音频")
    parser.add_argument("--plan", required=True, help="S11 plan.json 路径")
    parser.add_argument("--out", required=True, help="S11 输出目录")
    parser.add_argument("--language", default=None, help="语种代码（en/ja/es/ko/pt/id/vi/th）")
    parser.add_argument("--workers", type=int, default=4, help="并发音色数（默认 4）")
    parser.add_argument("--allow-minimax-upload", action="store_true",
                        help="明确允许把 REF 上传到 MiniMax，并进行可能计费的克隆和合成")
    parser.add_argument("--max-voices", type=int, help="超出本轮授权的音色上限时停止，不截断")
    args = parser.parse_args()
    if not args.allow_minimax_upload:
        parser.error("需显式指定 --allow-minimax-upload 才能上传音频")
    if args.workers < 1 or (args.max_voices is not None and args.max_voices < 0):
        parser.error("并发数必须为正整数，音色上限不能为负")
    out = Path(args.out).resolve()
    if Path(args.plan).resolve() != out / "plan.json":
        parser.error("仅允许执行本批次目录中的计划")
    with directory_lock(out, wait=False):
        run_qualified(args, parser, out)


def run_qualified(args, parser, out):
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    if plan["config"].get("generation_adapters", {}).get("minimax") != adapter(plan["config"]["language"]):
        parser.error("合成器与评测计划不符")
    voices = qualified_voices(out, plan, language=args.language)
    if args.max_voices is not None and len(voices) > args.max_voices:
        parser.error(f"REF 通过 {len(voices)}，超出上限 {args.max_voices}")
    print(f"MiniMax 允许队列 {len(voices)} 个音色，最多 {50*len(voices)} 条目标句（不含重试）", flush=True)
    if voices:
        generate(out, voices, lang=args.language, max_workers=args.workers)


if __name__ == "__main__":
    main()

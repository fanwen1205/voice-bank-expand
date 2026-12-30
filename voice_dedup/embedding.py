"""Reference embedding extraction, with model-bound content cache and optional device sharding."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
import os
import subprocess
import threading

import numpy as np

from pipeline.src.shared.common import ffmpeg_decode, sha256
from pipeline.src.shared.speaker import SR, WeSpeakerEmbedder, balanced_windows, unit_vector

PROTOCOL = "ref-simam100/ffmpeg16k/silero0.5/3s-8s-then6s/mean-unit/v2"


def fingerprint(model):
    spec = dict(protocol=PROTOCOL, weights=sha256(model/"avg_model.pt"),
                config=sha256(model/"config.yaml"), vad=version("silero-vad"),
                torch=version("torch").split("+")[0], torchaudio=version("torchaudio").split("+")[0],
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"]).splitlines()[0].decode())
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(), spec


class Extractor:
    def __init__(self, model, device):
        from silero_vad import load_silero_vad
        self.net = WeSpeakerEmbedder(model, device)
        self.vad = load_silero_vad()

    def __call__(self, x):
        import torch
        from silero_vad import get_speech_timestamps
        spans = get_speech_timestamps(torch.from_numpy(x), self.vad, sampling_rate=SR, threshold=.5)
        rec = dict(start_s=0, end_s=len(x)/SR, vad_segments=[(s["start"]/SR, s["end"]/SR) for s in spans])
        active = sum(s["end"] - s["start"] for s in spans)
        if 3*SR <= active <= 8*SR:
            speech = np.concatenate([x[s["start"]:s["end"]] for s in spans])
            windows = [(speech, {"speech_duration_s": active/SR})]
        else:
            windows = balanced_windows(rec, x)
        vectors = np.stack([self.net(w) for w, _ in windows])
        # Evaluate within-recording consistency only. No comparisons between new voices.
        lowest = min(float((vectors[i:i+128] @ vectors.T).min()) for i in range(0, len(windows), 128))
        return unit_vector(vectors.mean(0)), dict(
            duration_s=len(x)/SR, speech_s=sum(len(w) for w, _ in windows)/SR,
            windows=len(windows), min_window_sim=max(-1., min(1., lowest)))


def checked(vector):
    if vector.shape != (256,) or not np.isclose(np.linalg.norm(vector), 1., atol=1e-5):
        raise ValueError("无效声纹向量")
    return vector.astype("<f4")


class Cache:
    def __init__(self, cfg):
        self.key, self.spec = fingerprint(cfg.model)
        self.base = cfg.work / "cache" / self.key
        self.devices = [f"cuda:{i}" for i in range(len(cfg.gpu_ids))] or ["cpu"]
        self.models = {}
        self.cfg = cfg
        self.guard = threading.Lock()
        self.extracted = 0

    def one(self, device, path, digest):
        file = self.base / digest[:2] / (digest + ".npz")
        if file.exists():
            with np.load(file, allow_pickle=False) as obj:
                if str(obj["sha256"]) != digest or str(obj["key"]) != self.key:
                    raise ValueError(f"声纹缓存与音频不符: {file}")
                return checked(obj["vector"]), json.loads(str(obj["meta"]))
        pcm, err = ffmpeg_decode(path, 1, out_sr=SR)
        if err or pcm is None or not len(pcm) or not np.isfinite(pcm).all():
            return None, {"error": err or "无效音频"}
        x = pcm[:, 0].copy()
        with self.guard:
            if device not in self.models:
                self.models[device] = Extractor(self.cfg.model, device)
        try:
            vector, props = self.models[device](x)
        except (ValueError, OSError) as exc:
            return None, {"error": str(exc)[:500]}
        if sha256(path) != digest:
            raise ValueError(f"提取时文件变化: {path}")
        vector = checked(vector)
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, vector=vector, meta=json.dumps(props), sha256=digest, key=self.key)
        os.replace(tmp, file)
        with self.guard:
            self.extracted += 1
        return vector, props

    def extract(self, unique):
        jobs = list(unique.items())
        def shard(i):
            return {digest: self.one(self.devices[i], path, digest)
                    for digest, path in jobs[i::len(self.devices)]}
        with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
            return {k: v for part in pool.map(shard, range(len(self.devices))) for k, v in part.items()}

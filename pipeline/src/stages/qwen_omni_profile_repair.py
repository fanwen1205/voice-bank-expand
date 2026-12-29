"""Re-listen to failed voice profiles with a fixed JSON grammar and retain the original responses."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

from pipeline.src.stages import qwen_omni_voice_profile as base
from pipeline.src.shared.common import ffmpeg_decode, read_jsonl, write_jsonl


class ConstrainedThinker:
    """Apply each field's token trie at the generation boundary of the same Thinker."""
    def __init__(self, model, tokenizer):
        self.model = model
        self.dtype = model.dtype
        self.config = model.config
        self.get_input_embeddings = model.get_input_embeddings
        self.eos = tokenizer.eos_token_id
        vocab = base.FIELDS
        tag_lists = (list(tags) for n in range(4) for tags in itertools.permutations(vocab["timbre"], n))
        fields = [("gender", vocab["gender"]), ("age_years", [*range(121), None]),
                  ("pitch", vocab["pitch"]), ("timbre", tag_lists), ("speed", vocab["speed"]),
                  ("emotion", vocab["emotion"]), ("environment", vocab["environment"])]
        self.tries = []
        for i, (key, options) in enumerate(fields):
            prefix = ('{' if i == 0 else '') + json.dumps(key) + ': '
            suffix = '}' if i == len(fields) - 1 else ', '
            tree = {}
            for value in options:
                literal = prefix + json.dumps(value, ensure_ascii=False) + suffix
                node = tree
                for token in tokenizer.encode(literal, add_special_tokens=False):
                    node = node.setdefault(token, {})
            self.tries.append(tree)

    def generate(self, **kwargs):
        start = kwargs["input_ids"].shape[1]

        def allowed(batch_id, ids):
            field = 0
            node = self.tries[field]
            for token in ids[start:].tolist():
                node = node[token]
                if not node:
                    field += 1
                    if field == len(self.tries):
                        return [self.eos]
                    node = self.tries[field]
            return list(node)

        return self.model.generate(**kwargs, prefix_allowed_tokens_fn=allowed)


def repair(args):
    refs = base.by_voice(read_jsonl(args.input))
    initial = base.by_voice(read_jsonl(args.failed))
    config = json.loads(args.run_config.read_text())
    if not initial or not initial.keys() <= refs.keys():
        raise ValueError("重试 ID 为空或缺少对应音频")
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if config["script_sha256"] != base.sha256(Path(base.__file__)):
        raise ValueError("初次推理的脚本版本有变更")
    fingerprint = base.sha256(Path(__file__))
    ready = base.by_voice(read_jsonl(args.output)) if args.output.is_file() else {}
    if not ready.keys() <= initial.keys():
        raise ValueError("重试文件存在多余记录")
    model, processor = base.load_model(args)
    thinker = ConstrainedThinker(model, processor[0])
    for key, old in initial.items():
        ref = refs[key]
        if (old["status"] != "error" or old["run_id"] != run_id or old["sha256"] != ref["sha256"]
                or base.interval(ref) != base.interval(old)):
            raise ValueError(f"{key} 初次运行记录与重试不符")
        if key in ready:
            record = ready[key]
            if (record["run_id"] != run_id or record["sha256"] != old["sha256"]
                    or record["repair_script_sha256"] != fingerprint or base.interval(record) != base.interval(ref)
                    or record["unconstrained_output"] != old["raw_output"]
                    or base.parse_profile(record["raw_output"]) != record["profile"]):
                raise ValueError(f"{key} 重试记录不匹配")
            continue
        data = Path(ref["audio_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ValueError(f"{key} WAV 哈希有变更")
        audio, error = ffmpeg_decode(None, 1, data=data, out_sr=base.SAMPLE_RATE)
        if error:
            raise ValueError(error)
        signal = audio[:, 0]
        if "start_s" in ref:
            signal = signal[round(ref["start_s"]*base.SAMPLE_RATE):round(ref["end_s"]*base.SAMPLE_RATE)]
        if abs(len(signal)/base.SAMPLE_RATE - old["audio_seconds"]) > 1/base.SAMPLE_RATE:
            raise ValueError(f"{key} 重试音频区间有变更")
        started = time.monotonic()
        raw = base.generate(thinker, processor, signal, base.PROMPT, config)
        elapsed = time.monotonic() - started
        row = dict(old, status="ok", profile=base.parse_profile(raw), raw_output=raw,
                   unconstrained_output=old["raw_output"], unconstrained_error=old["error"],
                   generation_mode="fixed_vocabulary_repair", repair_script_sha256=fingerprint,
                   repair_elapsed_seconds=round(elapsed, 3), elapsed_seconds=round(old["elapsed_seconds"] + elapsed, 3))
        del row["error"]
        ready[key] = row
        write_jsonl(args.output, ready.values())
        print(key, "repaired", round(elapsed, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "input", "failed", "run-config", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", dest="device_map", default="cuda:0")
    parser.add_argument("--attention", default="sdpa")
    repair(parser.parse_args())

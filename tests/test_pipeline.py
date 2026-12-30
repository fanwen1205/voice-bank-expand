"""Offline integration tests. Synthetic PCM only. Never contact a speech service."""

import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from pipeline.src import runner, preflight
from pipeline.src.shared.common import read_jsonl, sha256, store_json, write_jsonl
from pipeline.src.shared.voice_ids import prefix_for
from pipeline.src.stages import (
    export_final as delivery,
    reference_duration_filter as ref,
    final_asr_gate as gate,
    qwen_omni_voice_profile as omni,
    s0_build_manifest as s0,
    s2_vad as s2,
    s3_yamnet as s3,
    s4_dnsmos as s4,
    s5_diarize as s5,
    s6_asr as s6,
    s6_dual_asr as dual,
    s7_boundaries as s7,
    s10_speaker_consistency as s10,
    s11_clone_intelligibility as s11,
    s11_minimax as minimax,
    s12_age_gender as s12,
    s12_qwen_omni as s12_omni,
)

ROOT = runner.ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


def tone(path, amplitude=0.12, rate=24000, seconds=1):
    t = np.arange(round(rate * seconds)) / rate
    data = np.rint(amplitude * 32767 * np.sin(2 * np.pi * 330 * t)).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(data.tobytes())
    return path


def sentence(word):
    return " ".join([word] * 65)


class SerialPool:
    """Run actual S2 tasks on the calling thread with a deterministic VAD."""

    def __init__(self, count, initializer, initargs):
        s2.CFG.update(initargs[0])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, fn, tasks):
        return map(fn, tasks)


class AcousticModel:
    device = "cpu"
    providers = ["CPUExecutionProvider"]
    names = ("Music",) + s3.SPECIAL_CLASSES

    def __init__(self, predict):
        self.predict = predict

    def __call__(self, *args):
        return self.predict(*args)


class SyntheticASR:
    device = "cpu"

    def __init__(self, expected=()):
        self.expected = iter(expected)

    def __call__(self, waveform, language):
        if len(waveform) < 16000:
            return next(self.expected), language
        return sentence("alpha" if np.max(waveform) < 0.16 else "beta"), language

    def transcribe_batch(self, waveforms, languages):
        return [self(x, lang) for x, lang in zip(waveforms, languages)]


def run_in_process(command, env):
    if command[1:3] != ["-B", "-m"]:
        raise AssertionError(command)
    module = importlib.import_module(command[3])
    with patch.dict(os.environ, env, clear=True):
        invoke(module, *command[4:])


class Pipeline(unittest.TestCase):
    def setUp(self):
        stack = self.stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.batch = self.root / "work/english/NewSet/run"
        self.config = self.root / "config.json"
        self.stage = self.batch / "s11_clone_minimax"
        self.options = dict(
            language="en",
            dataset="NewSet",
            envs=dict(basic=sys.executable),
            stages=dict(
                s1=dict(workers=1),
                s3=dict(workers=1),
                s4=dict(decode_workers=1),
                s11=dict(texts=str(ROOT / "pipeline/resources/evaluation/texts/en.txt")),
            ),
        )
        stack.enter_context(patch.object(runner, "LOCAL_CONFIG", self.root / "local.yaml"))
        stack.enter_context(
            patch("requests.sessions.Session.request", side_effect=AssertionError("No network"))
        )
        self.logs = io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(self.logs))
        stack.enter_context(contextlib.redirect_stderr(self.logs))

    def start(self, *args, code=0):
        self.logs.seek(0)
        self.logs.truncate(0)
        store_json(self.config, self.options)
        rc = runner.main(["--config", str(self.config), "--batch", str(self.batch), *args])
        self.assertEqual(rc, code, self.logs.getvalue()[-2400:])
        return self.logs.getvalue()

    def import_manifest(self, rows):
        source = self.root / "input.jsonl"
        write_jsonl(source, rows)
        invoke(
            s0,
            "--source",
            source,
            "--dataset-name",
            "NewSet",
            "--language",
            "en",
            "--out",
            self.batch / "s0_manifest",
        )

    def test_cli_s1_probe_and_resume(self):
        paths = [
            tone(self.root / "音频 sample.wav"),
            tone(self.root / "low.wav", rate=16000),
            tone(self.root / "silent.wav", amplitude=0),
        ]
        self.import_manifest(
            [dict(audio_path=p.name, reference_text="yes", text_source="manual") for p in paths]
        )
        self.start("--check-input")
        self.start("--to", "s1", "--preflight")
        self.assertFalse((self.batch / "pipeline_config.json").exists())
        self.start("--to", "s1")
        self.start("--to", "s1")
        basic = self.batch / "s1_basic"
        self.assertEqual(len(list(read_jsonl(basic / "results.jsonl"))), 3)
        self.assertEqual(len(list(read_jsonl(basic / "passed.jsonl"))), 1)
        self.options["stages"]["s1"]["min_sr"] = 16000
        self.assertIn("stages", self.start("--to", "s1", code=1))
        self.options["stages"]["s1"]["min_sr"] = 24000
        tone(paths[0], seconds=2)
        self.assertIn("sources_stat_sha256", self.start("--to", "s1", code=1))

    def test_preflight_refuses_missing_models_or_upload(self):
        self.import_manifest([dict(audio_path=tone(self.root / "a.wav").name)])
        self.assertIn("dual_asr", self.start("--check-input", code=1))
        self.options["stages"]["s6"] = {"mode": "dual_asr"}
        self.assertIn("allow-minimax-upload", self.start("--to", "s11_minimax", code=1))
        self.options["models"] = {"dnsmos": str(self.root)}
        self.assertIn("需要模型文件", self.start("--from", "s4", "--to", "s4", "--preflight", code=1))
        self.assertFalse((self.batch / "pipeline_status.json").exists())

    def install_fixtures(self):
        cfg = self.root / "pipeline/configs/default.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_bytes(runner.DEFAULT_CONFIG.read_bytes())
        for owner, key, val in (
            (runner, "ROOT", self.root),
            (runner, "DEFAULT_CONFIG", cfg),
            (delivery, "ROOT", self.root),
            (delivery, "WORK", self.root / "work"),
            (runner, "run_stage", run_in_process),
            (preflight, "check_runtime", lambda *a, **kw: None),
            (s2, "Pool", SerialPool),
            (s2, "run_vad", lambda x: [(0.2, 29.8)]),
        ):
            self.stack.enter_context(patch.object(owner, key, val))
        self.stack.enter_context(patch.dict(s2.CFG, {}))
        for owner, key, predict in (
            (s3, "Yamnet", lambda x: np.zeros((5, len(AcousticModel.names)))),
            (s4, "DNSMOS", lambda x: ([[4.0, 4.5, 3.8]], [[4.0, 4.5, 3.8]], 1)),
            (s5, "Community1", lambda x: [(0.2, 29.8, "SPEAKER_00")]),
            (s7, "LazyAligner", lambda x, text, language: [dict(text=text, start_s=0.2, end_s=29.8)]),
            (s10, "WeSpeakerEmbedder", lambda x: np.eye(1, 256)[0]),
            (dual, "WhisperASR", lambda x, lang: SyntheticASR()(x, lang)[0]),
        ):
            self.stack.enter_context(patch.object(owner, key, return_value=AcousticModel(predict)))

        sim = "pipeline.src.stages.s11_similarity."
        self.stack.enter_context(patch(sim + "load_models", return_value=(None, None)))
        self.stack.enter_context(patch(sim + "reference", return_value=np.array([1., 0.])))
        self.stack.enter_context(patch(sim + "generated_vector", return_value=np.array([0.8, 0.6])))

        def mock_asr(path, *args):
            self.assertEqual(Path(path), self.root / "custom/asr")
            utterances = (
                read(self.stage / "plan.json")["voices"][0]["utterances"]
                if (self.stage / "plan.json").exists()
                else []
            )
            return SyntheticASR(item["target_text"] for item in utterances)

        self.asr = self.stack.enter_context(patch.object(s6, "QwenASR", side_effect=mock_asr))
        self.options["models"] = dict(asr="custom/asr", omni="custom/omni")
        for name in (
            "model/dnsmos/sig_bak_ovr.onnx",
            "custom/asr/config.json",
            "custom/omni/config.json",
            "model/wespeaker_simamresnet100_ft/avg_model.pt",
            "model/wespeaker_simamresnet100_ft/config.yaml",
        ):
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"{}")

        profile = dict(
            gender="男生",
            pitch="适中",
            timbre=["清亮"],
            speed="适中",
            age_years=30,
            emotion="平静",
            environment="干净",
        )

        def omni_config(args):
            self.assertEqual(args.model, self.root / "custom/omni")
            return dict(
                model_files_sha256={"config.json": sha256(args.model / "config.json")},
                script_sha256=sha256(Path(omni.__file__)),
                age_band_rule=omni.BAND_RULE,
                backend="transformers-thinker",
                sample_rate=omni.SAMPLE_RATE,
                system=omni.SYSTEM,
                prompt=omni.PROMPT,
            )

        self.stack.enter_context(patch.object(omni, "run_config", side_effect=omni_config))
        self.stack.enter_context(patch.object(omni, "load_model", return_value=(None, None)))
        self.stack.enter_context(patch.object(omni, "generate", return_value=json.dumps(profile)))
        data = tone(self.root / "mock.wav", seconds=0.1).read_bytes()

        def reply(session, limiter, log, endpoint, uid, **kwargs):
            if endpoint == "/v1/files/upload":
                return {"file": {"file_id": 123}}
            if endpoint == "/v1/voice_clone":
                return {}
            self.assertEqual(endpoint, "/v1/t2a_v2")
            return {"base_resp": {"status_code": 0}, "data": {"audio": data.hex()}}

        self.stack.enter_context(patch.object(minimax, "_load_dotenv_key", return_value="offline"))
        self.api = self.stack.enter_context(patch.object(minimax, "call", side_effect=reply))

    def prepare(self, *, labelled, dual_mode):
        self.install_fixtures()
        if dual_mode:
            self.options["stages"]["s6"] = dict(mode="dual_asr")
            self.options["stages"]["s7"] = dict(mode="passthrough")
            self.options["stages"]["s8"] = dict(enabled=False)
        self.import_manifest(
            [
                dict(
                    audio_path=tone(self.root / f"sample{n}.wav", amplitude=0.12 + 0.08 * n, seconds=30).name,
                    reference_text="bad caption" if dual_mode else sentence(word),
                    speaker_id=28 if labelled else None,
                    source_audio_id="episode",
                    text_source="metadata" if dual_mode else "manual",
                )
                for n, word in enumerate(("alpha", "beta"))
            ]
        )
        self.start()
        self.api.assert_not_called()
        self.assertEqual(
            read(self.batch / "reference_duration/summary.json")["passed"], 1, self.logs.getvalue()[-1900:]
        )
        plan = read(self.stage / "plan.json")
        self.assertEqual(plan["config"]["backend"], "minimax")
        self.assertEqual(len(plan["voices"][0]["utterances"]), 50)
        return plan["voices"][0]

    def test_mixed_ref_queue_and_direct_approval(self):
        approved = self.prepare(labelled=True, dual_mode=False)
        plan_path = self.stage / "plan.json"
        plan = read(plan_path)
        vid = "voice_0123456789abcdef"
        short = tone(self.stage / "references" / (vid + ".wav"), seconds=1)
        rejected = dict(
            approved,
            voice_id=vid,
            speaker_id="short",
            reference_audio_path=str(short),
            reference_sha256=sha256(short),
            utterances=[
                dict(
                    u,
                    voice_id=vid,
                    ref_audio=str(short),
                    utt_id=u["utt_id"].replace(approved["voice_id"], vid),
                )
                for u in approved["utterances"]
            ],
        )
        plan["voices"].insert(0, rejected)
        store_json(plan_path, plan)
        ref.filter_references(self.stage, self.batch / "reference_duration")
        summary = read(self.batch / "reference_duration/summary.json")
        self.assertEqual((summary["total"], summary["passed"], summary["rejected"]), (2, 1, 1))
        args = ["--plan", plan_path, "--out", self.stage, "--language", "en", "--max-voices", 1]
        with patch.object(minimax, "generate") as generate:
            with self.assertRaises(SystemExit):
                invoke(minimax, *args)
            generate.assert_not_called()
            invoke(minimax, *args, "--allow-minimax-upload")
            generate.assert_called_once()
            self.assertEqual(generate.call_args.args[1], [approved])
            with self.assertRaisesRegex(ValueError, "未通过正式计划核验"):
                invoke(minimax, *args, "--allow-minimax-upload", "--language", "ja")
            self.assertEqual(generate.call_count, 1)
        self.api.assert_not_called()

    def test_s12_native_jit_default_and_override(self):
        ref = dict(voice_id="v1", reference_audio_path="ref.wav", reference_sha256="dummy")
        for setting, expected in ((None, "1"), ("0", "0")):
            with self.subTest(setting=setting), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
                if setting is None:
                    os.environ.pop("TORCH_DISABLE_NATIVE_JIT", None)
                else:
                    os.environ["TORCH_DISABLE_NATIVE_JIT"] = setting
                observed = []

                def evaluate(_):
                    observed.append(os.environ.get("TORCH_DISABLE_NATIVE_JIT"))
                    return 0

                with patch.object(s12_omni, "final_references", return_value=[ref]), \
                     patch.object(omni, "evaluate", side_effect=evaluate), patch.object(s12_omni, "publish"):
                    invoke(s12_omni, "--batch", self.batch, "--infer", "--s11-directory", self.stage.name)
                self.assertEqual(observed, [expected])

    def test_full_delivery_and_stale_audio(self):
        voice = self.prepare(labelled=True, dual_mode=False)
        begin = ["--from", "s11_minimax", "--to", "export", "--gpu", "0"]
        self.start(*begin, code=1)
        self.api.assert_not_called()
        allowed = [*begin, "--allow-minimax-upload", "--max-voices", "1"]
        self.start(*allowed)
        self.assertEqual(self.api.call_count, 52)
        self.assertEqual(self.asr.call_count, 2)
        self.assertEqual(read(self.stage / "summary.json")["scored_clips"], 50)
        self.assertEqual(read(self.stage / "final_asr_gate.json")["passed"], 1)
        self.assertEqual(len(s12.final_references(self.batch, s11_directory=self.stage.name)), 1)
        receipt = read(self.batch / "pipeline_status.json")
        self.assertEqual(set(receipt["stages"]), set(runner.STAGE_ORDER))
        final = self.root / "final/english/NewSet"
        catalog = delivery.read_csv(final / delivery.CATALOG)
        self.assertEqual([r["voice_id"] for r in catalog], [prefix_for(("english", "NewSet")) + "0001"])
        self.start(*allowed)
        self.assertEqual(self.api.call_count, 52)
        self.assertEqual(self.asr.call_count, 2)
        self.assertEqual(catalog, delivery.read_csv(final / delivery.CATALOG))
        self.assertEqual(gate.evaluate(self.stage)[1][0]["sim_mean"], 0.8)
        config_file = self.batch / "pipeline_config.json"
        config = read(config_file)
        config["stages"]["s11"]["min_sim_mean"] = .81
        store_json(config_file, config)
        decision = gate.evaluate(self.stage)[1][0]
        self.assertEqual((decision["asr_decision"], decision["sim_pass"], decision["decision"]),
                         ("passed", False, "rejected"))
        config["stages"]["s11"]["min_sim_mean"] = None
        store_json(config_file, config)
        sim_file = self.stage / "similarity/clips.jsonl"
        contents = sim_file.read_bytes()
        sim_file.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "SIM"):
            gate.evaluate(self.stage)
        sim_file.write_bytes(contents)
        generated = self.stage / "generated" / voice["voice_id"]
        wav = next(generated.glob("*.wav"))
        original = wav.read_bytes()
        tone(wav, seconds=0.2)
        for fn in (s11.collect, gate.evaluate):
            with self.assertRaises(ValueError):
                fn(self.stage)
        with self.assertRaises(ValueError):
            delivery.load_batch(self.batch)
        wav.write_bytes(original)
        (self.batch / "final-asr-threshold.json").unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            delivery.load_batch(self.batch)

    def test_no_eligible_voices_never_calls_provider(self):
        self.install_fixtures()
        self.import_manifest(
            [
                dict(
                    audio_path=tone(self.root / "one.wav", seconds=30).name,
                    speaker_id="only",
                    text_source="manual",
                    reference_text=sentence("alpha"),
                )
            ]
        )
        self.start("--to", "export", "--gpu", "0", "--allow-minimax-upload", "--max-voices", "0")
        self.api.assert_not_called()
        self.assertEqual(read(self.stage / "final_asr_gate.json")["voices"], 0)
        self.assertEqual(read(self.batch / "s12_age_gender/summary.json")["voices"], 0)
        self.assertEqual(delivery.load_batch(self.batch), {})

    def test_dual_asr_unlabelled_with_skips(self):
        voice = self.prepare(labelled=False, dual_mode=True)
        self.assertNotIn("bad caption", voice["reference_text"])
        self.assertIn("alpha", voice["reference_text"])
        self.assertIn("beta", voice["reference_text"])
        for row in voice["source_records"]:
            self.assertTrue(row["s10_pass"])
            self.assertIsNone(row["s7_pass"])
            self.assertIsNone(row["s8_pass"])
            self.assertEqual(row["s8_skip_reason"], "disabled_by_config")
            self.assertEqual(row["source_audio_id"], "episode")
            self.assertEqual(row["s6_status"], "passed")
        start = ["--from", "s11_minimax", "--to", "s11_minimax", "--allow-minimax-upload"]
        with self.assertRaises(SystemExit):
            self.start(*start, "--max-voices", "0")
        self.api.assert_not_called()
        self.start(*start)
        self.start(*start)
        self.assertEqual(self.api.call_count, 52)
        ledger = self.batch / "reference_duration/passed.jsonl"
        ledger.write_text("", encoding="utf-8")
        self.assertIn("产物丢失或变化", self.start(*start, code=1))
        self.assertEqual(self.api.call_count, 52)

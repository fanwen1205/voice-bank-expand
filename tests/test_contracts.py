"""Regression cases for new datasets, identity boundaries, skips, and incomplete runs."""

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.src import preflight, runner
from pipeline.src.shared import common, manifest, voice_ids
from pipeline.src.shared.checkpoints import checkpoint
from pipeline.src.shared.eligibility import eligible, skip_stage
from pipeline.src.shared.locking import directory_lock
from pipeline.src.stages import (
    export_final as export,
    final_asr_gate as gate,
    s0_build_manifest as s0,
    s1_basic_check as s1,
    s2_vad as s2,
    s6_asr as s6,
    s6_dual_asr as dual,
    s7_boundaries as s7,
    s9_text_dedup as s9,
    s10_speaker_consistency as s10,
    s11_clone_intelligibility as s11,
)


def sample(aid="A", through=9, **fields):
    record = dict(
        audio_id=aid,
        source_audio_id="episode",
        dataset="NewSet",
        audio_path="sample.wav",
        language="en",
        start_s=0.0,
        end_s=6.0,
        vad_segments=[[0.2, 5.8]],
        speaker_id=None,
        s4_sig=4.0,
        s4_bak=4.3,
        s4_ovrl=3.8,
        s6_error_rate=0.0,
        s6_asr_text="sentence " + aid,
        reference_text=None,
        s10_internal_min_cosine=None,
        s10_consistency_pass=None,
    )
    record.update({f"s{i}_pass": True for i in range(1, through + 1)})
    return {**record, **fields}


def classify(rows, mode="auto", threshold=0.7, sim=1, **kwargs):
    vectors = {r["audio_id"]: np.array([[1.0, 0.0]]) for r in rows}
    vectors[rows[-1]["audio_id"]] = np.array([[sim, np.sqrt(1.0 - sim**2)]])
    return s10.compare_and_classify(
        [r.copy() for r in rows], vectors, threshold, False, mode, False, cluster_threshold=0.8, **kwargs
    )[0]


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "manifest.jsonl"
        self.audio = self.root / "音频.wav"
        self.audio.write_bytes(b"dummy")
        self.row = dict(audio_path=str(self.audio), dataset="NewSet", language="en", audio_id="clip")
        self.config = self.root / "override.json"
        local = patch.object(runner, "LOCAL_CONFIG", self.root / "local.yaml")
        local.start()
        self.addCleanup(local.stop)

    def test_generic_csv_tsv_jsonl(self):
        for ext, sep in (("csv", ","), ("tsv", "\t")):
            file = self.root / ("input." + ext)
            file.write_text(
                sep.join(["audio_path", "reference_text", "reference_text_reliable"])
                + "\n"
                + sep.join([self.audio.name, "Hello", "true"]),
                encoding="utf-8-sig",
            )
            (a,) = manifest.import_rows(file, "en", "NewSet")
            (b,) = manifest.import_rows(file, "en", "NewSet")
            self.assertEqual(a["audio_id"], b["audio_id"])
            self.assertEqual(Path(a["audio_path"]), self.audio)
            self.assertEqual(manifest.inspect_rows([a])["trusted_text"], 1)
        common.write_jsonl(self.source, [dict(self.row, speaker_id=17, reference_text_reliable=False)])
        (row,) = manifest.import_rows(self.source, "en", "NewSet")
        self.assertEqual(manifest.speaker_key(row), ("speaker_id", "17"))
        self.assertEqual(manifest.inspect_rows([row])["needs_dual_asr"], 1)

    def test_fail_closed_on_bad_metadata(self):
        invalid = [
            dict(audio_id=" "),
            dict(audio_path="missing"),
            dict(language="es"),
            dict(dataset="other"),
            dict(speaker_scope="global"),
            dict(reference_text_reliable="false"),
            dict(parquet_row=-1),
            dict(s1_pass=True),
            dict(voice_id="client"),
            dict(start_s=0.0, end_s=1.0),
            dict(analysis_pcm_path="unverified"),
            dict(audio_path="https://unavailable.invalid"),
        ]
        for attrs in invalid:
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                manifest.inspect_rows([dict(self.row, **attrs)], dataset="NewSet", language="en")
        for record in (self.row, dict(self.row, audio_id="duplicate")):
            with self.assertRaises(ValueError):
                manifest.inspect_rows([self.row, record])

    def test_parquet_coordinates_and_schema(self):
        file = self.root / "input.parquet"
        row = dict(self.row, audio_path=str(file), parquet_row=1)
        pq.write_table(pa.table({"audio": [{"bytes": b"A"}, {"bytes": b"B"}]}), file, row_group_size=1)
        self.assertEqual(manifest.inspect_rows([row])["parquet"], 1)
        (task,) = common.build_tasks([row], 4)
        self.assertEqual(next(common.iter_task_audio(task)), (row, b"B", None))
        with self.assertRaisesRegex(ValueError, "超出"):
            manifest.inspect_rows([dict(row, parquet_row=2)])
        pq.write_table(pa.table({"audio": [b"raw"]}), file)
        with self.assertRaisesRegex(ValueError, "audio.bytes"):
            manifest.inspect_rows([dict(row, parquet_row=0)])

    def test_cml_null_label_and_incomplete_import(self):
        file = self.root / "spanish/CML-TTS/test-1.parquet"
        file.parent.mkdir(parents=True)
        cols = {
            "audio": [dict(path="01_02_03.wav", bytes=b"wav")],
            "text": ["hola"],
            "duration": [6.0],
            "speaker_id": [None],
        }
        with patch.object(s0, "DATA", self.root):
            pq.write_table(pa.table({**cols, "levenshtein": [0.0]}), file)
            (row,) = s0.scan_cml("spanish", [])
            self.assertIsNone(row["speaker_id"])
            self.assertIsNone(manifest.speaker_key(row))
            pq.write_table(pa.table(cols), file)
            dest = self.root / "s0_manifest"
            with (
                patch.object(
                    sys, "argv", ["s0", "--datasets", "cml", "--language", "es", "--out", str(dest)]
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                s0.main()
            self.assertTrue(json.loads((dest / "summary.json").read_text(encoding="utf8"))["skipped_files"])
            with self.assertRaisesRegex(ValueError, "skipped_files"):
                preflight.manifest_summary(self.root, runner.resolve_config("es", None))

    def test_checkpoint_rejects_changed_options_source_and_partial_split(self):
        common.write_jsonl(self.source, [self.row])
        folder = self.root / "output"
        folder.mkdir()
        opts = dict(min_speech=5)
        self.assertEqual(checkpoint(folder, self.source, opts, False, split=True), set())
        common.write_jsonl(folder / "results.jsonl", [dict(s2_input_audio_id="clip", s2_source_count=2)])
        with self.assertRaisesRegex(ValueError, "未写完"):
            checkpoint(folder, self.source, opts, False, split=True)
        checkpoint(folder, self.source, opts, True, split=True)
        with self.assertRaises(ValueError):
            checkpoint(folder, self.source, dict(min_speech=3), False)
        common.write_jsonl(self.source, [dict(self.row, audio_id="new")])
        with self.assertRaises(ValueError):
            checkpoint(folder, self.source, opts, False)

    def test_error_checkpoints_retry_without_duplicate_successes(self):
        from pipeline.src.shared.checkpoints import retry_errors

        common.write_jsonl(self.source, [self.row, dict(self.row, audio_id="other")])
        out = self.root / "out"
        out.mkdir()
        checkpoint(out, self.source, {}, False)
        ledger = out / "results.jsonl"
        common.write_jsonl(
            ledger, [dict(self.row, s1_error="retry"), dict(self.row, audio_id="other", s1_error=None)]
        )
        self.assertEqual(checkpoint(out, self.source, {}, False), {"other"})
        self.assertEqual([r["audio_id"] for r in common.read_jsonl(ledger)], ["other"])
        common.write_jsonl(ledger, [dict(self.row, audio_id="foreign")])
        with self.assertRaisesRegex(ValueError, "之外"):
            checkpoint(out, self.source, {}, False)
        latest = {"a": {"s6_error": "cuda"}, "b": {"s6_pass": False}, "c": {"s6_pass": True}}
        retry_errors(ledger, latest, "s6")
        self.assertEqual(set(latest), {"b", "c"})
        self.assertEqual(len(list(common.read_jsonl(ledger))), 2)

    def test_empty_stage_ledgers_but_empty_batch_is_invalid(self):
        self.source.write_bytes(b"")
        for stage, arg, name in ((s1, "--manifest", "s1"), (s2, "--input", "s2")):
            dest = self.root / name
            with (
                patch.object(sys, "argv", [name, arg, str(self.source), "--out", str(dest)]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                stage.main()
            self.assertEqual((dest / "results.jsonl").stat().st_size, 0)
            self.assertEqual((dest / "passed.jsonl").stat().st_size, 0)
        common.write_jsonl(self.root / "s0_manifest/manifest.jsonl", [])
        with self.assertRaisesRegex(ValueError, "清单为空"):
            preflight.manifest_summary(self.root, runner.resolve_config("en", None))

    def test_batch_lock_exclusive(self):
        with directory_lock(self.root, wait=False), self.assertRaises(BlockingIOError):
            with directory_lock(self.root, wait=False):
                self.fail("concurrent batch writer")

    def test_failed_vad_initializer_surfaces_in_parent(self):
        with (
            patch.dict(s2.MODEL, {}, clear=True),
            patch.object(s2, "load_vad", side_effect=ImportError("bad ONNX")),
        ):
            s2.init_worker({})
            with self.assertRaisesRegex(RuntimeError, "bad ONNX"):
                s2.run_task(("files", []))

    def test_long_recording_drops_unsplit_reference_only(self):
        cfg = runner.resolve_config("en", None)["stages"]["s2"]
        row = dict(
            self.row, reference_text="whole source", reference_text_reliable=True, source_audio_id="episode"
        )
        with patch.dict(s2.CFG, dict(cfg, min_margin=0.05, enforce_margin=False)):
            out = s2.process_waveform(row, np.full(33 * 16000, 0.1, dtype="f4"), [(0.2, 10.2), (12.0, 23.0)])
        self.assertEqual(len(out), 2)
        self.assertTrue(all(r["source_audio_id"] == "episode" and r["s2_pass"] for r in out))
        self.assertTrue(all(s6.review_reason(r) == "needs_dual_asr_no_reference" for r in out))

    def test_untrusted_text_and_dual_states(self):
        row = sample(reference_text="bad caption", reference_text_reliable=False, text_source="dataset")
        self.assertIn("unreliable_reference", s6.review_reason(row))
        for left, right, expected in [
            ("alpha", "beta", "rejected"),
            ("", "", "rejected"),
            ("word", "word", "passed"),
        ]:
            decision = dual.compare_dual(row, left, right, 0.05)
            self.assertEqual(decision["s6_status"], expected)
            self.assertEqual(decision["s6_pass"], expected == "passed")
        error = dual.failure(row, "decode_error", ValueError("invalid waveform"))
        self.assertEqual(error["s6_status"], "error")
        self.assertEqual(error["s6_error"], "invalid waveform")

    def test_status_files_are_disjoint(self):
        rows = [
            s6.evaluate(sample("A", reference_text="yes"), "yes", "English", 0.05),
            dual.compare_dual(sample("B"), "yes", "no", 0.05),
            dual.failure(sample("C"), "asr_error", RuntimeError()),
            s6.failed(sample("D"), "missing_reference", review=True),
        ]
        counts = s6.publish_decisions(self.root, rows)
        self.assertEqual(counts, dict(total=4, passed=1, rejected=1, errors=1, review_required=1))
        ids = [
            r["audio_id"]
            for filename in ("passed", "rejected", "errors", "review")
            for r in common.read_jsonl(self.root / (filename + ".jsonl"))
        ]
        self.assertEqual(ids, list("ABCD"))

    def test_missing_alignment_model(self):
        with (
            patch.object(s7, "decode_candidate", return_value=(np.ones(100), 6.0)),
            self.assertRaises(RuntimeError),
        ):
            s7.process_one(sample(), None, s7.LazyAligner(self.root, "cpu"), dict(min_margin_s=0.05))

    def test_skip_requires_explicit_evidence(self):
        s7dir, s8dir = self.root / "s7", self.root / "s8"
        common.write_jsonl(self.source, [sample(through=6)])
        skip_stage(self.source, s7dir, 7, "en")
        skip_stage(s7dir / "passed.jsonl", s8dir, 8, "en")
        (row,) = common.read_jsonl(s8dir / "passed.jsonl")
        self.assertTrue(eligible(row, 8))
        self.assertTrue(s9.deduplicate([row])[0]["s9_pass"])
        for fields in (dict(s7_pass=False), dict(s8_skip_reason=None), dict(s8_mode="measured")):
            self.assertFalse(eligible(dict(row, **fields), 8))
        self.assertFalse(eligible(sample(through=6), 7))
        common.write_jsonl(self.source, [sample("other", through=6)])
        with self.assertRaises(ValueError):
            skip_stage(self.source, s7dir, 7, "en")

    def test_local_and_global_speaker_scope(self):
        rows = [sample(a, through=8, speaker_id="SPEAKER_00", s6_asr_text="same text") for a in "AB"]
        self.assertEqual(sum(r["s9_pass"] for r in s9.deduplicate(rows)), 2)
        global_rows = [dict(r, speaker_scope="global") for r in rows]
        self.assertEqual(sum(r["s9_pass"] for r in s9.deduplicate(global_rows)), 1)
        sessions = [dict(r, session_id=r["audio_id"], session_source="manual") for r in global_rows]
        self.assertEqual(sum(r["s9_pass"] for r in s9.deduplicate(sessions, group_by="session")), 2)
        self.assertEqual(sum(r["s9_pass"] for r in s9.deduplicate(global_rows, group_by="source")), 2)

    def test_mixed_speakers_partition_before_comparison(self):
        rows = [sample("A"), sample("B"), sample("C", speaker_id="known")]
        self.assertEqual(s10.resolve_group_by(rows, "auto"), "mixed")
        self.assertEqual([r["s10_pass"] for r in classify(rows)], [True, True, False])
        rows[1]["s6_asr_text"] = rows[0]["s6_asr_text"]
        self.assertFalse(any(r["s10_pass"] for r in classify(rows)))

    def test_cluster_threshold_pair_budget_and_ids(self):
        rows = [sample("A"), sample("B")]
        results = classify(rows, "cluster", 0.91, 0.85)
        self.assertTrue(all(r["s10_threshold"] == 0.91 and not r["s10_pass"] for r in results))
        a = classify(rows, "cluster")
        b = classify(rows[::-1], "cluster")
        self.assertEqual(a[0]["s10_group"], b[0]["s10_group"])
        with self.assertRaisesRegex(ValueError, "49,995,000"):
            s10.pair_budget([rows[0]] * 10000, "cluster", False, 1000000)
        labelled = [sample(x, through=10, voice_id="old", s10_group=["en", "speaker_id", x]) for x in "AB"]
        self.assertEqual(len(s11.group_records(labelled, False)), 2)

    def test_graph_matches_pairwise_greedy_reference(self):
        rng = np.random.default_rng(191)
        for size in range(1, 17):
            rows = [sample(f"{i:02d}") for i in range(size)]
            vectors = {r["audio_id"]: np.ones((1, 2)) for r in rows}
            for density in (0.0, 0.3, 0.65, 1.0):
                graph = s10.ConsistencyGraph(rows[::-1], vectors, 0.7)
                links = rng.random((size, size)) < density
                for i in range(size):
                    for j in range(i):
                        links[j, i] = links[i, j]
                        if links[i, j]:
                            graph.add(graph.ids[i], graph.ids[j], 0.7)
                for multi in (True, False):
                    remain = list(range(size))
                    reference = []
                    while remain:
                        options = []
                        for seed in remain:
                            group = [seed]
                            for candidate in remain:
                                if candidate != seed and all(links[candidate, other] for other in group):
                                    group.append(candidate)
                            options.append(sorted(group))
                        best = min(options, key=lambda ids: (-len(ids), ids))
                        if multi and len(best) < 2:
                            break
                        reference.append([graph.ids[i] for i in best])
                        if not multi:
                            break
                        remain = [i for i in remain if i not in best]
                    self.assertEqual(list(graph.selected(multiple=multi)), reference)

    def test_long_uninterrupted_source_has_its_own_pair_limit(self):
        with self.assertRaisesRegex(ValueError, "分窗对"):
            s10.within_window_pairs([sample(vad_segments=[[0, 36000]])], 1000000)

    def test_libritts_uses_the_local_speaker_file(self):
        audio = self.root / "train/1/2/1_2_3.wav"
        audio.parent.mkdir(parents=True)
        audio.touch()

        def scan():
            return next(s0.scan_libritts(root=self.root, subsets=["train"]))

        self.assertEqual(scan()["gender"], "unknown")
        (self.root / "SPEAKERS.txt").write_text("1 | F | train\n", encoding="utf-8")
        row = scan()
        self.assertEqual(row["gender"], "female")
        self.assertEqual(row["label_source"], "dataset:SPEAKERS.txt")

    def test_legacy_path_and_managed_path(self):
        config = self.root / "pipeline_config.json"
        cfg = dict(stages={"s11": {"directory": "s11_clone_minimax"}})
        common.store_json(config, cfg)
        self.assertIsNone(gate.managed_batch(self.root))
        self.assertEqual(export.evaluation_dir(self.root), self.root / "s11_clone")
        common.store_json(config, dict(cfg, schema_version=2))
        self.assertEqual(export.evaluation_dir(self.root), self.root / "s11_clone_minimax")

    def test_reference_max_none_and_text_fallback(self):
        rows = [dict(sample(a), s6_mode="dual_asr", reference_text="bad", end_s=34.0) for a in "AB"]
        args = dict(read_cut=lambda r: np.full(34 * 24000, 0.1, dtype="f4"), loudness_target_lufs=None)
        ref = s11.build_reference(rows, self.root / "ref.wav", target_s=65.0, maximum_s=None, **args)
        self.assertAlmostEqual(ref["duration_s"], 68.075)
        self.assertEqual(export.transcript(dict(ref, voice_id="v"), None), "sentence A sentence B")
        bounded = s11.build_reference(rows, self.root / "bounded.wav", **args)
        self.assertLess(bounded["duration_s"], 58.0)

    def test_presets_languages_and_plans(self):
        for lang in manifest.LANGUAGES:
            cfg = runner.resolve_config(lang, None)
            plan = runner.build_stage_plan(cfg, self.root, "0")
            self.assertEqual(set(plan), set(runner.STAGE_ORDER))
            self.assertIn("score-all", plan["s11_score"]["cmd"])
            self.assertIn("--model", plan["s12"]["cmd"])
            self.assertNotIn("--allow-minimax-upload", plan["s11_minimax"]["cmd"])
            self.assertTrue(cfg["models"]["dnsmos"].endswith(".onnx"))
            self.assertEqual(gate.THRESHOLDS[lang]["metric"], cfg["stages"]["s11"]["metric"])
            self.assertAlmostEqual(
                gate.THRESHOLDS[lang]["max_error_rate"], cfg["stages"]["s11"]["max_voice_error_rate"]
            )
            self.assertEqual(len(s11.read_texts(runner.ROOT / cfg["stages"]["s11"]["texts"], 50)[lang]), 50)
            if lang in {"id", "vi", "th"}:
                with self.assertRaises(ValueError):
                    preflight.validate_route(cfg, ["s7"], "0")
                cfg["stages"]["s7"]["mode"] = "passthrough"
                preflight.validate_route(cfg, ["s7"], "0")
        for name, mode in (("new_dataset", "reference"), ("unlabelled", "dual_asr")):
            cfg = runner.resolve_config(None, runner.ROOT / f"pipeline/examples/{name}.yaml")
            self.assertEqual(cfg["stages"]["s6"]["mode"], mode)
            self.assertEqual(cfg["stages"]["s7"]["mode"], "strict")
        cfg = runner.resolve_config("ja", None)
        cfg["stages"]["ref"].update(target_seconds=65.0, max_seconds=None)
        cfg["stages"]["s7"]["mode"] = "passthrough"
        plan = runner.build_stage_plan(cfg, self.root, "0")
        args = plan["s11_prepare"]["cmd"]
        self.assertEqual(args[args.index("--target-seconds") + 1], "65.0")
        self.assertEqual(args[args.index("--max-seconds") + 1].lower(), "none")
        self.assertEqual(plan["s7"]["action"], "skip")

    def test_local_export_settings(self):
        path = self.root / "export.local.json"
        _, catalogs = voice_ids.export_settings(path)
        self.assertFalse(catalogs)
        common.store_json(path, dict(dataset_abbreviations={"Demo": "demo"},
                                     prior_catalogs=["local/existing.csv"]))
        names, catalogs = voice_ids.export_settings(path)
        self.assertEqual(names["Demo"], "demo")
        self.assertEqual(catalogs, ((self.root / "local/existing.csv").resolve(),))
        for aliases in ({"One": "bad path"}, {"One": "a", "Two": "a"}):
            common.store_json(path, dict(dataset_abbreviations=aliases))
            with self.assertRaises(ValueError):
                voice_ids.export_settings(path)

    def test_historical_s11_selection_is_bound_to_receipts(self):
        for name in ("s11_clone", "s11_clone_minimax"):
            common.store_json(self.root / name / "summary.json", {})
        with self.assertRaises(ValueError):
            export.evaluation_dir(self.root)
        path = self.root / "s12_age_gender/summary.json"
        common.store_json(path, {"policy": {"s11_directory": "s11_clone_minimax"}})
        self.assertEqual(export.evaluation_dir(self.root), self.root / "s11_clone_minimax")
        common.store_json(path, {"policy": {"s11_directory": "../other"}})
        with self.assertRaises(ValueError):
            export.evaluation_dir(self.root)

    def test_prior_export_verifies_audio_ledgers_and_policy(self):
        batch = self.root / "english/Demo/pilot"
        stage = batch / "s11_clone_minimax"
        stage.mkdir(parents=True)
        audit = dict(scored=50, decoded_generated_wavs=50, silent_generated_wavs=0, complete_voices=1)
        for name, path in (("summary", stage / "summary.json"), ("scores", stage / "clips_results.jsonl"),
                           ("plan", stage / "plan.json"), ("ref_passed", batch / "reference_duration/passed.jsonl")):
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}\n")
            audit[name + "_sha256"] = common.sha256(path)
        common.store_json(stage / "verification.json", audit)
        decisions = stage / "final_asr_voices.csv"
        decisions.write_text("decision\npassed\n")
        override = batch / gate.BATCH_POLICY
        policy = dict(language="en", metric="wer", max_error_rate=0.01)
        common.store_json(override, policy)
        common.store_json(stage / "final_asr_gate.json", dict(
            **policy, decisions_sha256=common.sha256(decisions), policy_sha256=common.sha256(override),
            status="complete", pending=0, voices=1))
        with patch.object(export, "WORK", self.root):
            export.verify_previous_generation(stage)
            common.store_json(override, dict(policy, max_error_rate=0.03))
            with self.assertRaises(ValueError):
                export.verify_previous_generation(stage)
            common.store_json(override, policy)
            (stage / "clips_results.jsonl").write_text("")
            with self.assertRaises(ValueError):
                export.verify_previous_generation(stage)

    def test_es_preflight_probes_voice_only_when_enabled(self):
        import sys
        from types import SimpleNamespace

        cfg = runner.resolve_config("es", None)
        cfg["envs"]["f5"] = sys.executable
        plan = runner.build_stage_plan(cfg, self.root, "0")
        checked = SimpleNamespace(returncode=0, stdout="", stderr="")
        failed = SimpleNamespace(returncode=1)
        with patch.object(preflight.subprocess, "run", side_effect=[checked, failed]) as run:
            with self.assertRaisesRegex(ValueError, "eSpeak NG 西语语音"):
                preflight.check_runtime(cfg, plan, ["s8"])
            self.assertNotIn("MINIMAX_API_KEY", run.call_args.kwargs["env"])
            self.assertIn("set_voice('es')", run.call_args.args[0][-1])
            cfg["stages"]["s8"]["enabled"] = False
            preflight.check_runtime(cfg, runner.build_stage_plan(cfg, self.root, "0"), ["s8"])
            self.assertEqual(run.call_count, 2)

    def test_duplicate_config_keys(self):
        for suffix, content in (
            (".json", '{"language":"en","language":"ja"}'),
            (".yaml", "stages:\n  s1:\n    min_sr: 24\n    min_sr: 48\n"),
        ):
            cfg = self.config.with_suffix(suffix)
            cfg.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不重复"):
                runner.resolve_config("en", cfg)

    def test_invalid_settings_fail_early(self):
        for stages in (
            {"s11": {"count": 1}},
            {"s9": {"min_near_unit": 1}},
            {"s4": {"min_sig": float("nan")}},
            {"s7": {"mode": "ignore"}},
            {"s8": {"enabled": "false"}},
            {"ref": {"target_seconds": 20}},
            {"s6": {"mode": "dual"}},
            {"s10": {"threshold": 1.2}},
            {"s12": {"backend": "other"}},
        ):
            common.store_json(self.config, dict(language="en", stages=stages))
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                runner.resolve_config(None, self.config)
        common.store_json(self.config, dict(language="ja"))
        with self.assertRaisesRegex(ValueError, "冲突"):
            runner.resolve_config("ko", self.config)
        self.assertTrue(gate.passes(13, 2000, 0.0065))
        self.assertFalse(gate.passes(14, 2000, 0.0065))

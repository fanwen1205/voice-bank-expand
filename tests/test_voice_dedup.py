"""Read-only similarity search. Uses no model, GPU, network or original work directory."""
import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

import run
from voice_dedup.scan import scan


def embed(samples):
    value = float(samples[0])
    vec = np.zeros(256)
    vec[:2] = [value, (1-value**2)**.5]
    return vec, dict(duration_s=10, speech_s=9, windows=2, min_window_sim=.8)


def decode(path, *args, **kwargs):
    value = path.read_text()
    if value == "corrupt":
        return None, "damaged"
    return np.full((10, 1), float(value)), None


class Dedup(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.conf = self.root/"test.yaml"
        self.opts = dict(paths=dict(existing_voices="old", new_voices="new", workspace="work",
                                    models="weights"),
                         dedup=dict(review_threshold=.7, duplicate_threshold=.9, top_k=1))
        self.old, self.new, self.work = [self.root/n for n in ("old", "new", "work")]
        self.old.mkdir()
        self.new.mkdir()
        (self.old/"ref.wav").write_text("1")
        (self.new/"A.wav").write_text(".2")
        for name, data in [("fingerprint", dict(return_value=("v1", {}))),
                           ("ffmpeg_decode", dict(side_effect=decode)),
                           ("Extractor", dict(return_value=embed))]:
            ctx = patch("voice_dedup.embedding."+name, **data)
            setattr(self, name, ctx.start())
            self.addCleanup(ctx.stop)
        env = patch.dict("os.environ", {})
        env.start()
        self.addCleanup(env.stop)

    def cli(self, cmd, *extra):
        self.conf.write_text(yaml.safe_dump(self.opts), encoding="utf-8")
        log = io.StringIO()
        with redirect_stdout(log):
            run.main([cmd, "--config", str(self.conf), *map(str, extra)])
        self.info = json.loads(log.getvalue())
        if "report" in self.info:
            self.folder = Path(self.info["report"]).parent
        return self.info

    def test_dedup_is_read_only_and_new_files_are_not_compared(self):
        (self.new/"B.mp3").write_text(".20001")
        (self.new/"C.aac").write_text(".8")
        (self.new/"D.flac").write_text(".95")
        (self.new/"renamed.ogg").write_text("1")
        (self.new/"坏.wav").write_text("corrupt")
        result = self.cli("dedup")
        self.assertEqual(result["counts"], dict(passed=2, review=1, suspected=1, exact=1, invalid=1))
        self.assertEqual(list(self.old.iterdir()), [self.old/"ref.wav"])
        self.assertEqual((self.old/"ref.wav").read_text(), "1")
        self.assertEqual(len(list(self.new.iterdir())), 6)
        self.assertFalse(list(self.work.rglob("*.wav")))
        self.assertEqual({p.name for p in self.folder.iterdir()},
                         {"summary.json", "report.html", "results.csv", "review.csv", "duplicates.csv",
                          "candidates.csv", "top_matches.csv", "errors.csv"})
        self.assertEqual(result["extracted"], 5)

    def test_cache_moving_adding_removing_and_model_change(self):
        self.assertEqual(self.cli("index")["extracted"], 2)
        (self.work/"cache").rename(self.root/"archived-cache")
        self.old.rename(self.root/"moved")
        self.opts["paths"]["existing_voices"] = "moved"
        (self.new/"A.wav").rename(self.new/"changed.flac")
        self.opts["dedup"]["review_threshold"] = .6
        self.assertEqual(self.cli("dedup")["extracted"], 0)
        (self.new/"changed.flac").write_text(".3")
        (self.new/"extra.wav").write_text(".3")
        self.assertEqual(self.cli("update")["extracted"], 1)
        (self.new/"extra.wav").unlink()
        self.assertEqual(self.cli("index", "--side", "new")["indexes"]["new"]["files"], 1)
        self.fingerprint.return_value = ("v2", {})
        self.assertEqual(self.cli("index", "--side", "new")["extracted"], 1)
        with self.assertRaisesRegex(ValueError, "版本不同"):
            self.cli("compare")

    def test_snapshot_compare_is_offline_and_checks_hashes(self):
        self.cli("index")
        self.fingerprint.side_effect = AssertionError("model read")
        (self.new/"A.wav").unlink()
        self.assertEqual(self.cli("compare")["counts"], {"passed": 1})
        (self.work/"indexes/new/embeddings.npy").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "索引不完整"):
            self.cli("compare")

    def test_only_new_index_and_no_reference(self):
        self.opts["paths"]["existing_voices"] = None
        (self.new/"copy.wav").write_text(".2")
        self.assertEqual(self.cli("index", "--side", "new")["extracted"], 1)
        self.assertEqual(set(self.cli("stats")), {"new"})
        with self.assertRaisesRegex(ValueError, "existing"):
            self.cli("compare")
        info = self.cli("dedup")
        self.assertEqual(info["counts"], {"empty_bank": 2})
        self.assertEqual(info["references"], 0)
        self.assertEqual(info["extracted"], 0)

    def test_legacy_config_does_not_add_references(self):
        self.opts["paths"]["voice_bank"] = "archive"
        archive = self.root/"archive"
        archive.mkdir()
        (archive/"other.wav").write_text(".2")
        with self.assertWarnsRegex(UserWarning, "已忽略"):
            info = self.cli("dedup")
        self.assertEqual(info["counts"], {"passed": 1})
        self.assertEqual(info["references"], 1)
        self.assertEqual(list(archive.iterdir()), [archive/"other.wav"])
        self.assertEqual((archive/"other.wav").read_text(), ".2")

    def test_review_report_has_matches_only(self):
        self.opts["dedup"] = {}
        info = self.cli("dedup")
        self.assertEqual(info["counts"], {"unrated": 1})
        with (self.folder/"review.csv").open(encoding="utf-8-sig") as f:
            row, = csv.DictReader(f)
        self.assertEqual(set(row), {"new_path", "status", "max_sim", "source", "matched_path", "sha256"})
        self.assertEqual((row["new_path"], row["matched_path"]), ("A.wav", "ref.wav"))
        self.assertAlmostEqual(float(row["max_sim"]), .2)
        html = (self.folder/"report.html").read_text(encoding="utf-8")
        self.assertIn("对比试听", html)
        self.assertIn((self.old/"ref.wav").as_uri(), html)

    def test_partial_reference_coverage_is_reported(self):
        (self.old/"bad.wav").write_text("corrupt")
        (self.new/"close.wav").write_text(".95")
        info = self.cli("dedup")
        self.assertEqual(info["counts"], {"incomplete": 2})
        self.assertEqual(info["usable_references"], 1)
        self.assertEqual(info["references"], 2)

    def test_removed_write_commands_are_rejected(self):
        for cmd in ("import", "dedup-import", "recover"):
            with self.subTest(command=cmd), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit:
                run.main([cmd])
            self.assertEqual(exit.exception.code, 2)
        self.assertFalse(self.work.exists())

    def test_default_top_five_order_matches_offline(self):
        self.opts["dedup"] = {}
        (self.new/"A.wav").write_text("1.00")
        for i in range(1, 7):
            (self.old/f"{i}.wav").write_text(f".{i}")
        self.cli("dedup")
        first = (self.folder/"top_matches.csv").read_bytes()
        self.cli("compare")
        self.assertEqual(first, (self.folder/"top_matches.csv").read_bytes())
        with (self.folder/"top_matches.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["reference"] for r in rows], ["ref.wav", "6.wav", "5.wav", "4.wav", "3.wav"])
        np.testing.assert_allclose([float(r["sim"]) for r in rows], [1., .6, .5, .4, .3])

    def test_inputs_and_bounds(self):
        for name, text in (("a.txt", "new/A.wav"), ("a.csv", "audio_path\nnew/A.wav"),
                           ("a.jsonl", '{"audio_path":"new/A.wav"}')):
            path = self.root/name
            path.write_text(text)
            self.assertEqual(scan(path)[0][1], self.new/"A.wav")
        self.opts["dedup"]["duplicate_threshold"] = .4
        with self.assertRaises(ValueError):
            self.cli("stats")
        self.opts["dedup"] = {}
        self.opts["paths"]["workspace"] = "old/tmp"
        with self.assertRaises(ValueError):
            self.cli("stats")

    def test_threshold_candidates_not_truncated_to_top_k(self):
        (self.old/"b.wav").write_text(".99")
        (self.new/"A.wav").write_text(".95")
        self.cli("dedup")
        for f, n in (("top_matches", 1), ("candidates", 2)):
            with (self.folder/(f+".csv")).open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), n)

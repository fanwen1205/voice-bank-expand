"""Portable bank contract. Uses no model, GPU, network or original work directory."""
import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

import run
from pipeline.src.shared.common import sha256
from voice_bank.store import records
from voice_dedup.config import load_config
from voice_dedup.index import Index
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
                                    voice_bank="bank", models="weights"),
                         dedup=dict(review_threshold=.7, duplicate_threshold=.9, top_k=1))
        self.old, self.new, self.work, self.bank = [self.root/n for n in ("old", "new", "work", "bank")]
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
        self.assertFalse(self.bank.exists())
        self.assertEqual((self.old/"ref.wav").read_text(), "1")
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

    def test_bank_updates_and_repeat_is_idempotent(self):
        self.assertEqual(self.cli("import")["imported"], 1)
        self.assertEqual(len(records(self.bank)), 1)
        self.assertEqual(sha256(self.new/"A.wav"), sha256(self.bank/"audio/VB000001.wav"))
        self.assertEqual(self.cli("dedup-import")["imported"], 0)
        self.assertEqual(self.info["counts"], {"exact": 1})
        (self.new/"A.wav").write_text(".21")
        self.assertEqual(self.cli("dedup")["counts"], {"suspected": 1})
        (self.bank/"audio/VB000001.wav").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "已被改动"):
            self.cli("import")

    def test_manual_approval_is_bound_to_bank(self):
        self.opts["dedup"] = {}
        self.assertEqual(self.cli("import")["imported"], 0)
        review = self.folder/"review.csv"
        with review.open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        row["decision"] = "approve"
        with review.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(row))
            w.writeheader()
            w.writerow(row)
        (self.old/"extra.wav").write_text(".95")
        with self.assertRaisesRegex(ValueError, "过期"):
            self.cli("import", "--approvals", review)
        (self.old/"extra.wav").unlink()
        self.assertEqual(self.cli("import", "--approvals", review)["imported"], 1)

    def test_partial_reference_coverage_blocks_automatic_import(self):
        (self.old/"bad.wav").write_text("corrupt")
        (self.new/"close.wav").write_text(".95")
        self.assertEqual(self.cli("import")["imported"], 0)
        self.assertEqual(self.info["counts"], {"incomplete": 2})
        self.assertEqual(self.info["usable_references"], 1)

    def test_bootstrap_requires_explicit_flag_and_unique_bytes(self):
        self.opts["paths"]["existing_voices"] = None
        (self.new/"copy.wav").write_text(".2")
        self.cli("index", "--side", "new")
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            self.cli("import")
        self.assertEqual(self.cli("import", "--bootstrap")["imported"], 1)
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            self.cli("import", "--bootstrap")

    def test_managed_bank_can_be_the_only_snapshot(self):
        self.opts["paths"]["existing_voices"] = None
        self.cli("import", "--bootstrap")
        self.fingerprint.side_effect = AssertionError("unexpected model access")
        self.assertEqual(self.cli("compare")["counts"], {"exact": 1})

    def test_interruption_before_publish_and_recovery(self):
        with patch("voice_bank.store.recover", side_effect=OSError("simulated")):
            with self.assertRaises(OSError):
                self.cli("import")
        with self.assertRaisesRegex(ValueError, "recover"):
            self.cli("import")
        self.assertEqual(self.cli("recover")["recovered"], 1)
        self.assertEqual(self.cli("import")["imported"], 0)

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

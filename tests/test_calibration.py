"""No audio or weights required. Small deterministic embedding fixtures."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pipeline.src.shared.common import sha256, store_json, write_jsonl
from pipeline.src.stages import s10_label_calibration as labels
from pipeline.src.stages.s10_calibrate_threshold import PROTOCOL_ID, load_report
from pipeline.src.stages.s10_trial import negative_pairs


class Calibration(unittest.TestCase):
    def test_bounded_pair_generation(self):
        records = [dict(audio_id=str(i), speaker_id=i) for i in range(10000)]
        pairs = negative_pairs(records, set(range(10000)), 20)
        self.assertEqual(len(set(pairs)), 20)
        self.assertTrue(all(a != b for a, b in pairs))

    def test_missing_or_duplicate_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            head = "audio_id,speaker_id,verification_source\n"
            for body in ("a,user,\n", "a,person,manual\na,other,manual\n", "a,unknown,manual\n"):
                path.write_text(head + body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    labels.load_labels(path)

    def test_verified_calibration_uses_disjoint_identities_and_detects_edits(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            stage, target = root / "s10_consistency", root / "calibration"
            (stage / "embeddings").mkdir(parents=True)
            model_hash = "a" * 64
            store_json(
                stage / "run_config.json",
                dict(model_sha256=model_hash, protocol_id=PROTOCOL_ID, diagnostic=False),
            )
            rows = []
            csv_file = root / "labels.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["audio_id", "speaker_id", "verification_source"])
                for speaker in range(10):
                    for clip in range(20):
                        aid = f"audio_{speaker}_{clip}"
                        writer.writerow([aid, f"verified_{speaker}", "fixture"])
                        name = hashlib.sha256(aid.encode()).hexdigest()[:24] + "_windows.npy"
                        path = stage / "embeddings" / name
                        vector = np.zeros((1, 256))
                        vector[0, speaker] = 1.0
                        vector[0, -1] = 0.25
                        np.save(path, vector)
                        rows.append(
                            dict(
                                audio_id=aid,
                                language="en",
                                dataset="Pilot",
                                speaker_id="ignored",
                                s10_window_count=1,
                                s10_embedding_extracted=True,
                                s10_window_embeddings_sha256=sha256(path),
                            )
                        )
            write_jsonl(stage / "results.jsonl", rows)
            result = labels.calibrate(stage, csv_file, target, 10000)
            self.assertEqual(len(result["calibration_speakers"]), 8)
            self.assertTrue(set(result["calibration_speakers"]).isdisjoint(result["validation_speakers"]))
            self.assertEqual(
                result["validation"],
                dict(
                    negative_pairs=400,
                    false_accepts=0,
                    empirical_far=0.0,
                    positive_pairs=380,
                    false_rejects=0,
                    empirical_frr=0.0,
                ),
            )
            saved = target / "calibration_report.json"
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), result)
            self.assertEqual(load_report(saved, model_hash)["threshold"], result["threshold"])
            (target / "calibration_pairs.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "已变化"):
                load_report(saved, model_hash)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "摘要不符"):
                labels.calibrate(stage, csv_file, root / "retest", 10000)

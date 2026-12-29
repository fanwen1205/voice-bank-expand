"""Exercise a real loopback dashboard with no historical files or speech data."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from dashboard import server, snapshot
from pipeline.src.shared.common import sha256, store_json, write_jsonl


def sample(work, folder="english", code="en", name="NewSet", run="run01"):
    dest = work / folder / name / run
    store_json(
        dest / "pipeline_config.json",
        dict(
            schema_version=2,
            language=code,
            models={"asr": "path-must-not-leak"},
            manifest=dict(total=89, language=code),
        ),
    )
    store_json(
        dest / "pipeline_status.json",
        dict(
            current_stage="s11_gate",
            status="complete",
            updated_at="2026-01-02T11:15:00+00:00",
            stages={
                "s1": dict(total=89, passed=82, errors=1, files={"unlisted-path": "secret-value"}),
                "s7": dict(total=10, skipped=10, forwarded=10, passed=None),
                "ref": dict(total=3, passed=2),
                "s11_gate": dict(voices=2, passed=1, pending=0),
            },
        ),
    )
    return dest


class Dashboard(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "work"
        for context in (
            patch.object(snapshot, "ROOT", self.root),
            patch.dict(os.environ, {"VOICE_BANK_LEGACY_DASHBOARD": "0"}),
            patch.dict(server.CACHE, {}, clear=True),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_runtime_rules_and_optional_local_targets(self):
        rules = snapshot.rules()
        stages = snapshot.pipeline_rules(rules)
        self.assertEqual(
            [s["id"] for s in stages], [f"s{i}" for i in range(1, 11)] + ["reference", "s11", "s12"]
        )
        self.assertIn("75 ms", rules["reference"])
        self.assertNotIn("### REF", rules[10])
        self.assertIn("MiniMax", rules[11])
        self.assertTrue(
            all(
                not entry["groups"] and entry["progress"] is None
                for entry in snapshot.voice_quotas().values()
            )
        )
        local = dict(
            code="T", name="Group", male=dict(existing=1, target=4), female=dict(existing=5, target=3)
        )
        store_json(self.work / "voice_targets.json", dict(languages={"en": [local]}))
        quotas = snapshot.voice_quotas()
        self.assertEqual(
            (quotas["en"]["target"], quotas["en"]["covered"], quotas["en"]["remaining"]), (7, 4, 3)
        )
        self.assertFalse(quotas["ja"]["groups"])
        self.assertEqual(snapshot.snapshot()["languages"], [])

    def test_summary_counts_follow_the_local_ledgers(self):
        run = Path("screening_runs") / "sample"
        folder = self.work / run
        stage = folder / "s10_consistency"
        parent = folder.parent / "voice-selection/s10_consistency/verification.json"
        store_json(parent, dict(checks="ok"))
        ledger = stage / "passed.jsonl"
        comparisons = stage / "prior-comparisons.json"
        rules = snapshot.rules()
        for groups, clips, prior in [(1, 3, 4), (3, 7, 5)]:
            write_jsonl(ledger, [dict(audio_id=str(i)) for i in range(clips)])
            store_json(comparisons, {str(i): dict(count=prior, hits=[]) for i in range(groups)})
            data = dict(
                mode="verified_subset",
                checks="ok",
                parent_sha256=sha256(parent),
                sha256=sha256(ledger),
                files={comparisons.name: sha256(comparisons)},
                verified_groups=groups,
                feasible=groups,
                passed=clips,
                prior_voices=prior,
                prior_comparisons=groups * prior,
                ge58=groups,
                ge60=groups,
                checked_at="now",
            )
            store_json(stage / "verification.json", data)
            result = snapshot._castbox_whole(rules, run, folder)
            self.assertEqual(result["stages"][0]["passed"], clips)
            self.assertIn(f"{groups} 组共 {clips} 段", result["stages"][0]["chips"])
            self.assertIn(f"{groups * prior} 次声纹比较", result["stages"][0]["chips"])
            store_json(stage / "verification.json", dict(data, prior_comparisons=groups * prior + 1))
            self.assertIsNone(snapshot._castbox_whole(rules, run, folder))
            store_json(stage / "verification.json", dict(data, passed=clips + 1))
            self.assertIsNone(snapshot._castbox_whole(rules, run, folder))

    def test_batch_progress_uses_local_manifest_totals(self):
        folder = self.work / "run"
        manifest = dict(
            state="complete",
            source_sha256=snapshot.CASTBOX_EXTRA_PIN,
            total=12,
            total_batches=3,
            source_files=4,
        )
        progress = dict(
            s00=manifest,
            source_sha256=manifest["source_sha256"],
            total_batches=3,
            checked_at="now",
            stages=[dict(stage=f"S{i:02}", batches=1, total=4, passed=4) for i in range(1, 9)],
        )
        store_json(folder / "screening-status.json", progress)
        rules = snapshot.rules()
        batch = snapshot._castbox_live("sample", Path("run"), folder, manifest, rules)
        self.assertEqual(batch["castbox_progress"]["input_segments"], 12)
        self.assertEqual(batch["castbox_progress"]["batches"], 3)
        store_json(folder / "screening-status.json", dict(progress, total_batches=4))
        self.assertIsNone(snapshot._castbox_live("sample", Path("run"), folder, manifest, rules))

    def test_empty_and_masked(self):
        self.assertEqual(snapshot.snapshot()["languages"], [])
        sample(self.work)
        sample(self.work, folder="japanese", code="ja", name="新データ")
        broken = sample(self.work, name="Broken")
        (broken / "pipeline_status.json").write_text("{", encoding="utf-8")
        sample(self.work, name="NewSet", run="archive/bak")
        data = server.get_snapshot()
        self.assertEqual(data["skipped_batches"], 1)
        self.assertEqual([x["code"] for x in data["languages"]], ["en", "ja"])
        en = data["languages"][0]["datasets"]
        self.assertEqual(len(en), 1)
        self.assertEqual(en[0]["stages"][1]["skipped"], 10)
        for marker in ("unlisted-path", "secret-value", "path-must-not-leak", "voices_evaluated"):
            self.assertNotIn(marker, json.dumps(data))

    def test_static_and_loopback(self):
        sample(self.work)
        web = self.root / "static"
        snapshot.export(web)
        self.assertIn('data-source="dashboard-data.json"', (web / "index.html").read_text(encoding="utf-8"))
        self.assertTrue(json.loads((web / "dashboard-data.json").read_text(encoding="utf-8"))["portable"])
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                base = "http://127.0.0.1:" + str(http.server_port)
                opener = build_opener(ProxyHandler({}))
                with opener.open(base, timeout=5) as page:
                    self.assertIn('data-source="/api/snapshot"', page.read().decode())
                for asset in ("portable.js", "portable.css"):
                    with opener.open(base + "/" + asset, timeout=5) as response:
                        self.assertEqual(response.read(), (web / asset).read_bytes())
                with opener.open(base + "/api/snapshot", timeout=5) as response:
                    self.assertTrue(json.load(response)["portable"])
                with self.assertRaises(HTTPError) as error:
                    opener.open(base + "/api/audio/libritts-clean-100/sample", timeout=5)
                self.assertEqual(error.exception.code, 404)
            finally:
                http.shutdown()
                thread.join(timeout=5)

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
from pipeline.src.shared.common import store_json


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

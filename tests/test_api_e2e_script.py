"""Cleanup failure injection for the opt-in script; never loads real models."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_api_e2e import cleanup_owned


class LiveCheckCleanupTests(unittest.TestCase):
    def test_independent_failures_do_not_skip_other_resources(self):
        for failed in ("worker", "thread", "socket", None):
            with self.subTest(failed=failed):
                worker = Mock()
                worker.ready = False
                worker.cleanup_uncertain = False
                app = SimpleNamespace(
                    state=SimpleNamespace(pipeline=SimpleNamespace(worker=worker))
                )
                thread, stream, server = Mock(), Mock(), Mock()
                thread.is_alive.return_value = False
                operations = {"worker": worker.close, "thread": thread.join, "socket": stream.close}
                if failed in operations:
                    operations[failed].side_effect = OSError("synthetic failure")
                report = cleanup_owned(server, thread, app, stream)
                worker.close.assert_called_once()
                thread.join.assert_called_once()
                stream.close.assert_called_once()
                self.assertTrue(server.should_exit)
                self.assertEqual(report["cleanup_complete"], failed is None)
                self.assertNotIn("synthetic failure", str(report))

    def test_live_process_or_thread_is_not_reported_as_clean_exit(self):
        worker, thread = Mock(), Mock()
        worker.ready = True
        worker.cleanup_uncertain = False
        thread.is_alive.return_value = True
        app = SimpleNamespace(state=SimpleNamespace(pipeline=SimpleNamespace(worker=worker)))
        report = cleanup_owned(None, thread, app, None)
        self.assertFalse(report["cleanup_complete"])
        self.assertFalse(report["worker_stopped"])
        self.assertFalse(report["api_stopped"])

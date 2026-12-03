"""Boundary regressions without downloading the optional ASR/OCR runtimes.

Load the production methods with postponed annotations; fake only external
services. Run with python -m unittest discover -s tests.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock
import sqlite3
import threading

ROOT = Path(__file__).resolve().parents[1]

def load(path, names, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(ast.Module(body=ast.parse("from __future__ import annotations").body + nodes, type_ignores=[]), path, "exec"), namespace)

class IncompleteAudioError(RuntimeError):
    pass
class NoAudioStreamError(RuntimeError):
    pass

class MediaRetries(TestCase):
    def setUp(self):
        ns = dict(IncompleteAudioError=IncompleteAudioError, NoAudioStreamError=NoAudioStreamError)
        load("src/pipeline/lecture_runner.py", ["LectureRunner"], ns)
        self.runner = ns["LectureRunner"].__new__(ns["LectureRunner"])
        self.runner._db = Mock()
        self.runner._client = Mock()
        self.runner._reporter = Mock()
        self.runner._scheduler = Mock()
        self.runner._transcriber = Mock()
        self.downloader = self.runner._scheduler.audio_downloader
        self.downloader.get.return_value = SimpleNamespace(path="audio", process=Mock(), stderr_chunks=[])

    def test_fresh_download_recovers_and_only_saves_complete_text(self):
        self.runner._transcriber.transcribe_tail.side_effect = [IncompleteAudioError("20% received"), ("complete text", [])]
        self.assertEqual(self.runner._transcribe_audio(None, "38883", "720192"), ("complete text", []))
        self.assertEqual(self.downloader.schedule.call_count, 2)
        self.downloader.release.assert_called_once_with("720192")
        self.runner._db.update_transcript.assert_called_once_with("720192", "complete text")
        self.runner._db.update_error.assert_not_called()

    def test_persistent_partial_download_stays_pending_without_partial_text(self):
        self.runner._transcriber.transcribe_tail.side_effect = IncompleteAudioError("20% received")
        self.assertEqual(self.runner._transcribe_audio(None, "38883", "720192"), (None, None))
        self.assertEqual(self.downloader.release.call_count, 2)
        self.runner._db.update_error.assert_called_once_with("720192", "media_pending", "20% received")
        self.runner._db.update_transcript.assert_not_called()
        self.runner._db.mark_processed.assert_not_called()

    def test_download_start_timeout_releases_pending_slot_and_retries(self):
        self.downloader.get.side_effect = TimeoutError("download did not start")
        self.assertEqual(self.runner._transcribe_audio(None, "c", "s"), (None, None))
        self.assertEqual(self.downloader.schedule.call_count, 2)
        self.assertEqual(self.downloader.release.call_count, 2)
        self.assertEqual(self.runner._db.update_error.call_args.args[1], "media_pending")

    def test_unexpected_asr_failure_remains_a_hard_error(self):
        self.runner._transcriber.transcribe_tail.side_effect = RuntimeError("model broken")
        with self.assertRaisesRegex(RuntimeError, "model broken"):
            self.runner._transcribe_audio(None, "c", "s")
        self.runner._db.update_error.assert_called_once_with("s", "transcribe", "model broken")
        self.runner._db.update_transcript.assert_not_called()

    def test_absent_recording_is_not_marked_processed(self):
        self.downloader.get.return_value = None
        self.runner._transcribe_audio(None, "c", "s")
        self.runner._db.update_error.assert_called_once_with("s", "no_video", "no playable video URL")
        self.runner._db.mark_processed.assert_not_called()

    def test_pending_media_does_not_fail_run_but_real_errors_do(self):
        ns = dict(_check_session=Mock(), LectureRunner=Mock(return_value=Mock(run=Mock(return_value=None))))
        load("main.py", ["_drive_lectures"], ns)
        db = Mock()
        for stage, expected in [("media_pending", False), ("no_video", False), ("transcribe", True), ("summarize", True)]:
            db.get_lecture.return_value = {"processed_at": None, "error_stage": stage}
            failures = []
            ns["_drive_lectures"](Mock(), db, Mock(), Mock(), Mock(), Mock(), [("c", "title", {"sub_id": "s"})], [], failures)
            self.assertEqual(bool(failures), expected, stage)

    def test_pending_recording_is_retried_even_after_many_attempts(self):
        ns = {}
        load("src/data/database.py", ["Database"], ns)
        db = ns["Database"].__new__(ns["Database"])
        db.conn = sqlite3.connect(":memory:")
        db.conn.row_factory = sqlite3.Row
        db._lock = threading.RLock()
        db.conn.execute("CREATE TABLE lectures (sub_id TEXT,course_id TEXT,processed_at TEXT,error_stage TEXT,error_count INTEGER)")
        db.conn.executemany("INSERT INTO lectures VALUES (?,?,?,?,?)", [("pending", "c", None, "media_pending", 10), ("broken", "c", None, "transcribe", 10), ("done", "c", "date", "media_pending", 10)])
        self.assertEqual([r["sub_id"] for r in db.get_unprocessed_lectures("c")], ["pending"])
        db.conn.close()

if __name__ == "__main__":
    main()

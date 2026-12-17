import unittest
from unittest.mock import MagicMock, patch

from src.data.database import Database
from src.pipeline import primary_semester as semester


def lecture(sid, day, playable=True, period="第4-5节"):
    return dict(sub_id=sid, date=day, sub_title=day + period, has_playback=playable)


class SemesterTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.addCleanup(self.db.conn.close)
        self.db.upsert_course("7", "测试课程", "教师")
        self.db.insert_lecture("1", "7", "2026-09-10第4-5节", "2026-09-11")
        self.db.update_summary("1", "旧笔记", "model")
        self.db.mark_emailed("1")
        self.original_time = self.db.get_lecture("1")["emailed_at"]
        self.cutoff = "2026-12-17"
        self.live = [lecture(2, "2026-09-10"), lecture(3, "2026-10-01", False),
                     lecture(4, self.cutoff), lecture(5, "2026-12-18")]

    def rows(self):
        return semester.plan(self.db.conn, "7", self.live, self.cutoff)

    def test_select(self):
        self.assertEqual(semester.parse_selector("semester1:2026-12-17:7,8,7:send"),
                         (self.cutoff, ["7", "8"], "send"))
        for bad in ("audio2:1", "semester1:2026-02-31:7:send", "semester1:2026-12-17:7:all"):
            with self.assertRaises(ValueError):
                semester.parse_selector(bad)

    def test_dedup_and_cutoff(self):
        self.live.append(lecture(6, self.cutoff, period="第1-2节"))
        self.assertEqual([r["sub_id"] for r in self.rows()], ["1", "3", "6", "4"])
        self.live = []
        self.assertEqual(self.rows()[0]["date"], "2026-09-10")

    def test_incomplete_or_failed_mail(self):
        mail = MagicMock()
        self.assertFalse(semester.deliver(self.db, mail, "course", self.rows(), self.cutoff))
        mail.send_markdown.assert_not_called()
        self.db.insert_lecture("4", "7", "2026-12-17第4-5节", self.cutoff)
        self.db.update_summary("4", "新笔记", "model")
        mail.send_markdown.return_value = False
        self.assertFalse(semester.deliver(self.db, mail, "course", self.rows(), self.cutoff))
        self.assertIsNone(self.db.get_lecture("4")["emailed_at"])

    def test_slides_do_not_mark_audio_done(self):
        self.db.insert_lecture("4", "7", "2026-12-17第4-5节", self.cutoff)
        self.db.update_error("4", "no_video", "pending")
        mail, model = MagicMock(), MagicMock()
        model.summarize.return_value = ("笔记正文", "model")
        pages = [dict(page_num=n, text=str(n) * 400, created_sec=n) for n in range(10)]
        with patch.object(self.db, "get_done_ppt_pages", return_value=pages):
            self.assertTrue(semester.deliver(self.db, mail, "course", self.rows(), self.cutoff, model))
        self.assertIn("课件整理", mail.send_markdown.call_args.args[1])
        row = self.db.get_lecture("4")
        for field in ("emailed_at", "summary", "processed_at"):
            self.assertIsNone(row[field])

    @patch.object(semester, "Summarizer")
    @patch.object(semester, "Transcriber")
    @patch.object(semester, "Scheduler")
    @patch.object(semester, "Emailer")
    def test_backfill_and_mail(self, email, scheduler, asr, model):
        def drive(client, db, sched, transcriber, summarizer, reporter, queue, items):
            self.assertEqual([r["sub_id"] for _, _, r in queue], ["4"])
            db.update_summary("4", "新笔记", "model")

        plans = [("7", {"title": "课程", "teacher": "教师"}, self.rows())]
        semester.export(None, self.db, drive, plans, self.cutoff)
        _, md, count, gaps = email.return_value.send_markdown.call_args.args
        self.assertEqual((count, gaps), (2, 0))
        self.assertLess(md.index("旧笔记"), md.index("新笔记"))
        self.assertNotIn("2026-10-01", md)
        self.assertEqual(self.db.get_lecture("1")["emailed_at"], self.original_time)
        self.assertTrue(self.db.get_lecture("4")["emailed_at"])
        semester.export(None, self.db, None, [("7", plans[0][1], self.rows())], self.cutoff)
        scheduler.assert_called_once()

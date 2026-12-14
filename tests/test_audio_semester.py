"""Account-two integration tests. No credentials, network or live mail needed."""
import contextlib
import io
import json
import os
from email import message_from_string, policy
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import main
from scripts import provider_env
from src.api.emailer import Emailer
from src.data.semester_cache import SemesterCache
from src.pipeline import audio_semester as audio
from src.runtime import config


class AccountRouting(TestCase):
    def test_target_must_match_allowlist_regardless_of_order(self):
        import hashlib
        key = hashlib.sha256(b"102").hexdigest()[:16]
        for scope in ("all", "2026-09-01+2026-09-03"):
            selector = f"audio2:{key}:{scope}"
            self.assertEqual(audio.select_course(selector, "101,103,102"), "102")
            with self.assertRaises(ValueError):
                audio.select_course(selector, "101,103")

    def test_selector(self):
        ids = "101, 102，103\n104"
        self.assertEqual(audio.select_course("audio2:2:repair", ids), "102")
        for mode in ("probe", "left", "excerpt:2026-09-01+2026-09-02"):
            selector = f"audio2:2:{mode}"
            self.assertEqual(audio.select_course(selector, ids), "102")
            self.assertEqual(audio.POSITION.fullmatch(selector)[2], mode)
        for i in range(1, 5):
            self.assertEqual(audio.select_course(f"audio2:{i}", ids), str(100 + i))
        for selector, raw in [("audio2:0", ids), ("audio2:5", ids), ("audio2:2", ""),
                              ("audio2:1", "1,1"), ("audio2:1", "1,abc"), ("audio2:-1", ids)]:
            with self.assertRaises(ValueError):
                audio.select_course(selector, raw)

    def test_no_secret_crossover(self):
        secrets = {"UIS_TOTP_SECRET": "first-factor", "UIS_LOGIN_PASSWORD": "first",
                   "STUID_2": "user2", "UISPSW_2": "second", "UIS_TOTP_SECRET_2": "other",
                   "AUDIO_ONLY_COURSE_IDS_2": "10,20", "DASHSCOPE_API_KEY": "shared"}
        for request in ["audio2:1", "123"]:
            with patch.object(os, "environ", {"GITHUB_WORKFLOW": "Single Run", "COURSE_IDS": request,
                                              "SECRETS_CONTEXT": json.dumps(secrets)}):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    provider_env.main()
                exported = output.getvalue()
                self.assertIn("DASHSCOPE_API_KEY=shared", exported)
                self.assertEqual("UISPSW_2=second" in exported, request == "audio2:1")
                self.assertEqual("UIS_TOTP_SECRET=first-factor" in exported, request == "123")
                self.assertEqual("UIS_TOTP_SECRET_2=other" in exported, request == "audio2:1")

    def test_missing_credentials_never_fall_back(self):
        env = dict(os.environ, StuId="first", UISPsw="first", UIS_LOGIN_PASSWORD="override",
                   UIS_TOTP_SECRET="first", COURSE_IDS="audio2:1", STUID_2="", UISPSW_2="",
                   UIS_TOTP_SECRET_2="")
        subprocess.run([sys.executable, "-c", "from src.runtime import config as c; "
                        "assert c.AUDIO_ONLY_2 and not (c.STUDENT_ID or c.PASSWORD or c.TOTP_SECRET)"],
                       env=env, check=True)

    def test_main_skips_primary_database_and_catalog(self):
        with patch.object(config, "AUDIO_ONLY_2", True), patch.object(main, "Database") as db, \
                patch.object(audio, "run_audio_semester") as export:
            main.run()
            export.assert_called_once()
            db.assert_not_called()

    def test_four_separate_dispatches(self):
        env = {"GITHUB_WORKFLOW": "Single Run", "AUDIO_ONLY_COURSE_IDS_2": "11,22,33,44"}
        with (patch.object(os, "environ", env),
              patch.multiple(config, AUDIO_ONLY_2=True, STUDENT_ID="user2", PASSWORD="pw",
                             SMTP_PASSWORD="app", SMTP_EMAIL="a@example.org",
                             RECEIVER_EMAIL="b@example.org"),
              patch.object(main, "login_with_retry"), patch.object(main, "_check_session"),
              patch.object(audio, "ICourseClient") as client,
              patch.object(audio, "SemesterCache") as caches,
              patch.object(audio, "AudioDownloader"), patch.object(audio, "Transcriber") as asr,
              patch.object(audio, "Summarizer") as ai, patch.object(audio, "Emailer") as email):
            caches.side_effect = lambda *args: Mock(notes={}, sent=None)
            client.return_value.get_course_detail.side_effect = lambda cid: {
                "title": "课" + cid, "lectures": [lecture(1), lecture(2)]}
            asr.return_value.transcribe_tail.return_value = ("录音", [])
            asr.return_value.duration_seconds = 60
            ai.return_value.summarize.side_effect = lambda title, _: (title + "笔记", "model")
            for i in range(1, 5):
                with patch.object(config, "RUN_SELECTOR", f"audio2:{i}"):
                    main.run()
                title, body, count, missing = email.return_value.send_markdown.call_args.args
                self.assertEqual((title, count, missing), (f"课{i * 11}", 2, 0))
                self.assertEqual(body.count(title + "笔记"), 2)
                caches.assert_called_with("user2", str(i * 11), "app")
            self.assertEqual(email.return_value.send_markdown.call_count, 4)


def lecture(n, playable=True):
    return {"sub_id": n, "date": f"2026-09-{n:02d}", "sub_title": f"课次{n}",
            "has_playback": playable}


class SemesterExport(TestCase):
    def setUp(self):
        self.client = Mock(spec=["get_course_detail"])
        self.rows = [lecture(n) for n in range(16, 0, -1)]
        self.client.get_course_detail.return_value = {"title": "中文课程", "lectures": self.rows}
        self.cache = Mock(notes={}, sent=None)
        self.asr = Mock()
        self.asr.duration_seconds = 60
        self.asr.transcribe_tail.return_value = ("这是录音", [])
        self.model = Mock()
        self.model.summarize.return_value = ("### 知识点\n课堂内容", "model")
        self.mail = Mock()
        self.mail.send_markdown.return_value = True
        self.downloader = Mock()

    def export(self, repair=False, scope=None):
        audio.export_course(self.client, "102", self.cache, self.downloader, self.asr,
                            self.model, self.mail, Mock(), repair=repair, scope=scope)

    def test_only_two_requested_dates_are_transcribed(self):
        self.cache.notes = {"2": "历史笔记"}
        self.export(scope="2026-09-01+2026-09-03")
        self.assertEqual([call.args[2] for call in self.downloader.schedule.call_args_list], ["1", "3"])
        _, body, count, gaps = self.mail.send_markdown.call_args.args
        self.assertIn("历史笔记", body)
        self.assertNotIn("09-04", body)
        self.assertEqual((count, gaps), (3, 0))

    def test_extract_two_lectures_offline_and_merge_without_other_dates(self):
        self.cache.notes = {"2": "已有笔记"}
        segs = [{"start_ms": i * 30000, "text": f"第{i}节的关键问题是如何理解这一概念的含义和特点"}
                for i in range(160)]
        self.asr.transcribe_tail.return_value = ("完整录音", segs)
        self.export(scope="excerpt:2026-09-01+2026-09-03")
        self.model.summarize.assert_not_called()
        self.assertEqual(self.asr.transcribe_tail.call_count, 2)
        _, body, count, gaps = self.mail.send_markdown.call_args.args
        self.assertEqual((count, gaps), (3, 0))
        self.assertEqual(body.count("录音重点摘编"), 2)
        self.assertIn("已有笔记", body)
        self.assertNotIn("09-04", body)

    def test_left_channel_repair_does_not_resubmit_good_notes(self):
        self.rows[:] = [lecture(1), lecture(2), lecture(3)]
        self.cache.notes = {"1": "旧" * 60, "2": "短"}
        self.model.summarize.return_value = ("恢复的讲义" * 80, "model")
        self.export(repair=True, scope="left")
        self.assertEqual([c.args[2] for c in self.downloader.schedule.call_args_list], ["2", "3"])
        self.assertEqual(self.mail.send_markdown.call_args.args[2:], (3, 0))
        self.assertEqual(self.cache.notes["1"], "旧" * 60)

    def test_channel_filter_only_when_requested(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(audio.AudioDownloader(d).filter_args, [])
            self.assertEqual(audio.AudioDownloader(d, left_only=True).filter_args,
                             ["-af", "pan=mono|c0=c0"])

    def test_full_retry_revisits_cached_notes_and_tries_another_camera(self):
        self.rows[:] = [lecture(1), lecture(2)]
        self.cache.notes = {"1": "旧" * 60, "2": "短"}
        self.client = Mock()
        self.client.get_course_detail.return_value = {"title": "课程", "lectures": self.rows}
        self.client.get_sub_info.return_value = {"video_list": {
            "a": {"preview_url": "a.mp4"}, "b": {"preview_url": "b.mp4"}}}
        self.client.get_stream_params.return_value = ("stream", "headers")
        self.asr.transcribe_tail.return_value = ("", [])
        self.asr.transcribe_url.side_effect = [("新录音" * 200, []), ("", [])]
        self.model.summarize.return_value = ("新笔记" * 50, "model")
        self.export(repair=True, scope="all")
        self.assertEqual(self.asr.transcribe_tail.call_count, 2)
        self.assertEqual(self.cache.notes["2"], "短")
        self.assertEqual(self.mail.send_markdown.call_args.args[2:], (1, 1))
        self.assertNotIn("短", self.mail.send_markdown.call_args.args[1])

    def test_failed_full_retry_preserves_cache_and_sends_nothing(self):
        self.rows[:] = [lecture(1)]
        self.cache.notes = {"1": "短"}
        self.model.summarize.return_value = ("太短", "model")
        with self.assertRaises(RuntimeError):
            self.export(repair=True, scope="all")
        self.assertEqual(self.cache.notes, {"1": "短"})
        self.mail.send_markdown.assert_not_called()

    def test_sparse_audio_and_silence_markers_do_not_spend_quota(self):
        self.asr.duration_seconds = 9729
        self.asr.transcribe_tail.return_value = ("啊" + "[注意：从 5 分钟处起未检测到语音。]" * 30, [])
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            self.export(repair=True)
        self.model.summarize.assert_not_called()
        self.mail.send_markdown.assert_not_called()

    def test_repair_short_notes_without_losing_good_notes(self):
        self.rows[:] = [lecture(1), lecture(2)]
        self.cache.notes = {"1": "完整" * 300, "2": "很短"}
        self.export()
        self.asr.transcribe_tail.assert_not_called()
        self.asr.duration_seconds = 9000
        self.export(repair=True)
        self.assertEqual(self.cache.notes["2"], "很短")
        self.mail.send_markdown.assert_called_once()
        self.asr.transcribe_tail.return_value = ("语音内容" * 500, [])
        self.model.summarize.return_value = ("改进" * 100, "model")
        self.export(repair=True)
        self.assertEqual(self.cache.notes, {"1": "完整" * 300, "2": "改进" * 100})
        self.assertEqual(self.mail.send_markdown.call_count, 2)
        self.model.summarize.assert_called_once()

    def test_api_diagnostics_only_emit_categories(self):
        from src.ai.summarizer import api_failure_category
        self.assertEqual(api_failure_category(Exception("insufficient_quota: private")), "quota")
        self.assertEqual(api_failure_category(Exception("private")), "unclassified")

    def test_semester_order_dedup_no_ppt_and_no_resend(self):
        self.rows.append(lecture(4))
        self.export()
        self.export()
        self.mail.send_markdown.assert_called_once()
        title, text, count, missing = self.mail.send_markdown.call_args.args
        self.assertEqual((title, count, missing), ("中文课程", 16, 0))
        self.assertLess(text.index("09-02"), text.index("09-11"))
        self.assertEqual(text.count('id="lecture-'), 16)
        self.assertEqual(self.asr.transcribe_tail.call_count, 16)
        self.assertEqual(self.model.summarize.call_count, 16)
        self.model.summarize.assert_called_with("中文课程", "这是录音")
        self.assertEqual(self.downloader.release.call_count, 16)

    def test_partial_and_later_completion(self):
        self.rows[:] = [lecture(1), lecture(2, False)]
        self.export()
        self.assertIn("待补清单", self.mail.send_markdown.call_args.args[1])
        self.rows[1]["has_playback"] = True
        self.export()
        self.assertEqual(self.model.summarize.call_count, 2)
        self.assertEqual(self.mail.send_markdown.call_args.args[2:], (2, 0))

    def test_timeout_then_recovery(self):
        self.rows[:] = [lecture(1)]
        self.asr.transcribe_tail.side_effect = [TimeoutError(), ("完整内容", [])]
        self.export()
        self.model.summarize.assert_called_once_with("中文课程", "完整内容")
        self.assertEqual(self.downloader.release.call_count, 2)

    def test_no_audio_no_success_or_empty_mail(self):
        self.downloader.get.return_value = None
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            self.export()
        self.model.summarize.assert_not_called()
        self.mail.send_markdown.assert_not_called()
        self.assertFalse(self.cache.notes)

    def test_send_failure_reuses_notes(self):
        self.mail.send_markdown.side_effect = [False, True]
        with self.assertRaisesRegex(RuntimeError, "SMTP"):
            self.export()
        self.assertIsNone(self.cache.sent)
        self.export()
        self.assertEqual(self.model.summarize.call_count, 16)
        self.assertEqual(self.mail.send_markdown.call_count, 2)

    @patch("src.api.emailer.smtplib.SMTP_SSL")
    def test_actual_mime_structure(self, smtp):
        self.mail = Emailer()
        self.mail.sender, self.mail.receiver = "a@example.org", "b@example.org"
        self.export()
        send = smtp.return_value.__enter__.return_value.sendmail
        sender, recipient, raw = send.call_args.args
        msg = message_from_string(raw, policy=policy.default)
        self.assertEqual(recipient, "b@example.org")
        attachment, = msg.iter_attachments()
        self.assertEqual(attachment.get_filename(), "中文课程.md")
        self.assertEqual(attachment.get_content_type(), "text/markdown")
        self.assertEqual(attachment.get_content().count("课堂内容"), 16)
        self.assertNotIn("课堂内容", msg.get_body().get_content())
        self.assertNotIn("这是录音", attachment.get_content())

    @patch("src.api.emailer.smtplib.SMTP_SSL")
    def test_original_email_stays_inline(self, smtp):
        mail = Emailer()
        mail.sender, mail.receiver = "a@example.org", "b@example.org"
        self.assertTrue(mail.send([dict(course_title="第一课程", date="2026-09-01",
                                        sub_title="第一讲", summary="原始内容")]))
        raw = smtp.return_value.__enter__.return_value.sendmail.call_args.args[2]
        msg = message_from_string(raw, policy=policy.default)
        self.assertIn("原始内容", msg.get_body(preferencelist=("plain",)).get_content())
        self.assertFalse(list(msg.iter_attachments()))


class CacheTest(TestCase):
    def test_round_trip_across_runners_and_isolation(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            def git(*args):
                subprocess.run(["git", "-c", "init.defaultBranch=main", *args],
                               cwd=tmp, check=True, stdout=subprocess.DEVNULL)
            git("init", "--bare", "origin.git")
            for runner in ("one", "two"):
                git("init", runner)
                git("-C", runner, "remote", "add", "origin", str(Path(tmp, "origin.git")))
            cache = SemesterCache("user", "123", "test-key", cwd=Path(tmp, "one"))
            cache.load()
            cache.notes["7"] = "sensitive plaintext"
            cache.save()
            cache.sent = "sent"
            cache.save()
            loaded = SemesterCache("user", "123", "test-key", cwd=Path(tmp, "two"))
            loaded.load()
            self.assertEqual(cache.notes, loaded.notes)
            self.assertEqual(loaded.sent, "sent")
            self.assertNotIn(b"sensitive plaintext", loaded._git("show", "FETCH_HEAD:notes.enc"))
            loaded.notes["8"] = "more"
            loaded.save()
            for user, course in [("other", "123"), ("user", "321")]:
                other = SemesterCache(user, course, "test-key", cwd=Path(tmp, "two"))
                other.load()
                self.assertEqual(other.notes, {})

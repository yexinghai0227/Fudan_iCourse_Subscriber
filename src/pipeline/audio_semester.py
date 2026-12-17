"""Manual account-two exports. Only the audio stream feeds the note generator."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile

from src.ai.summarizer import Summarizer
from src.ai.transcriber import NoAudioStreamError, Transcriber
from src.api.emailer import Emailer
from src.api.icourse import ICourseClient
from src.api.webvpn import AuthenticationRejected, SecondFactorError
from src.data.semester_cache import SemesterCache
from src.runtime import config
from src.runtime.scheduler import AudioDownloader


DATES = r"(?:excerpt:)?\d{4}-\d{2}-\d{2}(?:\+\d{4}-\d{2}-\d{2})*"
TARGET = re.compile(rf"audio2:([0-9a-f]{{16}}):(probe|all|left|{DATES})")
POSITION = re.compile(rf"audio2:([1-9][0-9]{{0,3}})(?::(repair|probe|left|{DATES}))?")


def select_course(selector, raw_ids):
    match = POSITION.fullmatch(selector)
    target = TARGET.fullmatch(selector)
    if not match and not target:
        raise ValueError("Use audio2:1, audio2:2, ... in Single Run")
    ids = [s.strip() for s in re.split(r"[,，\r\n]+", raw_ids.strip())]
    if not all(re.fullmatch("[0-9]+", s) for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("AUDIO_ONLY_COURSE_IDS_2 must contain distinct numeric course IDs")
    if target:
        # Resolve against the allowlist even if the user reordered it. Keep
        # literal course IDs out of the public workflow input.
        found = [s for s in ids if hashlib.sha256(s.encode()).hexdigest()[:16] == target[1]]
        if len(found) != 1:
            raise ValueError("Target course not uniquely matched in AUDIO_ONLY_COURSE_IDS_2")
        return found[0]
    index = int(match[1]) - 1
    if index >= len(ids):
        raise ValueError("Course position exceeds AUDIO_ONLY_COURSE_IDS_2 length")
    return ids[index]


def ordered_lectures(rows):
    """Keep actual sessions, preferring a playable copy for a duplicate slot."""
    slots = {}
    for row in rows:
        sid = str(row["sub_id"])
        if not sid.isascii() or not sid.isdecimal():
            raise ValueError("Invalid lecture identifier")
        title = row.get("sub_title") or ""
        key = (row["date"], title or sid)
        if key not in slots or (row["has_playback"] and not slots[key]["has_playback"]):
            slots[key] = dict(row, sub_id=sid, sub_title=title)
    def order(row):
        period = re.search(r"第\s*(\d+)", row["sub_title"])
        return row["date"], int(period[1]) if period else 0, int(row["sub_id"])
    return list({r["sub_id"]: r for r in sorted(slots.values(), key=order)}.values())


def render_markdown(title, rows, notes, gaps, *, description="课堂录音整理"):
    toc, body, missing = [], [], []
    for row in rows:
        sid = row["sub_id"]
        subtitle = " ".join(row["sub_title"].split())
        label = subtitle if row["date"] in subtitle else f"{row['date']} {subtitle}".strip()
        if sid in gaps:
            missing.append(f"- {label}（{gaps[sid]}）")
            continue
        number = len(toc) + 1
        heading = f"第 {number} 讲 · {label}"
        toc.append(f"- [{heading}](#lecture-{number})")
        body.append(f'<a id="lecture-{number}"></a>\n\n## {heading}\n\n{notes[sid].strip()}')
    parts = [f"# {title}", f"{description} · 已收录 {len(toc)} 讲", "## 目录", "\n".join(toc)]
    if missing:
        parts.extend(["## 待补清单", "\n".join(missing)])
    return "\n\n".join(parts + body) + "\n"


def sparse_speech(text, duration):
    # Silence warnings inserted by the transcriber are not recognized speech.
    speech = re.sub(r"\[注意：从 [^\]]*?未检测到语音[^\]]*\]", "", text)
    return duration >= 1800 and sum(c.isalnum() for c in speech) < 300


def transcribe(client, course, sid, downloader, asr, *, segments=None):
    """Refresh the stream on retry. Never send partial or empty text to the model."""
    for attempt in range(2):
        try:
            downloader.schedule(client, course, sid)
            handle = downloader.get(sid, timeout=120)
            if handle is None:
                if attempt:
                    return None, "未取得可用录音"
                continue
            text, timed = asr.transcribe_tail(handle.path, handle.process, handle.stderr_chunks)
            if not text.strip():
                return None, "未识别到语音"
            if sparse_speech(text, asr.duration_seconds):
                print("[Audio2] Too little speech for a long recording. Skipping AI.")
                return None, "录音中可识别的语音过少"
            if segments is not None:
                segments.extend(timed)
            return text, None
        except NoAudioStreamError:
            return None, "录播没有音轨"
        except (TimeoutError, RuntimeError):
            if attempt:
                raise
        finally:
            downloader.release(sid)


def alternate_audio(client, course, sid, asr):
    """Try a second published camera recording if the first has no usable speech."""
    videos = client.get_sub_info(course, sid).get("video_list")
    if not isinstance(videos, dict):
        return None
    urls = list(dict.fromkeys(
        v["preview_url"] for v in videos.values()
        if isinstance(v, dict) and isinstance(v.get("preview_url"), str)
        and v["preview_url"].endswith(".mp4")
    ))
    for url in urls[1:3]:
        print("[Audio2] Trying another available recording.")
        stream, headers = client.get_stream_params(client.sign_video_url(url))
        try:
            text, _ = asr.transcribe_url(stream, http_headers=headers)
        except (NoAudioStreamError, TimeoutError):
            continue
        if sum(c.isalnum() for c in text) >= 300 and not sparse_speech(text, asr.duration_seconds):
            return text
    return None


def export_course(client, course, cache, downloader, asr, model, mail, check_session,
                  *, repair=False, scope=None):
    detail = client.get_course_detail(course)
    title = " ".join((detail.get("title") or "课程").split())
    rows = ordered_lectures(detail["lectures"])
    local = bool(scope and scope.startswith("excerpt:"))
    if local:
        scope = scope.removeprefix("excerpt:")
    if scope and scope not in ("left", "all"):
        dates = set(scope.split("+"))
        if not dates.issubset({row["date"] for row in rows}):
            raise ValueError("Requested dates missing from course calendar")
        # Retain the existing semester notes, omit unrelated calendar gaps.
        rows = [r for r in rows if r["date"] in dates or r["sub_id"] in cache.notes]
    improved = 0
    gaps, errors = {}, 0
    for i, row in enumerate(rows, 1):
        sid = row["sub_id"]
        previous = cache.notes.get(sid)
        if previous and scope != "all" and not (repair and len(previous.strip()) <= 50):
            continue
        if not row["has_playback"]:
            if not previous:
                gaps[sid] = "暂无回放"
            continue
        print(f"[Audio2] Processing lecture {i}/{len(rows)}")
        check_session(client)
        try:
            timed = [] if local or scope == "left" else None
            text, reason = transcribe(client, course, sid, downloader, asr, segments=timed)
            if not text and scope == "all":
                text = alternate_audio(client, course, sid, asr)
            if not text:
                if not previous:
                    gaps[sid] = reason
                else:
                    print(f"[Audio2] Lecture {i}: no improvement, kept original.")
                continue
            if local:
                from src.ai.audio_excerpt import extract_notes
                summary = extract_notes(timed)
                print(f"[Audio2] Local extract: {len(summary)} chars")
            else:
                try:
                    summary, _ = model.summarize(title, text)
                except RuntimeError:
                    if scope != "left" or not timed:
                        raise
                    from src.ai.audio_excerpt import extract_notes
                    print("[Audio2] Model unavailable. Using local timestamped extracts.")
                    summary = extract_notes(timed)
            if not summary.strip():
                raise ValueError("Empty note")
            if (previous or scope in ("all", "left")) and len(summary.strip()) <= 50:
                print(f"[Audio2] Lecture {i}: still too short, kept original.")
                if not previous:
                    gaps[sid] = "笔记内容不足"
                continue
        except AuthenticationRejected:
            raise
        except Exception as exc:
            # Provider and ffmpeg errors can contain signed URLs or course text.
            print(f"[Audio2] Lecture {i} failed ({type(exc).__name__})")
            if not previous:
                gaps[sid] = "转写或总结失败，等待重试"
            errors += 1
            continue
        cache.notes[sid] = summary
        improved += 1
        cache.save()

    if scope in ("all", "left"):
        for row in rows:
            if len(cache.notes.get(row["sub_id"], "").strip()) <= 50:
                gaps.setdefault(row["sub_id"], "录音中可识别的语音过少")
    count = len(rows) - len(gaps)
    print(f"[Audio2] Notes: {count}/{len(rows)}, unavailable: {len(gaps)}, errors: {errors}")
    if not count:
        raise RuntimeError("No usable audio notes. No email sent. Check playback access.")
    if scope and not improved and (errors or gaps):
        raise RuntimeError(f"No requested notes improved ({errors} errors). Original notes preserved.")
    document = render_markdown(title, rows, cache.notes, gaps)
    digest = hashlib.sha256(document.encode()).hexdigest()
    if digest != cache.sent:
        if not mail.send_markdown(title, document, count, len(gaps)):
            raise RuntimeError("SMTP delivery failed. Re-run to send the cached notes.")
        cache.sent = digest
        cache.save()
        print("[Audio2] Delivery recorded.")
    else:
        print("[Audio2] Unchanged attachment already sent.")
    if errors:
        raise RuntimeError(f"{errors} lectures failed. Re-run to fill gaps.")


def run_audio_semester(login, check_session):
    if os.environ.get("GITHUB_WORKFLOW") != "Single Run":
        raise RuntimeError("Audio exports require Single Run")
    course = select_course(config.RUN_SELECTOR, os.environ.get("AUDIO_ONLY_COURSE_IDS_2", ""))
    if not config.STUDENT_ID or not config.PASSWORD:
        raise ValueError("Set STUID_2 and UISPSW_2")
    if not all((config.SMTP_EMAIL, config.SMTP_PASSWORD, config.RECEIVER_EMAIL)):
        raise ValueError("Missing existing SMTP credentials or receiver")
    cache = SemesterCache(config.STUDENT_ID, course, config.SMTP_PASSWORD)
    cache.load()
    target = TARGET.fullmatch(config.RUN_SELECTOR) or POSITION.fullmatch(config.RUN_SELECTOR)
    scope = target[2]
    repair = scope in ("repair", "all", "left")
    if scope == "repair":
        scope = None
    print(f"[Audio2] Loaded {len(cache.notes)} cached lecture(s), repair={repair}")
    model = None if scope and (scope.startswith("excerpt:") or scope == "probe") else Summarizer()
    try:
        client = ICourseClient(login())
        if scope == "probe":
            from src.pipeline.audio_probe import inspect_audio
            try:
                rows = ordered_lectures(client.get_course_detail(course)["lectures"])
                return inspect_audio(client, course, rows, check_session)
            finally:
                client.vpn.session.close()
        with tempfile.TemporaryDirectory() as directory:
            downloader = AudioDownloader(directory, max_concurrent=1,
                                         normalize_speech=repair and scope != "left",
                                         left_only=scope == "left")
            try:
                export_course(client, course, cache, downloader, Transcriber(),
                              model, Emailer(), check_session, repair=repair, scope=scope)
            finally:
                downloader.shutdown()
                client.vpn.session.close()
    except SecondFactorError:
        raise RuntimeError("Check the bound second-account UIS_TOTP_SECRET_2") from None
    except AuthenticationRejected:
        raise RuntimeError("Second account authentication refused. Check STUID_2 and UISPSW_2.") from None

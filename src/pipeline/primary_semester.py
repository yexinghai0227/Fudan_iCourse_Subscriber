"""Manual account-one semester exports using the original lecture summaries."""
import os
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from src.ai import bucketer
from src.ai.summarizer import Summarizer
from src.ai.transcriber import Transcriber
from src.api.emailer import Emailer
from src.api.icourse import ICourseClient, _extract_date_from_sub
from src.data.database import Database
from src.pipeline.audio_semester import ordered_lectures, render_markdown
from src.runtime import config
from src.runtime.reporter import Reporter
from src.runtime.scheduler import Scheduler


def parse_selector(selector):
    match = re.fullmatch(r"semester1:(\d{4}-\d{2}-\d{2}):([0-9]+(?:,[0-9]+)*):(audit|send)", selector)
    if not match:
        raise ValueError("Expected semester1:YYYY-MM-DD:course_ids:audit or :send")
    return date.fromisoformat(match[1]).isoformat(), list(dict.fromkeys(match[2].split(","))), match[3]


def plan(conn, course, live, cutoff):
    """Join by lecture ID, then collapse duplicate listings of the same slot."""
    cached = {row["sub_id"]: dict(row) for row in conn.execute(
        "SELECT sub_id, sub_title, date, summary, emailed_at, error_stage, "
        "length(trim(transcript)) AS speech FROM lectures WHERE course_id=?", (course,))}
    candidates = {sid: dict(row, has_playback=False) for sid, row in cached.items()}
    for row in live:
        sid = str(row["sub_id"])
        if sid not in candidates or row["has_playback"] or not candidates[sid]["has_playback"]:
            candidates[sid] = {**cached.get(sid, {}), **row}

    slots = {}
    for sid, row in candidates.items():
        row["sub_id"] = sid
        title = row.get("sub_title") or ""
        day = _extract_date_from_sub(title) or row["date"]
        row["date"] = date.fromisoformat(day).isoformat()
        if row["date"] > cutoff:
            continue
        key = (row["date"], title or sid)
        rank = (bool((row.get("summary") or "").strip()), bool(row["has_playback"]),
                bool(row.get("speech")))
        if key not in slots or rank > slots[key][0]:
            slots[key] = rank, row
    return ordered_lectures(row for _, row in slots.values())


def state(row):
    if (row.get("summary") or "").strip():
        return "sent" if row.get("emailed_at") else "saved"
    if row.get("speech"):
        return "transcript"
    return "playback" if row["has_playback"] else "unlisted"


def slide_note(db, sid, title, model):
    """Export only. Never let a slide-only note suppress future audio processing."""
    pages = db.get_done_ppt_pages(sid)
    if len(pages) < 5 or sum(len(p["text"].strip()) for p in pages) < 1500:
        return None
    content, _ = bucketer.assemble("", None, pages)
    prompt = ("本讲仅有课件截图识别文字，未取得录音。仅据可辨认的课件整理详细复习笔记，"
              "保留概念、公式、步骤和示例。不要推测教师口述或补写无法辨认的内容。\n")
    try:
        summary, used = model.summarize(title, prompt + content)
    except RuntimeError:
        return None
    print(f"[Semester] Slide notes from {len(pages)} pages via {used}, {len(summary)} chars")
    return "> **课件整理**　导出时录音暂不可用，本讲仅依据课堂投影片整理，不含口头讲解。\n\n" + summary


def deliver(db, mail, title, rows, cutoff, model=None):
    """Send only a complete set of recorded lectures, marking new notes after SMTP."""
    included = [row for row in rows if state(row) != "unlisted"]
    notes, unsent = {}, []
    for row in included:
        sid = row["sub_id"]
        saved = db.get_lecture(sid) or {}
        if not (saved.get("summary") or "").strip():
            if (model and row["date"] == cutoff and saved.get("error_stage") == "no_video"
                    and not saved.get("transcript")):
                note = slide_note(db, sid, title, model)
                if note:
                    notes[sid] = note
                    print(f"[Semester] {row['date']} slides only, recording still pending")
                    continue
            print(f"[Semester] Missing {row['date']} ({saved.get('error_stage') or 'empty'})")
            continue
        notes[sid] = saved["summary"]
        if not saved.get("emailed_at"):
            unsent.append(sid)
    if not notes or len(notes) != len(included):
        return False
    document = render_markdown(title, included, notes, {},
                               description=f"课堂笔记 · 截至 {cutoff}")
    if not mail.send_markdown(title, document, len(notes), 0):
        return False
    db.mark_emailed_batch(unsent)
    print(f"[Semester] Delivered {len(notes)} lectures, {len(unsent)} newly marked sent")
    return True


def export(client, db, drive, plans, cutoff):
    mail = Emailer()
    queue = []
    for course, detail, rows in plans:
        for row in rows:
            if state(row) not in ("transcript", "playback"):
                continue
            db.upsert_course(course, detail["title"], detail["teacher"])
            db.insert_lecture(row["sub_id"], course, row["sub_title"], row["date"])
            if db.get_lecture(row["sub_id"])["course_id"] != course:
                raise ValueError("Lecture ID belongs to a different course")
            queue.append((course, detail["title"], row))
    print(f"[Semester] Backfill {len(queue)} lectures")
    model = None
    if queue:
        model = Summarizer()
        # Limit extra ModelScope choices to this manual export. Some listed
        # models return HTTP 400 when no inference provider is serving them.
        for provider in model.providers:
            if provider["name"] == "modelscope":
                choices = ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-27B",
                           "deepseek-ai/DeepSeek-V4.1-Flash-1214", "Qwen/Qwen3.5-27B",
                           "MiniMax/MiniMax-M3", "ZhipuAI/GLM-4.7-Flash"]
                provider["models"] = list(dict.fromkeys(choices + provider["models"]))
        reporter = Reporter()
        scheduler = Scheduler(reporter=reporter)
        try:
            drive(client, db, scheduler, Transcriber(), model, reporter, queue, [])
        finally:
            scheduler.shutdown()
    incomplete = []
    for index, (_, detail, rows) in enumerate(plans, 1):
        print(f"[Semester] Export #{index}")
        if not deliver(db, mail, detail["title"], rows, cutoff, model):
            incomplete.append(index)
    if incomplete:
        raise RuntimeError(f"Withheld incomplete or undelivered exports {incomplete}")


def run_primary_semester(login, check_session, drive):
    if os.getenv("GITHUB_WORKFLOW") != "Single Run" or config.AUDIO_ONLY_2:
        raise RuntimeError("Only available via Single Run on account one")
    cutoff, courses, mode = parse_selector(config.RUN_SELECTOR)
    uri = Path(config.DB_PATH).resolve().as_uri() + "?mode=ro"
    client = ICourseClient(login())
    plans = []
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for index, course in enumerate(courses, 1):
            check_session(client)
            detail = client.get_course_detail(course)
            if not detail["lectures"]:
                raise RuntimeError(f"Empty iCourse listing for course #{index}")
            rows = plan(conn, course, detail["lectures"], cutoff)
            plans.append((course, detail, rows))
            for row in rows:
                print(f"[Semester] #{index} {row['date']} {state(row)} "
                      f"{row.get('error_stage') or '-'}")
                if mode == "audit" and state(row) in ("transcript", "playback"):
                    sid = row["sub_id"]
                    pages, size = conn.execute(
                        "SELECT count(*), sum(length(text)) FROM ppt_pages "
                        "WHERE sub_id=? AND ocr_status='done' AND length(text)>0", (sid,)
                    ).fetchone()
                    segments = client.get_transcript_segments(sid) or []
                    end = segments[-1]["end_ms"] // 1000 if segments else 0
                    print(f"[Semester] {row['date']} stored={row.get('speech')} pages={pages} "
                          f"ocr_chars={size} segments={len(segments)} end_sec={end}")
    if mode == "send":
        db = Database()
        with closing(db.conn):
            export(client, db, drive, plans, cutoff)

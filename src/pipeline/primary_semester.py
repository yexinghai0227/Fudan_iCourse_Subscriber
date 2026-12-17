"""Manual account-one semester exports using the original lecture summaries."""
import os
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from src.api.icourse import ICourseClient, _extract_date_from_sub
from src.pipeline.audio_semester import ordered_lectures
from src.runtime import config


def parse_selector(selector):
    match = re.fullmatch(r"semester1:(\d{4}-\d{2}-\d{2}):([0-9]+(?:,[0-9]+)*):(audit)", selector)
    if not match:
        raise ValueError("Expected semester1:YYYY-MM-DD:course_ids:audit")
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


def run_primary_semester(login, check_session, drive):
    if os.getenv("GITHUB_WORKFLOW") != "Single Run" or config.AUDIO_ONLY_2:
        raise RuntimeError("Only available via Single Run on account one")
    cutoff, courses, mode = parse_selector(config.RUN_SELECTOR)
    uri = Path(config.DB_PATH).resolve().as_uri() + "?mode=ro"
    client = ICourseClient(login())
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for index, course in enumerate(courses, 1):
            check_session(client)
            detail = client.get_course_detail(course)
            if not detail["lectures"]:
                raise RuntimeError(f"Empty iCourse listing for course #{index}")
            rows = plan(conn, course, detail["lectures"], cutoff)
            for row in rows:
                print(f"[Semester] #{index} {row['date']} {state(row)} "
                      f"{row.get('error_stage') or '-'}")

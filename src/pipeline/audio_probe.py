"""Inspect accessible lecture tracks without logging URLs, audio or transcripts."""
import json
from io import BytesIO
import subprocess
import numpy as np


def _read(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=50)
        return p.stdout if not p.returncode else b""
    except subprocess.TimeoutExpired:
        return b""


def probe_track(client, source, asr):
    url, headers = client.get_stream_params(client.sign_video_url(source))
    args = ["-v", "error", "-headers", headers, "-rw_timeout", "15000000"]
    streams = _read(["ffprobe", *args, "-select_streams", "a", "-show_entries",
                     "stream=channels,codec_name,duration", "-of", "json", url])
    if not streams:
        print("[Probe] Metadata unavailable")
        return
    for i, track in enumerate(json.loads(streams)["streams"]):
        channels = int(track["channels"])
        print(f"[Probe] audio {i}, channels={channels}, seconds={track.get('duration')}")
        if not 1 <= channels <= 8:
            continue
        data = _read(["ffmpeg", *args, "-ss", "1500", "-i", url, "-t", "60",
                      "-map", f"0:a:{i}", "-ar", "16000", "-f", "f32le", "-"])
        if not data:
            print("[Probe] Sample unavailable")
            continue
        samples = np.frombuffer(data, dtype="<f4").reshape(-1, channels)
        mix = np.column_stack((samples, samples.mean(axis=1)))
        rms = 10 * np.log10(np.maximum(1e-12, (mix ** 2).mean(axis=0)))
        levels = [round(float(level), 1) for level in rms]
        print(f"[Probe] RMS dBFS channels then mono: {levels}")
        if channels > 1 and levels[0] > -50 and levels[0] - levels[-1] >= 12:
            # Compare the same minute of speech in two downmixes. Never log text.
            for label, signal in (("mono", mix[:, -1]), ("left", mix[:, 0])):
                pcm = BytesIO(signal.astype("<f4").tobytes())
                text, segments = asr._consume_pcm_stream(
                    pcm.read, lambda: True, lambda: b"", lambda: 0,
                    timeout=120, label=f"probe-{label}",
                )
                chars = sum(c.isalnum() for c in text)
                print(f"[Probe] {label} ASR sample: {chars} characters in {len(segments)} clips")


def inspect_audio(client, course, rows, check_session):
    from src.ai.transcriber import Transcriber
    asr = Transcriber()
    sampled = 0
    for n, row in enumerate(rows, 1):
        if not row["has_playback"]:
            continue
        check_session(client)
        sid = row["sub_id"]
        try:
            segments = client.get_transcript_segments(sid) or []
            size = sum(len(s["text"]) for s in segments)
            end = segments[-1]["end_ms"] // 1000 if segments else 0
            print(f"[Probe] Lecture {n}: {len(segments)} captions, {size} chars, last={end}s")
        except Exception as exc:
            print(f"[Probe] Lecture {n}: captions {type(exc).__name__}")
        if sampled >= 2:
            continue
        try:
            info = client.get_sub_info(course, sid)
            videos = info.get("video_list") or {}
            sources = [v["preview_url"] for v in videos.values() if isinstance(v, dict)
                       and str(v.get("preview_url")).endswith(".mp4")]
            print(f"[Probe] Published recordings: {len(sources)}")
            for source in sources[:3]:
                probe_track(client, source, asr)
            if sources:
                sampled += 1
        except Exception as exc:
            print(f"[Probe] Lecture {n}: metadata {type(exc).__name__}")

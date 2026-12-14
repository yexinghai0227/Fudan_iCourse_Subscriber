"""Local extractive lecture notes from timestamped ASR, with no network calls."""
from collections import Counter, defaultdict
from math import log, sqrt
import re


def _time(ms):
    seconds = int(ms) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _terms(text):
    # Character n-grams work on Chinese speech without a segmentation dictionary.
    terms = Counter()
    for token in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]{3,}", text.lower()):
        if token.isascii():
            terms[token] += 1
        else:
            for width in (2, 3):
                terms.update(token[i:i + width] for i in range(len(token) - width + 1))
    return terms


def _chunks(segments):
    sections = defaultdict(list)
    start = None
    current = ""
    for seg in segments:
        text = (seg["text"] or "").strip()
        if not text or text.startswith("[注意：从 "):
            continue
        t = seg["start_ms"]
        if current and (len(current) >= 115 or t // 600000 != start // 600000):
            sections[start // 600000].append((start, current))
            current = ""
        if not current:
            start = t
        current += ("，" if current and current[-1] not in "。！？；，" else "") + text
    if current:
        sections[start // 600000].append((start, current))
    return sections


def _dot(a, b):
    return sum(weight * b.get(term, 0) for term, weight in a.items())


def _unit(counts):
    norm = sqrt(_dot(counts, counts)) or 1
    return {k: v / norm for k, v in counts.items()}


def extract_notes(segments):
    """Rank representative passages within each ten minutes, penalizing duplicates."""
    sections = _chunks(segments)
    df = Counter()
    for group in sections.values():
        df.update(set(_terms("".join(text for _, text in group))))
    result = ["### 录音重点摘编", "> 本讲由本地程序从语音转写中选取代表性段落，时间为录音起点后的分、秒。人名和术语可能有识别误差。"]
    selected = 0
    for group in sections.values():
        candidates = []
        center = Counter()
        for t, text in group:
            counts = _terms(text)
            if len(counts) < 10:
                continue
            vector = _unit({k: sqrt(v) * (1 + log((1 + len(sections)) / (1 + df[k])))
                            for k, v in counts.items()})
            candidates.append((t, text, vector))
            center.update(vector)
        center = _unit(center)
        chosen = []
        while candidates and len(chosen) < 3:
            def score(item):
                _, text, vec = item
                cue = bool(re.search("关键|本质|含义|所谓|区别|特点|原因|第一|总之|注意|考试|作业", text))
                overlap = max((_dot(vec, prev[2]) for prev in chosen), default=0)
                return _dot(vec, center) + .08 * cue - .55 * overlap
            best = max(candidates, key=score)
            candidates.remove(best)
            if all(_dot(best[2], prev[2]) < .75 for prev in chosen):
                chosen.append(best)
        if chosen:
            result.append(f"#### {_time(group[0][0])} 起")
            for t, text, _ in sorted(chosen, key=lambda x: x[0]):
                result.append(f"- **{_time(t)}**　{text}")
                selected += len(text)
    if selected < 300:
        raise ValueError("Insufficient source material for local extracts")
    return "\n\n".join(result)

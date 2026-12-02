"""Privacy-safe usage counters for the web app.

Stores only counts per day: sessions, turns, language, tool name, input kind, key mode, thumbs and the optional
?src= tag a share link carries. No question text, no replies, no IP addresses, no user ids. In memory only, so
the counters reset when the Render free instance restarts; the per-turn log line (see log_turn) is the durable
record while Render keeps its logs.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, defaultdict

log = logging.getLogger("voice.stats")
SRC_RE = re.compile(r"[^a-z0-9_-]")
MAX_SRC = 24
MAX_SRC_TAGS = 50  # per day; caps memory if someone sprays random tags
STARTED = time.time()
DAYS: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))


def clean_src(raw: str | None) -> str:
    return SRC_RE.sub("", (raw or "").lower())[:MAX_SRC]


def _day() -> str:
    return time.strftime("%Y-%m-%d")


def _bump(group: str, key: str, n: int = 1) -> None:
    c = DAYS[_day()][group]
    if key not in c and group == "src" and len(c) >= MAX_SRC_TAGS:
        key = "other"
    c[key] += n
    for old in sorted(DAYS)[:-14]:  # keep two weeks
        del DAYS[old]


def session(src: str) -> None:
    _bump("total", "sessions")
    _bump("src", src or "direct")


def feedback(value: str, src: str) -> None:
    if value in ("up", "down"):
        _bump("feedback", value)
        _bump("feedback_src", f"{src or 'direct'}:{value}")


def log_turn(*, src: str, kind: str, language: str | None, tools: list[str], key_mode: str,
             ok: bool, total_s: float | None, provider: str | None) -> None:
    lang = language or "unknown"
    _bump("total", "turns")
    _bump("language", lang)
    _bump("kind", kind)
    _bump("key_mode", key_mode)
    _bump("src_turns", src or "direct")
    _bump("outcome", "ok" if ok else "error")
    for t in tools or ["(none)"]:
        _bump("tool", t)
    log.warning("TURN %s", json.dumps({"day": _day(), "src": src or "direct", "kind": kind, "lang": lang,
                                       "tools": tools, "key": key_mode, "ok": ok, "total_s": total_s,
                                       "provider": provider}, separators=(",", ":")))


def snapshot() -> dict:
    return {"since_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(STARTED)),
            "note": "in-memory; resets when the instance restarts or sleeps",
            "days": {d: {g: dict(c) for g, c in groups.items()} for d, groups in sorted(DAYS.items())}}

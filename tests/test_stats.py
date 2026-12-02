"""Usage counters: privacy (no text/IP), /stats gating, src tags, feedback."""
import json

import pytest

from fastapi.testclient import TestClient

from app import pipeline, server, stats
from tests.test_pipeline import ScriptedLLM, fake_tts


@pytest.fixture(autouse=True)
def _no_stt(monkeypatch):
    monkeypatch.setenv("VOICE_NO_STT", "1")


def _client(monkeypatch):
    monkeypatch.setenv("VOICE_NO_STT", "1")
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy")
    orig = pipeline.run_turn

    async def run_turn(**kw):
        kw.setdefault("tts_fn", fake_tts)
        return await orig(**kw)
    monkeypatch.setattr(server, "run_turn", run_turn)
    stats.DAYS.clear()
    return TestClient(server.app)


def test_clean_src():
    assert stats.clean_src("RVITM-ISE7a!<script>") == "rvitm-ise7ascript"
    assert len(stats.clean_src("a" * 99)) == 24 and stats.clean_src(None) == ""


def test_stats_404_without_token(monkeypatch):
    monkeypatch.delenv("STATS_TOKEN", raising=False)
    with TestClient(server.app) as c:
        assert c.get("/stats").status_code == 404
        assert c.get("/stats?token=").status_code == 404


def test_stats_needs_matching_token(monkeypatch):
    monkeypatch.setenv("STATS_TOKEN", "s3cret-token")
    with TestClient(server.app) as c:
        assert c.get("/stats?token=wrong").status_code == 404
        assert c.get("/stats?token=s3cret-token").status_code == 200
        assert c.get("/stats", headers={"x-stats-token": "s3cret-token"}).status_code == 200


def test_turn_is_counted_without_text_or_ip(monkeypatch, caplog):
    monkeypatch.setenv("STATS_TOKEN", "tok")
    question = "When is the CN exam? my secret phrase xyzzy"
    with _client(monkeypatch) as c:
        server.STATE["llm"] = ScriptedLLM()
        with c.websocket_connect("/ws?src=RVITM-ISE7A", headers={"x-forwarded-for": "203.0.113.9"}) as ws:
            ws.receive_json()
            ws.send_json({"type": "text", "text": question})
            while ws.receive_json()["type"] not in ("done", "error"):
                pass
            ws.send_json({"type": "feedback", "value": "up"})
            ws.send_json({"type": "feedback", "value": "<script>"})  # ignored
        snap = c.get("/stats?token=tok").json()
    day = next(iter(snap["days"].values()))
    assert day["total"] == {"sessions": 1, "turns": 1}
    assert day["src"] == {"rvitm-ise7a": 1} and day["kind"] == {"text": 1}
    assert day["tool"] and day["language"] and day["feedback"] == {"up": 1}
    blob = json.dumps(snap) + "".join(r.getMessage() for r in caplog.records)
    assert "xyzzy" not in blob and "203.0.113.9" not in blob
    assert any(r.getMessage().startswith("TURN ") for r in caplog.records)


def test_health_has_cors_for_landing_page():
    with TestClient(server.app) as c:
        r = c.get("/health")
    assert r.json()["ok"] and r.headers["access-control-allow-origin"] == "https://mathuryashash.github.io"

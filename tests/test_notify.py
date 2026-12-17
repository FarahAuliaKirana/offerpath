import pytest

from offerpath import db, notify, pipeline
from offerpath.models import Job
from offerpath.scoring import score_job


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    for title, loc in [("AI Engineer Intern <LLM>", "Jakarta"), ("AI Engineer Intern", "San Francisco, CA"),
                       ("Marketing Intern", "Jakarta"), ("Machine Learning Intern", "Bekasi")]:
        job = Job(title=title, company="Tokopedia", location=loc,
                  description="LLM, RAG, Python, PyTorch, production. Paid internship, uang saku.")
        db.upsert_job(c, job, score_job(job))
    return c


def test_only_new_reachable_untracked_openings(conn):
    titles = {r["title"] for r in notify.new_openings(conn, min_score=60)}
    assert titles == {"AI Engineer Intern <LLM>", "Machine Learning Intern"}  # abroad + marketing excluded
    ml = next(r["id"] for r in notify.new_openings(conn, 60) if r["title"] == "Machine Learning Intern")
    pipeline.change_status(conn, ml, "sudah_daftar")
    assert {r["title"] for r in notify.new_openings(conn, 60)} == {"AI Engineer Intern <LLM>"}


def test_digest_escapes_html_and_is_empty_when_nothing_new(conn):
    text = notify.digest(notify.new_openings(conn, 60), [])
    assert "&lt;LLM&gt;" in text and "<LLM>" not in text
    assert notify.digest([], []) is None


def test_watermark_moves_only_after_successful_send(conn, monkeypatch):
    def fail(text):
        raise RuntimeError("network down")
    monkeypatch.setattr(notify, "send", fail)
    with pytest.raises(RuntimeError):
        notify.run(conn, 60)
    assert len(notify.new_openings(conn, 60)) == 2  # not marked as announced

    sent = []
    monkeypatch.setattr(notify, "send", sent.append)
    assert notify.run(conn, 60)["sent"] and len(sent) == 1
    assert notify.new_openings(conn, 60) == []      # announced once
    assert not notify.run(conn, 60)["sent"]          # nothing new → no message

    assert notify.run(conn, 60, dry_run=True)["text"] is None


def test_send_requires_credentials(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with pytest.raises(RuntimeError, match="TELEGRAM_BOT_TOKEN"):
        notify.send("hi")

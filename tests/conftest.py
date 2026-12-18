import os
from pathlib import Path

import pytest

# Set OFFERPATH_TEST_DATABASE_URL=postgresql://... to run the whole suite against Postgres
# (CI does). Every test then starts from an empty schema.
PG_URL = os.getenv("OFFERPATH_TEST_DATABASE_URL")


@pytest.fixture(autouse=True)
def _isolated_profile(tmp_path, monkeypatch):
    """Tests always score with the ai-ml preset and never touch the real data/ dir."""
    from offerpath import config

    monkeypatch.setenv("OFFERPATH_PROFILE", "ai-ml")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    config.load_preferences.cache_clear()
    yield
    config.load_preferences.cache_clear()


@pytest.fixture(autouse=True)
def _backend(monkeypatch):
    """In Postgres mode, a new database (":memory:" or a file that doesn't exist yet) becomes
    a freshly reset Postgres schema. Existing SQLite files stay SQLite (migration tests)."""
    if not PG_URL:
        yield
        return
    from offerpath import db

    real, reset = db.connect, []

    def connect(path=None):
        p = None if path is None else str(path)
        if p is None or p == ":memory:" or not Path(p).exists():
            if not reset:
                c = real(PG_URL)
                c.executescript("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
                c.close()
                reset.append(True)
            return real(PG_URL)
        return real(path)
    monkeypatch.setattr(db, "connect", connect)
    yield

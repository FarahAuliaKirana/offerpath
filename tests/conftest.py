import pytest


@pytest.fixture(autouse=True)
def _isolated_profile(tmp_path, monkeypatch):
    """Tests always score with the ai-ml preset and never touch the real data/ dir."""
    from offerpath import config

    monkeypatch.setenv("OFFERPATH_PROFILE", "ai-ml")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    config.load_preferences.cache_clear()
    yield
    config.load_preferences.cache_clear()

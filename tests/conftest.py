import pytest


@pytest.fixture(autouse=True)
def _no_real_toasts(monkeypatch):
    """Never pop a desktop notification from a test run (ADR-0022)."""
    from ai_memory import notify

    monkeypatch.setattr(notify, "toast", lambda title, body: False)
